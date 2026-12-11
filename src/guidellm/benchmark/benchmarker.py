"""
Benchmark execution orchestration and lifecycle management.

Provides the core benchmarking engine that coordinates request scheduling,
data aggregation, and result compilation across execution strategies and
environments. The Benchmarker manages the complete benchmark lifecycle from
request submission through result compilation while implementing thread-safe
singleton operations for consistent state management across concurrent workflows.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import inspect
import threading
import uuid
from abc import ABC
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from contextvars import ContextVar
from types import TracebackType
from typing import Any, Generic

from guidellm.benchmark.profiles import Profile
from guidellm.benchmark.progress import BenchmarkerProgress
from guidellm.benchmark.schemas import (
    BenchmarkAccumulatorT,
    BenchmarkConfig,
    BenchmarkT,
)
from guidellm.collectors import CollectorProcess
from guidellm.logger import logger
from guidellm.scheduler import (
    BackendInterface,
    Constraint,
    Environment,
    RequestT,
    ResponseT,
    Scheduler,
    SchedulerState,
    SchedulingStrategy,
    prefetch_requests,
)
from guidellm.schemas import DatasetIterT
from guidellm.schemas.benchmark import GoodputSLO, TransientPhaseConfig
from guidellm.schemas.benchmark.warnings import (
    WarningRuleArgs,
    default_warning_rules,
)
from guidellm.utils.mixins import InfoMixin
from guidellm.utils.singleton import ThreadSafeSingletonMixin

__all__ = [
    "DEFAULT_LIVE_RESPONSE_QUEUE_SIZE",
    "Benchmarker",
    "ensure_not_in_live_response_callback",
    "validate_live_response_options",
]

DEFAULT_LIVE_RESPONSE_QUEUE_SIZE: int = 256
_in_live_response_callback: ContextVar[bool] = ContextVar(
    "in_live_response_callback", default=False
)


def ensure_not_in_live_response_callback() -> None:
    """Reject a nested benchmark before it can block on the current run's lock.

    :raises RuntimeError: If called from a live-response callback
    """
    if _in_live_response_callback.get():
        raise RuntimeError(
            "Cannot start a benchmark from a live response callback. "
            "Start the follow-up benchmark after the current run returns."
        )


def _is_async_callable(callback: Any) -> bool:
    if inspect.iscoroutinefunction(callback):
        return True
    if isinstance(callback, functools.partial):
        return _is_async_callable(callback.func)
    return callable(callback) and inspect.iscoroutinefunction(type(callback).__call__)


def validate_live_response_options(
    on_response: Callable[[Any], Awaitable[Any]] | None,
    on_response_queue_size: int,
) -> None:
    """
    Validate live-response callback and bounded-queue configuration.

    :param on_response: Optional asynchronous callback to validate
    :param on_response_queue_size: Maximum number of buffered live responses
    :raises TypeError: If ``on_response`` is provided and is not an async callable
    :raises ValueError: If ``on_response_queue_size`` is not an int >= 1
    """
    if (
        isinstance(on_response_queue_size, bool)
        or not isinstance(on_response_queue_size, int)
        or on_response_queue_size < 1
    ):
        raise ValueError("on_response_queue_size must be an integer >= 1")
    if on_response is not None and not _is_async_callable(on_response):
        raise TypeError(
            "on_response must be an async callable (for example, an `async def` "
            "function or a callable object with `async def __call__`). Offload "
            "blocking synchronous work inside the callback with "
            "`asyncio.to_thread(...)`."
        )


class _LiveResponseDispatcher:
    """Dispatch live responses in FIFO order with a bounded non-blocking buffer."""

    def __init__(
        self,
        callback: Callable[[Any], Awaitable[Any]],
        max_queue_size: int = DEFAULT_LIVE_RESPONSE_QUEUE_SIZE,
    ) -> None:
        validate_live_response_options(callback, max_queue_size)
        self._callback = callback
        self._max_queue_size = max_queue_size
        self._queue: deque[Any] = deque()
        self._wake = asyncio.Event()
        self._closed = False
        self._cancelling = False
        self._dropped = 0
        self._task: asyncio.Task[None] | None = None

    @property
    def dropped_count(self) -> int:
        return self._dropped

    async def __aenter__(self) -> _LiveResponseDispatcher:
        self._task = asyncio.create_task(self._run())
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        _ = (exc_val, exc_tb)
        if self._task is None:
            return
        if exc_type is not None and not issubclass(exc_type, Exception):
            await self._cancel()
            return
        self._closed = True
        self._wake.set()
        try:
            await asyncio.shield(self._task)
        except asyncio.CancelledError:
            await self._cancel()
            raise
        finally:
            self._task = None
            if self._dropped > 0:
                logger.warning(
                    "Dropped {} live response(s) because the live response queue "
                    "(capacity {}) filled faster than the callback consumed them",
                    self._dropped,
                    self._max_queue_size,
                )

    def has_capacity(self) -> bool:
        return len(self._queue) < self._max_queue_size

    def record_drop(self) -> None:
        self._dropped += 1
        if self._dropped == 1:
            logger.warning(
                "Live response queue reached capacity ({}); dropping new "
                "live responses until the callback catches up",
                self._max_queue_size,
            )

    def enqueue(self, item: Any) -> bool:
        if not self.has_capacity():
            self.record_drop()
            return False
        self._queue.append(item)
        self._wake.set()
        return True

    async def _cancel(self) -> None:
        if self._task is None:
            return
        self._cancelling = True
        self._closed = True
        self._queue.clear()
        self._wake.set()
        self._task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self._task
        self._task = None

    async def _invoke_callback(self, item: Any) -> None:
        token = _in_live_response_callback.set(True)
        try:
            await self._callback(item)
        finally:
            _in_live_response_callback.reset(token)

    async def _cancel_callback_task(self, callback_task: asyncio.Task[None]) -> None:
        if callback_task.done():
            return
        callback_task.cancel()
        try:
            await callback_task
        except asyncio.CancelledError:
            pass
        except Exception as cleanup_err:  # noqa: BLE001
            logger.error(
                "Error in live response callback during cancellation: {}",
                type(cleanup_err).__name__,
            )

    async def _run(self) -> None:
        while not self._cancelling:
            while not self._queue:
                if self._closed or self._cancelling:
                    return
                self._wake.clear()
                await self._wake.wait()
            if self._cancelling:
                return
            item = self._queue.popleft()
            callback_task = asyncio.create_task(self._invoke_callback(item))
            try:
                await asyncio.shield(callback_task)
            except asyncio.CancelledError as err:
                if self._cancelling:
                    await self._cancel_callback_task(callback_task)
                    return
                logger.error("Error in live response callback: {}", type(err).__name__)
            except Exception as err:  # noqa: BLE001
                logger.error("Error in live response callback: {}", type(err).__name__)


@contextlib.asynccontextmanager
async def _open_live_dispatcher(
    on_response: Callable[[Any], Awaitable[Any]] | None,
    on_response_queue_size: int = DEFAULT_LIVE_RESPONSE_QUEUE_SIZE,
) -> AsyncIterator[_LiveResponseDispatcher | None]:
    if on_response is None:
        yield None
        return
    async with _LiveResponseDispatcher(
        on_response, max_queue_size=on_response_queue_size
    ) as dispatcher:
        yield dispatcher


class Benchmarker(
    Generic[BenchmarkT, RequestT, ResponseT],
    ABC,
    ThreadSafeSingletonMixin,
):
    """
    Orchestrates benchmark execution across scheduling strategies.

    Coordinates benchmarking runs by managing request scheduling, metric aggregation,
    and result compilation. Implements a thread-safe singleton pattern to ensure
    consistent state management across concurrent operations while supporting multiple
    scheduling strategies and execution environments.
    """

    def __init__(self) -> None:
        """Initialize the benchmarker outside any live-response callback."""
        ensure_not_in_live_response_callback()
        super().__init__()

    async def run(
        self,
        accumulator_class: type[BenchmarkAccumulatorT],
        benchmark_class: type[BenchmarkT],
        requests: DatasetIterT[RequestT],
        backend: BackendInterface[RequestT, ResponseT],
        profile: Profile,
        environment: Environment,
        warmup: TransientPhaseConfig,
        cooldown: TransientPhaseConfig,
        progress: BenchmarkerProgress[BenchmarkAccumulatorT, BenchmarkT],
        sample_size: int | None = None,
        prefer_response_metrics: bool = True,
        slo: GoodputSLO | None = None,
        confidence: float | None = 0.95,
        warnings: list[WarningRuleArgs] | None = None,
        collectors: CollectorProcess | None = None,
        on_response: Callable[[Any], Awaitable[Any]] | None = None,
        on_response_queue_size: int = DEFAULT_LIVE_RESPONSE_QUEUE_SIZE,
    ) -> AsyncIterator[BenchmarkT]:
        """
        Execute benchmark runs across scheduling strategies in the profile.

        :param accumulator_class: Class for accumulating metrics during execution
        :param benchmark_class: Class for constructing final benchmark results
        :param requests: Request datasets to process across strategies
        :param backend: Backend interface for executing requests
        :param profile: Profile defining scheduling strategies and constraints
        :param environment: Environment for execution coordination
        :param warmup: Warmup phase configuration before benchmarking
        :param cooldown: Cooldown phase configuration after benchmarking
        :param progress: Tracker for benchmark lifecycle events
        :param sample_size: Maximum number of requests per status group
            (completed, errored, incomplete) to retain full data for.
            None keeps all, 0 strips all, N > 0 uses reservoir sampling.
        :param prefer_response_metrics: Whether to prefer response metrics over
            request metrics, defaults to True
        :param slo: Per-request latency objectives defining which requests count
            toward goodput, or None to disable goodput measurement
        :param confidence: Two-sided confidence level for the intervals reported
            alongside request-level metrics, or None to omit them
        :param warnings: Post-benchmark warning checks. None uses the defaults.
        :param collectors: Started collector process, told when each benchmark
            starts and stops, whose results are added to each benchmark
        :param on_response: Optional asynchronous callback (``async def`` or
            callable with ``async def __call__``) executed sequentially in FIFO
            order by a dedicated task on the benchmark's asyncio event loop.
            Offload blocking synchronous or CPU-bound work inside the callback
            with ``asyncio.to_thread(...)``. Non-async callables raise
            :class:`TypeError` before execution starts. Payloads are deep-copied
            and isolated from the compiled benchmark report. When the bounded
            buffer is full, newly arriving live responses are dropped with a
            warning rather than blocking scheduler draining; all buffered items
            are drained before each benchmark yields. Exceptions and
            :class:`asyncio.CancelledError` raised by the callback are logged
            and isolated, whereas cancelling the benchmark task itself cancels
            the dispatcher immediately and propagates cancellation.
        :param on_response_queue_size: Maximum number of pending live responses
            buffered when ``on_response`` is slower than incoming completions
            (must be >= 1, defaults to ``DEFAULT_LIVE_RESPONSE_QUEUE_SIZE``)
        :yield: Compiled benchmark result for each strategy execution
        :raises TypeError: If ``on_response`` is provided and is not async
        :raises ValueError: If ``on_response_queue_size`` is less than 1
        :raises RuntimeError: If a live-response callback tries to start a benchmark
        :raises Exception: If benchmark execution or compilation fails
        """
        ensure_not_in_live_response_callback()
        validate_live_response_options(on_response, on_response_queue_size)

        with self.thread_lock:
            await progress.on_initialize(profile)

            run_id = str(uuid.uuid4())
            strategies_generator = profile.strategies_generator()
            strategy: SchedulingStrategy | None
            constraints: dict[str, Constraint] | None
            strategy, constraints = next(strategies_generator)

            while strategy is not None:
                logger.info("Starting benchmark for strategy: {}", strategy)
                await progress.on_benchmark_start(strategy)

                prefetch_stop_event = threading.Event()
                try:
                    strategy_requests = await asyncio.to_thread(
                        prefetch_requests,
                        requests,
                        strategy.prefetch_count(),
                        on_fetched=progress.on_requests_prefetched,
                        stop_event=prefetch_stop_event,
                    )
                finally:
                    prefetch_stop_event.set()

                config = BenchmarkConfig(
                    run_id=run_id,
                    run_index=len(profile.completed_strategies),
                    strategy=strategy,
                    constraints=(
                        {
                            key: InfoMixin.extract_from_obj(val)
                            for key, val in constraints.items()
                        }
                        if isinstance(constraints, dict)
                        else {"constraint": InfoMixin.extract_from_obj(constraints)}
                        if constraints
                        else {}
                    ),
                    sample_size=sample_size,
                    warmup=warmup,
                    cooldown=cooldown,
                    prefer_response_metrics=prefer_response_metrics,
                    slo=slo,
                    confidence=confidence,
                    warnings=(
                        default_warning_rules() if warnings is None else warnings
                    ),
                    profile=InfoMixin.extract_from_obj(profile),
                    requests=InfoMixin.extract_from_obj(requests),
                    backend=InfoMixin.extract_from_obj(backend),
                    environment=InfoMixin.extract_from_obj(environment),
                )
                accumulator = accumulator_class(config=config)
                scheduler: Scheduler[RequestT, ResponseT] = Scheduler()

                if collectors:
                    await collectors.benchmark_started()
                try:
                    scheduler_state = await self._consume_scheduler_updates(
                        scheduler=scheduler,
                        requests=strategy_requests,
                        backend=backend,
                        strategy=strategy,
                        environment=environment,
                        constraints=constraints,
                        accumulator=accumulator,
                        progress=progress,
                        on_response=on_response,
                        on_response_queue_size=on_response_queue_size,
                    )
                finally:
                    if collectors:
                        await collectors.benchmark_stopped()

                await progress.on_benchmark_compile()

                benchmark = benchmark_class.compile(
                    accumulator=accumulator,
                    scheduler_state=scheduler_state,  # type: ignore[arg-type]
                )
                if collectors:
                    benchmark = benchmark.model_copy(
                        update={
                            "collectors": await collectors.results(
                                benchmark.start_time, benchmark.end_time
                            )
                        }
                    )

                await progress.on_benchmark_complete(benchmark)

                yield benchmark

                try:
                    strategy, constraints = strategies_generator.send(benchmark)
                except StopIteration:
                    strategy = None
                    constraints = None

            logger.info("All benchmarks finalized")
            await progress.on_finalize()

    async def _consume_scheduler_updates(
        self,
        *,
        scheduler: Scheduler[RequestT, ResponseT],
        requests: DatasetIterT[RequestT],
        backend: BackendInterface[RequestT, ResponseT],
        strategy: SchedulingStrategy,
        environment: Environment,
        constraints: dict[str, Constraint] | None,
        accumulator: BenchmarkAccumulatorT,
        progress: BenchmarkerProgress[BenchmarkAccumulatorT, BenchmarkT],
        on_response: Callable[[Any], Awaitable[Any]] | None,
        on_response_queue_size: int = DEFAULT_LIVE_RESPONSE_QUEUE_SIZE,
    ) -> SchedulerState | None:
        scheduler_state: SchedulerState | None = None
        async with _open_live_dispatcher(
            on_response, on_response_queue_size=on_response_queue_size
        ) as dispatcher:
            async for (
                response,
                request,
                request_info,
                scheduler_state,
            ) in scheduler.run(
                requests=requests,
                backend=backend,
                strategy=strategy,
                env=environment,
                **constraints or {},
            ):
                try:
                    if dispatcher is None:
                        accumulator.update_estimate(
                            response,
                            request,
                            request_info,
                            scheduler_state,
                        )
                    elif dispatcher.has_capacity():
                        live_response = accumulator.update_estimate(
                            response,
                            request,
                            request_info,
                            scheduler_state,
                            capture_live_response=True,
                        )
                        if live_response is not None:
                            dispatcher.enqueue(live_response)
                    else:
                        accumulator.update_estimate(
                            response,
                            request,
                            request_info,
                            scheduler_state,
                        )
                        if accumulator.is_live_response_update(request_info):
                            dispatcher.record_drop()
                    await progress.on_benchmark_update(accumulator, scheduler_state)
                except Exception as err:  # noqa: BLE001
                    logger.error("Error updating benchmark estimate/progress: {}", err)
        return scheduler_state
