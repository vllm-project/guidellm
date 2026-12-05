"""Regression tests for independent concurrent progress observers."""

import asyncio
import threading
import time
from functools import partial
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
from logot import Logot, logged
from pydantic import BaseModel

from guidellm.benchmark import CompositeBenchmarkerProgress
from guidellm.benchmark import benchmarker as module
from guidellm.benchmark.progress import BenchmarkerProgress
from guidellm.benchmark.schemas import (
    GenerativeBenchmark,
    GenerativeBenchmarkAccumulator,
    GenerativeLiveResponse,
)
from guidellm.benchmark.schemas import accumulator as accumulator_module
from guidellm.scheduler import SchedulerState, SynchronousStrategy
from guidellm.schemas import (
    GenerationRequest,
    GenerationResponse,
    GenerativeRequestStats,
    RequestInfo,
    RequestTimings,
    UsageMetrics,
)
from guidellm.schemas.benchmark import TransientPhaseConfig


@pytest.mark.regression
@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [None, "update", "scheduler", "initialize"])
async def test_progress_observers_run_concurrently_and_finalize(monkeypatch, failure):
    """Notify observers concurrently and finalize only when execution completes.

    ## WRITTEN BY AI ##
    """
    hooks = [
        "on_initialize",
        "on_benchmark_start",
        "on_benchmark_update",
        "on_benchmark_compile",
        "on_benchmark_complete",
        "on_finalize",
    ]
    arrivals = dict.fromkeys(hooks, 0)
    gates = {hook: asyncio.Event() for hook in hooks}
    finished = []

    observers = [Mock(spec=BenchmarkerProgress) for _ in range(2)]
    for index, observer in enumerate(observers):
        for hook in hooks:
            setattr(
                observer,
                hook,
                AsyncMock(
                    side_effect=partial(
                        _callback, arrivals, gates, finished, failure, index, hook
                    )
                ),
            )

    strategy = Mock()
    strategy.prefetch_count = Mock(return_value=0)

    def strategies():
        yield strategy, {}

    profile = Mock(completed_strategies=[])
    profile.strategies_generator.side_effect = strategies
    monkeypatch.setattr(module.InfoMixin, "extract_from_obj", lambda _: {})
    monkeypatch.setattr(module, "BenchmarkConfig", Mock())
    accumulator_class = Mock()
    benchmark_class = Mock()
    benchmark_class.compile.side_effect = partial(
        _compile_benchmark, observers, finished, benchmark_class.compile.return_value
    )

    async def schedule(**kwargs):
        yield None, None, None, Mock()
        if failure == "scheduler":
            raise RuntimeError("scheduler failure")

    monkeypatch.setattr(module, "Scheduler", Mock(return_value=Mock(run=schedule)))

    async def consume():
        return [
            result
            async for result in module.Benchmarker().run(
                accumulator_class=accumulator_class,
                benchmark_class=benchmark_class,
                requests=[],
                backend=Mock(),
                profile=profile,
                environment=Mock(),
                warmup=Mock(),
                cooldown=Mock(),
                progress=CompositeBenchmarkerProgress(observers),
            )
        ]

    if failure in ("initialize", "scheduler"):
        with pytest.raises(RuntimeError, match="failure"):
            await asyncio.wait_for(consume(), timeout=3)
    else:
        assert await asyncio.wait_for(consume(), timeout=3) == [
            benchmark_class.compile.return_value
        ]
        assert [o.on_benchmark_complete.await_count for o in observers] == [1, 1]
    for observer in observers:
        observer.on_initialize.assert_awaited_once()
        assert observer.on_benchmark_compile.await_count == int(
            failure not in ("initialize", "scheduler")
        )
        assert observer.on_finalize.await_count == int(
            failure not in ("initialize", "scheduler")
        )
    assert [(index, "on_finalize") in finished for index in range(2)] == [
        failure not in ("initialize", "scheduler")
    ] * 2


def _compile_benchmark(observers, finished, result, **kwargs):
    for observer in observers:
        observer.on_benchmark_compile.assert_awaited_once()
        observer.on_benchmark_complete.assert_not_awaited()
    assert set(finished[-2:]) == {(index, "on_benchmark_compile") for index in range(2)}
    return result


async def _callback(arrivals, gates, finished, failure, index, hook, *args):
    arrivals[hook] += 1
    if arrivals[hook] == 2:
        gates[hook].set()
    await gates[hook].wait()
    # A sequential dispatcher would deadlock waiting for the second observer.
    await asyncio.sleep(0)
    finished.append((index, hook))
    failing_hook = {
        "update": "on_benchmark_update",
        "initialize": "on_initialize",
    }.get(failure)
    if index == 0 and hook == failing_hook:
        raise RuntimeError("observer failure")


class _CompiledBenchmark(BaseModel):
    start_time: float
    end_time: float
    collectors: list[Any] | None = None


def _collector_process(events: list[str]) -> Mock:
    process = Mock()
    process.benchmark_started = AsyncMock(side_effect=lambda: events.append("start"))
    process.benchmark_stopped = AsyncMock(side_effect=lambda: events.append("stop"))
    process.results = AsyncMock(side_effect=lambda start, end: [("result", start, end)])
    return process


@pytest.mark.smoke
@pytest.mark.asyncio
async def test_collectors_wrap_each_benchmark(monkeypatch):
    """Start and stop collectors around each benchmark and attach their results.

    ## WRITTEN BY AI ##
    """
    events: list[str] = []
    collectors = _collector_process(events)
    strategy = Mock()
    strategy.prefetch_count.return_value = 0

    def strategies():
        yield strategy, {}
        yield strategy, {}

    profile = Mock(completed_strategies=[])
    profile.strategies_generator.side_effect = strategies
    monkeypatch.setattr(module.InfoMixin, "extract_from_obj", lambda _: {})
    monkeypatch.setattr(module, "BenchmarkConfig", Mock())
    benchmark_class = Mock()
    benchmark_class.compile.return_value = _CompiledBenchmark(
        start_time=10.0, end_time=20.0
    )

    async def schedule(**kwargs):
        events.append("requests")
        yield None, None, None, Mock()

    monkeypatch.setattr(module, "Scheduler", Mock(return_value=Mock(run=schedule)))

    results = [
        result
        async for result in module.Benchmarker().run(
            accumulator_class=Mock(),
            benchmark_class=benchmark_class,
            requests=[],
            backend=Mock(),
            profile=profile,
            environment=Mock(),
            warmup=Mock(),
            cooldown=Mock(),
            progress=Mock(spec=BenchmarkerProgress),
            collectors=collectors,
        )
    ]

    assert events == ["start", "requests", "stop"] * 2
    assert [result.collectors for result in results] == [[("result", 10.0, 20.0)]] * 2


@pytest.mark.sanity
@pytest.mark.asyncio
async def test_collectors_stop_when_requests_fail(monkeypatch):
    """Stop the collectors even when the benchmark's requests raise.

    ## WRITTEN BY AI ##
    """
    events: list[str] = []
    collectors = _collector_process(events)
    strategy = Mock()
    strategy.prefetch_count.return_value = 0

    def strategies():
        yield strategy, {}

    profile = Mock(completed_strategies=[])
    profile.strategies_generator.side_effect = strategies
    monkeypatch.setattr(module.InfoMixin, "extract_from_obj", lambda _: {})
    monkeypatch.setattr(module, "BenchmarkConfig", Mock())

    async def schedule(**kwargs):
        yield None, None, None, Mock()
        raise RuntimeError("scheduler failure")

    monkeypatch.setattr(module, "Scheduler", Mock(return_value=Mock(run=schedule)))

    with pytest.raises(RuntimeError, match="scheduler failure"):
        async for _ in module.Benchmarker().run(
            accumulator_class=Mock(),
            benchmark_class=Mock(),
            requests=[],
            backend=Mock(),
            profile=profile,
            environment=Mock(),
            warmup=Mock(),
            cooldown=Mock(),
            progress=Mock(spec=BenchmarkerProgress),
            collectors=collectors,
        ):
            pass

    assert events == ["start", "stop"]
    collectors.results.assert_not_awaited()


@pytest.mark.regression
@pytest.mark.asyncio
async def test_prefetching_stops_when_benchmark_task_is_cancelled(monkeypatch):
    """Cancelling a benchmark task signals prefetching to stop loading graphs.

    ## WRITTEN BY AI ##
    """
    real_prefetch_requests = module.prefetch_requests
    stop_events = []
    first_callback = threading.Event()
    prefetch_done = threading.Event()

    class _Graph:
        nodes = ["request"]

    def requests_source():
        yield _Graph()
        if stop_events[0].wait(timeout=2):
            return
        yield _Graph()

    def prefetch_wrapper(requests, count, on_fetched=None, stop_event=None):
        stop_events.append(stop_event)
        try:
            return real_prefetch_requests(
                requests,
                count,
                on_fetched=on_fetched,
                stop_event=stop_event,
            )
        finally:
            prefetch_done.set()

    monkeypatch.setattr(module, "prefetch_requests", prefetch_wrapper)

    strategy = Mock()
    strategy.prefetch_count.return_value = "all"

    def strategies():
        yield strategy, {}

    profile = Mock(completed_strategies=[])
    profile.strategies_generator.side_effect = strategies
    progress = Mock(spec=BenchmarkerProgress)
    progress.on_initialize = AsyncMock()
    progress.on_benchmark_start = AsyncMock()
    progress.on_requests_prefetched.side_effect = lambda *_: first_callback.set()

    async def consume():
        async for _ in module.Benchmarker().run(
            accumulator_class=Mock(),
            benchmark_class=Mock(),
            requests=requests_source(),
            backend=Mock(),
            profile=profile,
            environment=Mock(),
            warmup=Mock(),
            cooldown=Mock(),
            progress=progress,
        ):
            pass

    task = asyncio.create_task(consume())
    assert await asyncio.to_thread(first_callback.wait, 2)

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert prefetch_done.wait(timeout=2)
    assert progress.on_requests_prefetched.call_count == 1


def _make_completed_update(
    request_id: str,
    text: str,
    timestamp: float,
    successful_count: int,
) -> tuple[GenerationResponse, GenerationRequest, RequestInfo, SchedulerState]:
    """Build a complete scheduler update tuple for live-response benchmarker tests."""
    request = GenerationRequest(
        request_id=request_id,
        columns={"text_column": [f"prompt-{request_id}"]},
    )
    response = GenerationResponse(
        request_id=request_id,
        request_args=f'{{"prompt": "prompt-{request_id}"}}',
        text=text,
        input_metrics=UsageMetrics(text_tokens=3),
        output_metrics=UsageMetrics(text_tokens=4),
    )
    info = RequestInfo(
        request_id=request_id,
        status="completed",
        timings=RequestTimings(
            queued=timestamp - 0.3,
            dequeued=timestamp - 0.2,
            scheduled_at=timestamp - 0.15,
            resolve_start=timestamp - 0.1,
            request_start=timestamp - 0.1,
            first_token_iteration=timestamp - 0.05,
            first_output_token_iteration=timestamp - 0.05,
            last_token_iteration=timestamp,
            token_iterations=4,
            request_end=timestamp,
            resolve_end=timestamp,
            finalized=timestamp + 0.01,
        ),
    )
    state = SchedulerState(
        start_time=9.0,
        start_requests_time=9.5,
        processed_requests=successful_count,
        successful_requests=successful_count,
    )
    return response, request, info, state


def _make_progress_mock() -> Mock:
    """Create an async-capable BenchmarkerProgress mock."""
    progress = Mock(spec=BenchmarkerProgress)
    progress.on_initialize = AsyncMock()
    progress.on_benchmark_start = AsyncMock()
    progress.on_benchmark_update = AsyncMock()
    progress.on_benchmark_compile = AsyncMock()
    progress.on_benchmark_complete = AsyncMock()
    progress.on_finalize = AsyncMock()
    return progress


class _AsyncCallableHandler:
    """Async callable object used to test callable-instance on_response support."""

    def __init__(
        self,
        received: list[GenerativeLiveResponse],
        first_delivered: asyncio.Event,
    ) -> None:
        self._received = received
        self._first_delivered = first_delivered

    async def __call__(self, item: GenerativeLiveResponse) -> None:
        self._received.append(item)
        if len(self._received) == 1:
            self._first_delivered.set()


def _make_async_live_callback(
    callback_kind: str,
    received: list[GenerativeLiveResponse],
    first_delivered: asyncio.Event,
) -> Any:
    """Construct the requested async callable variant for live-delivery tests."""

    async def _record(prefix: str, item: GenerativeLiveResponse) -> None:
        _ = prefix
        received.append(item)
        if len(received) == 1:
            first_delivered.set()

    if callback_kind == "coroutine_fn":

        async def on_response(item: GenerativeLiveResponse) -> None:
            received.append(item)
            if len(received) == 1:
                first_delivered.set()

        return on_response
    if callback_kind == "partial":
        return partial(_record, "p")
    return _AsyncCallableHandler(received, first_delivered)


@pytest.mark.smoke
@pytest.mark.asyncio
@pytest.mark.parametrize("callback_kind", ["coroutine_fn", "partial", "callable_obj"])
async def test_on_response_delivers_live_before_benchmark_finishes(
    monkeypatch, callback_kind: str
):
    """Deliver live responses while the scheduler is still running across async
    callable forms.

    ## WRITTEN BY AI ##
    """
    first_delivered = asyncio.Event()
    received: list[GenerativeLiveResponse] = []
    callback = _make_async_live_callback(callback_kind, received, first_delivered)

    strategy = SynchronousStrategy()

    def strategies():
        yield strategy, {}

    profile = Mock(completed_strategies=[])
    profile.strategies_generator.side_effect = strategies
    monkeypatch.setattr(module.InfoMixin, "extract_from_obj", lambda _: {})

    async def schedule(**kwargs):
        _ = kwargs
        yield _make_completed_update("req-1", "first", 10.0, 1)
        await asyncio.wait_for(first_delivered.wait(), timeout=2.0)
        yield _make_completed_update("req-2", "second", 11.0, 2)

    monkeypatch.setattr(module, "Scheduler", Mock(return_value=Mock(run=schedule)))

    benchmarks = [
        bench
        async for bench in module.Benchmarker().run(
            accumulator_class=GenerativeBenchmarkAccumulator,
            benchmark_class=GenerativeBenchmark,
            requests=[],
            backend=Mock(info={}),
            profile=profile,
            environment=Mock(info={}),
            warmup=TransientPhaseConfig(),
            cooldown=TransientPhaseConfig(),
            progress=_make_progress_mock(),
            sample_size=0,
            on_response=callback,
        )
    ]

    assert len(benchmarks) == 1
    assert [item.stats.request_id for item in received] == ["req-1", "req-2"]
    assert [item.stats.output for item in received] == ["first", "second"]
    assert all(item.benchmark_id == benchmarks[0].config.id_ for item in received)
    assert [r.output for r in benchmarks[0].requests.successful] == [None, None]


class _SyncCallableHandler:
    """Sync callable stub used to verify non-async rejection."""

    def __call__(self, item: Any) -> None:
        _ = item


@pytest.mark.regression
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "invalid_callback",
    [
        lambda item: None,
        [].append,
        _SyncCallableHandler(),
        "not-callable",
    ],
)
async def test_on_response_rejects_sync_or_non_async_callables(
    monkeypatch, invalid_callback: Any
):
    """Reject synchronous or non-callable on_response values before starting work.

    ## WRITTEN BY AI ##
    """
    progress = _make_progress_mock()
    scheduler_cls = Mock()
    monkeypatch.setattr(module, "Scheduler", scheduler_cls)

    with pytest.raises(TypeError, match="async callable"):
        async for _ in module.Benchmarker().run(
            accumulator_class=GenerativeBenchmarkAccumulator,
            benchmark_class=GenerativeBenchmark,
            requests=[],
            backend=Mock(info={}),
            profile=Mock(completed_strategies=[]),
            environment=Mock(info={}),
            warmup=TransientPhaseConfig(),
            cooldown=TransientPhaseConfig(),
            progress=progress,
            on_response=invalid_callback,
        ):
            pass

    progress.on_initialize.assert_not_awaited()
    scheduler_cls.assert_not_called()


@pytest.mark.regression
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "invalid_size",
    [0, -5, True, False, 1.5, float("inf"), float("nan")],
)
async def test_on_response_rejects_invalid_queue_size(monkeypatch, invalid_size: Any):
    """Reject non-positive or boolean on_response_queue_size values eagerly.

    ## WRITTEN BY AI ##
    """
    progress = _make_progress_mock()

    async def on_response(item: GenerativeLiveResponse) -> None:
        _ = item

    with pytest.raises(ValueError, match="on_response_queue_size"):
        async for _ in module.Benchmarker().run(
            accumulator_class=GenerativeBenchmarkAccumulator,
            benchmark_class=GenerativeBenchmark,
            requests=[],
            backend=Mock(info={}),
            profile=Mock(completed_strategies=[]),
            environment=Mock(info={}),
            warmup=TransientPhaseConfig(),
            cooldown=TransientPhaseConfig(),
            progress=progress,
            on_response=on_response,
            on_response_queue_size=invalid_size,
        ):
            pass

    progress.on_initialize.assert_not_awaited()


@pytest.mark.sanity
@pytest.mark.asyncio
async def test_async_on_response_with_to_thread_keeps_event_loop_timers_responsive(
    monkeypatch,
):
    """An async callback offloading blocking work with asyncio.to_thread keeps
    event-loop timers responsive while the blocking work runs.

    ## WRITTEN BY AI ##
    """
    blocking_started = asyncio.Event()
    timer_elapsed: float | None = None

    async def on_response(item: GenerativeLiveResponse) -> None:
        _ = item
        blocking_started.set()
        await asyncio.to_thread(time.sleep, 0.15)

    strategy = SynchronousStrategy()

    def strategies():
        yield strategy, {}

    profile = Mock(completed_strategies=[])
    profile.strategies_generator.side_effect = strategies
    monkeypatch.setattr(module.InfoMixin, "extract_from_obj", lambda _: {})

    async def schedule(**kwargs):
        nonlocal timer_elapsed
        _ = kwargs
        yield _make_completed_update("req-1", "ok", 10.0, 1)
        await asyncio.wait_for(blocking_started.wait(), timeout=2.0)
        start = time.monotonic()
        await asyncio.sleep(0.01)
        timer_elapsed = time.monotonic() - start

    monkeypatch.setattr(module, "Scheduler", Mock(return_value=Mock(run=schedule)))

    benchmarks = [
        bench
        async for bench in module.Benchmarker().run(
            accumulator_class=GenerativeBenchmarkAccumulator,
            benchmark_class=GenerativeBenchmark,
            requests=[],
            backend=Mock(info={}),
            profile=profile,
            environment=Mock(info={}),
            warmup=TransientPhaseConfig(),
            cooldown=TransientPhaseConfig(),
            progress=_make_progress_mock(),
            on_response=on_response,
        )
    ]

    assert len(benchmarks) == 1
    assert timer_elapsed is not None
    assert timer_elapsed < 0.08


@pytest.mark.sanity
@pytest.mark.asyncio
async def test_on_response_preserves_fifo_order_and_strategy_ids(monkeypatch):
    """Flush each strategy's responses in FIFO order with matching run metadata.

    ## WRITTEN BY AI ##
    """
    received: list[GenerativeLiveResponse] = []
    seen_at_yield: list[int] = []
    strategies_list = [SynchronousStrategy(), SynchronousStrategy()]

    async def on_response(item: GenerativeLiveResponse) -> None:
        received.append(item)

    profile = Mock(completed_strategies=[])

    def strategies():
        for idx, strat in enumerate(strategies_list):
            profile.completed_strategies = strategies_list[:idx]
            yield strat, {}

    profile.strategies_generator.side_effect = strategies
    monkeypatch.setattr(module.InfoMixin, "extract_from_obj", lambda _: {})

    call_count = 0

    async def schedule(**kwargs):
        nonlocal call_count
        _ = kwargs
        strategy_idx = call_count
        call_count += 1
        yield _make_completed_update(
            f"s{strategy_idx}-r1", f"out-{strategy_idx}-1", 10.0, 1
        )
        yield _make_completed_update(
            f"s{strategy_idx}-r2", f"out-{strategy_idx}-2", 11.0, 2
        )

    monkeypatch.setattr(module, "Scheduler", Mock(return_value=Mock(run=schedule)))

    benchmarks: list[GenerativeBenchmark] = []
    async for bench in module.Benchmarker().run(
        accumulator_class=GenerativeBenchmarkAccumulator,
        benchmark_class=GenerativeBenchmark,
        requests=[],
        backend=Mock(info={}),
        profile=profile,
        environment=Mock(info={}),
        warmup=TransientPhaseConfig(),
        cooldown=TransientPhaseConfig(),
        progress=_make_progress_mock(),
        on_response=on_response,
    ):
        benchmarks.append(bench)
        seen_at_yield.append(len(received))

    assert seen_at_yield == [2, 4]
    assert [item.stats.request_id for item in received] == [
        "s0-r1",
        "s0-r2",
        "s1-r1",
        "s1-r2",
    ]
    assert {item.run_id for item in received} == {benchmarks[0].config.run_id}
    assert [item.run_index for item in received] == [0, 0, 1, 1]
    assert [item.benchmark_id for item in received] == [
        benchmarks[0].config.id_,
        benchmarks[0].config.id_,
        benchmarks[1].config.id_,
        benchmarks[1].config.id_,
    ]


@pytest.mark.sanity
@pytest.mark.asyncio
async def test_slow_async_on_response_does_not_block_scheduler_drain(monkeypatch):
    """A blocked async callback must not stall scheduler draining or accumulation.

    ## WRITTEN BY AI ##
    """
    callback_started = asyncio.Event()
    release_callback = asyncio.Event()
    all_drained = asyncio.Event()
    received: list[str] = []
    drained_count = 0

    async def on_response(item: GenerativeLiveResponse) -> None:
        if item.stats.request_id == "req-1":
            callback_started.set()
            await release_callback.wait()
        received.append(item.stats.request_id)

    class _TrackingAccumulator(GenerativeBenchmarkAccumulator):
        def update_estimate(
            self,
            response,
            request,
            info,
            scheduler_state,
            *,
            capture_live_response=False,
        ):
            nonlocal drained_count
            result = super().update_estimate(
                response,
                request,
                info,
                scheduler_state,
                capture_live_response=capture_live_response,
            )
            drained_count += 1
            if drained_count == 3:
                all_drained.set()
            return result

    strategy = SynchronousStrategy()

    def strategies():
        yield strategy, {}

    profile = Mock(completed_strategies=[])
    profile.strategies_generator.side_effect = strategies
    monkeypatch.setattr(module.InfoMixin, "extract_from_obj", lambda _: {})

    async def schedule(**kwargs):
        _ = kwargs
        yield _make_completed_update("req-1", "a", 10.0, 1)
        await asyncio.wait_for(callback_started.wait(), timeout=2.0)
        yield _make_completed_update("req-2", "b", 11.0, 2)
        yield _make_completed_update("req-3", "c", 12.0, 3)

    monkeypatch.setattr(module, "Scheduler", Mock(return_value=Mock(run=schedule)))

    async def run_benchmark():
        return [
            bench
            async for bench in module.Benchmarker().run(
                accumulator_class=_TrackingAccumulator,
                benchmark_class=GenerativeBenchmark,
                requests=[],
                backend=Mock(info={}),
                profile=profile,
                environment=Mock(info={}),
                warmup=TransientPhaseConfig(),
                cooldown=TransientPhaseConfig(),
                progress=_make_progress_mock(),
                on_response=on_response,
            )
        ]

    task = asyncio.create_task(run_benchmark())
    await asyncio.wait_for(all_drained.wait(), timeout=2.0)
    assert drained_count == 3
    assert received == []

    release_callback.set()
    benchmarks = await asyncio.wait_for(task, timeout=2.0)

    assert len(benchmarks) == 1
    assert received == ["req-1", "req-2", "req-3"]


@pytest.mark.regression
@pytest.mark.asyncio
async def test_on_response_bounded_queue_drops_excess_and_warns_without_stalling(
    monkeypatch, logot: Logot
):
    """When a slow consumer fills the bounded live-response queue, excess live
    events are dropped with warnings while scheduler draining and the final
    report remain complete and unblocked.

    ## WRITTEN BY AI ##
    """
    callback_started = asyncio.Event()
    release_callback = asyncio.Event()
    all_drained = asyncio.Event()
    received: list[str] = []
    drained_count = 0

    async def on_response(item: GenerativeLiveResponse) -> None:
        if item.stats.request_id == "req-1":
            callback_started.set()
            await release_callback.wait()
        received.append(item.stats.request_id)

    class _TrackingAccumulator(GenerativeBenchmarkAccumulator):
        def update_estimate(
            self,
            response,
            request,
            info,
            scheduler_state,
            *,
            capture_live_response=False,
        ):
            nonlocal drained_count
            result = super().update_estimate(
                response,
                request,
                info,
                scheduler_state,
                capture_live_response=capture_live_response,
            )
            drained_count += 1
            if drained_count == 10:
                all_drained.set()
            return result

    strategy = SynchronousStrategy()

    def strategies():
        yield strategy, {}

    profile = Mock(completed_strategies=[])
    profile.strategies_generator.side_effect = strategies
    monkeypatch.setattr(module.InfoMixin, "extract_from_obj", lambda _: {})

    async def schedule(**kwargs):
        _ = kwargs
        yield _make_completed_update("req-1", "out-1", 10.0, 1)
        await asyncio.wait_for(callback_started.wait(), timeout=2.0)
        for idx in range(2, 11):
            yield _make_completed_update(f"req-{idx}", f"out-{idx}", 10.0 + idx, idx)

    monkeypatch.setattr(module, "Scheduler", Mock(return_value=Mock(run=schedule)))

    async def run_benchmark():
        return [
            bench
            async for bench in module.Benchmarker().run(
                accumulator_class=_TrackingAccumulator,
                benchmark_class=GenerativeBenchmark,
                requests=[],
                backend=Mock(info={}),
                profile=profile,
                environment=Mock(info={}),
                warmup=TransientPhaseConfig(),
                cooldown=TransientPhaseConfig(),
                progress=_make_progress_mock(),
                on_response=on_response,
                on_response_queue_size=2,
            )
        ]

    task = asyncio.create_task(run_benchmark())
    await asyncio.wait_for(all_drained.wait(), timeout=2.0)
    assert drained_count == 10

    release_callback.set()
    benchmarks = await asyncio.wait_for(task, timeout=2.0)

    assert len(benchmarks) == 1
    # 1 in-flight (req-1) + 2 queued (req-2, req-3); req-4..req-10 dropped (7)
    assert received == ["req-1", "req-2", "req-3"]
    assert len(benchmarks[0].requests.successful) == 10
    logot.assert_logged(
        logged.warning(
            "Live response queue reached capacity (2); dropping new live "
            "responses until the callback catches up"
        )
    )
    logot.assert_logged(
        logged.warning(
            "Dropped 7 live response(s) because the live response queue "
            "(capacity 2) filled faster than the callback consumed them"
        )
    )


def _install_live_payload_spies(monkeypatch) -> dict[str, int]:
    """Attach call-count spies for live-response construction and deep copies."""
    counts = {
        "live_ctor": 0,
        "stats_deep_copy": 0,
        "request_deep_copy": 0,
        "response_deep_copy": 0,
    }
    orig_live_cls = accumulator_module.GenerativeLiveResponse
    orig_stats_copy = GenerativeRequestStats.model_copy
    orig_request_copy = GenerationRequest.model_copy
    orig_response_copy = GenerationResponse.model_copy

    def spy_live_cls(*args: Any, **kwargs: Any) -> GenerativeLiveResponse:
        counts["live_ctor"] += 1
        return orig_live_cls(*args, **kwargs)

    def _make_copy_spy(key: str, orig: Any) -> Any:
        def _spy(self, *args: Any, **kwargs: Any):
            if kwargs.get("deep"):
                counts[key] += 1
            return orig(self, *args, **kwargs)

        return _spy

    monkeypatch.setattr(accumulator_module, "GenerativeLiveResponse", spy_live_cls)
    monkeypatch.setattr(
        GenerativeRequestStats,
        "model_copy",
        _make_copy_spy("stats_deep_copy", orig_stats_copy),
    )
    monkeypatch.setattr(
        GenerationRequest,
        "model_copy",
        _make_copy_spy("request_deep_copy", orig_request_copy),
    )
    monkeypatch.setattr(
        GenerationResponse,
        "model_copy",
        _make_copy_spy("response_deep_copy", orig_response_copy),
    )
    return counts


def _make_completed_drain_accumulator(
    target_completed: int, all_drained: asyncio.Event
) -> type[GenerativeBenchmarkAccumulator]:
    """Build a GenerativeBenchmarkAccumulator subclass signalling at target count."""
    drained = 0

    class _TrackingAccumulator(GenerativeBenchmarkAccumulator):
        def update_estimate(
            self,
            response,
            request,
            info,
            scheduler_state,
            *,
            capture_live_response=False,
        ):
            nonlocal drained
            result = super().update_estimate(
                response,
                request,
                info,
                scheduler_state,
                capture_live_response=capture_live_response,
            )
            if info.status == "completed":
                drained += 1
                if drained == target_completed:
                    all_drained.set()
            return result

    return _TrackingAccumulator


@pytest.mark.regression
@pytest.mark.asyncio
async def test_full_queue_skips_live_payload_construction_and_deep_copy(
    monkeypatch, logot: Logot
):
    """When the live-response queue is full, un-enqueued responses skip live
    payload construction and deep copies while still accumulating into the
    final report.

    ## WRITTEN BY AI ##
    """
    callback_started = asyncio.Event()
    release_callback = asyncio.Event()
    all_drained = asyncio.Event()
    received: list[str] = []
    counts = _install_live_payload_spies(monkeypatch)

    async def on_response(item: GenerativeLiveResponse) -> None:
        if item.stats.request_id == "req-1":
            callback_started.set()
            await release_callback.wait()
        received.append(item.stats.request_id)

    strategy = SynchronousStrategy()

    def strategies():
        yield strategy, {}

    profile = Mock(completed_strategies=[])
    profile.strategies_generator.side_effect = strategies
    monkeypatch.setattr(module.InfoMixin, "extract_from_obj", lambda _: {})

    async def schedule(**kwargs):
        _ = kwargs
        yield _make_completed_update("req-1", "out-1", 10.0, 1)
        await asyncio.wait_for(callback_started.wait(), timeout=2.0)
        for idx in range(2, 11):
            if idx == 5:
                # Non-terminal update while full must not count as a dropped live event
                yield (
                    None,
                    GenerationRequest(request_id="req-non-terminal"),
                    RequestInfo(
                        request_id="req-non-terminal",
                        status="in_progress",
                        timings=RequestTimings(queued=14.0, resolve_start=14.1),
                    ),
                    SchedulerState(
                        start_time=9.0,
                        start_requests_time=9.5,
                        processed_requests=idx - 1,
                        successful_requests=idx - 1,
                    ),
                )
            yield _make_completed_update(f"req-{idx}", f"out-{idx}", 10.0 + idx, idx)

    monkeypatch.setattr(module, "Scheduler", Mock(return_value=Mock(run=schedule)))

    async def run_benchmark():
        return [
            bench
            async for bench in module.Benchmarker().run(
                accumulator_class=_make_completed_drain_accumulator(10, all_drained),
                benchmark_class=GenerativeBenchmark,
                requests=[],
                backend=Mock(info={}),
                profile=profile,
                environment=Mock(info={}),
                warmup=TransientPhaseConfig(),
                cooldown=TransientPhaseConfig(),
                progress=_make_progress_mock(),
                on_response=on_response,
                on_response_queue_size=2,
            )
        ]

    task = asyncio.create_task(run_benchmark())
    await asyncio.wait_for(all_drained.wait(), timeout=2.0)
    release_callback.set()
    benchmarks = await asyncio.wait_for(task, timeout=2.0)

    assert len(benchmarks) == 1
    assert received == ["req-1", "req-2", "req-3"]
    assert counts == {
        "live_ctor": 3,
        "stats_deep_copy": 3,
        "request_deep_copy": 3,
        "response_deep_copy": 3,
    }
    assert len(benchmarks[0].requests.successful) == 10
    logot.assert_logged(
        logged.warning(
            "Dropped 7 live response(s) because the live response queue "
            "(capacity 2) filled faster than the callback consumed them"
        )
    )


@pytest.mark.regression
@pytest.mark.asyncio
async def test_on_response_exception_is_logged_and_isolated(monkeypatch):
    """Callback errors omit payloads and do not abort the benchmark.

    ## WRITTEN BY AI ##
    """
    delivered: list[str] = []

    async def on_response(item: GenerativeLiveResponse) -> None:
        if item.stats.request_id == "req-1":
            raise RuntimeError(item.stats.output)
        delivered.append(item.stats.request_id)

    strategy = SynchronousStrategy()

    def strategies():
        yield strategy, {}

    profile = Mock(completed_strategies=[])
    profile.strategies_generator.side_effect = strategies
    monkeypatch.setattr(module.InfoMixin, "extract_from_obj", lambda _: {})

    async def schedule(**kwargs):
        _ = kwargs
        yield _make_completed_update("req-1", "first", 10.0, 1)
        yield _make_completed_update("req-2", "second", 11.0, 2)

    monkeypatch.setattr(module, "Scheduler", Mock(return_value=Mock(run=schedule)))

    messages: list[str] = []
    sink = module.logger.add(
        messages.append, level="ERROR", format="{message}", diagnose=True
    )
    try:
        benchmarks = [
            bench
            async for bench in module.Benchmarker().run(
                accumulator_class=GenerativeBenchmarkAccumulator,
                benchmark_class=GenerativeBenchmark,
                requests=[],
                backend=Mock(info={}),
                profile=profile,
                environment=Mock(info={}),
                warmup=TransientPhaseConfig(),
                cooldown=TransientPhaseConfig(),
                progress=_make_progress_mock(),
                on_response=on_response,
            )
        ]
    finally:
        module.logger.remove(sink)

    assert len(benchmarks) == 1
    assert delivered == ["req-2"]
    assert len(benchmarks[0].requests.successful) == 2
    assert [message.strip() for message in messages] == [
        "Error in live response callback: RuntimeError"
    ]


@pytest.mark.regression
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cancel_mode",
    ["direct_raise", "cancelled_child_task", "self_cancel"],
)
async def test_callback_originated_cancelled_error_does_not_cancel_benchmark(
    monkeypatch, logot: Logot, cancel_mode: str
):
    """CancelledError originating inside on_response is logged and isolated so
    subsequent live responses and the compiled benchmark still complete.

    ## WRITTEN BY AI ##
    """
    delivered: list[str] = []

    async def on_response(item: GenerativeLiveResponse) -> None:
        if item.stats.request_id == "req-1":
            if cancel_mode == "direct_raise":
                raise asyncio.CancelledError("callback cancelled")
            if cancel_mode == "cancelled_child_task":
                child = asyncio.create_task(asyncio.sleep(10))
                child.cancel()
                await child
            if cancel_mode == "self_cancel":
                current = asyncio.current_task()
                assert current is not None
                current.cancel()
                await asyncio.sleep(0)
        delivered.append(item.stats.request_id)

    strategy = SynchronousStrategy()

    def strategies():
        yield strategy, {}

    profile = Mock(completed_strategies=[])
    profile.strategies_generator.side_effect = strategies
    monkeypatch.setattr(module.InfoMixin, "extract_from_obj", lambda _: {})

    async def schedule(**kwargs):
        _ = kwargs
        yield _make_completed_update("req-1", "first", 10.0, 1)
        yield _make_completed_update("req-2", "second", 11.0, 2)
        yield _make_completed_update("req-3", "third", 12.0, 3)

    monkeypatch.setattr(module, "Scheduler", Mock(return_value=Mock(run=schedule)))

    benchmarks = [
        bench
        async for bench in module.Benchmarker().run(
            accumulator_class=GenerativeBenchmarkAccumulator,
            benchmark_class=GenerativeBenchmark,
            requests=[],
            backend=Mock(info={}),
            profile=profile,
            environment=Mock(info={}),
            warmup=TransientPhaseConfig(),
            cooldown=TransientPhaseConfig(),
            progress=_make_progress_mock(),
            on_response=on_response,
        )
    ]

    assert len(benchmarks) == 1
    assert delivered == ["req-2", "req-3"]
    assert len(benchmarks[0].requests.successful) == 3
    logot.assert_logged(logged.error("Error in live response callback: CancelledError"))


@pytest.mark.regression
@pytest.mark.asyncio
async def test_callback_self_cancel_without_await_does_not_cancel_benchmark(
    monkeypatch,
):
    """A callback that calls asyncio.current_task().cancel() and returns
    immediately without awaiting cannot leak cancellation into the dispatcher
    or benchmark on Python 3.11/3.12.

    ## WRITTEN BY AI ##
    """
    first_done = asyncio.Event()
    delivered: list[str] = []

    async def on_response(item: GenerativeLiveResponse) -> None:
        if item.stats.request_id == "req-1":
            current = asyncio.current_task()
            assert current is not None
            current.cancel()
            first_done.set()
            return
        delivered.append(item.stats.request_id)

    strategy = SynchronousStrategy()

    def strategies():
        yield strategy, {}

    profile = Mock(completed_strategies=[])
    profile.strategies_generator.side_effect = strategies
    monkeypatch.setattr(module.InfoMixin, "extract_from_obj", lambda _: {})

    async def schedule(**kwargs):
        _ = kwargs
        yield _make_completed_update("req-1", "first", 10.0, 1)
        await asyncio.wait_for(first_done.wait(), timeout=2.0)
        # Let the dispatcher return to waiting on _wake before yielding req-2.
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        yield _make_completed_update("req-2", "second", 11.0, 2)
        yield _make_completed_update("req-3", "third", 12.0, 3)

    monkeypatch.setattr(module, "Scheduler", Mock(return_value=Mock(run=schedule)))

    benchmarks = [
        bench
        async for bench in module.Benchmarker().run(
            accumulator_class=GenerativeBenchmarkAccumulator,
            benchmark_class=GenerativeBenchmark,
            requests=[],
            backend=Mock(info={}),
            profile=profile,
            environment=Mock(info={}),
            warmup=TransientPhaseConfig(),
            cooldown=TransientPhaseConfig(),
            progress=_make_progress_mock(),
            on_response=on_response,
        )
    ]

    assert len(benchmarks) == 1
    assert delivered == ["req-2", "req-3"]
    assert len(benchmarks[0].requests.successful) == 3


@pytest.mark.regression
@pytest.mark.asyncio
async def test_on_response_drains_buffered_items_on_scheduler_error(monkeypatch):
    """Live responses captured before a scheduler error are still delivered.

    ## WRITTEN BY AI ##
    """
    received: list[str] = []

    async def on_response(item: GenerativeLiveResponse) -> None:
        await asyncio.sleep(0)
        received.append(item.stats.request_id)

    strategy = SynchronousStrategy()

    def strategies():
        yield strategy, {}

    profile = Mock(completed_strategies=[])
    profile.strategies_generator.side_effect = strategies
    monkeypatch.setattr(module.InfoMixin, "extract_from_obj", lambda _: {})

    async def schedule(**kwargs):
        _ = kwargs
        yield _make_completed_update("req-before-crash", "ok", 10.0, 1)
        raise RuntimeError("scheduler crashed")

    monkeypatch.setattr(module, "Scheduler", Mock(return_value=Mock(run=schedule)))

    with pytest.raises(RuntimeError, match="scheduler crashed"):
        async for _ in module.Benchmarker().run(
            accumulator_class=GenerativeBenchmarkAccumulator,
            benchmark_class=GenerativeBenchmark,
            requests=[],
            backend=Mock(info={}),
            profile=profile,
            environment=Mock(info={}),
            warmup=TransientPhaseConfig(),
            cooldown=TransientPhaseConfig(),
            progress=_make_progress_mock(),
            on_response=on_response,
        ):
            pass

    assert received == ["req-before-crash"]


@pytest.mark.regression
@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_phase", ["during_scheduler", "during_drain"])
@pytest.mark.parametrize("cleanup_raises", [False, True])
async def test_benchmark_cancellation_cancels_dispatcher_cleanly(
    monkeypatch, logot: Logot, cancel_phase: str, cleanup_raises: bool
):
    """Cancelling the benchmark task cancels a blocked live-response callback
    and logs cleanup failures without exposing exception text.

    ## WRITTEN BY AI ##
    """
    callback_entered = asyncio.Event()
    callback_cancelled = False

    async def on_response(item: GenerativeLiveResponse) -> None:
        nonlocal callback_cancelled
        _ = item
        callback_entered.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            callback_cancelled = True
            if cleanup_raises:
                raise RuntimeError("private callback cleanup details") from None
            raise

    strategy = SynchronousStrategy()

    def strategies():
        yield strategy, {}

    profile = Mock(completed_strategies=[])
    profile.strategies_generator.side_effect = strategies
    monkeypatch.setattr(module.InfoMixin, "extract_from_obj", lambda _: {})

    async def schedule(**kwargs):
        _ = kwargs
        yield _make_completed_update("req-1", "ok", 10.0, 1)
        if cancel_phase == "during_scheduler":
            await asyncio.Event().wait()

    monkeypatch.setattr(module, "Scheduler", Mock(return_value=Mock(run=schedule)))

    async def consume():
        async for _ in module.Benchmarker().run(
            accumulator_class=GenerativeBenchmarkAccumulator,
            benchmark_class=GenerativeBenchmark,
            requests=[],
            backend=Mock(info={}),
            profile=profile,
            environment=Mock(info={}),
            warmup=TransientPhaseConfig(),
            cooldown=TransientPhaseConfig(),
            progress=_make_progress_mock(),
            on_response=on_response,
        ):
            pass

    task = asyncio.create_task(consume())
    await asyncio.wait_for(callback_entered.wait(), timeout=2.0)

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=2.0)

    assert callback_cancelled is True
    if cleanup_raises:
        logot.assert_logged(
            logged.error(
                "Error in live response callback during cancellation: RuntimeError"
            )
        )


@pytest.mark.regression
@pytest.mark.asyncio
async def test_benchmark_cancellation_exits_when_callback_swallows_cancel(
    monkeypatch,
):
    """Cancelling the benchmark while scheduler.run is active exits promptly and
    skips queued responses even when the active callback catches CancelledError
    and returns normally after cleanup.

    ## WRITTEN BY AI ##
    """
    first_entered = asyncio.Event()
    second_enqueued = asyncio.Event()
    first_cleaned_up = False
    executed_ids: list[str] = []
    drained_count = 0

    async def on_response(item: GenerativeLiveResponse) -> None:
        nonlocal first_cleaned_up
        executed_ids.append(item.stats.request_id)
        if item.stats.request_id == "req-1":
            first_entered.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                await asyncio.sleep(0)
                first_cleaned_up = True
                return

    class _TrackingAccumulator(GenerativeBenchmarkAccumulator):
        def update_estimate(
            self,
            response,
            request,
            info,
            scheduler_state,
            *,
            capture_live_response=False,
        ):
            nonlocal drained_count
            result = super().update_estimate(
                response,
                request,
                info,
                scheduler_state,
                capture_live_response=capture_live_response,
            )
            drained_count += 1
            if drained_count == 2:
                second_enqueued.set()
            return result

    strategy = SynchronousStrategy()

    def strategies():
        yield strategy, {}

    profile = Mock(completed_strategies=[])
    profile.strategies_generator.side_effect = strategies
    monkeypatch.setattr(module.InfoMixin, "extract_from_obj", lambda _: {})

    async def schedule(**kwargs):
        _ = kwargs
        yield _make_completed_update("req-1", "first", 10.0, 1)
        await asyncio.wait_for(first_entered.wait(), timeout=2.0)
        yield _make_completed_update("req-2", "second", 11.0, 2)
        await asyncio.Event().wait()

    monkeypatch.setattr(module, "Scheduler", Mock(return_value=Mock(run=schedule)))

    async def consume():
        async for _ in module.Benchmarker().run(
            accumulator_class=_TrackingAccumulator,
            benchmark_class=GenerativeBenchmark,
            requests=[],
            backend=Mock(info={}),
            profile=profile,
            environment=Mock(info={}),
            warmup=TransientPhaseConfig(),
            cooldown=TransientPhaseConfig(),
            progress=_make_progress_mock(),
            on_response=on_response,
        ):
            pass

    task = asyncio.create_task(consume())
    await asyncio.wait_for(second_enqueued.wait(), timeout=2.0)

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=2.0)

    assert first_cleaned_up is True
    assert executed_ids == ["req-1"]


@pytest.mark.regression
@pytest.mark.asyncio
async def test_on_response_none_calls_accumulator_without_live_capture_kwarg(
    monkeypatch,
):
    """When on_response is None, update_estimate is called with 4 positional args only.

    ## WRITTEN BY AI ##
    """
    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    class _StrictAccumulator:
        def __init__(self, config):
            self.config = config

        def update_estimate(self, response, request, info, scheduler_state):
            calls.append(((response, request, info, scheduler_state), {}))

    strategy = SynchronousStrategy()

    def strategies():
        yield strategy, {}

    profile = Mock(completed_strategies=[])
    profile.strategies_generator.side_effect = strategies
    monkeypatch.setattr(module.InfoMixin, "extract_from_obj", lambda _: {})
    benchmark_class = Mock()
    benchmark_class.compile.return_value = "done"

    async def schedule(**kwargs):
        _ = kwargs
        yield None, None, None, Mock()

    monkeypatch.setattr(module, "Scheduler", Mock(return_value=Mock(run=schedule)))

    results = [
        bench
        async for bench in module.Benchmarker().run(
            accumulator_class=_StrictAccumulator,
            benchmark_class=benchmark_class,
            requests=[],
            backend=Mock(info={}),
            profile=profile,
            environment=Mock(info={}),
            warmup=TransientPhaseConfig(),
            cooldown=TransientPhaseConfig(),
            progress=_make_progress_mock(),
        )
    ]

    assert results == ["done"]
    assert len(calls) == 1
    assert calls[0][1] == {}
