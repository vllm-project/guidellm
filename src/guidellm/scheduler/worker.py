"""
Worker process implementation for distributed request execution and coordination.

Manages individual worker processes within the scheduler system, handling request
lifecycle from queue consumption through backend processing and status publication.
Workers coordinate with other processes through barriers and events, apply timing
strategies for request scheduling, maintain concurrency limits, and publish real-time
status updates throughout request processing.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import sys
import time
import traceback
from collections.abc import AsyncIterator
from multiprocessing.connection import Connection
from multiprocessing.synchronize import Barrier as ProcessingBarrier
from multiprocessing.synchronize import Event as ProcessingEvent
from typing import TYPE_CHECKING, Annotated, Generic, Literal, cast

try:
    import uvloop

    HAS_UVLOOP: Annotated[
        bool, "Flag indicating uvloop availability for event loop optimization"
    ] = True
except ImportError:
    uvloop = None  # type: ignore[assignment] # Optional dependency

    HAS_UVLOOP = False


from guidellm.logger import logger, reinstall_inherited_logger
from guidellm.scheduler.dag import DAGExecutionState
from guidellm.scheduler.loop_lag import LoopLagHistograms
from guidellm.scheduler.schemas import (
    BackendInterface,
    RequestT,
    ResponseT,
)
from guidellm.scheduler.strategies import SchedulingStrategy
from guidellm.schemas import ConversationGraph, RequestInfo
from guidellm.utils.messaging import InterProcessMessaging
from guidellm.utils.synchronous import (
    wait_for_sync_barrier,
    wait_for_sync_event,
    wait_for_sync_objects,
)

if TYPE_CHECKING:
    from loguru import Logger

__all__ = ["WorkerProcess"]


class WorkerProcess(Generic[RequestT, ResponseT]):
    """
    Worker process for distributed request execution in the scheduler system.

    Manages complete request lifecycle including queue consumption, backend processing,
    timing strategy application, and status publication. Coordinates with other workers
    through synchronization primitives while maintaining concurrency limits and handling
    graceful shutdown scenarios including errors and cancellations.

    Example:
    ::
        worker = WorkerProcess(
            worker_index=0,
            messaging=messaging_interface,
            backend=backend_instance,
            strategy=timing_strategy,
            async_limit=10,
            fut_scheduling_time_limit=5.0,
            startup_barrier=barrier,
            requests_generated_event=generated_event,
            constraint_reached_event=constraint_event,
            shutdown_event=shutdown,
            error_event=error,
        )
        worker.run()
    """

    # Wake event for waiters blocked on the session cap. Each worker owns its
    # own event; it is never awaited until the worker's event loop runs, so it
    # is safe to create before the process is forked or spawned.
    _turns_changed: asyncio.Event

    def __init__(
        self,
        worker_index: int,
        messaging: InterProcessMessaging[
            tuple[ResponseT | None, RequestT, RequestInfo],
            ConversationGraph[RequestT],
        ],
        backend: BackendInterface[RequestT, ResponseT],
        strategy: SchedulingStrategy,
        async_limit: int,
        fut_scheduling_time_limit: float,
        startup_barrier: ProcessingBarrier,
        requests_generated_event: ProcessingEvent,
        constraint_reached_event: ProcessingEvent,
        shutdown_event: ProcessingEvent,
        error_event: ProcessingEvent,
        stdout_conn: Connection | None,
        stderr_conn: Connection | None,
        parent_logger: Logger | None,
        loop_lag: LoopLagHistograms | None = None,
        session_limit: int | None = None,
    ):
        """
        Initialize worker process instance.

        :param worker_index: Unique identifier for this worker within the process group
        :param messaging: Inter-process messaging interface for request coordination
        :param backend: Backend interface for processing requests
        :param strategy: Scheduling strategy for determining request timing
        :param async_limit: Maximum concurrent requests this worker can process
        :param session_limit: Maximum active conversation sessions this worker can
            hold, or None for no session cap
        :param fut_scheduling_time_limit: Maximum time in seconds to schedule requests
            into the future
        :param startup_barrier: Synchronization barrier for coordinated startup
        :param requests_generated_event: Event signaling request generation completion
        :param constraint_reached_event: Event signaling processing constraint reached
        :param shutdown_event: Event signaling graceful shutdown request
        :param error_event: Event signaling error conditions across processes
        :param stdout_conn: Write-end pipe connection for stdout redirect
        :param stderr_conn: Write-end pipe connection for stderr redirect
        :param parent_logger: Logger instance inherited from the parent process
        :param loop_lag: Shared histograms to record this worker's event-loop lag
            in while it processes requests, or None to skip recording
        """
        self.worker_index = worker_index
        self.messaging = messaging
        self.backend = backend
        self.strategy = strategy
        self.async_limit = async_limit
        self.session_limit = session_limit
        self.fut_scheduling_time_limit = fut_scheduling_time_limit
        self.startup_barrier = startup_barrier
        self.requests_generated_event = requests_generated_event
        self.constraint_reached_event = constraint_reached_event
        self.shutdown_event = shutdown_event
        self.error_event = error_event

        # Logging and output redirection
        self.stdout_conn = stdout_conn
        self.stderr_conn = stderr_conn
        self.parent_logger = parent_logger
        self.loop_lag = loop_lag

        # Internal states
        self.startup_completed = False
        self.backend_started = False
        self.messaging_started = False
        self.turns_queue: list[DAGExecutionState[RequestT, ResponseT]] = []
        self._node_tasks: dict[
            DAGExecutionState[RequestT, ResponseT], dict[str, asyncio.Task]
        ] = {}
        # Sessions being pulled from IPC but not yet appended to turns_queue;
        # reserved across the await so concurrent getters cannot overshoot
        # session_limit.
        self._sessions_pending = 0
        self._turns_changed = asyncio.Event()

    def run(self):
        """
        Main entry point for worker process execution.

        Initializes asyncio event loop with optional uvloop optimization and executes
        worker async operations. Handles event loop cleanup and error propagation.

        :raises RuntimeError: If worker encounters unrecoverable error during execution
        """
        # Redirect stdout/stderr to the provided pipe connections
        if self.stdout_conn is not None and self.stderr_conn is not None:
            os.dup2(self.stdout_conn.fileno(), sys.stdout.fileno())
            os.dup2(self.stderr_conn.fileno(), sys.stderr.fileno())
            self.stdout_conn.close()
            self.stderr_conn.close()

        # Reinstall the logger to inherit the parent's logging configuration
        if self.parent_logger is not None:
            reinstall_inherited_logger(self.parent_logger)

        try:
            if HAS_UVLOOP:
                asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())
            asyncio.run(self.run_async())
        except Exception as err:
            self.error_event.set()
            raise RuntimeError(
                f"Worker process {self.messaging.worker_index} encountered an "
                f"error: {err}"
            ) from err
        finally:
            logger.complete()

    async def run_async(self):
        """
        Execute main asynchronous worker process logic.

        Orchestrates concurrent execution of request processing and shutdown monitoring.
        Handles task cleanup, error propagation, and cancellation coordination when any
        task completes or encounters an error.

        :raises RuntimeError: If worker tasks encounter unrecoverable errors
        :raises asyncio.CancelledError: If worker process was cancelled
        """
        stop_task = asyncio.create_task(self._stop_monitor())
        request_proc_task = asyncio.create_task(self._process_requests())
        caller_cancelled = False

        try:
            await asyncio.wait(
                [stop_task, request_proc_task],
                return_when=asyncio.FIRST_COMPLETED,
            )
        except asyncio.CancelledError:
            caller_cancelled = True

        stop_task.cancel()
        request_proc_task.cancel()

        try:
            # Ensure all child tasks cancel correctly
            await asyncio.wait(
                [stop_task, request_proc_task], return_when=asyncio.ALL_COMPLETED
            )
        except asyncio.CancelledError:
            caller_cancelled = True

        if (
            task_err := (
                request_proc_task.exception()
                if not request_proc_task.cancelled()
                else stop_task.exception()
                if not stop_task.cancelled()
                else None
            )
        ) is not None:
            raise RuntimeError(
                f"Worker process {self.messaging.worker_index} encountered an "
                f"error: {task_err}"
            ) from task_err

        if caller_cancelled:
            raise asyncio.CancelledError("Worker process was cancelled")

    async def _stop_monitor(
        self,
    ) -> None:
        """
        Monitor shutdown and error events for worker termination.
        :raises RuntimeError if the work process received an error signal.
        """
        exit_key = await wait_for_sync_objects(
            {
                "error_event": self.error_event,
                "shutdown_event": self.shutdown_event,
            },
            poll_interval=self.messaging.poll_interval,
        )

        if exit_key == "error_event":
            raise RuntimeError(
                f"Worker process {self.messaging.worker_index} received error signal."
            )

    async def _process_requests(self):
        """
        Manage request processing lifecycle from startup to shutdown.

        Coordinates startup synchronization, processes requests until constraints are
        reached, then cancels pending requests until shutdown or error occurs.
        """
        loop_lag_task: asyncio.Task | None = None
        try:
            # 1. Start up synchronization (backend, messaging, and other processes)
            # 2. Messaging startup, receive requests until requests_generated event
            await self._processing_startup()

            # 3. Run process requests loop until constraint_reached event
            if self.loop_lag is not None:
                loop_lag_task = asyncio.create_task(
                    self.loop_lag.monitor(self.worker_index)
                )
            processing_task = asyncio.create_task(self._process_requests_loop())
            await wait_for_sync_event(
                self.constraint_reached_event,
                poll_interval=self.messaging.poll_interval,
            )
            processing_task.cancel()
            # Let in-flight nodes finish reporting their own terminal update
            # before the sweep below, so a node is never reported twice.
            with contextlib.suppress(asyncio.CancelledError):
                await processing_task
            if loop_lag_task is not None:
                loop_lag_task.cancel()

            # 4. Cancel pending requests until proc canceled (manual, shutdown, error)
            await self._cancel_requests_loop()
        finally:
            if loop_lag_task is not None:
                loop_lag_task.cancel()
            # 5. On cancel, shut down event, error event, or internal error:
            #    attempt to shut down this worker cleanly (stop backend and messaging)
            await self._processing_shutdown()

    async def _processing_startup(self):
        """Initialize backend, messaging, and synchronize with other workers."""
        # Get backend ready
        await self.backend.process_startup()
        self.backend_started = True
        await self.backend.validate()

        # Get messaging system ready
        await self.messaging.start(
            receive_stop_criteria=[self.requests_generated_event]
        )
        self.messaging_started = True

        # Wait for all processes to be ready
        await wait_for_sync_barrier(
            self.startup_barrier,
            poll_interval=self.messaging.poll_interval,
        )

        self.startup_completed = True

    async def _processing_shutdown(self):
        if self.backend_started:
            await self.backend.process_shutdown()
            self.backend_started = False

        if self.messaging_started:
            await self.messaging.stop()
            self.messaging_started = False

        self.startup_completed = False

    async def _process_requests_loop(self):
        """
        Process requests continuously until cancelled with concurrency limits.

        Schedules and processes requests according to the timing strategy while
        maintaining the configured concurrency limit through semaphore coordination.
        """
        pending_tasks: set[asyncio.Task] = set()
        try:
            # Run request processing
            async_semaphore = asyncio.Semaphore(self.async_limit)

            def _task_done(task: asyncio.Task):
                pending_tasks.discard(task)
                async_semaphore.release()

                if not task.cancelled() and (exception := task.exception()):
                    raise exception

            # Main loop; loop until canceled
            while True:
                await async_semaphore.acquire()
                request_time = await self.strategy.next_request_time(
                    worker_index=self.worker_index
                )

                if (
                    time_until := request_time - time.time()
                ) >= self.fut_scheduling_time_limit:
                    await asyncio.sleep(time_until - self.fut_scheduling_time_limit)

                request_task = asyncio.create_task(
                    self._process_next_graph_node(target_start=request_time)
                )
                pending_tasks.add(request_task)
                request_task.add_done_callback(_task_done)
        except asyncio.CancelledError as err:
            for task in pending_tasks:
                task.cancel()
            await asyncio.gather(*pending_tasks, return_exceptions=True)

            raise err

    async def _cancel_requests_loop(self):
        """Cancel all remaining queued graph nodes until worker process terminates."""
        for state in self.turns_queue:
            remaining = state.abort()
            for node_id in remaining:
                node = state.graph.nodes[node_id]
                request_info = state.request_infos.get(node_id)
                if request_info is not None:
                    request_info.scheduler_node_id = self.worker_index
                    request_info.error = "Request was cancelled"
                    request_info.timings.resolve_end = time.time()
                    self._send_update("cancelled", None, node.request, request_info)
        self.turns_queue.clear()

        while True:
            try:
                graph: ConversationGraph[RequestT] = await self.messaging.get(
                    timeout=self.messaging.poll_interval
                )
            except TimeoutError:
                continue
            for node_id, node in graph.nodes.items():
                request_info = graph.request_infos.get(node_id)
                if request_info is not None:
                    request_info.scheduler_node_id = self.worker_index
                    request_info.error = "Request was cancelled"
                    request_info.timings.resolve_end = time.time()
                    self._send_update("cancelled", None, node.request, request_info)

    async def _get_next_ready_node(
        self,
    ) -> tuple[DAGExecutionState[RequestT, ResponseT], str]:
        """Get the next ready node from active graphs or dequeue a new graph.

        Preference order:
        1. A schedulable node from an in-flight graph (claim it).
        2. At the session cap, wait until a think-time gate expires or a
           session finishes; do not pull new graphs from IPC.
        3. Otherwise wait until a think-time gate expires or a new graph
           arrives, or block on IPC for a new graph when nothing is delayed.
        """
        while True:
            now = time.time()
            earliest: float | None = None
            for state in self.turns_queue:
                nxt = state.next_node_ready_at()
                if nxt is not None:
                    if nxt[1] <= now:
                        node_id, _ = nxt
                        state.claim_node(node_id)
                        return state, node_id
                    if earliest is None or nxt[1] < earliest:
                        earliest = nxt[1]

            if self._at_session_cap():
                # Sessions hold their user slots across think time. Wait for
                # the earliest gate or for a session to finish; the scan runs
                # again after either. No await happens between the scan above
                # and the clear below, so a set-then-clear race cannot occur.
                turns_changed = self._turns_changed
                turns_changed.clear()
                if earliest is not None:
                    timeout = max(0.0, earliest - time.time())
                    with contextlib.suppress(TimeoutError):
                        await asyncio.wait_for(turns_changed.wait(), timeout)
                else:
                    await turns_changed.wait()
                continue

            # Reserve a session slot before awaiting IPC so concurrent getters
            # cannot all pass the cap check, then release it once the graph is
            # queued or the pull times out.
            self._sessions_pending += 1
            try:
                if earliest is not None:
                    pull_timeout = max(0.0, earliest - time.time())
                    try:
                        graph: ConversationGraph[RequestT] = await self.messaging.get(
                            timeout=pull_timeout
                        )
                    except TimeoutError:
                        continue
                else:
                    graph = await self.messaging.get()
                state = DAGExecutionState(
                    graph,
                    apply_requeue_delay=self.strategy.uses_dataset_requeue_delay,
                )
                self.turns_queue.append(state)
            finally:
                self._sessions_pending -= 1
                self._turns_changed.set()

    def _at_session_cap(self) -> bool:
        """Whether the worker already holds its maximum active sessions."""
        return (
            self.session_limit is not None
            and len(self.turns_queue) + self._sessions_pending >= self.session_limit
        )

    async def _process_next_graph_node(self, target_start: float) -> None:
        """Process a single graph node from queue to completion."""
        request: RequestT | None = None
        request_info: RequestInfo | None = None
        response: ResponseT | None = None
        state: DAGExecutionState[RequestT, ResponseT] | None = None
        node_id: str | None = None

        try:
            state, node_id = await self._get_next_ready_node()
            task = cast("asyncio.Task", asyncio.current_task())
            self._node_tasks.setdefault(state, {})[node_id] = task
            request, request_info = self._prepare_node(state, node_id, target_start)
            # Yield each backend chunk into outer `response` so cancel/error
            # handlers still see the final partial response backends emit
            # before re-raising CancelledError.
            async for resp in self._execute_node(
                state, node_id, request, request_info, target_start
            ):
                response = resp
            self._finalize_node(state, node_id, request, request_info, response)
            response = request = None
        except asyncio.CancelledError:
            if request is not None and request_info is not None:
                request_info.error = "Request was cancelled"
                request_info.timings.resolve_end = time.time()
                self._send_update("cancelled", response, request, request_info)
            if state is not None:
                self._abort_remaining_nodes(state, skip_node_id=node_id)
            raise
        except Exception as exc:  # noqa: BLE001
            self._handle_node_error(
                exc, state, node_id, request, request_info, response
            )
        finally:
            if state is not None and node_id is not None:
                tasks = self._node_tasks[state]
                del tasks[node_id]
                if not tasks:
                    del self._node_tasks[state]
                    if state.is_aborted:
                        self._release_session(state)
            if request_info is not None:
                self.strategy.request_completed(request_info)

    def _prepare_node(
        self,
        state: DAGExecutionState[RequestT, ResponseT],
        node_id: str,
        target_start: float,
    ) -> tuple[RequestT, RequestInfo]:
        """Look up request and RequestInfo for a node, set dequeue timing."""
        node = state.graph.nodes[node_id]
        request = node.request
        request_info = state.request_infos.get(node_id)
        if request_info is None:
            raise RuntimeError(
                f"No RequestInfo for node '{node_id}' in graph '{state.graph.graph_id}'"
            )
        request_info.timings.dequeued = time.time()
        request_info.scheduler_node_id = self.worker_index
        request_info.timings.targeted_start = target_start
        self._send_update("pending", None, request, request_info)
        return request, request_info

    async def _execute_node(
        self,
        state: DAGExecutionState[RequestT, ResponseT],
        node_id: str,
        request: RequestT,
        request_info: RequestInfo,
        target_start: float,
    ) -> AsyncIterator[ResponseT | None]:
        """Schedule, assemble history, and execute a node via backend.

        Yields each backend response chunk so the caller can retain the latest
        value if the backend yields a final partial result before propagating
        :class:`asyncio.CancelledError`.
        """
        effective_target_start = await self.strategy.resolve_dequeued_target_start(
            self.worker_index,
            target_start,
            request_info.settings,
            request_info,
        )
        # A custom strategy may suppress cancellation while resolving the start.
        if state.is_aborted:
            raise asyncio.CancelledError
        if effective_target_start != target_start:
            request_info.timings.targeted_start = effective_target_start
            self._send_update("pending", None, request, request_info)
        await self._schedule_request(request, request_info, effective_target_start)

        history = state.assemble_history(node_id)
        # Prior messages sent with this request (``new`` edges restart at 0).
        request_info.history_len = len(history) if history else 0
        request_info.turn_index = state.compute_turn_index(node_id)
        async for resp, info in self.backend.resolve(  # type: ignore[attr-defined]
            request, request_info, history
        ):
            if info is None:
                raise RuntimeError("Received invalid request info from backend")
            if resp is None and info.timings.first_token_iteration is not None:
                self._send_update("first_token", None, request, info)
            yield resp

    def _finalize_node(
        self,
        state: DAGExecutionState[RequestT, ResponseT],
        node_id: str,
        request: RequestT,
        request_info: RequestInfo,
        response: ResponseT | None,
    ) -> None:
        """Mark node completed and clean up finished graphs."""
        request_info.timings.resolve_end = time.time()
        self._send_update("completed", response, request, request_info)
        if state.is_aborted:
            # Preserve the result without unlocking more turns.
            return
        state.mark_completed(node_id, request, response)
        if state.is_complete:
            self.turns_queue.remove(state)
        # Children may have become ready (or a session slot may have freed);
        # wake waiters blocked on the session cap.
        self._turns_changed.set()

    def _handle_node_error(
        self,
        exc: Exception,
        state: DAGExecutionState[RequestT, ResponseT] | None,
        node_id: str | None,
        request: RequestT | None,
        request_info: RequestInfo | None,
        response: ResponseT | None,
    ) -> None:
        """Report error for the failed node and abort the entire graph."""
        if request is not None and request_info is not None:
            request_info.error = repr(exc)
            request_info.traceback = traceback.format_exc()
            request_info.timings.resolve_end = time.time()
            self._send_update("errored", response, request, request_info)
            logger.opt(exception=True).debug(
                f"Backend exception for request {request_info.request_id}"
            )
        else:
            logger.opt(exception=True).debug(
                "Graph node failed: worker={} graph={} node={}",
                self.worker_index,
                state.graph.graph_id if state is not None else None,
                node_id,
            )
        if state is not None:
            self._abort_remaining_nodes(state, skip_node_id=node_id)

    def _abort_remaining_nodes(
        self,
        state: DAGExecutionState[RequestT, ResponseT],
        skip_node_id: str | None = None,
    ) -> None:
        """Cancel unclaimed nodes and let claimed tasks report their own outcome.

        :param state: Graph execution state to abort.
        :param skip_node_id: Node already reported (errored/cancelled); do not
            send a second cancel update for it.
        """
        if state.is_aborted:
            return
        tasks = self._node_tasks.get(state, {})
        remaining = state.abort()
        for rem_id in remaining:
            if rem_id == skip_node_id:
                continue
            rem_info = state.request_infos.get(rem_id)
            if rem_id in tasks:
                # Interrupt scheduled waits, but let backend calls drain.
                if rem_info is not None and rem_info.status == "pending":
                    tasks[rem_id].cancel()
                continue
            rem_node = state.graph.nodes[rem_id]
            if rem_info is not None:
                rem_info.error = "Request was cancelled"
                rem_info.timings.resolve_end = time.time()
                self._send_update("cancelled", None, rem_node.request, rem_info)
        if not tasks:
            self._release_session(state)

    def _release_session(self, state: DAGExecutionState[RequestT, ResponseT]) -> None:
        if state in self.turns_queue:
            self.turns_queue.remove(state)
            # A session slot freed; wake waiters blocked on the session cap.
            self._turns_changed.set()

    async def _schedule_request(
        self, request: RequestT, request_info: RequestInfo, target_start: float
    ):
        request_info.timings.scheduled_at = request_info.timings.dequeued
        if target_start > (current_time := time.time()):
            await asyncio.sleep(target_start - current_time)
            # Adapt delay so that scheduled at reflects the sleep time
            request_info.timings.scheduled_at = target_start

        # Process the request with the backend
        request_info.timings.resolve_start = time.time()
        self._send_update("in_progress", None, request, request_info)

    def _send_update(
        self,
        new_status: Literal[
            "pending",
            "in_progress",
            "first_token",
            "completed",
            "errored",
            "cancelled",
        ],
        response: ResponseT | None,
        request: RequestT,
        request_info: RequestInfo,
    ):
        """
        Publish request status update through messaging system.

        Updates request status and publishes to messaging queue for coordinator
        consumption. Prevents duplicate status updates for the same state.

        :param new_status: New status for the request
        :param response: Response object if available, None otherwise
        :param request: Request object being processed
        :param request_info: Request metadata and timing information
        :raises Exception: If messaging system fails to publish the update
        """
        prev_status = request_info.status

        if new_status == prev_status:
            # already sent this update, don't send again
            return

        try:
            request_info.status = new_status
            request_info = (
                request_info.model_copy()
                if new_status not in {"completed", "errored", "cancelled"}
                else request_info  # last update, don't need to copy
            )
            self.messaging.put_sync(
                (response, request, request_info),
                timeout=-1,
            )
            prev_status = new_status
        except Exception as exc:
            # Reset status to last one that succeeded or started function with
            # Calling logic can retry after handling error, if possible
            request_info.status = prev_status
            raise exc
