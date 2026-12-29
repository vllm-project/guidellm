"""
Integration tests for WorkerProcess handling of missing tool calls.

Tests all three tool_call_missing_behavior modes using a mock backend that
simulates the streaming control flow of OpenAIHTTPBackend.

## WRITTEN BY AI ##
"""

from __future__ import annotations

import asyncio
import json
import time
from functools import wraps
from multiprocessing import Barrier, Event
from unittest.mock import MagicMock

import pytest
import pytest_asyncio

from guidellm.backends.openai.http import OpenAIHTTPBackend
from guidellm.benchmark.schemas.metrics import GenerativeMetrics
from guidellm.scheduler import SynchronousStrategy, WorkerProcess
from guidellm.schemas import (
    ConversationEdge,
    GenerationRequest,
    GenerativeConversationGraph,
    GenerativeConversationNode,
    GenerativeRequestStats,
    RequestInfo,
    RequestSettings,
)
from guidellm.schemas.backends import OpenAIHTTPBackendArgs
from guidellm.schemas.benchmark import GoodputSLO
from guidellm.utils.messaging import InterProcessMessagingQueue


def async_timeout(delay: float):
    """Decorator to add timeout to async test functions."""

    def decorator(func):
        @wraps(func)
        async def new_func(*args, **kwargs):
            return await asyncio.wait_for(func(*args, **kwargs), timeout=delay)

        return new_func

    return decorator


class _MockToolBackend:
    """Mock backend that raises exceptions for missing tool calls.

    Mimics the streaming path of OpenAIHTTPBackend.resolve():

    * ``_check_tool_call_expectations`` runs BEFORE the final yield.
    * If it raises ``CancelledError`` (ignore_stop), the ``except`` block
      yields the response once, then re-raises -- so the consumer sees the
      response followed by ``CancelledError`` on the next iteration.
    * If it raises ``ValueError`` (error_stop), the exception is NOT caught
      by the ``except asyncio.CancelledError`` block, so it propagates
      without ever yielding the final response.
    """

    stamps_tokens_on_event_loop = True

    def __init__(
        self,
        has_tool_calls: bool = True,
        tool_call_missing_behavior: str = "error_stop",
    ):
        self.has_tool_calls = has_tool_calls
        self.tool_call_missing_behavior = tool_call_missing_behavior
        self.process_startup_called = False
        self.validate_called = False
        self.process_shutdown_called = False

    @property
    def processes_limit(self):
        return None

    @property
    def requests_limit(self):
        return None

    @property
    def info(self):
        return {"type": "mock_tool"}

    async def process_startup(self):
        self.process_startup_called = True

    async def validate(self):
        self.validate_called = True

    async def process_shutdown(self):
        self.process_shutdown_called = True

    async def resolve(self, request, request_info, history=None):
        response = MagicMock()
        response.tool_calls = (
            [{"id": "call_1", "type": "function", "function": {"name": "fn"}}]
            if self.has_tool_calls
            else None
        )

        if request.turn_type == "client_tool_call" and not self.has_tool_calls:
            if self.tool_call_missing_behavior == "ignore_stop":
                yield response, request_info
                raise asyncio.CancelledError(
                    "Expected tool call but model produced none"
                )
            elif self.tool_call_missing_behavior == "error_stop":
                raise ValueError("Expected tool call but model produced none")

        yield response, request_info


def _make_graph(num_turns: int, tool_call_turns: int) -> GenerativeConversationGraph:
    """Build a linear conversation graph for testing.

    ## WRITTEN BY AI ##
    """
    nodes: dict[str, GenerativeConversationNode] = {}
    edges: list[ConversationEdge] = []
    for i in range(num_turns):
        node_id = f"turn_{i}"
        nodes[node_id] = GenerativeConversationNode(
            node_id=node_id,
            agent_id="default",
            request=GenerationRequest(
                columns={"text_column": [f"turn_{i}"]},
                turn_type="client_tool_call" if i < tool_call_turns else "standard",
            ),
            settings=RequestSettings(),
        )
        if i > 0:
            edges.append(
                ConversationEdge(
                    source_node_id=f"turn_{i - 1}",
                    target_node_id=node_id,
                    history_context="full",
                )
            )

    graph = GenerativeConversationGraph(
        graph_id="test_graph",
        nodes=nodes,
        edges=edges,
    )
    for i in range(num_turns):
        node_id = f"turn_{i}"
        node = graph.nodes[node_id]
        graph.request_infos[node_id] = RequestInfo(
            request_id=node.request.request_id,
            conversation_id=graph.graph_id,
            node_id=node_id,
            history_len=i,
            status="queued",
        )
    return graph


class TestWorkerMissingToolCallBehavior:
    """Test worker handling of missing tool calls for all 3 behaviors.

    ## WRITTEN BY AI ##
    """

    @pytest_asyncio.fixture
    async def make_worker(self):
        """Factory fixture that creates a worker with the given backend.

        ## WRITTEN BY AI ##
        """
        workers = []

        async def _factory(backend):
            messaging = InterProcessMessagingQueue(
                serialization="dict",
                encoding=None,
                max_buffer_receive_size=10,
                poll_interval=0.01,
            )
            await messaging.start(
                pydantic_models=[GenerativeConversationGraph, GenerationRequest]
            )

            worker = WorkerProcess(
                worker_index=0,
                messaging=messaging.create_worker_copy(0),
                backend=backend,
                strategy=SynchronousStrategy(),
                async_limit=1,
                fut_scheduling_time_limit=10.0,
                startup_barrier=Barrier(1),
                requests_generated_event=Event(),
                constraint_reached_event=Event(),
                shutdown_event=Event(),
                error_event=Event(),
                stdout_conn=None,
                stderr_conn=None,
                parent_logger=None,
            )
            workers.append((worker, messaging))
            return worker, messaging

        yield _factory

        for _, msg in workers:
            await msg.stop()

    @pytest.mark.regression
    @pytest.mark.parametrize("endpoint", ["/v1/completions", "/v1/chat/completions"])
    @pytest.mark.asyncio
    async def test_abort_errors_and_cancels_following_turns(
        self, make_worker, respx_mock, endpoint
    ):
        """Keep abort accounting and stop dependent turns. ## WRITTEN BY AI ##"""
        choice = {"index": 0, "finish_reason": "abort"}
        if endpoint.endswith("chat/completions"):
            choice["delta"] = {"content": "partial"}
        else:
            choice["text"] = "partial"
        events = [
            {"id": "response-123", "choices": [choice]},
            {"choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 3}},
        ]
        payload = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
        route = respx_mock.post(f"http://test{endpoint}").respond(
            content=payload + "data: [DONE]\n\n"
        )
        backend = OpenAIHTTPBackend(
            OpenAIHTTPBackendArgs(
                target="http://test",
                model="test",
                stream=True,
                validate_backend=False,
                request_format=endpoint,
            )
        )
        worker, messaging = await make_worker(backend)
        graph = _make_graph(num_turns=2, tool_call_turns=0)
        await messaging.put(graph)
        await worker._processing_startup()
        updates = []
        original_send = worker._send_update

        def capture_send(status, response, request, request_info):
            original_send(status, response, request, request_info)
            updates.append((status, response, request_info))

        worker._send_update = capture_send
        try:
            await worker._process_next_graph_node(target_start=time.time())
        finally:
            await backend.process_shutdown()
        errors = [
            (response, info)
            for status, response, info in updates
            if status == "errored"
        ]
        assert len(errors) == 1
        response, info = errors[0]
        assert response.response_id == "response-123"
        assert response.output_metrics.total_tokens == 3
        assert sum(status == "cancelled" for status, _, _ in updates) == 1
        assert not any(status == "completed" for status, _, _ in updates)
        assert route.call_count == 1
        assert not worker.turns_queue
        stats = GenerativeRequestStats(
            request_id=info.request_id,
            info=info,
            input_metrics=response.input_metrics,
            output_metrics=response.output_metrics,
        )
        attainment, determined, _, _, by_metric = GenerativeMetrics._compile_goodput(
            GoodputSLO(e2el_ms=5000), [], [stats], time.time() - 10, time.time()
        )
        assert attainment == 0.0
        assert determined == 1
        assert by_metric["e2el_ms"].conforming_requests == 0

    @async_timeout(5.0)
    @pytest.mark.asyncio
    @pytest.mark.smoke
    async def test_ignore_continue_keeps_remaining_turns(self, make_worker):
        """ignore_continue: conversation continues to next turn normally.

        ## WRITTEN BY AI ##
        """
        backend = _MockToolBackend(
            has_tool_calls=False,
            tool_call_missing_behavior="ignore_continue",
        )
        worker, messaging = await make_worker(backend)

        graph = _make_graph(num_turns=3, tool_call_turns=2)
        await messaging.put(graph)

        await worker._processing_startup()
        await worker._process_next_graph_node(target_start=time.time())

        assert len(worker.turns_queue) == 1
        state = worker.turns_queue[0]
        remaining = state.get_remaining_node_ids()
        assert remaining == ["turn_1", "turn_2"]
        assert graph.nodes[remaining[0]].request.turn_type == "client_tool_call"
        assert graph.nodes[remaining[1]].request.turn_type == "standard"

    @async_timeout(5.0)
    @pytest.mark.asyncio
    @pytest.mark.smoke
    async def test_ignore_stop_cancels_all_turns(self, make_worker):
        """ignore_stop: current turn and all remaining turns are cancelled.

        The backend raises CancelledError which the worker catches and
        marks the current request as cancelled, then cancels remaining turns.

        ## WRITTEN BY AI ##
        """
        backend = _MockToolBackend(
            has_tool_calls=False,
            tool_call_missing_behavior="ignore_stop",
        )
        worker, messaging = await make_worker(backend)

        graph = _make_graph(num_turns=3, tool_call_turns=2)
        await messaging.put(graph)

        await worker._processing_startup()

        updates = []
        original_send = worker._send_update

        def capture_send(status, response, request, request_info):
            updates.append((status, request_info.request_id))
            original_send(status, response, request, request_info)

        worker._send_update = capture_send

        with pytest.raises(asyncio.CancelledError):
            await worker._process_next_graph_node(target_start=time.time())

        cancelled_updates = [u for u in updates if u[0] == "cancelled"]
        assert len(cancelled_updates) == 3
        assert worker.turns_queue == []

    @async_timeout(5.0)
    @pytest.mark.asyncio
    @pytest.mark.smoke
    async def test_error_stop_errors_and_cancels_remaining(self, make_worker):
        """error_stop: current turn errored, remaining turns cancelled.

        The backend raises ValueError (before yielding the response) which
        the worker catches via its generic exception handler, setting
        request_info.error and sending an "errored" status update. The
        remaining conversation turns are cancelled.

        ## WRITTEN BY AI ##
        """
        backend = _MockToolBackend(
            has_tool_calls=False,
            tool_call_missing_behavior="error_stop",
        )
        worker, messaging = await make_worker(backend)

        graph = _make_graph(num_turns=3, tool_call_turns=2)
        await messaging.put(graph)

        await worker._processing_startup()

        updates = []
        original_send = worker._send_update

        def capture_send(status, response, request, request_info):
            updates.append((status, request_info.request_id))
            original_send(status, response, request, request_info)

        worker._send_update = capture_send

        await worker._process_next_graph_node(target_start=time.time())

        errored_updates = [u for u in updates if u[0] == "errored"]
        assert len(errored_updates) == 1

        cancelled_updates = [u for u in updates if u[0] == "cancelled"]
        assert len(cancelled_updates) == 2
        assert worker.turns_queue == []

    @async_timeout(5.0)
    @pytest.mark.asyncio
    @pytest.mark.sanity
    async def test_tool_call_present_continues_normally(self, make_worker):
        """When tool call IS present, conversation continues normally.

        ## WRITTEN BY AI ##
        """
        backend = _MockToolBackend(
            has_tool_calls=True,
            tool_call_missing_behavior="error_stop",
        )
        worker, messaging = await make_worker(backend)

        graph = _make_graph(num_turns=3, tool_call_turns=2)
        await messaging.put(graph)

        await worker._processing_startup()
        await worker._process_next_graph_node(target_start=time.time())

        assert len(worker.turns_queue) == 1
        assert worker.turns_queue[0].get_remaining_node_ids() == ["turn_1", "turn_2"]

    @async_timeout(5.0)
    @pytest.mark.asyncio
    @pytest.mark.sanity
    async def test_non_tool_turn_ignores_behavior(self, make_worker):
        """Non-tool turns don't trigger missing-tool-call logic at all.

        ## WRITTEN BY AI ##
        """
        backend = _MockToolBackend(
            has_tool_calls=False,
            tool_call_missing_behavior="error_stop",
        )
        worker, messaging = await make_worker(backend)

        graph = _make_graph(num_turns=2, tool_call_turns=0)
        await messaging.put(graph)

        await worker._processing_startup()

        updates = []
        original_send = worker._send_update

        def capture_send(status, response, request, request_info):
            updates.append((status, request_info.request_id))
            original_send(status, response, request, request_info)

        worker._send_update = capture_send

        await worker._process_next_graph_node(target_start=time.time())

        assert worker.turns_queue[0].get_remaining_node_ids() == ["turn_1"]
        errored = [u for u in updates if u[0] == "errored"]
        cancelled = [u for u in updates if u[0] == "cancelled"]
        assert len(errored) == 0
        assert len(cancelled) == 0

    @async_timeout(5.0)
    @pytest.mark.asyncio
    @pytest.mark.sanity
    async def test_ignore_continue_per_turn_independence(self, make_worker):
        """ignore_continue: each tool turn succeeds or fails independently.

        Process two turns sequentially. First turn misses tool call but
        conversation continues. Second tool turn gets its own chance.

        ## WRITTEN BY AI ##
        """
        backend = _MockToolBackend(
            has_tool_calls=False,
            tool_call_missing_behavior="ignore_continue",
        )
        worker, messaging = await make_worker(backend)

        graph = _make_graph(num_turns=3, tool_call_turns=2)
        await messaging.put(graph)

        await worker._processing_startup()
        await worker._process_next_graph_node(target_start=time.time())

        assert len(worker.turns_queue) == 1
        remaining = worker.turns_queue[0].get_remaining_node_ids()
        assert remaining == ["turn_1", "turn_2"]
        assert graph.nodes[remaining[0]].request.turn_type == "client_tool_call"
