"""Integration tests for live response streaming across real worker processes."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest

from guidellm.benchmark import (
    Benchmarker,
    BenchmarkerProgress,
    GenerativeBenchmark,
    GenerativeBenchmarkAccumulator,
    GenerativeLiveResponse,
)
from guidellm.benchmark.profiles import ProfileFactory
from guidellm.scheduler import BackendInterface, NonDistributedEnvironment
from guidellm.scheduler.schemas.conversation_graph import (
    GenerativeConversationGraph,
    GenerativeConversationNode,
)
from guidellm.schemas import (
    GenerationRequest,
    GenerationResponse,
    RequestInfo,
    UsageMetrics,
)
from guidellm.schemas.benchmark import SynchronousProfileArgs, TransientPhaseConfig


class _PickleableGenerativeBackend(
    BackendInterface[GenerationRequest, GenerationResponse]
):
    """Pickleable backend stub for multiprocess Benchmarker live-response tests."""

    @property
    def processes_limit(self) -> int | None:
        return 1

    @property
    def requests_limit(self) -> int | None:
        return 1

    @property
    def info(self) -> dict[str, Any]:
        return {"kind": "stub_live"}

    async def process_startup(self) -> None:
        return None

    async def process_shutdown(self) -> None:
        return None

    async def validate(self) -> None:
        return None

    async def resolve(
        self,
        request: GenerationRequest,
        request_info: RequestInfo,
        history: list[Any] | None = None,
    ) -> AsyncIterator[tuple[GenerationResponse | None, RequestInfo]]:
        _ = history
        now = time.time()
        request_info.timings.request_start = now
        if request.columns.get("fail") == [True]:
            raise RuntimeError(f"forced failure for {request.request_id}")

        await asyncio.sleep(0.02)
        first = time.time()
        request_info.timings.first_token_iteration = first
        request_info.timings.first_output_token_iteration = first
        request_info.timings.token_iterations = 2
        yield None, request_info

        await asyncio.sleep(0.02)
        end = time.time()
        request_info.timings.last_token_iteration = end
        request_info.timings.request_end = end
        prompt = request.columns["text_column"][0]
        response = GenerationResponse(
            request_id=request.request_id,
            request_args=f'{{"prompt": "{prompt}"}}',
            text=f"reply:{prompt}",
            input_metrics=UsageMetrics(text_tokens=4),
            output_metrics=UsageMetrics(text_tokens=6),
        )
        yield response, request_info


def _make_graph(
    request_id: str, prompt: str, fail: bool = False
) -> GenerativeConversationGraph:
    """Create a single-turn GenerativeConversationGraph for integration tests."""
    request = GenerationRequest(
        request_id=request_id,
        columns={
            "text_column": [prompt],
            "fail": [fail],
        },
    )
    node = GenerativeConversationNode(
        node_id=f"node-{request_id}",
        agent_id="user",
        request=request,
    )
    return GenerativeConversationGraph(
        graph_id=f"graph-{request_id}",
        nodes={node.node_id: node},
    )


@pytest.mark.sanity
@pytest.mark.asyncio
async def test_live_responses_stream_multiprocess_with_sample_size_zero():
    """
    Live responses stream in real time across worker processes with full
    payloads while sample_size=0 strips stored report request outputs.

    ## WRITTEN BY AI ##
    """
    received: list[tuple[float, GenerativeLiveResponse]] = []

    async def on_response(item: GenerativeLiveResponse) -> None:
        received.append((time.monotonic(), item))

    progress = Mock(spec=BenchmarkerProgress)
    progress.on_initialize = AsyncMock()
    progress.on_benchmark_start = AsyncMock()
    progress.on_benchmark_update = AsyncMock()
    progress.on_benchmark_compile = AsyncMock()
    progress.on_benchmark_complete = AsyncMock()
    progress.on_finalize = AsyncMock()

    graphs = [
        _make_graph("req-1", "alpha"),
        _make_graph("req-2", "beta", fail=True),
        _make_graph("req-3", "gamma"),
    ]
    profile = ProfileFactory.create(SynchronousProfileArgs(), 42, {})

    benchmarks = [
        bench
        async for bench in Benchmarker().run(
            accumulator_class=GenerativeBenchmarkAccumulator,
            benchmark_class=GenerativeBenchmark,
            requests=graphs,
            backend=_PickleableGenerativeBackend(),
            profile=profile,
            environment=NonDistributedEnvironment(),
            warmup=TransientPhaseConfig(),
            cooldown=TransientPhaseConfig(),
            progress=progress,
            sample_size=0,
            on_response=on_response,
        )
    ]

    assert len(benchmarks) == 1
    benchmark = benchmarks[0]
    assert len(received) == 3

    timestamps = [ts for ts, _ in received]
    items = [item for _, item in received]
    assert timestamps == sorted(timestamps)
    assert [item.stats.request_id for item in items] == ["req-1", "req-2", "req-3"]
    assert all(item.benchmark_id == benchmark.config.id_ for item in items)
    assert all(item.run_id == benchmark.config.run_id for item in items)
    assert all(item.run_index == 0 for item in items)

    assert items[0].stats.info.status == "completed"
    assert items[0].stats.output == "reply:alpha"
    assert items[0].request.columns["text_column"] == ["alpha"]
    assert items[0].response is not None
    assert items[0].response.text == "reply:alpha"

    assert items[1].stats.info.status == "errored"
    assert items[1].response is None
    assert items[1].stats.info.error is not None
    assert "forced failure for req-2" in items[1].stats.info.error

    assert items[2].stats.info.status == "completed"
    assert items[2].stats.output == "reply:gamma"

    assert len(benchmark.requests.successful) == 2
    assert len(benchmark.requests.errored) == 1
    assert all(req.output is None for req in benchmark.requests.successful)
