from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import pytest

import guidellm.entrypoints as entry
from guidellm.benchmark import entrypoints as entrypoints_module
from guidellm.benchmark.benchmarker import Benchmarker, _LiveResponseDispatcher
from guidellm.benchmark.entrypoints import (
    LiveResponseCallback,
    resolve_backend,
    resolve_output_formats,
)
from guidellm.benchmark.outputs import GenerativeBenchmarkerOutput
from guidellm.benchmark.profiles import ProfileFactory
from guidellm.benchmark.progress import BenchmarkerProgress
from guidellm.benchmark.schemas import (
    GenerativeBenchmark,
    GenerativeBenchmarkAccumulator,
    GenerativeLiveResponse,
)
from guidellm.scheduler import SchedulerState
from guidellm.schemas import (
    GenerationRequest,
    GenerationResponse,
    RequestInfo,
    RequestTimings,
    UsageMetrics,
)
from guidellm.schemas.backends import (
    OpenAIHTTPBackendArgs,
    VLLMPythonAsyncBackendArgs,
)
from guidellm.schemas.benchmark import (
    BenchmarkArgs,
    BenchmarkScenario,
    GoodputSLO,
    JSONBenchmarkOutputArgs,
    SynchronousProfileArgs,
    TransientPhaseConfig,
)


@pytest.mark.asyncio
@pytest.mark.sanity
async def test_resolve_output_formats_preserves_duplicate_kinds(tmp_path: Path):
    """
    resolve_output_formats returns one resolved output per arg, in order,
    without collapsing repeated kinds into a single entry.

    ## WRITTEN BY AI ##
    """
    outputs = [
        JSONBenchmarkOutputArgs(path=tmp_path / "first.json"),
        JSONBenchmarkOutputArgs(path=tmp_path / "second.json"),
    ]

    resolved = await resolve_output_formats(outputs)

    assert isinstance(resolved, list)
    assert len(resolved) == 2
    assert all(isinstance(o, GenerativeBenchmarkerOutput) for o in resolved)
    assert resolved[0] is not resolved[1]
    assert [o.output_path for o in resolved] == [
        tmp_path / "first.json",
        tmp_path / "second.json",
    ]


@pytest.mark.asyncio
@pytest.mark.regression
async def test_resolve_backend_shuts_down_after_validation_error():
    """
    resolve_backend shuts down a started backend when validation fails.

    ## WRITTEN BY AI ##
    """
    backend = MagicMock()
    backend.backend_defines_model = False
    backend.process_startup = AsyncMock()
    backend.validate = AsyncMock(side_effect=RuntimeError("validation failed"))
    backend.default_model = AsyncMock()
    backend.process_shutdown = AsyncMock()
    args = OpenAIHTTPBackendArgs(target="http://localhost:8000")

    with (
        patch("guidellm.benchmark.entrypoints.Backend.create", return_value=backend),
        pytest.raises(RuntimeError, match="validation failed"),
    ):
        await resolve_backend(args)

    backend.process_startup.assert_awaited_once_with()
    backend.validate.assert_awaited_once_with()
    backend.default_model.assert_not_awaited()
    backend.process_shutdown.assert_awaited_once_with()


@pytest.mark.asyncio
@pytest.mark.regression
async def test_resolve_backend_skips_startup_for_in_process_backend():
    """
    resolve_backend does not start up or validate a backend that defines its own
    model (backend_defines_model is True); it resolves the model directly so the
    backend is only initialized in the worker process.

    ## WRITTEN BY AI ##
    """
    backend = MagicMock()
    backend.backend_defines_model = True
    backend.process_startup = AsyncMock()
    backend.validate = AsyncMock()
    backend.default_model = AsyncMock(return_value="Qwen/Qwen3-0.6B")
    backend.process_shutdown = AsyncMock()
    args = VLLMPythonAsyncBackendArgs(model="Qwen/Qwen3-0.6B")

    with patch("guidellm.benchmark.entrypoints.Backend.create", return_value=backend):
        resolved_backend, model = await resolve_backend(args)

    assert resolved_backend is backend
    assert model == "Qwen/Qwen3-0.6B"
    backend.process_startup.assert_not_awaited()
    backend.validate.assert_not_awaited()
    backend.process_shutdown.assert_not_awaited()
    backend.default_model.assert_awaited_once_with()


@pytest.mark.asyncio
@pytest.mark.regression
async def test_resolve_backend_starts_up_for_remote_backend():
    """
    resolve_backend starts up, validates, resolves the model, and shuts down a
    backend that does not define its own model (backend_defines_model is False).

    ## WRITTEN BY AI ##
    """
    backend = MagicMock()
    backend.backend_defines_model = False
    backend.process_startup = AsyncMock()
    backend.validate = AsyncMock()
    backend.default_model = AsyncMock(return_value="test-model")
    backend.process_shutdown = AsyncMock()
    args = OpenAIHTTPBackendArgs(target="http://localhost:8000")

    with patch("guidellm.benchmark.entrypoints.Backend.create", return_value=backend):
        resolved_backend, model = await resolve_backend(args)

    assert resolved_backend is backend
    assert model == "test-model"
    backend.process_startup.assert_awaited_once_with()
    backend.validate.assert_awaited_once_with()
    backend.default_model.assert_awaited_once_with()
    backend.process_shutdown.assert_awaited_once_with()


@pytest.mark.regression
def test_goodput_profile_requires_objectives():
    """
    Reject a goodput search configured without latency objectives.

    The search has nothing to search against, and without this check the run
    fails only after its first probe has already spent a full probe duration.

    ## WRITTEN BY AI ##
    """
    base = {
        "backend": {"kind": "openai_http", "target": "http://localhost:8000"},
        "data": [{"kind": "synthetic_text", "prompt_tokens": 8, "output_tokens": 8}],
    }

    with pytest.raises(ValueError, match="goodput profile"):
        BenchmarkArgs.model_validate({**base, "profile": {"kind": "goodput"}})

    configured = BenchmarkArgs.model_validate(
        {
            **base,
            "profile": {"kind": "goodput"},
            "metrics": {"kind": "generative", "slo": {"ttft_ms": 2000}},
        }
    )
    assert configured.metrics.slo == GoodputSLO(ttft_ms=2000)


@pytest.mark.regression
def test_other_profiles_do_not_require_objectives():
    """
    Leave profiles other than goodput unaffected by the objectives check.

    ## WRITTEN BY AI ##
    """
    args = BenchmarkArgs.model_validate(
        {
            "backend": {"kind": "openai_http", "target": "http://localhost:8000"},
            "data": [
                {"kind": "synthetic_text", "prompt_tokens": 8, "output_tokens": 8}
            ],
            "profile": {"kind": "sweep"},
        }
    )

    assert args.profile.kind == "sweep"
    assert args.metrics.slo is None


class _RecordingAccumulator:
    """Accumulator stub that records the config the benchmarker builds."""

    configs: list = []

    def __init__(self, config):
        type(self).configs.append(config)

    def update_estimate(self, *args, **kwargs):
        """Ignore request updates; only the config matters here."""


class _StubBenchmark:
    """Benchmark stub standing in for a compiled result."""

    @classmethod
    def compile(cls, accumulator, scheduler_state):
        """Return a sentinel instead of compiling real metrics."""
        _ = (accumulator, scheduler_state)
        return "compiled"


@pytest.mark.regression
@pytest.mark.asyncio
async def test_benchmarker_forwards_objectives_into_benchmark_config():
    """
    Carry latency objectives from Benchmarker.run onto each BenchmarkConfig.

    This is the only link between the configured objectives and the accumulator
    that compiles goodput. Severing it leaves every goodput metric None while
    the run still reports success, so nothing else in the suite would fail.

    ## WRITTEN BY AI ##
    """

    class _StubScheduler:
        async def run(self, **kwargs):
            _ = kwargs
            yield (None, None, None, MagicMock())

    def _info_stub():
        stub = MagicMock()
        stub.info = {}
        return stub

    _RecordingAccumulator.configs = []
    slo = GoodputSLO(ttft_ms=1234)
    profile = ProfileFactory.create(SynchronousProfileArgs(), 42, {})

    with patch("guidellm.benchmark.benchmarker.Scheduler", _StubScheduler):
        results = [
            benchmark
            async for benchmark in Benchmarker().run(
                accumulator_class=_RecordingAccumulator,
                benchmark_class=_StubBenchmark,
                requests=_info_stub(),
                backend=_info_stub(),
                profile=profile,
                environment=_info_stub(),
                warmup=TransientPhaseConfig(),
                cooldown=TransientPhaseConfig(),
                progress=MagicMock(spec=BenchmarkerProgress),
                slo=slo,
            )
        ]

    assert results == ["compiled"]
    assert _RecordingAccumulator.configs
    assert all(config.slo == slo for config in _RecordingAccumulator.configs)


@pytest.mark.regression
@pytest.mark.asyncio
async def test_entrypoint_passes_configured_objectives_to_benchmarker():
    """
    Forward the objectives from the metrics arguments into the benchmarker.

    ## WRITTEN BY AI ##
    """
    captured: dict = {}

    async def _fake_run(self, **kwargs):
        captured.update(kwargs)
        return
        yield  # pragma: no cover - makes this an async generator

    slo = GoodputSLO(ttft_ms=4321)
    args = BenchmarkScenario(
        spec=BenchmarkArgs.model_validate(
            {
                "backend": {
                    "kind": "openai_http",
                    "target": "http://localhost:8000",
                },
                "data": [
                    {"kind": "synthetic_text", "prompt_tokens": 8, "output_tokens": 8}
                ],
                "profile": {"kind": "synchronous"},
                "metrics": {"kind": "generative", "slo": slo.model_dump()},
                "outputs": [],
            }
        )
    )

    with (
        patch.object(entrypoints_module.Benchmarker, "run", _fake_run),
        patch.object(
            entrypoints_module,
            "resolve_backend",
            AsyncMock(return_value=(MagicMock(), "model")),
        ),
        patch.object(
            entrypoints_module, "resolve_tokenizer", AsyncMock(return_value=None)
        ),
        patch.object(
            entrypoints_module,
            "create_data_loader",
            AsyncMock(return_value=MagicMock()),
        ),
        patch.object(
            entrypoints_module, "resolve_profile", AsyncMock(return_value=MagicMock())
        ),
        patch.object(
            entrypoints_module, "resolve_output_formats", AsyncMock(return_value=[])
        ),
    ):
        await entrypoints_module.benchmark_generative_text(args=args)

    assert captured.get("slo") == slo


@pytest.mark.smoke
@pytest.mark.asyncio
async def test_entrypoint_forwards_on_response_to_benchmarker():
    """
    Forward on_response and on_response_queue_size from benchmark_generative_text
    to Benchmarker.run.

    ## WRITTEN BY AI ##
    """
    captured: dict = {}

    async def _fake_run(self, **kwargs):
        captured.update(kwargs)
        return
        yield  # pragma: no cover - makes this an async generator

    async def _callback(item: GenerativeLiveResponse) -> None:
        _ = item

    args = BenchmarkScenario(
        spec=BenchmarkArgs.model_validate(
            {
                "backend": {
                    "kind": "openai_http",
                    "target": "http://localhost:8000",
                },
                "data": [
                    {"kind": "synthetic_text", "prompt_tokens": 8, "output_tokens": 8}
                ],
                "profile": {"kind": "synchronous"},
                "outputs": [],
            }
        )
    )

    with (
        patch.object(entrypoints_module.Benchmarker, "run", _fake_run),
        patch.object(
            entrypoints_module,
            "resolve_backend",
            AsyncMock(return_value=(MagicMock(), "model")),
        ),
        patch.object(
            entrypoints_module, "resolve_tokenizer", AsyncMock(return_value=None)
        ),
        patch.object(
            entrypoints_module,
            "create_data_loader",
            AsyncMock(return_value=MagicMock()),
        ),
        patch.object(
            entrypoints_module, "resolve_profile", AsyncMock(return_value=MagicMock())
        ),
        patch.object(
            entrypoints_module, "resolve_output_formats", AsyncMock(return_value=[])
        ),
    ):
        await entrypoints_module.benchmark_generative_text(
            args=args,
            progress=False,
            on_response=_callback,
            on_response_queue_size=32,
        )

    assert captured.get("on_response") is _callback
    assert captured.get("on_response_queue_size") == 32


@pytest.mark.regression
@pytest.mark.asyncio
async def test_live_response_callback_cannot_start_another_benchmark():
    """Reject nested entrypoint and direct benchmark calls before initialization.

    ## WRITTEN BY AI ##
    """
    args = Mock(spec=BenchmarkScenario)
    benchmarker = Benchmarker()
    progress = Mock(spec=BenchmarkerProgress)
    finished = False

    async def on_response(_item: object) -> None:
        nonlocal finished
        with pytest.raises(RuntimeError, match="from a live response callback"):
            await entrypoints_module.benchmark_generative_text(args=args)
        with pytest.raises(RuntimeError, match="from a live response callback"):
            Benchmarker()
        run = benchmarker.run(
            accumulator_class=GenerativeBenchmarkAccumulator,
            benchmark_class=GenerativeBenchmark,
            requests=[],
            backend=Mock(),
            profile=Mock(),
            environment=Mock(),
            progress=progress,
            warmup=TransientPhaseConfig(),
            cooldown=TransientPhaseConfig(),
        )
        with pytest.raises(RuntimeError, match="from a live response callback"):
            await anext(run)
        finished = True

    with patch.object(
        entrypoints_module, "resolve_backend", new_callable=AsyncMock
    ) as resolve:
        async with _LiveResponseDispatcher(on_response) as dispatcher:
            dispatcher.enqueue(object())
        resolve.assert_not_awaited()

    assert finished
    args.get_benchmarks.assert_not_called()
    progress.on_initialize.assert_not_called()
    assert Benchmarker() is benchmarker


@pytest.mark.regression
@pytest.mark.asyncio
async def test_entrypoint_rejects_sync_on_response_before_resolving_backend():
    """
    benchmark_generative_text rejects synchronous on_response callbacks eagerly
    before initializing the backend.

    ## WRITTEN BY AI ##
    """
    resolve_backend_mock = AsyncMock()
    args = BenchmarkScenario(
        spec=BenchmarkArgs.model_validate(
            {
                "backend": {
                    "kind": "openai_http",
                    "target": "http://localhost:8000",
                },
                "data": [
                    {"kind": "synthetic_text", "prompt_tokens": 8, "output_tokens": 8}
                ],
                "profile": {"kind": "synchronous"},
                "outputs": [],
            }
        )
    )

    with (
        patch.object(entrypoints_module, "resolve_backend", resolve_backend_mock),
        pytest.raises(TypeError, match="async callable"),
    ):
        await entrypoints_module.benchmark_generative_text(
            args=args,
            progress=False,
            on_response=lambda item: None,  # type: ignore[arg-type]
        )

    resolve_backend_mock.assert_not_awaited()


@pytest.mark.regression
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "invalid_size",
    [0, -1, True, False, 1.5, float("inf"), float("nan")],
)
async def test_entrypoint_rejects_invalid_on_response_queue_size(invalid_size):
    """
    benchmark_generative_text rejects invalid on_response_queue_size eagerly.

    ## WRITTEN BY AI ##
    """
    resolve_backend_mock = AsyncMock()
    args = BenchmarkScenario(
        spec=BenchmarkArgs.model_validate(
            {
                "backend": {
                    "kind": "openai_http",
                    "target": "http://localhost:8000",
                },
                "data": [
                    {"kind": "synthetic_text", "prompt_tokens": 8, "output_tokens": 8}
                ],
                "profile": {"kind": "synchronous"},
                "outputs": [],
            }
        )
    )

    with (
        patch.object(entrypoints_module, "resolve_backend", resolve_backend_mock),
        pytest.raises(ValueError, match="on_response_queue_size"),
    ):
        await entrypoints_module.benchmark_generative_text(
            args=args,
            progress=False,
            on_response_queue_size=invalid_size,
        )

    resolve_backend_mock.assert_not_awaited()


@pytest.mark.sanity
@pytest.mark.asyncio
async def test_benchmark_generative_text_streams_live_responses_with_sample_size_zero():
    """
    benchmark_generative_text streams full GenerativeLiveResponse payloads even
    when metrics.sample_size is 0, while the compiled report strips stored outputs.

    ## WRITTEN BY AI ##
    """
    received: list[GenerativeLiveResponse] = []

    async def _on_response(item: GenerativeLiveResponse) -> None:
        received.append(item)

    async def _fake_scheduler_run(self, **kwargs):
        _ = (self, kwargs)
        request = GenerationRequest(
            request_id="req-live-1",
            columns={"text_column": ["Hello?"], "ref": ["World!"]},
        )
        response = GenerationResponse(
            request_id="req-live-1",
            request_args='{"prompt": "Hello?"}',
            text="World!",
            input_metrics=UsageMetrics(text_tokens=2),
            output_metrics=UsageMetrics(text_tokens=2),
        )
        info = RequestInfo(
            request_id="req-live-1",
            status="completed",
            timings=RequestTimings(
                queued=9.7,
                dequeued=9.8,
                scheduled_at=9.85,
                resolve_start=9.9,
                request_start=9.9,
                first_token_iteration=9.95,
                first_output_token_iteration=9.95,
                last_token_iteration=10.0,
                token_iterations=2,
                request_end=10.0,
                resolve_end=10.0,
                finalized=10.01,
            ),
        )
        state = SchedulerState(
            start_time=9.0,
            start_requests_time=9.9,
            processed_requests=1,
            successful_requests=1,
        )
        yield response, request, info, state

    args = BenchmarkScenario(
        spec=BenchmarkArgs.model_validate(
            {
                "backend": {
                    "kind": "openai_http",
                    "target": "http://localhost:8000",
                },
                "data": [
                    {"kind": "synthetic_text", "prompt_tokens": 8, "output_tokens": 8}
                ],
                "profile": {"kind": "synchronous"},
                "metrics": {"kind": "generative", "sample_size": 0},
                "outputs": [],
            }
        )
    )
    backend = MagicMock(info={})
    loader = MagicMock(info={})

    with (
        patch.object(
            entrypoints_module,
            "resolve_backend",
            AsyncMock(return_value=(backend, "model")),
        ),
        patch.object(
            entrypoints_module, "resolve_tokenizer", AsyncMock(return_value=None)
        ),
        patch.object(
            entrypoints_module,
            "create_data_loader",
            AsyncMock(return_value=loader),
        ),
        patch("guidellm.benchmark.benchmarker.Scheduler.run", _fake_scheduler_run),
    ):
        report, output_results = await entrypoints_module.benchmark_generative_text(
            args=args,
            progress=False,
            on_response=_on_response,
        )

    assert output_results == []
    assert len(report.benchmarks) == 1
    assert len(received) == 1
    live = received[0]
    assert live.benchmark_id == report.benchmarks[0].config.id_
    assert live.run_id == report.benchmarks[0].config.run_id
    assert live.run_index == 0
    assert live.stats.output == "World!"
    assert live.stats.request_args == '{"prompt": "Hello?"}'
    assert live.request.columns == {"text_column": ["Hello?"], "ref": ["World!"]}
    assert live.response is not None
    assert live.response.text == "World!"
    assert report.benchmarks[0].requests.successful[0].output is None


@pytest.mark.regression
@pytest.mark.asyncio
async def test_benchmark_generative_text_isolates_callback_mutations_from_report():
    """
    Mutating timings and output_metrics inside on_response leaves the final
    compiled GenerativeBenchmarksReport unchanged.

    ## WRITTEN BY AI ##
    """

    async def _mutating_callback(item: GenerativeLiveResponse) -> None:
        item.stats.info.timings.request_end = 999.0
        item.stats.output_metrics.text_tokens = 9999

    async def _fake_scheduler_run(self, **kwargs):
        _ = (self, kwargs)
        request = GenerationRequest(
            request_id="req-iso-1",
            columns={"text_column": ["Hello"]},
        )
        response = GenerationResponse(
            request_id="req-iso-1",
            request_args='{"prompt": "Hello"}',
            text="Hi",
            input_metrics=UsageMetrics(text_tokens=3),
            output_metrics=UsageMetrics(text_tokens=5),
        )
        info = RequestInfo(
            request_id="req-iso-1",
            status="completed",
            timings=RequestTimings(
                queued=9.7,
                dequeued=9.8,
                scheduled_at=9.85,
                resolve_start=9.9,
                request_start=9.9,
                first_token_iteration=9.95,
                first_output_token_iteration=9.95,
                last_token_iteration=10.5,
                token_iterations=5,
                request_end=10.5,
                resolve_end=10.5,
                finalized=10.51,
            ),
        )
        state = SchedulerState(
            start_time=9.0,
            start_requests_time=9.9,
            processed_requests=1,
            successful_requests=1,
        )
        yield response, request, info, state

    args = BenchmarkScenario(
        spec=BenchmarkArgs.model_validate(
            {
                "backend": {
                    "kind": "openai_http",
                    "target": "http://localhost:8000",
                },
                "data": [
                    {"kind": "synthetic_text", "prompt_tokens": 8, "output_tokens": 8}
                ],
                "profile": {"kind": "synchronous"},
                "outputs": [],
            }
        )
    )
    backend = MagicMock(info={})
    loader = MagicMock(info={})

    with (
        patch.object(
            entrypoints_module,
            "resolve_backend",
            AsyncMock(return_value=(backend, "model")),
        ),
        patch.object(
            entrypoints_module, "resolve_tokenizer", AsyncMock(return_value=None)
        ),
        patch.object(
            entrypoints_module,
            "create_data_loader",
            AsyncMock(return_value=loader),
        ),
        patch("guidellm.benchmark.benchmarker.Scheduler.run", _fake_scheduler_run),
    ):
        report, _ = await entrypoints_module.benchmark_generative_text(
            args=args,
            progress=False,
            on_response=_mutating_callback,
        )

    sample = report.benchmarks[0].requests.successful[0]
    assert sample.info.timings.request_end == 10.5
    assert sample.request_latency == pytest.approx(0.6)
    assert sample.output_metrics.text_tokens == 5


@pytest.mark.smoke
def test_guidellm_entrypoints_lazily_exports_live_response_types():
    """
    guidellm.entrypoints exposes GenerativeLiveResponse and LiveResponseCallback.

    ## WRITTEN BY AI ##
    """
    assert entry.GenerativeLiveResponse is GenerativeLiveResponse
    assert entry.LiveResponseCallback is LiveResponseCallback
    assert (
        entry.benchmark_generative_text is entrypoints_module.benchmark_generative_text
    )
