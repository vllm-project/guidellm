from __future__ import annotations

import pytest
from logot import Logot, logged

from guidellm.benchmark.schemas.accumulator import (
    GenerativeBenchmarkAccumulator,
    GenerativeRequestsAccumulator,
)
from guidellm.benchmark.schemas.base import BenchmarkConfig
from guidellm.benchmark.schemas.benchmark import GenerativeBenchmark
from guidellm.benchmark.schemas.live import GenerativeLiveResponse
from guidellm.scheduler import SchedulerState, SynchronousStrategy
from guidellm.schemas import (
    GenerationRequest,
    GenerationResponse,
    GenerativeRequestStats,
    RequestInfo,
    RequestTimings,
    ToolCall,
    ToolCallFunction,
    UsageMetrics,
    VLLMRequestMetrics,
)


def _make_stats(
    request_id: str = "req-1",
    output: str | None = "some output",
    reasoning_output: str | None = None,
    request_args: str | None = "args",
) -> GenerativeRequestStats:
    """Build a minimal GenerativeRequestStats for testing."""
    info = RequestInfo(request_id=request_id, status="completed")
    info.timings.request_start = 0.0
    info.timings.request_end = 1.0
    info.timings.resolve_end = 1.0
    return GenerativeRequestStats(
        request_id=request_id,
        request_args=request_args,
        output=output,
        reasoning_output=reasoning_output,
        info=info,
        input_metrics=UsageMetrics(text_tokens=5),
        output_metrics=UsageMetrics(text_tokens=10),
    )


def _make_audio_update(
    request_id: str,
) -> tuple[GenerationResponse, GenerationRequest, RequestInfo]:
    """Build a complete audio response tuple for accumulator sampling tests.

    :param request_id: Stable identifier shared by response, request and info.
    :return: Response, source request and completed request info.
    """
    request = GenerationRequest(
        request_id=request_id,
        columns={"text_column": ["Speak."]},
    )
    response = GenerationResponse(
        request_id=request_id,
        request_args=None,
        use_request_output_metrics=False,
        output_media=[{"modality": "audio", "data": b"audio-payload"}],
        output_metrics=UsageMetrics(audio_seconds=0.1),
    )
    info = RequestInfo(
        request_id=request_id,
        status="completed",
        timings=RequestTimings(
            request_start=1,
            request_end=2,
            resolve_end=2,
        ),
    )
    return response, request, info


@pytest.mark.parametrize("clear_outputs", [False, True])
def test_audio_payload_follows_output_retention_policy(clear_outputs):
    """Clear retained audio bytes with text while keeping measured metrics.

    :param clear_outputs: Whether unsampled output payloads should be removed.
    :return: None.
    ## WRITTEN BY AI ##
    """
    accumulator = GenerativeRequestsAccumulator(clear_nonsampled_outputs=clear_outputs)
    stats = _make_stats()
    stats.output_media = [{"modality": "audio", "data": b"\x00\x00"}]
    stats.output_metrics.audio_seconds = 0.1

    accumulator.clear_stats_data(stats)

    assert (stats.output_media is None) is clear_outputs
    assert stats.output_metrics.audio_seconds == 0.1


def test_sample_size_zero_clears_audio_payload_but_keeps_measurement():
    """Apply zero-sized request sampling to audio payload retention.

    :return: None.
    ## WRITTEN BY AI ##
    """
    accumulator = GenerativeRequestsAccumulator(sample_size=0)
    response, request, info = _make_audio_update("audio-no-sample")

    stats = accumulator.update_estimate(
        response, request, info, prefer_response_metrics=True
    )

    assert stats.output_media is None
    assert stats.output_metrics.audio_seconds == 0.1


def test_reservoir_eviction_clears_audio_payload(monkeypatch):
    """Release evicted audio bytes while preserving request audio metrics.

    :param monkeypatch: Pytest monkeypatch fixture for deterministic sampling.
    :return: None.
    ## WRITTEN BY AI ##
    """
    monkeypatch.setattr(
        "guidellm.benchmark.schemas.accumulator.random.random", lambda: 0.0
    )
    monkeypatch.setattr(
        "guidellm.benchmark.schemas.accumulator.random.randrange", lambda size: 0
    )
    accumulator = GenerativeRequestsAccumulator(sample_size=1)
    first_response, first_request, first_info = _make_audio_update("audio-first")
    second_response, second_request, second_info = _make_audio_update("audio-second")
    first_stats = accumulator.update_estimate(
        first_response, first_request, first_info, prefer_response_metrics=True
    )

    accumulator.update_estimate(
        second_response, second_request, second_info, prefer_response_metrics=True
    )

    assert accumulator.samples == [1]
    assert first_stats.output_media is None
    assert first_stats.output_metrics.audio_seconds == 0.1
    assert accumulator.get_sampled()[0].output_media is not None


class TestClearStatsData:
    """
    Tests for GenerativeRequestsAccumulator.clear_stats_data.

    ## WRITTEN BY AI ##
    """

    @pytest.mark.smoke
    def test_clears_output_and_reasoning_output(self):
        """
        clear_stats_data clears output, reasoning_output, and tool_calls
        when clear_nonsampled_outputs is True.

        ## WRITTEN BY AI ##
        """
        acc = GenerativeRequestsAccumulator(
            clear_nonsampled_outputs=True,
            clear_nonsampled_request_args=False,
        )
        stats = _make_stats(
            output="answer",
            reasoning_output="thinking...",
            request_args="args",
        )

        acc.clear_stats_data(stats)

        assert stats.output is None
        assert stats.reasoning_output is None
        assert stats.tool_calls is None
        assert stats.request_args == "args"

    @pytest.mark.smoke
    def test_clears_request_args(self):
        """
        clear_stats_data clears request_args when
        clear_nonsampled_request_args is True.

        ## WRITTEN BY AI ##
        """
        acc = GenerativeRequestsAccumulator(
            clear_nonsampled_outputs=False,
            clear_nonsampled_request_args=True,
        )
        stats = _make_stats(
            output="answer",
            reasoning_output="thinking...",
            request_args="args",
        )

        acc.clear_stats_data(stats)

        assert stats.request_args is None
        assert stats.output == "answer"
        assert stats.reasoning_output == "thinking..."

    @pytest.mark.smoke
    def test_clears_both(self):
        """
        clear_stats_data clears all fields when both flags are True.

        ## WRITTEN BY AI ##
        """
        acc = GenerativeRequestsAccumulator(
            clear_nonsampled_outputs=True,
            clear_nonsampled_request_args=True,
        )
        stats = _make_stats(
            output="answer",
            reasoning_output="thinking...",
            request_args="args",
        )

        acc.clear_stats_data(stats)

        assert stats.request_args is None
        assert stats.output is None
        assert stats.reasoning_output is None
        assert stats.tool_calls is None

    @pytest.mark.smoke
    def test_clears_by_index(self):
        """
        clear_stats_data accepts an integer index to look up the stats
        in requests_stats.

        ## WRITTEN BY AI ##
        """
        acc = GenerativeRequestsAccumulator(
            clear_nonsampled_outputs=True,
            clear_nonsampled_request_args=True,
        )
        stats = _make_stats(reasoning_output="step 1")
        acc.requests_stats.append(stats)

        acc.clear_stats_data(0)

        assert stats.output is None
        assert stats.reasoning_output is None
        assert stats.request_args is None

    @pytest.mark.smoke
    def test_preserves_when_both_flags_false(self):
        """
        clear_stats_data preserves all fields when both flags are False.

        ## WRITTEN BY AI ##
        """
        acc = GenerativeRequestsAccumulator(
            clear_nonsampled_outputs=False,
            clear_nonsampled_request_args=False,
        )
        stats = _make_stats(
            output="answer",
            reasoning_output="thinking...",
            request_args="args",
        )

        acc.clear_stats_data(stats)

        assert stats.request_args == "args"
        assert stats.output == "answer"
        assert stats.reasoning_output == "thinking..."


def _make_timed_stats(
    request_id: str,
    request_start: float,
    request_end: float,
) -> GenerativeRequestStats:
    """Build a GenerativeRequestStats with explicit request timing bounds."""
    info = RequestInfo(request_id=request_id, status="completed")
    info.timings.request_start = request_start
    info.timings.request_end = request_end
    info.timings.resolve_end = request_end
    return GenerativeRequestStats(
        request_id=request_id,
        info=info,
        input_metrics=UsageMetrics(text_tokens=5),
        output_metrics=UsageMetrics(text_tokens=10),
    )


class TestGetWithinRange:
    """
    Tests for GenerativeRequestsAccumulator.get_within_range.

    ## WRITTEN BY AI ##
    """

    @pytest.mark.sanity
    def test_partial_overlap_includes_events_crossing_boundary(self):
        """
        Default closed=False includes events that partially overlap the window.

        ## WRITTEN BY AI ##
        """
        acc = GenerativeRequestsAccumulator()
        acc.requests_stats = [
            _make_timed_stats("before", 5.0, 12.0),
            _make_timed_stats("inside", 11.0, 18.0),
            _make_timed_stats("after", 18.0, 24.0),
        ]

        in_range = acc.get_within_range(10.0, 20.0)

        assert [stats.request_id for stats in in_range] == [
            "before",
            "inside",
            "after",
        ]

    @pytest.mark.sanity
    def test_closed_range_requires_full_enclosure(self):
        """
        closed=True excludes boundary-crossing events and keeps only fully
        enclosed ones.

        ## WRITTEN BY AI ##
        """
        acc = GenerativeRequestsAccumulator()
        acc.requests_stats = [
            _make_timed_stats("before", 5.0, 12.0),
            _make_timed_stats("inside", 11.0, 18.0),
            _make_timed_stats("after", 18.0, 24.0),
        ]

        in_range = acc.get_within_range(10.0, 20.0, closed=True)

        assert [stats.request_id for stats in in_range] == ["inside"]


def _make_benchmark_config(
    sample_size: int | None = None,
    run_id: str = "run-123",
    run_index: int = 0,
) -> BenchmarkConfig:
    """Build a minimal BenchmarkConfig for accumulator live-response tests."""
    return BenchmarkConfig(
        run_id=run_id,
        run_index=run_index,
        strategy=SynchronousStrategy(),
        constraints={},
        sample_size=sample_size,
        profile={},
        requests={},
        backend={},
        environment={},
    )


def _make_terminal_timings(
    start: float = 10.0,
    end: float = 11.0,
) -> RequestTimings:
    """Build complete scheduler timings for a terminal request."""
    return RequestTimings(
        queued=start - 0.2,
        dequeued=start - 0.1,
        scheduled_at=start - 0.05,
        resolve_start=start,
        request_start=start,
        first_token_iteration=start + 0.1,
        first_output_token_iteration=start + 0.1,
        last_token_iteration=end,
        token_iterations=4,
        request_end=end,
        resolve_end=end,
        finalized=end + 0.01,
    )


class TestLiveResponseCapture:
    """
    Tests for capturing live responses in GenerativeBenchmarkAccumulator.

    ## WRITTEN BY AI ##
    """

    @pytest.mark.regression
    @pytest.mark.parametrize(
        "copy_type", [GenerativeRequestStats, GenerationRequest, GenerationResponse]
    )
    def test_failed_live_capture_keeps_request_in_report(
        self, monkeypatch, logot: Logot, copy_type
    ):
        """Account for a completed request even when its live payload cannot be copied.

        ## WRITTEN BY AI ##
        """
        acc = GenerativeBenchmarkAccumulator(config=_make_benchmark_config())
        request = GenerationRequest(request_id="req-1", columns={"prompt": ["hi"]})
        response = GenerationResponse(
            request_id="req-1",
            request_args=None,
            text="hello",
            input_metrics=UsageMetrics(text_tokens=2),
            output_metrics=UsageMetrics(text_tokens=4),
        )
        info = RequestInfo(
            request_id="req-1",
            status="completed",
            timings=_make_terminal_timings(),
        )
        state = SchedulerState(
            start_time=9.0, start_requests_time=10.0, successful_requests=1
        )

        original_copy = copy_type.model_copy

        def reject_deep_copy(model, *, deep=False):
            if deep:
                raise TypeError("cannot copy the live payload")
            return original_copy(model)

        with monkeypatch.context() as patch:
            patch.setattr(copy_type, "model_copy", reject_deep_copy)
            assert (
                acc.update_estimate(
                    response, request, info, state, capture_live_response=True
                )
                is None
            )

        report = GenerativeBenchmark.compile(acc, state)
        assert [sample.request_id for sample in report.requests.successful] == ["req-1"]
        assert acc.completed_metrics.requests.count == 1
        assert acc.total_metrics.requests.count == 1
        assert acc.total_metrics.output_tokens.value_sum == 4
        logot.assert_logged(
            logged.warning("Could not capture live response: TypeError")
        )

    @pytest.mark.smoke
    def test_capture_live_response_disabled_by_default(self):
        """
        update_estimate returns None when capture_live_response is not enabled.

        ## WRITTEN BY AI ##
        """
        acc = GenerativeBenchmarkAccumulator(config=_make_benchmark_config())
        request = GenerationRequest(request_id="req-1", columns={"prompt": ["hi"]})
        response = GenerationResponse(
            request_id="req-1",
            request_args='{"prompt": "hi"}',
            text="hello",
            input_metrics=UsageMetrics(text_tokens=2),
            output_metrics=UsageMetrics(text_tokens=4),
        )
        info = RequestInfo(
            request_id="req-1",
            status="completed",
            timings=_make_terminal_timings(),
        )
        state = SchedulerState(start_requests_time=10.0, successful_requests=1)

        result = acc.update_estimate(response, request, info, state)

        assert result is None
        assert len(acc.completed.requests_stats) == 1

    @pytest.mark.smoke
    @pytest.mark.parametrize(
        "status",
        ["queued", "pending", "in_progress", "first_token", "cancelled"],
    )
    def test_capture_live_response_ignores_non_terminal_and_unstarted_cancelled(
        self,
        status: str,
    ):
        """
        Non-terminal updates and requests cancelled before starting emit nothing.

        ## WRITTEN BY AI ##
        """
        acc = GenerativeBenchmarkAccumulator(config=_make_benchmark_config())
        request = GenerationRequest(request_id="req-1")
        info = RequestInfo(
            request_id="req-1",
            status=status,  # type: ignore[arg-type]
            timings=RequestTimings(queued=10.0),
        )
        state = SchedulerState(start_requests_time=10.0)

        live = acc.update_estimate(
            None, request, info, state, capture_live_response=True
        )

        assert live is None

    @pytest.mark.sanity
    def test_capture_live_response_emits_for_completed_errored_and_incomplete(self):
        """
        Completed, errored, and started-then-cancelled requests each emit a
        GenerativeLiveResponse linked to the benchmark config.

        ## WRITTEN BY AI ##
        """
        config = _make_benchmark_config(run_id="run-abc", run_index=2)
        acc = GenerativeBenchmarkAccumulator(config=config)
        state = SchedulerState(start_requests_time=10.0)

        completed_req = GenerationRequest(
            request_id="req-ok",
            columns={"text_column": ["hello"], "label": ["pos"]},
        )
        completed_resp = GenerationResponse(
            request_id="req-ok",
            request_args='{"prompt": "hello"}',
            text="world",
            input_metrics=UsageMetrics(text_tokens=3),
            output_metrics=UsageMetrics(text_tokens=5),
        )
        completed_info = RequestInfo(
            request_id="req-ok",
            status="completed",
            timings=_make_terminal_timings(10.0, 11.0),
        )
        state.successful_requests = 1
        completed_live = acc.update_estimate(
            completed_resp,
            completed_req,
            completed_info,
            state,
            capture_live_response=True,
        )

        errored_req = GenerationRequest(request_id="req-err")
        errored_info = RequestInfo(
            request_id="req-err",
            status="errored",
            error="RuntimeError('backend failed')",
            timings=_make_terminal_timings(11.0, 11.5),
        )
        state.errored_requests = 1
        errored_live = acc.update_estimate(
            None,
            errored_req,
            errored_info,
            state,
            capture_live_response=True,
        )

        incomplete_req = GenerationRequest(request_id="req-inc")
        incomplete_resp = GenerationResponse(
            request_id="req-inc",
            request_args='{"prompt": "partial"}',
            text="partial output",
        )
        incomplete_info = RequestInfo(
            request_id="req-inc",
            status="cancelled",
            error="Request was cancelled",
            timings=_make_terminal_timings(12.0, 12.5),
        )
        state.cancelled_requests = 1
        incomplete_live = acc.update_estimate(
            incomplete_resp,
            incomplete_req,
            incomplete_info,
            state,
            capture_live_response=True,
        )

        assert isinstance(completed_live, GenerativeLiveResponse)
        assert completed_live.benchmark_id == config.id_
        assert completed_live.run_id == "run-abc"
        assert completed_live.run_index == 2
        assert completed_live.stats.output == "world"
        assert completed_live.request.columns == {
            "text_column": ["hello"],
            "label": ["pos"],
        }
        assert completed_live.response == completed_resp

        assert isinstance(errored_live, GenerativeLiveResponse)
        assert errored_live.response is None
        assert errored_live.stats.info.status == "errored"
        assert errored_live.stats.info.error == "RuntimeError('backend failed')"

        assert isinstance(incomplete_live, GenerativeLiveResponse)
        assert incomplete_live.response == incomplete_resp
        assert incomplete_live.stats.info.status == "cancelled"
        assert incomplete_live.stats.output == "partial output"

    @pytest.mark.regression
    def test_capture_live_response_preserves_payload_with_sample_size_zero(self):
        """
        Live responses retain full request/response payloads even when
        sample_size=0 strips them from the stored benchmark accumulator.

        ## WRITTEN BY AI ##
        """
        acc = GenerativeBenchmarkAccumulator(
            config=_make_benchmark_config(sample_size=0)
        )
        request = GenerationRequest(
            request_id="req-zero",
            columns={"text_column": ["prompt"]},
        )
        tool_calls = [
            ToolCall(
                id="call-1",
                function=ToolCallFunction(name="lookup", arguments='{"q":"x"}'),
            )
        ]
        response = GenerationResponse(
            request_id="req-zero",
            request_args='{"prompt": "prompt"}',
            text="generated answer",
            reasoning_text="chain of thought",
            tool_calls=tool_calls,
            output_media=[{"modality": "audio", "data": "encoded"}],
            input_metrics=UsageMetrics(text_tokens=4),
            output_metrics=UsageMetrics(text_tokens=8),
        )
        info = RequestInfo(
            request_id="req-zero",
            status="completed",
            timings=_make_terminal_timings(),
        )
        state = SchedulerState(start_requests_time=10.0, successful_requests=1)

        live = acc.update_estimate(
            response, request, info, state, capture_live_response=True
        )

        assert live is not None
        assert live.stats.output == "generated answer"
        assert live.stats.reasoning_output == "chain of thought"
        assert live.stats.request_args == '{"prompt": "prompt"}'
        assert live.stats.tool_calls == tool_calls
        assert live.stats.output_media == [{"modality": "audio", "data": "encoded"}]

        stored = acc.completed.requests_stats[0]
        assert stored.output is None
        assert stored.reasoning_output is None
        assert stored.request_args is None
        assert stored.tool_calls is None
        assert stored.output_media is None

    @pytest.mark.regression
    def test_capture_live_response_isolated_from_reservoir_eviction(self, monkeypatch):
        """
        Evicting a previous request from the reservoir does not clear fields on
        an already-exported GenerativeLiveResponse.

        ## WRITTEN BY AI ##
        """
        monkeypatch.setattr(
            "guidellm.benchmark.schemas.accumulator.random.random", lambda: 0.0
        )
        monkeypatch.setattr(
            "guidellm.benchmark.schemas.accumulator.random.randrange", lambda size: 0
        )
        acc = GenerativeBenchmarkAccumulator(
            config=_make_benchmark_config(sample_size=1)
        )
        state = SchedulerState(start_requests_time=10.0)

        first_req = GenerationRequest(request_id="req-1")
        first_resp = GenerationResponse(
            request_id="req-1",
            request_args='{"prompt": "first"}',
            text="first output",
        )
        first_info = RequestInfo(
            request_id="req-1",
            status="completed",
            timings=_make_terminal_timings(10.0, 11.0),
        )
        state.successful_requests = 1
        first_live = acc.update_estimate(
            first_resp, first_req, first_info, state, capture_live_response=True
        )

        second_req = GenerationRequest(request_id="req-2")
        second_resp = GenerationResponse(
            request_id="req-2",
            request_args='{"prompt": "second"}',
            text="second output",
        )
        second_info = RequestInfo(
            request_id="req-2",
            status="completed",
            timings=_make_terminal_timings(11.0, 12.0),
        )
        state.successful_requests = 2
        second_live = acc.update_estimate(
            second_resp, second_req, second_info, state, capture_live_response=True
        )

        assert first_live is not None
        assert second_live is not None
        assert first_live.stats.output == "first output"
        assert first_live.stats.request_args == '{"prompt": "first"}'
        assert acc.completed.requests_stats[0].output is None
        assert acc.completed.get_sampled()[0].output == "second output"

    @pytest.mark.smoke
    def test_generative_live_response_json_round_trip(self):
        """
        GenerativeLiveResponse serializes and deserializes cleanly as JSON.

        ## WRITTEN BY AI ##
        """
        acc = GenerativeBenchmarkAccumulator(config=_make_benchmark_config())
        request = GenerationRequest(
            request_id="req-json",
            columns={"text_column": ["hello"], "expected": ["world"]},
        )
        response = GenerationResponse(
            request_id="req-json",
            request_args='{"prompt": "hello"}',
            text="world",
            input_metrics=UsageMetrics(text_tokens=2),
            output_metrics=UsageMetrics(text_tokens=3),
        )
        info = RequestInfo(
            request_id="req-json",
            status="completed",
            timings=_make_terminal_timings(),
        )
        state = SchedulerState(start_requests_time=10.0, successful_requests=1)

        live = acc.update_estimate(
            response, request, info, state, capture_live_response=True
        )

        assert live is not None
        restored = GenerativeLiveResponse.model_validate_json(live.model_dump_json())
        assert restored.type_ == "generative_live_response"
        assert restored.benchmark_id == live.benchmark_id
        assert restored.run_id == live.run_id
        assert restored.run_index == live.run_index
        assert restored.stats.output == "world"
        assert restored.stats.request_latency == pytest.approx(1.0)
        assert restored.request.columns == {
            "text_column": ["hello"],
            "expected": ["world"],
        }
        assert restored.response is not None
        assert restored.response.text == "world"

    @pytest.mark.regression
    def test_mutating_live_response_does_not_mutate_compiled_report_sample(self):
        """
        Mutating nested mutable fields on an exported GenerativeLiveResponse
        (timings, metrics, tool calls, media, response_metrics, request columns)
        leaves the stored accumulator sample and compiled report intact.

        ## WRITTEN BY AI ##
        """
        acc = GenerativeBenchmarkAccumulator(config=_make_benchmark_config())
        request = GenerationRequest(
            request_id="req-iso",
            columns={"text_column": ["original prompt"]},
        )
        response = GenerationResponse(
            request_id="req-iso",
            request_args='{"prompt": "original prompt"}',
            text="original output",
            tool_calls=[
                ToolCall(
                    id="call-1",
                    function=ToolCallFunction(name="search", arguments='{"q": "a"}'),
                )
            ],
            output_media=[{"modality": "audio", "meta": ["orig"]}],
            input_metrics=UsageMetrics(text_tokens=7),
            output_metrics=UsageMetrics(text_tokens=13),
            response_metrics=VLLMRequestMetrics(num_preemptions=1),
        )
        info = RequestInfo(
            request_id="req-iso",
            status="completed",
            parent_node_ids=["parent-0"],
            timings=_make_terminal_timings(10.0, 12.0),
        )
        state = SchedulerState(
            start_time=9.0,
            start_requests_time=10.0,
            processed_requests=1,
            successful_requests=1,
        )

        live = acc.update_estimate(
            response, request, info, state, capture_live_response=True
        )
        assert live is not None
        assert live.response is not None

        # Mutate nested mutable fields across stats, response, and request
        live.stats.info.timings.request_end = 999.0
        live.stats.info.parent_node_ids.append("injected-parent")
        live.stats.input_metrics.text_tokens = 8888
        live.stats.output_metrics.text_tokens = 9999
        assert live.stats.tool_calls is not None
        live.stats.tool_calls[0].function.name = "mutated-tool"
        assert live.stats.output_media is not None
        live.stats.output_media[0]["modality"] = "corrupted"
        assert live.stats.response_metrics is not None
        live.stats.response_metrics.num_preemptions = 777

        assert live.response.tool_calls is not None
        live.response.tool_calls.clear()
        assert live.response.output_media is not None
        live.response.output_media[0]["meta"].append("mutated")
        assert live.response.response_metrics is not None
        live.response.response_metrics.num_preemptions = 666
        live.request.columns["text_column"].append("mutated-prompt")

        compiled = GenerativeBenchmark.compile(acc, state)
        sample = compiled.requests.successful[0]

        assert sample.info.timings.request_end == 12.0
        assert sample.request_latency == pytest.approx(2.0)
        assert sample.info.parent_node_ids == ["parent-0"]
        assert sample.input_metrics.text_tokens == 7
        assert sample.output_metrics.text_tokens == 13
        assert sample.tool_calls is not None
        assert len(sample.tool_calls) == 1
        assert sample.tool_calls[0].function.name == "search"
        assert sample.output_media == [{"modality": "audio", "meta": ["orig"]}]
        assert sample.response_metrics is not None
        assert sample.response_metrics.num_preemptions == 1
        assert request.columns == {"text_column": ["original prompt"]}
