"""
Tests for metrics compilation, specifically verifying that tool call metrics
tables appear when all expected tool call requests errored.
"""

from __future__ import annotations

from typing import ClassVar, Literal

import pytest

from guidellm.benchmark.metrics.metric_definitions import MetricDefinition
from guidellm.benchmark.schemas.accumulator import GenerativeBenchmarkAccumulator
from guidellm.benchmark.schemas.base import BenchmarkConfig
from guidellm.benchmark.schemas.metrics import (
    GenerativeAudioMetricsSummary,
    GenerativeMetrics,
    GenerativeMetricsSummary,
    GenerativeToolCallMetricsSummary,
    SchedulerMetrics,
)
from guidellm.scheduler import (
    AsyncConstantStrategy,
    SchedulerState,
    SchedulingStrategy,
    ThroughputStrategy,
)
from guidellm.schemas import (
    FloatMetric,
    GenerativeRequestStats,
    RequestInfo,
    RequestTimings,
    UsageMetrics,
    VLLMRequestMetrics,
)
from guidellm.schemas.benchmark import GoodputSLO


@pytest.mark.smoke
def test_audio_metrics_summary_preserves_measurements_and_zero_quality_values():
    """Aggregate audio metrics, including a measured zero underrun and failure.

    :return: None.
    ## WRITTEN BY AI ##
    """
    stats = GenerativeRequestStats(
        request_id="audio-summary",
        info=RequestInfo(
            request_id="audio-summary",
            status="completed",
            timings=RequestTimings(
                request_start=1,
                request_end=2,
                resolve_end=2,
                first_audio_iteration=1.1,
            ),
        ),
        input_metrics=UsageMetrics(audio_tokens=5),
        output_metrics=UsageMetrics(
            audio_tokens=7,
            audio_samples=2400,
            audio_seconds=0.1,
            audio_bytes=4800,
            audio_ttfp_ms=100,
            audio_rtf=0.5,
            audio_underrun_seconds=0,
            audio_continuity_ok=0,
        ),
    )

    summary = GenerativeAudioMetricsSummary.compile([stats], [], [])

    assert summary.tokens.output.successful.mean == 7
    assert summary.samples.output.successful.mean == 2400
    assert summary.seconds.output.successful.mean == pytest.approx(0.1)
    assert summary.bytes.output.successful.mean == 4800
    assert summary.ttfp_ms.output.successful.mean == 100
    assert summary.rtf.output.successful.mean == pytest.approx(0.5)
    assert summary.underrun_seconds.output.successful.mean == 0
    assert summary.continuity_ok_rate.output.successful.mean == 0


def _speculative_stats(
    request_id: str,
    steps: int,
    accepted: int,
    drafted: int,
    histogram: list[int] | None,
) -> GenerativeRequestStats:
    """Build a request carrying raw vLLM acceptance counters."""
    stats = _make_scheduled_stats(request_id, 11, 11, 12)
    stats.response_metrics = VLLMRequestMetrics.model_validate(
        {
            "speculative_decoding": {
                "num_spec_steps": steps,
                "num_accepted_draft_tokens": accepted,
                "num_draft_tokens": drafted,
                "acceptance_histogram": histogram,
            }
        }
    )
    return stats


@pytest.mark.regression
def test_speculative_window_and_result_round_trip():
    """Use full overlapping counters and ignore outside and non-successful outliers.

    ## WRITTEN BY AI ##
    """
    included = _speculative_stats("included", 2, 2, 4, [1, 0, 1])
    included.response_metrics.speculative_decoding.num_verified_draft_tokens = 2
    included.info.timings.request_start = 9
    outside = _speculative_stats("outside", 100, 0, 100, [100, 0])
    outside.response_metrics.speculative_decoding.num_verified_draft_tokens = 100
    outside.info.timings.request_start = 30
    outside.info.timings.request_end = 31
    outside.info.timings.resolve_end = 31
    accumulator = _make_accumulator([included, outside], 10, 20)
    baseline = GenerativeMetrics.compile(accumulator)
    outlier = _speculative_stats("outlier", 1, 10, 10, [0] * 10 + [1])
    outlier.response_metrics.speculative_decoding.num_verified_draft_tokens = 10
    accumulator.incomplete.requests_stats.append(outlier)
    accumulator.errored.requests_stats.append(outlier)
    metrics = GenerativeMetrics.compile(accumulator)
    assert metrics.metric_entries == baseline.metric_entries
    assert (
        metrics.metric_entries[
            "speculative_decoding.pooled_verified_acceptance_rate"
        ].value
        == 100
    )
    assert (
        metrics.metric_entries["speculative_decoding.pooled_verification_length"].value
        == 1
    )
    assert (
        metrics.metric_entries["speculative_decoding.pooled_acceptance_rate"].value
        == 50
    )
    step_length = metrics.metric_entries[
        "speculative_decoding.per_step_acceptance_length"
    ]
    assert step_length.count == 2
    assert step_length.mean == 2
    restored = GenerativeMetrics.model_validate_json(metrics.model_dump_json())
    assert restored.metric_entries == metrics.metric_entries
    assert (
        restored.metric_entries[
            "speculative_decoding.pooled_cumulative_acceptance[draft_position=2]"
        ].value
        == 0.5
    )
    legacy = metrics.model_dump(exclude=set(metrics.metric_entries))
    assert not GenerativeMetrics.model_validate(legacy).metric_entries
    accumulator.completed.requests_stats = []
    assert not GenerativeMetrics.compile(accumulator).metric_entries


def _phase_stats(request_id, accepted, drafted, reasoning, output):
    """Build request counters with a reconstructed reasoning prefix."""
    width = max(drafted, default=0)
    stats = _speculative_stats(
        request_id,
        len(accepted),
        sum(accepted),
        sum(drafted),
        [accepted.count(j) for j in range(width + 1)],
    )
    stats.output_metrics = UsageMetrics(text_tokens=output, reasoning_tokens=reasoning)
    raw = stats.response_metrics.speculative_decoding
    raw.per_step_accepted = accepted
    raw.per_step_drafted = drafted
    raw.num_spec_tokens = width
    return stats


@pytest.mark.regression
def test_phase_window_and_result_round_trip():
    """Persist phase entries selected by the existing overlap window.

    ## WRITTEN BY AI ##
    """
    included = _phase_stats("included", [2, 0], [2, 2], 4, 5)
    included.info.timings.request_start = 9
    outside = _phase_stats("outside", [0], [100], 3, 3)
    outside.info.timings.request_start = 30
    outside.info.timings.request_end = outside.info.timings.resolve_end = 31
    metrics = GenerativeMetrics.compile(_make_accumulator([included, outside], 10, 20))
    entries = metrics.metric_entries
    step_rate = entries["speculative_decoding.per_step_acceptance_rate"]
    assert step_rate.count == 2
    assert step_rate.mean == 50
    assert (
        entries[
            "speculative_decoding.pooled_acceptance_rate[generation_phase=reasoning]"
        ].value
        == 100
    )
    assert (
        entries[
            "speculative_decoding.pooled_acceptance_rate[generation_phase=content]"
        ].value
        == 0
    )
    restored = GenerativeMetrics.model_validate_json(metrics.model_dump_json())
    assert restored.metric_entries == entries


@pytest.mark.regression
def test_dynamic_callbacks_preserve_legacy_metrics_and_run_once(mocker):
    """Dispatch independent factories without storing callbacks or per-run state.

    ## WRITTEN BY AI ##
    """
    request = _phase_stats("phase", [2, 0], [2, 2], 4, 5)
    accumulator = _make_accumulator([request], 10, 20)
    accumulator.config.confidence = None
    original = GenerativeMetrics.compile(accumulator)
    compute = mocker.Mock(
        return_value=FloatMetric(
            name="example.count", units="requests", filters=[], value=1
        )
    )
    undefined = mocker.Mock(return_value=None)

    def counts(requests):
        assert requests == [request]
        yield MetricDefinition("example.count", compute)

    def missing(requests):
        yield MetricDefinition("example.missing", undefined)

    class ExtendedMetrics(GenerativeMetrics):
        _metric_factories: ClassVar[tuple] = (
            *GenerativeMetrics._metric_factories,
            counts,
            missing,
        )

    extended = ExtendedMetrics.compile(accumulator)
    compute.assert_called_once_with()
    undefined.assert_called_once_with()
    assert (
        extended.model_dump(exclude={"example.count", "example.missing"})
        == original.model_dump()
    )
    loaded = ExtendedMetrics.model_validate_json(extended.model_dump_json())
    assert loaded.metric_entries == extended.metric_entries
    compute.assert_called_once_with()
    undefined.assert_called_once_with()
    with pytest.raises(TypeError):
        extended.metric_entries["example.count"] = None
    assert not GenerativeMetrics.compile(_make_accumulator([], 10, 20)).metric_entries


@pytest.mark.regression
@pytest.mark.parametrize("key", ["request_totals", "example.null"])
def test_dynamic_definition_collisions_include_nulls(mocker, key):
    """Reject legacy-field and duplicate-null keys before processing the collision.

    ## WRITTEN BY AI ##
    """
    colliding = mocker.Mock(return_value=None)

    def definitions(requests):
        if key == "example.null":
            yield MetricDefinition(key, lambda: None)
        yield MetricDefinition(key, colliding)

    class CollidingMetrics(GenerativeMetrics):
        _metric_factories: ClassVar[tuple] = (definitions,)

    with pytest.raises(ValueError, match="Duplicate or reserved"):
        CollidingMetrics.compile(_make_accumulator([], 10, 20))
    colliding.assert_not_called()


@pytest.mark.regression
def test_dynamic_callback_failures_propagate():
    """Calculation errors cannot silently erase a metric from a report.

    ## WRITTEN BY AI ##
    """

    def compute():
        raise RuntimeError("producer failed")

    def definitions(requests):
        yield MetricDefinition("example.failure", compute)

    class FailingMetrics(GenerativeMetrics):
        _metric_factories: ClassVar[tuple] = (definitions,)

    with pytest.raises(RuntimeError, match="producer failed"):
        FailingMetrics.compile(_make_accumulator([], 10, 20))


def _make_errored_tool_call_stats(request_id: str) -> GenerativeRequestStats:
    """Build a GenerativeRequestStats representing an errored tool-call request.

    The output_metrics.tool_call_count is 0 (expected but failed) and all
    other output fields are None, matching the behaviour of
    ``GenerationResponse.compile_stats`` for errored requests with
    ``turn_type='client_tool_call'``.
    """
    timings = RequestTimings(
        resolve_start=1.0,
        resolve_end=2.0,
        request_start=1.0,
        request_end=2.0,
    )
    return GenerativeRequestStats(
        request_id=request_id,
        info=RequestInfo(request_id=request_id, status="errored", timings=timings),
        input_metrics=UsageMetrics(),
        output_metrics=UsageMetrics(tool_call_count=0),
    )


class TestToolCallMetricsAllErrored:
    """
    Verify that tool call metrics are non-None when all requests
    expected tool calls but errored.

    ## WRITTEN BY AI ##
    """

    @pytest.mark.smoke
    def test_compile_timed_metrics_zero_values_produces_distribution(self):
        """
        compile_timed_metrics returns a non-None summary when all values
        are zero (not None), representing errored tool-call requests.

        ## WRITTEN BY AI ##
        """
        errored_metrics = [
            (1.0, 2.0, None, 0),
            (2.0, 3.0, None, 0),
            (3.0, 4.0, None, 0),
        ]

        result = GenerativeMetricsSummary.compile_timed_metrics(
            successful=[],
            incomplete=[],
            errored=errored_metrics,
        )

        assert result is not None
        # Input is always None for tool_call_count (not applicable)
        assert result.input is None
        # Output should have a valid distribution with errored data
        assert result.output is not None
        assert result.output.errored is not None
        assert result.output.errored.count == 3
        assert result.output.errored.mean == 0.0

    @pytest.mark.smoke
    def test_compile_timed_metrics_empty_lists_all_fields_none(self):
        """
        compile_timed_metrics with empty lists produces a summary where
        all distribution fields are None, indicating no data.

        ## WRITTEN BY AI ##
        """
        result = GenerativeMetricsSummary.compile_timed_metrics(
            successful=[],
            incomplete=[],
            errored=[],
        )
        assert result is not None
        assert result.input is None
        assert result.output is None
        assert result.total is None

    @pytest.mark.sanity
    def test_tool_call_summary_compile_all_errored(self):
        """
        GenerativeToolCallMetricsSummary.compile produces a non-None
        count metric when all tool-call requests errored with
        tool_call_count=0.

        ## WRITTEN BY AI ##
        """
        errored = [
            _make_errored_tool_call_stats("err-1"),
            _make_errored_tool_call_stats("err-2"),
        ]

        summary = GenerativeToolCallMetricsSummary.compile(
            successful=[],
            incomplete=[],
            errored=errored,
        )

        assert summary.count is not None
        assert summary.count.output is not None
        assert summary.count.output.errored is not None
        assert summary.count.output.errored.count == 2
        assert summary.count.output.errored.mean == 0.0

    @pytest.mark.sanity
    def test_tool_call_summary_compile_no_tool_calls(self):
        """
        GenerativeToolCallMetricsSummary.compile produces metrics with
        all-None distribution fields when no requests had tool call data
        (tool calls not applicable).

        ## WRITTEN BY AI ##
        """
        timings = RequestTimings(
            resolve_start=1.0,
            resolve_end=2.0,
            request_start=1.0,
            request_end=2.0,
        )
        plain_stats = GenerativeRequestStats(
            request_id="plain-1",
            info=RequestInfo(request_id="plain-1", status="completed", timings=timings),
            input_metrics=UsageMetrics(text_tokens=10),
            output_metrics=UsageMetrics(text_tokens=20),
        )

        summary = GenerativeToolCallMetricsSummary.compile(
            successful=[plain_stats],
            incomplete=[],
            errored=[],
        )

        # All sub-metrics exist but have no distribution data
        assert summary.count is not None
        assert summary.count.input is None
        assert summary.count.output is None

        assert summary.tokens is not None
        assert summary.tokens.input is None
        assert summary.tokens.output is None

        assert summary.mixed_tokens is not None
        assert summary.mixed_tokens.input is None
        assert summary.mixed_tokens.output is None


@pytest.mark.regression
def test_timed_metrics_exclude_missing_values_from_rates_and_concurrency():
    """
    Missing optional values do not become zero-valued rate or concurrency events.

    Mixed workloads can contain requests where a modality-specific metric does not
    apply. Those requests must be excluded consistently from every distribution for
    that metric, while real zero values remain valid observations.

    ## WRITTEN BY AI ##
    """
    summary = GenerativeMetricsSummary.compile_timed_metrics(
        successful=[
            (1.0, 2.0, None, 8),
            (2.0, 3.0, None, None),
            (5.0, 6.0, None, 8),
        ],
        incomplete=[],
        errored=[],
    )

    assert summary is not None
    assert summary.output is not None
    assert summary.output_per_second is not None
    assert summary.output_concurrency is not None
    assert summary.output.successful.count == 2
    assert summary.output_per_second.successful.median == pytest.approx(4.0)
    assert summary.output_concurrency.successful.count == 2


@pytest.mark.sanity
def test_round_trip_metrics_compile():
    """
    WebSocket round-trip metrics expose GenerativeMetrics fields and compile
    into StatusDistributionSummary distributions from request timings.

    ## WRITTEN BY AI ##
    """
    timings = RequestTimings(
        resolve_start=0.0,
        resolve_end=2.0,
        request_start=0.0,
        request_end=2.0,
        last_request_sent=0.2,
        last_token_iteration=0.5,
        request_sent_sum=0.3,  # mean 0.1 over 3 sends
        request_sent_count=3,
        token_received_sum=1.2,  # mean 0.4 over 3 receives
        token_received_count=3,
    )
    stats = GenerativeRequestStats(
        request_id="rtt",
        info=RequestInfo(request_id="rtt", status="completed", timings=timings),
        input_metrics=UsageMetrics(),
        output_metrics=UsageMetrics(),
    )

    # Schema exposes the new metric fields.
    assert "time_to_last_round_trip_ms" in GenerativeMetrics.model_fields
    assert "avg_round_trip_time_ms" in GenerativeMetrics.model_fields

    metrics = GenerativeMetrics.compile(
        _make_accumulator([stats], start_time=0.1, end_time=2.1)
    )

    assert metrics.time_to_last_round_trip_ms.successful.mean == pytest.approx(
        300.0, abs=0.1
    )
    assert metrics.avg_round_trip_time_ms.successful.mean == pytest.approx(
        300.0, abs=0.1
    )


def _make_scheduled_stats(
    request_id: str, targeted_start: float, request_start: float, request_end: float
) -> GenerativeRequestStats:
    """Build a completed request with an explicit targeted start time.

    ## WRITTEN BY AI ##
    """
    timings = RequestTimings(
        targeted_start=targeted_start,
        resolve_start=request_start,
        resolve_end=request_end,
        request_start=request_start,
        request_end=request_end,
    )
    return GenerativeRequestStats(
        request_id=request_id,
        info=RequestInfo(request_id=request_id, status="completed", timings=timings),
        input_metrics=UsageMetrics(text_tokens=8),
        output_metrics=UsageMetrics(text_tokens=8),
    )


@pytest.mark.regression
def test_compile_round_trip_metrics_skips_missing_but_preserves_zero():
    """Only recorded round trips contribute to each status distribution.

    ## WRITTEN BY AI ##
    """
    accumulator = _make_accumulator([], start_time=1.0, end_time=3.0)
    for requests in (
        accumulator.completed,
        accumulator.incomplete,
        accumulator.errored,
    ):
        for offset in (None, 0.0, 0.25):
            stats = _make_scheduled_stats(str(offset), 1.0, 1.0, 2.0)
            stats.info.timings.last_token_iteration = 1.5
            stats.info.timings.token_received_sum = 1.5
            stats.info.timings.token_received_count = 1
            if offset is not None:
                stats.info.timings.last_request_sent = 1.5 - offset
                stats.info.timings.request_sent_sum = 1.5 - offset
                stats.info.timings.request_sent_count = 1
            requests.requests_stats.append(stats)

    metrics = GenerativeMetrics.compile(accumulator)
    for distribution in (
        metrics.time_to_last_round_trip_ms,
        metrics.avg_round_trip_time_ms,
    ):
        for status in (
            distribution.successful,
            distribution.incomplete,
            distribution.errored,
        ):
            assert status.count == 2  # Missing, zero, and nonzero were supplied.
            assert status.min == 0.0
            assert status.max == 250.0
            assert status.mean == pytest.approx(125.0)
        assert distribution.total.count == 6


# Non-zero epoch base; a measurement window starting at 0.0 reads as unset.
SCHEDULE_BASE_TIME = 1000.0


def _make_accumulator(
    successful: list[GenerativeRequestStats],
    start_time: float,
    end_time: float,
    strategy: SchedulingStrategy | None = None,
) -> GenerativeBenchmarkAccumulator:
    """Build an accumulator holding completed requests over a measurement window.

    Defaults to a constant-rate strategy, which defines an arrival schedule.

    ## WRITTEN BY AI ##
    """
    accumulator = GenerativeBenchmarkAccumulator(
        config=BenchmarkConfig(
            run_id="schedule-metrics",
            run_index=0,
            strategy=strategy or AsyncConstantStrategy(rate=10.0),
            constraints={},
            profile={},
            requests={},
            backend={},
            environment={},
        )
    )
    accumulator.timings.measure_start = start_time
    accumulator.timings.measure_end = end_time
    accumulator.completed.requests_stats = list(successful)

    return accumulator


@pytest.mark.regression
def test_compile_skips_missing_token_and_ttft_values_but_preserves_zero():
    """Skip missing metrics while retaining measured zero values.

    :return: None.
    :raises AssertionError: If missing values are included or measured zeroes
        are omitted.
    ## WRITTEN BY AI ##
    """
    missing = GenerativeRequestStats(
        request_id="missing-usage",
        info=RequestInfo(
            request_id="missing-usage",
            status="completed",
            timings=RequestTimings(
                resolve_start=10.0,
                resolve_end=11.0,
                request_end=11.0,
                first_token_iteration=10.0,
            ),
        ),
        input_metrics=UsageMetrics(
            text_words=3,
            text_characters=13,
        ),
        output_metrics=UsageMetrics(
            audio_samples=2400,
            audio_seconds=0.1,
            audio_bytes=4800,
        ),
    )
    measured_zero = GenerativeRequestStats(
        request_id="measured-zero",
        info=RequestInfo(
            request_id="measured-zero",
            status="completed",
            timings=RequestTimings(
                resolve_start=10.0,
                resolve_end=11.0,
                request_start=10.0,
                request_end=11.0,
                first_token_iteration=10.0,
            ),
        ),
        input_metrics=UsageMetrics(text_tokens=0),
        output_metrics=UsageMetrics(text_tokens=0),
    )

    metrics = GenerativeMetrics.compile(
        _make_accumulator(
            [missing, measured_zero],
            start_time=9.0,
            end_time=12.0,
        )
    )

    for distribution in (
        metrics.prompt_token_count,
        metrics.output_token_count,
        metrics.total_token_count,
        metrics.time_to_first_token_ms,
    ):
        assert distribution.successful.count == 1
        assert distribution.successful.mean == 0.0


@pytest.mark.regression
def test_compile_filters_token_and_ttft_events_to_measurement_window():
    """
    Token rates and TTFT include only events that overlap the measurement window.

    Requests crossing either boundary remain part of the request totals. TTFT is
    filtered by the first-token event timestamp with partial overlap, so requests
    whose first token falls inside the window are included even when request
    start is before the window.

    ## WRITTEN BY AI ##
    """

    def _make_stats(
        request_id: str,
        request_start: float,
        request_end: float,
        first_token: float,
        last_token: float,
    ) -> GenerativeRequestStats:
        timings = RequestTimings(
            resolve_start=request_start,
            resolve_end=request_end,
            request_start=request_start,
            request_end=request_end,
            first_token_iteration=first_token,
            last_token_iteration=last_token,
            token_iterations=3,
        )
        return GenerativeRequestStats(
            request_id=request_id,
            info=RequestInfo(
                request_id=request_id, status="completed", timings=timings
            ),
            input_metrics=UsageMetrics(text_tokens=4),
            output_metrics=UsageMetrics(text_tokens=3),
        )

    metrics = GenerativeMetrics.compile(
        _make_accumulator(
            [
                _make_stats("warmup", 5.0, 12.0, 8.0, 12.0),
                _make_stats("warmup-first-in-profile", 8.0, 18.0, 12.0, 16.0),
                _make_stats("profile", 11.0, 18.0, 12.0, 16.0),
                _make_stats("cooldown", 18.0, 24.0, 22.0, 24.0),
            ],
            start_time=10.0,
            end_time=20.0,
        )
    )

    assert metrics.request_totals.successful == 4
    assert metrics.time_to_first_token_ms.successful.count == 3
    assert metrics.time_to_first_token_ms.successful.mean == pytest.approx(3000.0)
    assert metrics.prompt_tokens_per_second.successful.count == 8
    assert metrics.output_tokens_per_second.successful.count == 8
    assert metrics.tokens_per_second.successful.count == 16


@pytest.mark.regression
def test_compile_filters_ttfot_by_first_output_token_event():
    """
    TTFOT is filtered by first_output_token_iteration, which can differ from TTFT
    when reasoning tokens precede content tokens.

    ## WRITTEN BY AI ##
    """

    def _make_stats(
        request_id: str,
        request_start: float,
        request_end: float,
        first_token: float,
        first_output_token: float,
    ) -> GenerativeRequestStats:
        timings = RequestTimings(
            resolve_start=request_start,
            resolve_end=request_end,
            request_start=request_start,
            request_end=request_end,
            first_token_iteration=first_token,
            first_output_token_iteration=first_output_token,
            last_token_iteration=request_end,
            token_iterations=3,
        )
        return GenerativeRequestStats(
            request_id=request_id,
            info=RequestInfo(
                request_id=request_id, status="completed", timings=timings
            ),
            input_metrics=UsageMetrics(text_tokens=4),
            output_metrics=UsageMetrics(text_tokens=3),
        )

    metrics = GenerativeMetrics.compile(
        _make_accumulator(
            [
                _make_stats("both-in-window", 10.0, 18.0, 12.0, 15.0),
                # Reasoning token in window; first content token before window.
                _make_stats("output-before-window", 8.0, 18.0, 12.0, 8.5),
            ],
            start_time=10.0,
            end_time=20.0,
        )
    )

    assert metrics.time_to_first_token_ms.successful.count == 2
    assert metrics.time_to_first_output_token_ms.successful.count == 1


def _make_audio_metric_request(
    request_id: str,
    *,
    output_seconds: float | None,
    output_rtf: float | None,
    input_seconds: float | None = 0.0,
    status: Literal["completed", "errored", "cancelled"] = "completed",
    request_start: float | None = 100.1,
    request_end: float | None = 100.5,
) -> GenerativeRequestStats:
    """Build request statistics for audio aggregate metric tests.

    :param request_id: Identifier for the synthetic request.
    :param output_seconds: Generated-audio duration, if measured.
    :param output_rtf: Stored per-request RTF, if measured.
    :param input_seconds: Input-audio duration, if measured.
    :param status: Request status for its status accumulator.
    :param request_start: Request start time, or None when unavailable.
    :param request_end: Request end time, or None when unavailable.
    :return: Request statistics containing the supplied audio values.
    :raises ValidationError: If a supplied timing or usage value is invalid.
    """
    return GenerativeRequestStats(
        request_id=request_id,
        info=RequestInfo(
            request_id=request_id,
            status=status,
            timings=RequestTimings(
                request_start=request_start,
                request_end=request_end,
                resolve_start=request_start,
                resolve_end=request_end,
            ),
        ),
        input_metrics=UsageMetrics(audio_seconds=input_seconds),
        output_metrics=UsageMetrics(
            audio_seconds=output_seconds,
            audio_rtf=output_rtf,
        ),
    )


def test_compile_audio_aggregates_successful_output_audio_only() -> None:
    """Check throughput and duration-weighted RTF using successful output audio.

    Input audio, incomplete output, and errored output do not affect successful
    output totals. A successful request without RTF contributes to throughput
    but not aggregate RTF.

    :return: None.
    :raises AssertionError: If the compiled totals or rates differ.
    :raises ValueError: If the accumulator lacks its measurement window.
    ## WRITTEN BY AI ##
    """
    successful = [
        _make_audio_metric_request(
            "audio-2s",
            output_seconds=2,
            output_rtf=0.5,
            input_seconds=100,
        ),
        _make_audio_metric_request(
            "audio-4s",
            output_seconds=4,
            output_rtf=1.5,
            input_seconds=100,
            request_start=101.1,
            request_end=101.5,
        ),
        _make_audio_metric_request(
            "audio-3s-no-rtf",
            output_seconds=3,
            output_rtf=None,
            input_seconds=100,
            request_start=102.1,
            request_end=104,
        ),
    ]
    accumulator = _make_accumulator(successful, 100.0, 110.0)
    accumulator.incomplete.requests_stats = [
        _make_audio_metric_request(
            "incomplete",
            output_seconds=1000,
            output_rtf=50,
            status="cancelled",
            request_start=105,
            request_end=106,
        )
    ]
    accumulator.errored.requests_stats = [
        _make_audio_metric_request(
            "errored",
            output_seconds=2000,
            output_rtf=80,
            status="errored",
            request_start=107,
            request_end=108,
        )
    ]

    audio = GenerativeMetrics.compile(accumulator).audio

    assert audio.seconds is not None
    assert audio.seconds.input is not None
    assert audio.seconds.output is not None
    assert audio.seconds.input.successful.total_sum == 300
    assert audio.seconds.output.successful.total_sum == 9
    assert audio.seconds.output.successful.count == 3
    assert audio.seconds.output.incomplete.total_sum == 1000
    assert audio.seconds.output.errored.total_sum == 2000
    assert audio.audio_throughput == pytest.approx(0.9)
    assert audio.aggregate_rtf == pytest.approx(7 / 6)


def test_compile_audio_omits_rates_without_valid_measurements() -> None:
    """Return None when audio rates lack samples or a valid denominator.

    :return: None.
    :raises AssertionError: If missing data or a zero measurement window yields a rate.
    ## WRITTEN BY AI ##
    """
    no_audio = GenerativeMetrics._compile_audio([], [], [], 10)
    assert no_audio.audio_throughput is None
    assert no_audio.aggregate_rtf is None

    no_rtf = GenerativeMetrics._compile_audio(
        [
            _make_audio_metric_request(
                "audio-without-latency",
                output_seconds=2,
                output_rtf=None,
            )
        ],
        [],
        [],
        10,
    )
    assert no_rtf.audio_throughput == pytest.approx(0.2)
    assert no_rtf.aggregate_rtf is None

    zero_window = GenerativeMetrics._compile_audio(
        [
            _make_audio_metric_request(
                "audio-with-rtf",
                output_seconds=2,
                output_rtf=0.5,
            )
        ],
        [],
        [],
        0,
    )
    assert zero_window.audio_throughput is None
    assert zero_window.aggregate_rtf == pytest.approx(0.5)


class TestScheduleRelativeMetrics:
    """
    Verify the schedule-relative distributions added alongside request_latency.

    ## WRITTEN BY AI ##
    """

    @pytest.mark.smoke
    def test_schedule_fields_are_optional_for_existing_reports(self):
        """
        The schedule-relative fields carry defaults so reports written before
        they existed still validate.

        ## WRITTEN BY AI ##
        """
        successful = [
            _make_scheduled_stats(
                "req",
                SCHEDULE_BASE_TIME,
                SCHEDULE_BASE_TIME + 1.0,
                SCHEDULE_BASE_TIME + 1.5,
            )
        ]
        metrics = GenerativeMetrics.compile(
            _make_accumulator(successful, SCHEDULE_BASE_TIME, SCHEDULE_BASE_TIME + 10.0)
        )

        # Strip the new keys to mimic a report written before they existed.
        payload = metrics.model_dump()
        for name in (
            "request_dispatch_delay",
            "request_scheduled_latency",
            "turn_predecessor_delay",
            "turn_scheduling_delay",
        ):
            del payload[name]

        restored = GenerativeMetrics.model_validate(payload)

        assert restored.request_dispatch_delay is None
        assert restored.request_scheduled_latency is None
        assert restored.turn_predecessor_delay is None
        assert restored.turn_scheduling_delay is None
        assert restored.request_latency.successful.mean == pytest.approx(0.5)

    @pytest.mark.sanity
    def test_dispatch_delays_by_turn(self):
        """Separate late predecessors from scheduling delay at each position.

        ## WRITTEN BY AI ##
        """
        root = _make_scheduled_stats("root", 10.0, 11.0, 15.0)
        child = _make_scheduled_stats("child", 12.0, 17.0, 18.0)
        child.info.turn_index = 1
        child.info.timings.predecessor_completed = 15.0
        metrics = GenerativeMetrics.compile(
            _make_accumulator([root, child], 10.0, 20.0)
        )

        assert metrics.turns is not None
        first, second = metrics.turns
        assert first.request_dispatch_delay.successful.mean == 1.0
        assert first.turn_predecessor_delay.successful.count == 1
        assert first.turn_predecessor_delay.successful.mean == 0.0
        assert first.turn_scheduling_delay.successful.mean == 1.0
        assert second.request_dispatch_delay.successful.mean == 5.0
        assert second.turn_predecessor_delay.successful.mean == 3.0
        assert second.turn_scheduling_delay.successful.mean == 2.0
        assert metrics.request_dispatch_delay.successful.mean == 3.0

    @pytest.mark.regression
    def test_turn_delays_follow_the_request_window_and_status(self):
        """Skip missing dispatch times and keep the status of overlapping requests.

        ## WRITTEN BY AI ##
        """
        early = _make_scheduled_stats("early", 2.0, 7.0, 8.0)
        overlapping = _make_scheduled_stats("overlap", 8.0, 9.0, 11.0)
        missing = _make_scheduled_stats("missing", 10.0, 12.0, 13.0)
        missing.info.timings.request_start = None
        failed = _make_scheduled_stats("failed", 12.0, 14.0, 15.0)
        failed.info.turn_index = 1
        failed.info.status = "errored"
        accumulator = _make_accumulator([early, overlapping, missing], 10.0, 20.0)
        accumulator.errored.requests_stats.append(failed)
        metrics = GenerativeMetrics.compile(accumulator)

        assert metrics.turns is not None
        first, second = metrics.turns
        assert first.request_totals.successful == 2
        assert first.request_dispatch_delay.successful.count == 1
        assert first.request_dispatch_delay.successful.mean == 1.0
        assert first.turn_predecessor_delay.total.count == 1
        assert first.turn_scheduling_delay.total.count == 1
        assert second.request_dispatch_delay.successful.count == 0
        assert second.request_dispatch_delay.errored.mean == 2.0
        assert second.turn_scheduling_delay.errored.mean == 2.0

    @pytest.mark.regression
    def test_turn_delays_are_optional_for_asap_and_legacy_reports(self):
        """Leave turn delays unset without an arrival schedule or in old reports.

        ## WRITTEN BY AI ##
        """
        requests = _make_conversations(n_conversations=1, n_turns=2)
        for request in requests:
            request.info.timings.targeted_start = SCHEDULE_BASE_TIME
        metrics = GenerativeMetrics.compile(
            _make_accumulator(
                requests,
                SCHEDULE_BASE_TIME,
                SCHEDULE_BASE_TIME + 10.0,
                strategy=ThroughputStrategy(),
            )
        )
        assert metrics.turns is not None
        payload = metrics.model_dump()
        for turn in payload["turns"]:
            assert turn.pop("request_dispatch_delay") is None
            assert turn.pop("turn_predecessor_delay") is None
            assert turn.pop("turn_scheduling_delay") is None

        restored = GenerativeMetrics.model_validate(payload)
        assert restored.turns == metrics.turns

    @pytest.mark.sanity
    def test_compile_distributions_track_scheduler_backlog(self):
        """
        Compiled dispatch delay reflects how far behind its targeted start each
        request was issued, while request latency stays flat.

        ## WRITTEN BY AI ##
        """
        # Constant 0.5s service time, dispatched 0s / 1s / 2s behind schedule.
        successful = [
            _make_scheduled_stats(
                f"req-{index}",
                SCHEDULE_BASE_TIME,
                SCHEDULE_BASE_TIME + index,
                SCHEDULE_BASE_TIME + index + 0.5,
            )
            for index in range(3)
        ]
        metrics = GenerativeMetrics.compile(
            _make_accumulator(successful, SCHEDULE_BASE_TIME, SCHEDULE_BASE_TIME + 10.0)
        )

        assert metrics.request_latency.successful.mean == pytest.approx(0.5)
        assert metrics.request_dispatch_delay.successful.mean == pytest.approx(1.0)
        assert metrics.request_scheduled_latency.successful.mean == pytest.approx(1.5)
        assert metrics.request_scheduled_latency.successful.max == pytest.approx(2.5)

    @pytest.mark.sanity
    def test_compile_reports_percentiles_for_schedule_metrics(self):
        """
        Compiled schedule-relative metrics carry percentiles, so a tail hidden
        from request_latency is visible in the report.

        ## WRITTEN BY AI ##
        """
        # Steady 0.1s service time with dispatch falling a second further behind.
        successful = [
            _make_scheduled_stats(
                f"req-{index}",
                SCHEDULE_BASE_TIME,
                SCHEDULE_BASE_TIME + index,
                SCHEDULE_BASE_TIME + index + 0.1,
            )
            for index in range(100)
        ]
        metrics = GenerativeMetrics.compile(
            _make_accumulator(
                successful, SCHEDULE_BASE_TIME, SCHEDULE_BASE_TIME + 200.0
            )
        )

        assert metrics.request_scheduled_latency is not None
        latency = metrics.request_latency.successful
        scheduled = metrics.request_scheduled_latency.successful

        assert latency.percentiles.p99 == pytest.approx(0.1)
        assert scheduled.percentiles.p99 > 90.0

    @pytest.mark.regression
    def test_compile_scheduled_latency_decomposes_across_requests(self):
        """
        Every compiled request satisfies scheduled latency equal to dispatch
        delay plus request latency.

        ## WRITTEN BY AI ##
        """
        successful = [
            _make_scheduled_stats(
                "even",
                SCHEDULE_BASE_TIME,
                SCHEDULE_BASE_TIME + 2.0,
                SCHEDULE_BASE_TIME + 2.75,
            ),
            _make_scheduled_stats(
                "odd",
                SCHEDULE_BASE_TIME + 1.0,
                SCHEDULE_BASE_TIME + 4.5,
                SCHEDULE_BASE_TIME + 5.0,
            ),
        ]
        metrics = GenerativeMetrics.compile(
            _make_accumulator(successful, SCHEDULE_BASE_TIME, SCHEDULE_BASE_TIME + 10.0)
        )

        assert metrics.request_dispatch_delay is not None
        assert metrics.request_scheduled_latency is not None
        assert metrics.request_scheduled_latency.successful.mean == pytest.approx(
            metrics.request_dispatch_delay.successful.mean
            + metrics.request_latency.successful.mean
        )

    @pytest.mark.sanity
    def test_compile_omits_metrics_for_asap_strategies(self):
        """
        Strategies without an arrival schedule report None.

        Under throughput every target is the benchmark start time, so populated
        values would report elapsed run time rather than a delay or a latency.

        ## WRITTEN BY AI ##
        """
        successful = [
            _make_scheduled_stats(
                f"req-{index}",
                SCHEDULE_BASE_TIME,
                SCHEDULE_BASE_TIME + index,
                SCHEDULE_BASE_TIME + index + 0.5,
            )
            for index in range(3)
        ]
        metrics = GenerativeMetrics.compile(
            _make_accumulator(
                successful,
                SCHEDULE_BASE_TIME,
                SCHEDULE_BASE_TIME + 10.0,
                strategy=ThroughputStrategy(),
            )
        )

        # None rather than a zero-filled distribution, which would read as
        # "no delay measured" instead of "not applicable".
        assert metrics.request_dispatch_delay is None
        assert metrics.request_scheduled_latency is None
        assert metrics.turn_predecessor_delay is None
        assert metrics.turn_scheduling_delay is None
        assert metrics.root_dispatch_delay is None
        # Existing metrics are unaffected by the gating.
        assert metrics.request_latency.successful.mean == pytest.approx(0.5)

    @pytest.mark.sanity
    def test_compile_splits_dispatch_delay_into_predecessor_and_scheduler(self):
        """
        Compiled predecessor and scheduler delays sum to dispatch delay.

        The root has no predecessor, so its delay is entirely scheduler delay.
        The child was blocked by a predecessor for part of the wait.

        ## WRITTEN BY AI ##
        """
        root = _make_scheduled_stats(
            "root",
            SCHEDULE_BASE_TIME,
            SCHEDULE_BASE_TIME + 3.0,
            SCHEDULE_BASE_TIME + 3.5,
        )
        child = _make_scheduled_stats(
            "child",
            SCHEDULE_BASE_TIME,
            SCHEDULE_BASE_TIME + 7.0,
            SCHEDULE_BASE_TIME + 7.5,
        )
        child.info.timings.predecessor_completed = SCHEDULE_BASE_TIME + 4.0
        metrics = GenerativeMetrics.compile(
            _make_accumulator(
                [root, child], SCHEDULE_BASE_TIME, SCHEDULE_BASE_TIME + 10.0
            )
        )

        assert metrics.turn_predecessor_delay is not None
        assert metrics.turn_scheduling_delay is not None
        assert metrics.request_dispatch_delay is not None
        assert metrics.turn_predecessor_delay.successful.mean == pytest.approx(2.0)
        assert metrics.turn_scheduling_delay.successful.mean == pytest.approx(3.0)
        assert metrics.request_dispatch_delay.successful.mean == pytest.approx(
            metrics.turn_predecessor_delay.successful.mean
            + metrics.turn_scheduling_delay.successful.mean
        )

    @pytest.mark.regression
    def test_compile_skips_requests_without_a_dispatch_timestamp(self):
        """
        Requests that never reached dispatch are excluded, not counted as zero.

        A request cancelled while the scheduler was backed up has no
        request_start, so its delay is unknown. Recording it as 0.0 would drag
        the distribution toward zero for exactly the requests these metrics
        exist to describe.

        ## WRITTEN BY AI ##
        """
        dispatched = _make_scheduled_stats(
            "dispatched",
            SCHEDULE_BASE_TIME,
            SCHEDULE_BASE_TIME + 4.0,
            SCHEDULE_BASE_TIME + 4.5,
        )
        never_dispatched = GenerativeRequestStats(
            request_id="never-dispatched",
            info=RequestInfo(
                request_id="never-dispatched",
                status="completed",
                timings=RequestTimings(
                    targeted_start=SCHEDULE_BASE_TIME,
                    resolve_start=SCHEDULE_BASE_TIME + 4.0,
                    resolve_end=SCHEDULE_BASE_TIME + 4.5,
                ),
            ),
            input_metrics=UsageMetrics(text_tokens=8),
            output_metrics=UsageMetrics(text_tokens=8),
        )
        assert never_dispatched.request_dispatch_delay is None

        metrics = GenerativeMetrics.compile(
            _make_accumulator(
                [dispatched, never_dispatched],
                SCHEDULE_BASE_TIME,
                SCHEDULE_BASE_TIME + 10.0,
            )
        )

        assert metrics.request_dispatch_delay is not None
        assert metrics.request_dispatch_delay.successful.count == 1
        assert metrics.request_dispatch_delay.successful.mean == pytest.approx(4.0)


def _make_latency_stats(
    request_id: str,
    request_start: float,
    first_token: float,
    request_end: float,
    output_tokens: int = 9,
) -> GenerativeRequestStats:
    """Build a completed streaming request with explicit token timings.

    ## WRITTEN BY AI ##
    """
    timings = RequestTimings(
        resolve_start=request_start,
        resolve_end=request_end,
        request_start=request_start,
        request_end=request_end,
        first_token_iteration=first_token,
        last_token_iteration=request_end,
        token_iterations=output_tokens,
    )
    return GenerativeRequestStats(
        request_id=request_id,
        info=RequestInfo(request_id=request_id, status="completed", timings=timings),
        input_metrics=UsageMetrics(text_tokens=8),
        output_metrics=UsageMetrics(text_tokens=output_tokens),
    )


def _make_errored_stats(request_id: str, start: float) -> GenerativeRequestStats:
    """
    Build an errored request with no usable output metrics.

    ## WRITTEN BY AI ##
    """
    timings = RequestTimings(
        resolve_start=start,
        resolve_end=start + 1.0,
        request_start=start,
        request_end=start + 1.0,
    )
    return GenerativeRequestStats(
        request_id=request_id,
        info=RequestInfo(request_id=request_id, status="errored", timings=timings),
        input_metrics=UsageMetrics(text_tokens=8),
        output_metrics=UsageMetrics(),
    )


def _make_goodput_accumulator(
    successful: list[GenerativeRequestStats],
    start_time: float,
    end_time: float,
    slo: GoodputSLO | None,
) -> GenerativeBenchmarkAccumulator:
    """Build an accumulator carrying latency objectives on its config.

    ## WRITTEN BY AI ##
    """
    accumulator = _make_accumulator(successful, start_time, end_time)
    accumulator.config.slo = slo

    return accumulator


class TestGoodputMetrics:
    """
    Verify goodput attainment and rate compiled against latency objectives.

    ## WRITTEN BY AI ##
    """

    @pytest.mark.smoke
    def test_no_objectives_reports_nothing(self):
        """
        Leave goodput unset when no objectives were configured.

        ## WRITTEN BY AI ##
        """
        successful = [
            _make_latency_stats(
                "a",
                SCHEDULE_BASE_TIME,
                SCHEDULE_BASE_TIME + 0.1,
                SCHEDULE_BASE_TIME + 1.0,
            )
        ]
        metrics = GenerativeMetrics.compile(
            _make_goodput_accumulator(
                successful, SCHEDULE_BASE_TIME, SCHEDULE_BASE_TIME + 10.0, None
            )
        )

        assert metrics.slo_attainment is None
        assert metrics.request_goodput is None
        assert metrics.slo_determined_requests == 0
        assert metrics.output_token_goodput is None
        assert metrics.slo_attainment_by_metric is None

    @pytest.mark.sanity
    def test_attainment_is_the_conforming_fraction(self):
        """
        Report attainment as the share of requests meeting every objective.

        Three of four requests finish within a 2s end-to-end objective.

        ## WRITTEN BY AI ##
        """
        base = SCHEDULE_BASE_TIME
        successful = [
            _make_latency_stats("a", base, base + 0.1, base + 1.0),
            _make_latency_stats("b", base, base + 0.1, base + 1.5),
            _make_latency_stats("c", base, base + 0.1, base + 1.9),
            _make_latency_stats("d", base, base + 0.1, base + 5.0),
        ]
        metrics = GenerativeMetrics.compile(
            _make_goodput_accumulator(
                successful, base, base + 10.0, GoodputSLO(e2el_ms=2000)
            )
        )

        assert metrics.slo_attainment == pytest.approx(0.75)
        assert metrics.slo_determined_requests == 4

    @pytest.mark.sanity
    def test_goodput_never_exceeds_throughput(self):
        """
        Report a conforming-request rate at or below the overall request rate.

        ## WRITTEN BY AI ##
        """
        base = SCHEDULE_BASE_TIME
        successful = [
            _make_latency_stats("a", base, base + 0.1, base + 1.0),
            _make_latency_stats("b", base, base + 0.1, base + 5.0),
        ]
        metrics = GenerativeMetrics.compile(
            _make_goodput_accumulator(
                successful, base, base + 10.0, GoodputSLO(e2el_ms=2000)
            )
        )

        assert metrics.request_goodput is not None
        # One of two requests conforms over a 10s window. The ordering check
        # alone is a tautology: conforming is a subset of successful over the
        # same window, so it holds for any subset selection, right or wrong.
        assert metrics.request_goodput.successful.mean == pytest.approx(0.1)
        assert metrics.requests_per_second.successful.mean == pytest.approx(0.2)

    @pytest.mark.regression
    def test_unmeasurable_objective_reports_none_not_zero(self):
        """
        Report None when no request can be evaluated, rather than zero.

        A non-streaming workload has no first-token timing, so a ttft objective
        leaves every request undetermined. Reporting 0.0 would read as "nothing
        met the objectives" instead of "the objectives do not apply here".

        ## WRITTEN BY AI ##
        """
        base = SCHEDULE_BASE_TIME
        successful = [
            _make_scheduled_stats("a", base, base, base + 1.0),
            _make_scheduled_stats("b", base, base, base + 9.0),
        ]
        metrics = GenerativeMetrics.compile(
            _make_goodput_accumulator(
                successful, base, base + 10.0, GoodputSLO(ttft_ms=500, e2el_ms=2000)
            )
        )

        assert metrics.slo_attainment is None
        assert metrics.request_goodput is None
        assert metrics.slo_determined_requests == 0

    @pytest.mark.smoke
    def test_goodput_fields_are_optional_for_existing_reports(self):
        """
        Carry defaults so reports written before goodput existed still validate.

        ## WRITTEN BY AI ##
        """
        base = SCHEDULE_BASE_TIME
        metrics = GenerativeMetrics.compile(
            _make_goodput_accumulator(
                [_make_latency_stats("a", base, base + 0.1, base + 1.0)],
                base,
                base + 10.0,
                GoodputSLO(e2el_ms=2000),
            )
        )

        payload = metrics.model_dump()
        for name in (
            "slo_attainment",
            "slo_determined_requests",
            "request_goodput",
            "output_token_goodput",
            "slo_attainment_by_metric",
        ):
            del payload[name]

        restored = GenerativeMetrics.model_validate(payload)

        assert restored.slo_attainment is None
        assert restored.request_goodput is None
        assert restored.slo_determined_requests == 0
        assert restored.output_token_goodput is None
        assert restored.slo_attainment_by_metric is None


class TestDetailedGoodputMetrics:
    """Exercise token accounting and independent objective populations."""

    @pytest.mark.regression
    def test_token_goodput_weights_only_conforming_outputs(self):
        """Count unequal output lengths and bundled streaming tokens correctly.

        ## WRITTEN BY AI ##
        """
        base = SCHEDULE_BASE_TIME
        short = _make_latency_stats("short", base, base + 0.1, base + 1.0, 5)
        long = _make_latency_stats("long", base, base + 0.1, base + 1.5, 15)
        long.info.timings.token_iterations = 3
        slow = _make_latency_stats("slow", base, base + 0.1, base + 5.0, 99)
        accumulator = _make_goodput_accumulator(
            [short, long, slow], base, base + 10.0, GoodputSLO(e2el_ms=2000)
        )
        accumulator.errored.requests_stats = [_make_errored_stats("error", base)]
        accumulator.incomplete.requests_stats = [
            _make_latency_stats("cancelled", base, base + 0.1, base + 1.0, 500)
        ]

        metrics = GenerativeMetrics.compile(accumulator)

        assert metrics.slo_attainment == pytest.approx(0.5)
        assert metrics.request_goodput.successful.mean == pytest.approx(0.2)
        assert metrics.output_token_goodput.successful.mean == pytest.approx(2.0)
        assert metrics.output_token_goodput.errored.mean == 0.0
        assert metrics.output_token_goodput.incomplete.mean == 0.0
        assert metrics.slo_attainment_by_metric["e2el_ms"].model_dump() == {
            "conforming_requests": 2,
            "determined_requests": 4,
            "attainment": 0.5,
        }

    @pytest.mark.regression
    def test_individual_attainment_differs_from_the_intersection(self):
        """Attribute breaches to each objective without averaging their fractions.

        ## WRITTEN BY AI ##
        """
        base = SCHEDULE_BASE_TIME
        accumulator = _make_goodput_accumulator(
            [
                _make_latency_stats("all", base, base + 0.1, base + 1.0, 10),
                _make_latency_stats("ttft", base, base + 0.4, base + 1.3, 10),
                _make_latency_stats("tpot-e2el", base, base + 0.1, base + 2.8, 10),
            ],
            base,
            base + 10.0,
            GoodputSLO(ttft_ms=200, tpot_ms=150, e2el_ms=2000),
        )
        accumulator.errored.requests_stats = [_make_errored_stats("error", base)]

        metrics = GenerativeMetrics.compile(accumulator)

        assert metrics.slo_attainment == pytest.approx(0.25)
        assert metrics.slo_determined_requests == 4
        assert metrics.output_token_goodput.successful.mean == pytest.approx(1.0)
        assert set(metrics.slo_attainment_by_metric) == {
            "ttft_ms",
            "tpot_ms",
            "e2el_ms",
        }
        for summary in metrics.slo_attainment_by_metric.values():
            assert summary.conforming_requests == 2
            assert summary.determined_requests == 4
            assert summary.attainment == pytest.approx(0.5)

    @pytest.mark.regression
    def test_each_objective_has_its_own_evaluated_population(self):
        """Keep measurable objectives on non-streaming and single-token requests.

        ## WRITTEN BY AI ##
        """
        base = SCHEDULE_BASE_TIME
        accumulator = _make_goodput_accumulator(
            [
                _make_latency_stats("stream", base, base + 0.1, base + 1.0, 10),
                _make_scheduled_stats("nonstream", base, base, base + 1.0),
                _make_latency_stats("single", base, base + 0.1, base + 0.2, 1),
            ],
            base,
            base + 10.0,
            GoodputSLO(ttft_ms=200, tpot_ms=150, e2el_ms=2000),
        )
        accumulator.errored.requests_stats = [_make_errored_stats("error", base)]

        metrics = GenerativeMetrics.compile(accumulator)

        assert metrics.slo_attainment == pytest.approx(0.5)
        assert metrics.slo_determined_requests == 2
        for name, passing, evaluated in (
            ("ttft_ms", 2, 3),
            ("tpot_ms", 1, 2),
            ("e2el_ms", 3, 4),
        ):
            summary = metrics.slo_attainment_by_metric[name]
            assert summary.conforming_requests == passing
            assert summary.determined_requests == evaluated
            assert summary.attainment == pytest.approx(passing / evaluated)

    @pytest.mark.regression
    @pytest.mark.parametrize("conforms", [True, False])
    def test_missing_token_usage_uses_existing_iteration_fallback(self, conforms):
        """Use the output-throughput fallback only for SLO-conforming requests.

        ## WRITTEN BY AI ##
        """
        base = SCHEDULE_BASE_TIME
        missing = _make_latency_stats(
            "missing", base, base + 0.1, base + (1.0 if conforms else 5.0)
        )
        missing.output_metrics = UsageMetrics()
        assert missing.output_tokens == 9  # Existing iteration fallback.
        metrics = GenerativeMetrics.compile(
            _make_goodput_accumulator(
                [
                    _make_latency_stats("known", base, base + 0.1, base + 1.0, 20),
                    missing,
                ],
                base,
                base + 10.0,
                GoodputSLO(e2el_ms=2000),
            )
        )

        assert metrics.output_tokens_per_second.successful.mean == pytest.approx(2.9)
        assert metrics.output_token_goodput.successful.mean == pytest.approx(
            2.9 if conforms else 2.0
        )
        assert metrics.request_goodput.successful.mean == pytest.approx(
            0.2 if conforms else 0.1
        )

    @pytest.mark.regression
    @pytest.mark.parametrize("zero_usage", [True, False])
    def test_zero_token_goodput_is_distinct_from_unavailable(self, zero_usage):
        """Report zero for known empty outputs and for an evaluated failing run.

        ## WRITTEN BY AI ##
        """
        base = SCHEDULE_BASE_TIME
        stats = _make_latency_stats("request", base, base + 0.1, base + 1.0)
        stats.output_metrics = (
            UsageMetrics(text_tokens=0) if zero_usage else UsageMetrics()
        )
        metrics = GenerativeMetrics.compile(
            _make_goodput_accumulator(
                [stats],
                base,
                base + 10.0,
                GoodputSLO(e2el_ms=2000 if zero_usage else 500),
            )
        )

        assert metrics.output_token_goodput is not None
        assert metrics.output_token_goodput.successful.mean == 0.0
        assert metrics.slo_attainment == (1.0 if zero_usage else 0.0)

    @pytest.mark.regression
    @pytest.mark.parametrize("empty", [True, False])
    def test_no_combined_population_preserves_individual_results(self, empty):
        """Keep null combined metrics distinct from a measurable E2EL objective.

        ## WRITTEN BY AI ##
        """
        base = SCHEDULE_BASE_TIME
        successful = (
            []
            if empty
            else [_make_scheduled_stats("nonstream", base, base, base + 1.0)]
        )
        metrics = GenerativeMetrics.compile(
            _make_goodput_accumulator(
                successful,
                base,
                base + 10.0,
                GoodputSLO(ttft_ms=200, e2el_ms=2000),
            )
        )

        assert metrics.slo_attainment is None
        assert metrics.request_goodput is None
        assert metrics.output_token_goodput is None
        assert metrics.slo_attainment_by_metric["ttft_ms"].attainment is None
        assert metrics.slo_attainment_by_metric["ttft_ms"].determined_requests == 0
        e2el = metrics.slo_attainment_by_metric["e2el_ms"]
        assert e2el.attainment == (None if empty else 1.0)
        assert e2el.determined_requests == (0 if empty else 1)

    @pytest.mark.regression
    def test_token_goodput_clips_events_to_the_measurement_window(self):
        """Exclude warmup and cooldown tokens even for conforming requests.

        ## WRITTEN BY AI ##
        """
        metrics = GenerativeMetrics.compile(
            _make_goodput_accumulator(
                [
                    _make_latency_stats("warmup", 5.0, 8.0, 12.0, 3),
                    _make_latency_stats("inside", 11.0, 12.0, 16.0, 3),
                    _make_latency_stats("cooldown", 18.0, 22.0, 24.0, 3),
                    _make_latency_stats("outside", 1.0, 2.0, 3.0, 100),
                ],
                10.0,
                20.0,
                GoodputSLO(e2el_ms=20000),
            )
        )

        # Warmup contributes its events at 10 and 12; inside contributes three.
        assert metrics.output_token_goodput.successful.mean == pytest.approx(0.5)
        assert metrics.output_tokens_per_second.successful.mean == pytest.approx(0.5)
        assert metrics.slo_determined_requests == 3

    @pytest.mark.regression
    def test_detailed_metrics_survive_json_round_trip(self):
        """Persist objective counts, derived fractions and token rate summaries.

        ## WRITTEN BY AI ##
        """
        base = SCHEDULE_BASE_TIME
        metrics = GenerativeMetrics.compile(
            _make_goodput_accumulator(
                [_make_latency_stats("ok", base, base + 0.1, base + 1.0, 20)],
                base,
                base + 10.0,
                GoodputSLO(e2el_ms=1000),
            )
        )

        restored = GenerativeMetrics.model_validate_json(metrics.model_dump_json())

        assert restored.slo_attainment_by_metric["e2el_ms"].model_dump() == {
            "conforming_requests": 1,
            "determined_requests": 1,
            "attainment": 1.0,
        }
        assert restored.output_token_goodput.successful.mean == pytest.approx(2.0)


class TestEosCountedInUsageTokens:
    """
    Keep ITL/TPOT aligned when usage.completion_tokens includes the EOS token.

    ## WRITTEN BY AI ##
    """

    @pytest.mark.regression
    def test_itl_uses_finish_iteration_when_usage_counts_eos(self):
        """
        When the finish chunk arrives one interval after the last content token
        and usage counts that EOS step, ITL should stay at the true 10 ms pace.

        ## WRITTEN BY AI ##
        """
        # TTFT 100 ms, one token every 10 ms, 16 content tokens, usage=17.
        first = 0.100
        last_content = first + (16 - 1) * 0.010
        finish = last_content + 0.010
        timings = RequestTimings(
            request_start=0.0,
            first_request_iteration=first,
            first_token_iteration=first,
            last_token_iteration=last_content,
            last_request_iteration=finish,
            finish_iteration=finish,
            token_iterations=16,
            request_end=finish,
        )
        stats = GenerativeRequestStats(
            request_id="r",
            info=RequestInfo(request_id="r", timings=timings),
            input_metrics=UsageMetrics(text_tokens=26),
            output_metrics=UsageMetrics(text_tokens=17),
        )

        assert stats.inter_token_latency_ms == pytest.approx(10.0, abs=0.001)
        assert stats.time_per_output_token_ms == pytest.approx(
            1000 * finish / 17, abs=0.001
        )

    @pytest.mark.regression
    def test_itl_unchanged_when_usage_matches_content_tokens(self):
        """
        Without an extra EOS count, preferring finish_iteration must not
        change ITL when the finish chunk shares the last content timestamp.

        ## WRITTEN BY AI ##
        """
        first = 0.100
        last = first + (16 - 1) * 0.010
        timings = RequestTimings(
            request_start=0.0,
            first_token_iteration=first,
            last_token_iteration=last,
            last_request_iteration=last,
            finish_iteration=last,
            token_iterations=16,
            request_end=last,
        )
        stats = GenerativeRequestStats(
            request_id="r",
            info=RequestInfo(request_id="r", timings=timings),
            input_metrics=UsageMetrics(text_tokens=26),
            output_metrics=UsageMetrics(text_tokens=16),
        )

        assert stats.inter_token_latency_ms == pytest.approx(10.0, abs=0.001)

    @pytest.mark.regression
    def test_itl_ignores_late_finish_without_extra_usage_token(self):
        """
        A metadata-only finish event after the last content token must not
        stretch ITL/TPOT when usage does not report an extra token.

        ## WRITTEN BY AI ##
        """
        first = 0.100
        last = first + (16 - 1) * 0.010
        finish = last + 0.050
        timings = RequestTimings(
            request_start=0.0,
            first_token_iteration=first,
            last_token_iteration=last,
            last_request_iteration=finish,
            finish_iteration=finish,
            token_iterations=16,
            request_end=finish,
        )
        stats = GenerativeRequestStats(
            request_id="r",
            info=RequestInfo(request_id="r", timings=timings),
            input_metrics=UsageMetrics(text_tokens=26),
            output_metrics=UsageMetrics(text_tokens=16),
        )

        assert stats.inter_token_latency_ms == pytest.approx(10.0, abs=0.001)
        assert stats.time_per_output_token_ms == pytest.approx(
            1000 * last / 16, abs=0.001
        )

    @pytest.mark.regression
    def test_itl_ignores_late_usage_chunk_after_finish(self):
        """
        Multi-token chunks plus a usage chunk that arrives well after the
        finish_reason chunk must not inflate ITL: the finish timestamp is
        used, not the later usage/[DONE] arrival.

        ## WRITTEN BY AI ##
        """
        # 8 chunks of 2 tokens every 20 ms, finish chunk 20 ms later,
        # usage chunk 500 ms after that. usage=17 (16 content + EOS).
        first = 0.100
        last_content = first + (8 - 1) * 0.020
        finish = last_content + 0.020
        usage_arrival = finish + 0.500
        timings = RequestTimings(
            request_start=0.0,
            first_request_iteration=first,
            first_token_iteration=first,
            last_token_iteration=last_content,
            last_request_iteration=usage_arrival,
            finish_iteration=finish,
            token_iterations=16,
            request_end=usage_arrival,
        )
        stats = GenerativeRequestStats(
            request_id="r",
            info=RequestInfo(request_id="r", timings=timings),
            input_metrics=UsageMetrics(text_tokens=26),
            output_metrics=UsageMetrics(text_tokens=17),
        )

        assert stats.inter_token_latency_ms == pytest.approx(
            1000 * (finish - first) / 16, abs=0.001
        )
        assert stats.time_per_output_token_ms == pytest.approx(
            1000 * finish / 17, abs=0.001
        )

    @pytest.mark.regression
    def test_itl_falls_back_without_finish_iteration(self):
        """
        Backends that never record a finish event keep using the last
        content token, even when usage counts an extra token.

        ## WRITTEN BY AI ##
        """
        first = 0.100
        last = first + (16 - 1) * 0.010
        timings = RequestTimings(
            request_start=0.0,
            first_token_iteration=first,
            last_token_iteration=last,
            last_request_iteration=last + 0.500,
            token_iterations=16,
            request_end=last + 0.500,
        )
        stats = GenerativeRequestStats(
            request_id="r",
            info=RequestInfo(request_id="r", timings=timings),
            input_metrics=UsageMetrics(text_tokens=26),
            output_metrics=UsageMetrics(text_tokens=17),
        )

        assert stats.inter_token_latency_ms == pytest.approx(
            1000 * (last - first) / 16, abs=0.001
        )


class TestGoodputObjectiveMapping:
    """
    Verify which measured latency each objective is compared against.

    ## WRITTEN BY AI ##
    """

    @pytest.mark.regression
    def test_tpot_uses_inter_token_latency_not_time_per_output_token(self):
        """
        Compare tpot against inter-token latency, which excludes the first
        token, rather than against time per output token, which includes it.

        The two differ whenever time to first token differs from the steady
        inter-token interval, and the documented objective mapping depends on
        this choice.

        ## WRITTEN BY AI ##
        """
        base = SCHEDULE_BASE_TIME
        # 9 output tokens: slow first token at 0.5s, then 1.0s of generation.
        # inter-token latency = 1000 * 1.0 / 8 = 125ms
        # time per output token = 1000 * 1.5 / 9 = 166.7ms
        stats = _make_latency_stats("a", base, base + 0.5, base + 1.5, output_tokens=9)
        assert stats.inter_token_latency_ms == pytest.approx(125.0, abs=0.1)
        assert stats.time_per_output_token_ms == pytest.approx(166.7, abs=0.1)

        # A threshold between the two must accept the request.
        conforming = GenerativeMetrics.compile(
            _make_goodput_accumulator(
                [stats], base, base + 10.0, GoodputSLO(tpot_ms=150)
            )
        )

        assert conforming.slo_attainment == pytest.approx(1.0)

    @pytest.mark.regression
    def test_ttft_and_tpot_objectives_are_not_swapped(self):
        """
        Compare each objective against its own measurement.

        ## WRITTEN BY AI ##
        """
        base = SCHEDULE_BASE_TIME
        # ttft = 500ms, inter-token latency = 125ms.
        stats = _make_latency_stats("a", base, base + 0.5, base + 1.5, output_tokens=9)

        # Thresholds that pass only when each is matched to its own metric.
        matched = GenerativeMetrics.compile(
            _make_goodput_accumulator(
                [stats], base, base + 10.0, GoodputSLO(ttft_ms=600, tpot_ms=150)
            )
        )
        # Swapping the thresholds must fail: ttft 500 > 150, tpot 125 <= 600.
        swapped = GenerativeMetrics.compile(
            _make_goodput_accumulator(
                [stats], base, base + 10.0, GoodputSLO(ttft_ms=150, tpot_ms=600)
            )
        )

        assert matched.slo_attainment == pytest.approx(1.0)
        assert swapped.slo_attainment == pytest.approx(0.0)

    @pytest.mark.regression
    def test_single_token_requests_are_undetermined_under_tpot(self):
        """
        Leave requests with one output token undetermined when tpot is set.

        Inter-token latency needs two tokens, so such requests are excluded
        from the population rather than counted either way.

        ## WRITTEN BY AI ##
        """
        base = SCHEDULE_BASE_TIME
        stats = _make_latency_stats("a", base, base + 0.1, base + 0.2, output_tokens=1)
        metrics = GenerativeMetrics.compile(
            _make_goodput_accumulator(
                [stats], base, base + 10.0, GoodputSLO(tpot_ms=1000)
            )
        )

        assert metrics.slo_determined_requests == 0
        assert metrics.slo_attainment is None


class TestGoodputPopulation:
    """
    Verify which requests the attainment fraction is averaged over.

    ## WRITTEN BY AI ##
    """

    @pytest.mark.regression
    def test_denominator_counts_only_determined_requests(self):
        """
        Divide by the requests that could be evaluated, not by every
        successful request.

        A mixed population is the only case that separates the two, and it is
        reachable whenever some requests carry token timings and others do not.

        ## WRITTEN BY AI ##
        """
        base = SCHEDULE_BASE_TIME
        # Two streaming requests that conform, two without token timings.
        successful = [
            _make_latency_stats("s1", base, base + 0.1, base + 1.0),
            _make_latency_stats("s2", base, base + 0.1, base + 1.0),
            _make_scheduled_stats("n1", base, base, base + 1.0),
            _make_scheduled_stats("n2", base, base, base + 1.0),
        ]
        metrics = GenerativeMetrics.compile(
            _make_goodput_accumulator(
                successful, base, base + 10.0, GoodputSLO(ttft_ms=500)
            )
        )

        assert metrics.slo_determined_requests == 2
        assert metrics.slo_attainment == pytest.approx(1.0)

    @pytest.mark.regression
    def test_errored_requests_count_against_attainment(self):
        """
        Score errored requests as non-conforming.

        On a saturated server overload surfaces as errors rather than slow
        successes. Averaging over successful requests alone reports a level
        that is mostly failing as fully conforming, which would make a search
        driven by attainment climb straight past the knee.

        ## WRITTEN BY AI ##
        """
        base = SCHEDULE_BASE_TIME
        successful = [_make_latency_stats("ok", base, base + 0.1, base + 1.0)]
        errored = [_make_errored_stats(f"err-{i}", base) for i in range(9)]
        accumulator = _make_goodput_accumulator(
            successful, base, base + 10.0, GoodputSLO(e2el_ms=5000)
        )
        accumulator.errored.requests_stats = errored
        metrics = GenerativeMetrics.compile(accumulator)

        assert metrics.slo_determined_requests == 10
        assert metrics.slo_attainment == pytest.approx(0.1)

    @pytest.mark.regression
    def test_incomplete_requests_are_excluded(self):
        """
        Ignore requests cancelled at the measurement boundary.

        Those were truncated by the run's own duration limit rather than by
        the server, so counting them would penalise every duration-limited run.

        ## WRITTEN BY AI ##
        """
        base = SCHEDULE_BASE_TIME
        successful = [_make_latency_stats("ok", base, base + 0.1, base + 1.0)]
        accumulator = _make_goodput_accumulator(
            successful, base, base + 10.0, GoodputSLO(e2el_ms=5000)
        )
        accumulator.incomplete.requests_stats = [
            _make_errored_stats(f"cancelled-{i}", base) for i in range(9)
        ]
        metrics = GenerativeMetrics.compile(accumulator)

        assert metrics.slo_determined_requests == 1
        assert metrics.slo_attainment == pytest.approx(1.0)


class TestGoodputConfigWiring:
    """
    Verify latency objectives reach the accumulator from configuration.

    ## WRITTEN BY AI ##
    """

    @pytest.mark.regression
    def test_objectives_reach_benchmark_config(self):
        """
        Carry the configured objectives onto BenchmarkConfig so metric
        compilation can read them.

        Without this the plumbing between the metrics arguments and the
        accumulator can be severed and every goodput metric silently becomes
        None while the run still reports success.

        ## WRITTEN BY AI ##
        """
        slo = GoodputSLO(ttft_ms=2000)
        accumulator = _make_goodput_accumulator(
            [], SCHEDULE_BASE_TIME, SCHEDULE_BASE_TIME + 1.0, slo
        )

        assert accumulator.config.slo == slo

    @pytest.mark.regression
    def test_config_round_trips_objectives(self):
        """
        Serialize and restore objectives on BenchmarkConfig.

        ## WRITTEN BY AI ##
        """
        config = BenchmarkConfig(
            run_id="goodput",
            run_index=0,
            strategy=AsyncConstantStrategy(rate=10.0),
            constraints={},
            profile={},
            requests={},
            backend={},
            environment={},
            slo=GoodputSLO(ttft_ms=2000, tpot_ms=100),
        )
        restored = BenchmarkConfig.model_validate(config.model_dump())

        assert restored.slo is not None
        assert restored.slo.ttft_ms == 2000
        assert restored.slo.tpot_ms == 100

    @pytest.mark.regression
    def test_config_without_objectives_still_validates(self):
        """
        Restore a config written before the objectives field existed.

        ## WRITTEN BY AI ##
        """
        config = BenchmarkConfig(
            run_id="goodput",
            run_index=0,
            strategy=AsyncConstantStrategy(rate=10.0),
            constraints={},
            profile={},
            requests={},
            backend={},
            environment={},
        )
        payload = config.model_dump()
        del payload["slo"]

        assert BenchmarkConfig.model_validate(payload).slo is None


class TestSchedulerMetricsGenerationDelayCompile:
    """Compile generation delay samples into a distribution summary.

    ## WRITTEN BY AI ##
    """

    @pytest.mark.smoke
    def test_single_turn_workload_reports_no_turns(self):
        """
        Leave the per-turn breakdown unset when every request is at turn 0.

        ## WRITTEN BY AI ##
        """
        successful = _make_conversations(n_conversations=3, n_turns=1)
        metrics = GenerativeMetrics.compile(
            _make_accumulator(
                successful, SCHEDULE_BASE_TIME, SCHEDULE_BASE_TIME + 100.0
            )
        )

        assert metrics.turns is None

    @pytest.mark.sanity
    def test_turns_are_ordered_and_counted_per_position(self):
        """
        Emit one entry per turn index in ascending order with per-turn counts.

        ## WRITTEN BY AI ##
        """
        successful = _make_conversations(n_conversations=4, n_turns=3)
        metrics = GenerativeMetrics.compile(
            _make_accumulator(
                successful, SCHEDULE_BASE_TIME, SCHEDULE_BASE_TIME + 100.0
            )
        )

        assert metrics.turns is not None
        assert [turn.turn_index for turn in metrics.turns] == [0, 1, 2]
        for turn in metrics.turns:
            assert turn.request_totals.successful == 4
            assert turn.request_totals.total == 4

    @pytest.mark.sanity
    def test_turn_distributions_track_their_own_position(self):
        """
        Report each turn's own latency and prompt size, not the pooled mean.

        ## WRITTEN BY AI ##
        """
        successful = _make_conversations(n_conversations=4, n_turns=3)
        metrics = GenerativeMetrics.compile(
            _make_accumulator(
                successful, SCHEDULE_BASE_TIME, SCHEDULE_BASE_TIME + 100.0
            )
        )

        assert metrics.turns is not None
        for turn in metrics.turns:
            expected = turn.turn_index + 1
            assert turn.time_to_first_token_ms.successful.mean == pytest.approx(
                100.0 * expected, abs=0.1
            )
            assert turn.prompt_token_count.successful.mean == pytest.approx(
                8.0 * expected
            )
        assert metrics.time_to_first_token_ms.successful.mean == pytest.approx(
            200.0, abs=0.1
        )

    @pytest.mark.regression
    def test_turns_partition_the_aggregate_distributions(self):
        """
        Sum per-turn counts to the aggregate counts, including windowed metrics.

        The extra request starts and receives its first token before the
        measurement window opens but finishes inside it, so it counts toward
        request latency and inter-token latency but not toward time to first
        token. It is the only request at its turn index, so that turn has a
        request count of 1 and an empty first-token distribution.

        ## WRITTEN BY AI ##
        """
        successful = _make_conversations(n_conversations=4, n_turns=3)
        early = _make_turn_stats(
            request_id="early",
            conversation_id="c9",
            turn_index=3,
            request_start=SCHEDULE_BASE_TIME - 5.0,
            first_token=SCHEDULE_BASE_TIME - 4.5,
            request_end=SCHEDULE_BASE_TIME + 1.0,
        )
        metrics = GenerativeMetrics.compile(
            _make_accumulator(
                [*successful, early], SCHEDULE_BASE_TIME, SCHEDULE_BASE_TIME + 100.0
            )
        )

        assert metrics.turns is not None
        assert [turn.turn_index for turn in metrics.turns] == [0, 1, 2, 3]
        pairs = (
            (
                "request_latency",
                metrics.request_latency,
                [turn.request_latency for turn in metrics.turns],
            ),
            (
                "prompt_token_count",
                metrics.prompt_token_count,
                [turn.prompt_token_count for turn in metrics.turns],
            ),
            (
                "time_to_first_token_ms",
                metrics.time_to_first_token_ms,
                [turn.time_to_first_token_ms for turn in metrics.turns],
            ),
            (
                "inter_token_latency_ms",
                metrics.inter_token_latency_ms,
                [turn.inter_token_latency_ms for turn in metrics.turns],
            ),
        )
        for name, aggregate, per_turn in pairs:
            assert sum(dist.successful.count for dist in per_turn) == (
                aggregate.successful.count
            ), name
        assert metrics.turns[3].request_totals.total == 1
        assert metrics.turns[3].time_to_first_token_ms.successful.count == 0
        assert metrics.time_to_first_token_ms.successful.count == (
            metrics.request_latency.successful.count - 1
        )

    @pytest.mark.sanity
    def test_errored_turns_are_counted_at_their_position(self):
        """
        Count errored requests under the turn they failed at.

        ## WRITTEN BY AI ##
        """
        successful = _make_conversations(n_conversations=2, n_turns=2)
        accumulator = _make_accumulator(
            successful, SCHEDULE_BASE_TIME, SCHEDULE_BASE_TIME + 100.0
        )
        accumulator.errored.requests_stats = [
            _make_turn_stats(
                request_id="err",
                conversation_id="c0",
                turn_index=2,
                request_start=SCHEDULE_BASE_TIME + 5.0,
                first_token=SCHEDULE_BASE_TIME + 5.1,
                request_end=SCHEDULE_BASE_TIME + 6.0,
                status="errored",
            )
        ]
        metrics = GenerativeMetrics.compile(accumulator)

        assert metrics.turns is not None
        assert [turn.turn_index for turn in metrics.turns] == [0, 1, 2]
        last = metrics.turns[2]
        assert last.request_totals.errored == 1
        assert last.request_totals.successful == 0

    @pytest.mark.sanity
    def test_prefix_cache_metrics(self):
        """
        Summarize cached tokens and per-request hit rates over the run.

        Turn ``t`` has a prompt of ``8 * (t + 1)`` tokens, of which the
        previous turns' ``8 * t`` are cached, so its hit rate is
        ``t / (t + 1)``. One extra request reports no cached count and is
        left out of both distributions.

        ## WRITTEN BY AI ##
        """
        metrics = _compile_cached_conversations()

        assert metrics.cached_token_count.successful.count == 12
        assert metrics.cached_token_count.successful.mean == pytest.approx(8.0)
        assert metrics.prefix_cache_hit_rate.successful.count == 12
        assert metrics.prefix_cache_hit_rate.successful.mean == pytest.approx(
            (0.0 + 1 / 2 + 2 / 3) / 3
        )

    @pytest.mark.sanity
    def test_turn_prefix_cache_metrics(self):
        """
        Report each turn's own hit rate, and partition the run's counts.

        ## WRITTEN BY AI ##
        """
        metrics = _compile_cached_conversations()

        assert metrics.turns is not None
        hit_rates = [turn.prefix_cache_hit_rate for turn in metrics.turns]
        assert [rate.successful.mean for rate in hit_rates] == pytest.approx(
            [0.0, 1 / 2, 2 / 3]
        )
        turn_1 = metrics.turns[1]
        assert turn_1.request_totals.successful == 5
        assert turn_1.prefix_cache_hit_rate.successful.count == 4
        assert turn_1.cached_token_count.successful.mean == pytest.approx(8.0)
        assert sum(rate.successful.count for rate in hit_rates) == (
            metrics.prefix_cache_hit_rate.successful.count
        )

    @pytest.mark.sanity
    def test_prefix_cache_metrics_unreported(self):
        """
        Report empty cache distributions when the server reports no counts.

        ## WRITTEN BY AI ##
        """
        successful = _make_conversations(n_conversations=2, n_turns=2)
        metrics = GenerativeMetrics.compile(
            _make_accumulator(
                successful, SCHEDULE_BASE_TIME, SCHEDULE_BASE_TIME + 100.0
            )
        )

        assert metrics.turns is not None
        for summary in (metrics, *metrics.turns):
            assert summary.prefix_cache_hit_rate.count == 0
            assert summary.cached_token_count.count == 0


def _make_streamed_request(
    request_id: str,
    start: float,
    ttft: float,
    duration: float,
    prompt_tokens: int,
    output_tokens: int,
) -> GenerativeRequestStats:
    """Build a completed streaming request with token timings populated.

    Values vary between requests so that the compiled distributions have
    non-zero spread, which is what an interval has to be read against.

    ## WRITTEN BY AI ##
    """
    timings = RequestTimings(
        resolve_start=start,
        resolve_end=start + duration,
        request_start=start,
        request_end=start + duration,
        first_token_iteration=start + ttft,
        first_output_token_iteration=start + ttft,
        last_token_iteration=start + duration,
        token_iterations=output_tokens,
        request_iterations=output_tokens + 1,
    )
    return GenerativeRequestStats(
        request_id=request_id,
        info=RequestInfo(request_id=request_id, status="completed", timings=timings),
        input_metrics=UsageMetrics(text_tokens=prompt_tokens),
        output_metrics=UsageMetrics(text_tokens=output_tokens),
    )


def _make_non_streamed_request(
    request_id: str, start: float, duration: float, output_tokens: int
) -> GenerativeRequestStats:
    """Build a completed non-streaming request: usage counts, no token timings.

    ## WRITTEN BY AI ##
    """
    timings = RequestTimings(
        resolve_start=start,
        resolve_end=start + duration,
        request_start=start,
        request_end=start + duration,
    )
    return GenerativeRequestStats(
        request_id=request_id,
        info=RequestInfo(request_id=request_id, status="completed", timings=timings),
        input_metrics=UsageMetrics(text_tokens=32),
        output_metrics=UsageMetrics(text_tokens=output_tokens),
    )


class TestInterTokenLatencyWithoutTokenTimings:
    """
    Requests without streamed token timings are left out of the ITL distribution.

    ## WRITTEN BY AI ##
    """

    @pytest.mark.regression
    def test_non_streaming_requests_report_no_inter_token_latency(self):
        """
        A non-streaming run reports no ITL samples, as it reports no TTFT.

        Each request still has output tokens from usage, so it used to add
        ``output_tokens - 1`` zero-valued ITL samples.

        ## WRITTEN BY AI ##
        """
        requests = [
            _make_non_streamed_request(
                f"request-{index}", SCHEDULE_BASE_TIME + index, 0.5, 16
            )
            for index in range(4)
        ]
        metrics = GenerativeMetrics.compile(
            _make_accumulator(requests, SCHEDULE_BASE_TIME, SCHEDULE_BASE_TIME + 10.0)
        )

        assert metrics.time_to_first_token_ms.successful.count == 0
        assert metrics.inter_token_latency_ms.successful.count == 0
        assert metrics.inter_token_latency_ms.successful.mean == 0.0
        # Time per output token needs no token timings and is still reported.
        assert metrics.time_per_output_token_ms.successful.count == 4 * 16
        assert metrics.time_per_output_token_ms.successful.mean == pytest.approx(
            500.0 / 16
        )

    @pytest.mark.regression
    def test_mixed_run_inter_token_latency_uses_streamed_requests_only(self):
        """
        Non-streaming requests do not pull a mixed run's ITL toward zero.

        ## WRITTEN BY AI ##
        """
        # Each streamed request has 10 ms between its first and its 11th token.
        streamed = [
            _make_streamed_request(
                f"streamed-{index}", SCHEDULE_BASE_TIME + index, 0.05, 0.15, 8, 11
            )
            for index in range(3)
        ]
        non_streamed = [
            _make_non_streamed_request(
                f"non-streamed-{index}", SCHEDULE_BASE_TIME + index + 0.5, 0.2, 16
            )
            for index in range(3)
        ]
        metrics = GenerativeMetrics.compile(
            _make_accumulator(
                [*streamed, *non_streamed],
                SCHEDULE_BASE_TIME,
                SCHEDULE_BASE_TIME + 10.0,
            )
        )

        itl = metrics.inter_token_latency_ms.successful
        assert itl.count == 3 * 10
        assert itl.mean == pytest.approx(10.0)
        assert itl.min == pytest.approx(10.0)

    @pytest.mark.sanity
    def test_interactivity_derives_from_itl_once_per_request(self):
        """
        Interactivity is 1 / ITL in seconds, one observation per streamed request.

        ## WRITTEN BY AI ##
        """
        # Each streamed request has 10 ms between its first and its 11th token.
        streamed = [
            _make_streamed_request(
                f"streamed-{index}", SCHEDULE_BASE_TIME + index, 0.05, 0.15, 8, 11
            )
            for index in range(3)
        ]
        non_streamed = [
            _make_non_streamed_request(
                f"non-streamed-{index}", SCHEDULE_BASE_TIME + index + 0.5, 0.2, 16
            )
            for index in range(3)
        ]
        metrics = GenerativeMetrics.compile(
            _make_accumulator(
                [*streamed, *non_streamed],
                SCHEDULE_BASE_TIME,
                SCHEDULE_BASE_TIME + 10.0,
            )
        )

        assert metrics.interactivity is not None
        interactivity = metrics.interactivity.successful
        # One observation per streamed request, not per token gap.
        assert interactivity.count == 3
        expected = 1.0 / (10.0 / 1000.0)
        assert interactivity.mean == pytest.approx(expected)
        assert interactivity.median == pytest.approx(expected)

    @pytest.mark.smoke
    def test_interactivity_is_optional_for_existing_reports(self):
        """
        Interactivity carries a default so reports written before it still load.

        ## WRITTEN BY AI ##
        """
        streamed = [
            _make_streamed_request("streamed", SCHEDULE_BASE_TIME, 0.05, 0.15, 8, 11)
        ]
        metrics = GenerativeMetrics.compile(
            _make_accumulator(streamed, SCHEDULE_BASE_TIME, SCHEDULE_BASE_TIME + 10.0)
        )
        assert metrics.interactivity is not None

        payload = metrics.model_dump()
        payload.pop("interactivity", None)
        restored = GenerativeMetrics.model_validate(payload)

        assert restored.interactivity is None

    @pytest.mark.regression
    def test_turn_inter_token_latency_skips_non_streaming_requests(self):
        """
        Per-turn ITL skips non-streaming requests and still partitions the run.

        ## WRITTEN BY AI ##
        """
        non_streamed = _make_non_streamed_request(
            "non-streamed", SCHEDULE_BASE_TIME + 50.0, 1.0, 9
        )
        non_streamed.info.conversation_id = "c0"
        non_streamed.info.turn_index = 2
        successful = [
            *_make_conversations(n_conversations=3, n_turns=2),
            non_streamed,
        ]
        metrics = GenerativeMetrics.compile(
            _make_accumulator(
                successful, SCHEDULE_BASE_TIME, SCHEDULE_BASE_TIME + 100.0
            )
        )

        assert metrics.turns is not None
        assert [turn.turn_index for turn in metrics.turns] == [0, 1, 2]
        assert metrics.turns[2].request_totals.successful == 1
        assert metrics.turns[2].inter_token_latency_ms.successful.count == 0
        # Six streamed requests, each with 9 output tokens and so 8 gaps.
        aggregate_count = metrics.inter_token_latency_ms.successful.count
        assert aggregate_count == 6 * 8
        assert aggregate_count == sum(
            turn.inter_token_latency_ms.successful.count for turn in metrics.turns
        )


def _compile_with_confidence(
    confidence: float | None, count: int = 400
) -> GenerativeMetrics:
    """Compile metrics over a run of streaming requests at the given confidence.

    ## WRITTEN BY AI ##
    """
    requests = [
        _make_streamed_request(
            f"request-{index}",
            SCHEDULE_BASE_TIME + index * 0.01,
            0.05 + (index % 17) * 0.002,
            0.8 + (index % 13) * 0.02,
            12 + index % 7,
            100 + index % 23,
        )
        for index in range(count)
    ]
    accumulator = _make_accumulator(
        requests, SCHEDULE_BASE_TIME, SCHEDULE_BASE_TIME + count * 0.01 + 2.0
    )
    accumulator.config.confidence = confidence

    return GenerativeMetrics.compile(accumulator)


class TestReportedUncertainty:
    """Verify which compiled metrics carry confidence intervals."""

    # Recorded once per request, so each value is one observation.
    PER_REQUEST_METRICS = (
        "request_latency",
        "request_streaming_iterations_count",
        "prompt_token_count",
        "output_token_count",
        "total_token_count",
        "time_to_first_token_ms",
        "time_to_first_output_token_ms",
        "interactivity",
    )
    # Weighted by output tokens, or derived from event timings, so an interval
    # assuming interchangeable observations would not apply.
    EXCLUDED_METRICS = (
        "time_per_output_token_ms",
        "inter_token_latency_ms",
        "output_tokens_per_iteration",
        "requests_per_second",
        "request_concurrency",
        "output_tokens_per_second",
        "tokens_per_second",
    )

    @pytest.mark.smoke
    @pytest.mark.parametrize("metric_name", PER_REQUEST_METRICS)
    def test_per_request_metrics_report_intervals(self, metric_name: str):
        """
        Metrics recorded once per request carry mean and percentile intervals.

        ## WRITTEN BY AI ##
        """
        metrics = _compile_with_confidence(0.95)

        distribution = getattr(metrics, metric_name).successful
        assert distribution.mean_ci is not None
        assert (
            distribution.mean_ci.lower < distribution.mean < distribution.mean_ci.upper
        )
        assert distribution.percentile_cis is not None
        assert distribution.percentile_cis.p50 is not None

    @pytest.mark.sanity
    @pytest.mark.parametrize("metric_name", EXCLUDED_METRICS)
    def test_weighted_and_rate_metrics_report_no_intervals(self, metric_name: str):
        """
        Token-weighted and rate metrics are reported without intervals.

        Their reported mean is a ratio of totals rather than a mean over
        interchangeable per-request observations.

        ## WRITTEN BY AI ##
        """
        metrics = _compile_with_confidence(0.95)

        distribution = getattr(metrics, metric_name).successful
        assert distribution.mean_ci is None
        assert distribution.percentile_cis is None

    @pytest.mark.sanity
    def test_no_intervals_when_confidence_is_disabled(self):
        """
        Setting the confidence level to None reports every metric as before.

        ## WRITTEN BY AI ##
        """
        metrics = _compile_with_confidence(None)

        for metric_name in self.PER_REQUEST_METRICS:
            distribution = getattr(metrics, metric_name).successful
            assert distribution.mean_ci is None
            assert distribution.percentile_cis is None

    @pytest.mark.regression
    def test_confidence_level_widens_the_interval(self):
        """
        A higher confidence level produces a wider interval.

        ## WRITTEN BY AI ##
        """
        narrow = _compile_with_confidence(0.90).time_to_first_token_ms.successful
        wide = _compile_with_confidence(0.99).time_to_first_token_ms.successful

        assert narrow.mean_ci is not None
        assert wide.mean_ci is not None
        assert (wide.mean_ci.upper - wide.mean_ci.lower) > (
            narrow.mean_ci.upper - narrow.mean_ci.lower
        )

    @pytest.mark.regression
    def test_short_runs_report_no_upper_percentile_interval(self):
        """
        A run too short to bound p99 reports None rather than a false bound.

        With fewer than 368 requests the reported p99 is the slowest request in
        the run, which is the case this feature exists to make visible.

        ## WRITTEN BY AI ##
        """
        short = _compile_with_confidence(0.95, count=80).time_to_first_token_ms
        long_run = _compile_with_confidence(0.95, count=400).time_to_first_token_ms

        assert short.successful.percentile_cis is not None
        assert short.successful.percentile_cis.p50 is not None
        assert short.successful.percentile_cis.p99 is None
        assert long_run.successful.percentile_cis is not None
        assert long_run.successful.percentile_cis.p99 is not None


def _make_turn_stats(
    request_id: str,
    conversation_id: str,
    turn_index: int,
    request_start: float,
    first_token: float,
    request_end: float,
    prompt_tokens: int = 8,
    status: str = "completed",
) -> GenerativeRequestStats:
    """Build a streaming request placed at a given turn of a conversation.

    ## WRITTEN BY AI ##
    """
    timings = RequestTimings(
        resolve_start=request_start,
        resolve_end=request_end,
        request_start=request_start,
        request_end=request_end,
        first_token_iteration=first_token,
        last_token_iteration=request_end,
        token_iterations=9,
    )
    return GenerativeRequestStats(
        request_id=request_id,
        info=RequestInfo(
            request_id=request_id,
            conversation_id=conversation_id,
            turn_index=turn_index,
            status=status,
            timings=timings,
        ),
        input_metrics=UsageMetrics(text_tokens=prompt_tokens),
        output_metrics=UsageMetrics(text_tokens=9),
    )


def _make_conversations(
    n_conversations: int, n_turns: int
) -> list[GenerativeRequestStats]:
    """Build conversations whose first-token latency and prompt grow per turn.

    Turn ``t`` of every conversation has a first-token latency of
    ``100 * (t + 1)`` ms and a prompt of ``8 * (t + 1)`` tokens, so each
    turn position has a distinct, known mean.

    ## WRITTEN BY AI ##
    """
    stats: list[GenerativeRequestStats] = []
    for conv in range(n_conversations):
        for turn in range(n_turns):
            start = SCHEDULE_BASE_TIME + conv * 10.0 + turn * 2.0
            stats.append(
                _make_turn_stats(
                    request_id=f"c{conv}-t{turn}",
                    conversation_id=f"c{conv}",
                    turn_index=turn,
                    request_start=start,
                    first_token=start + 0.1 * (turn + 1),
                    request_end=start + 1.0,
                    prompt_tokens=8 * (turn + 1),
                )
            )
    return stats


def _compile_cached_conversations() -> GenerativeMetrics:
    """Compile four three-turn conversations whose turns reuse earlier turns.

    Turn ``t`` caches ``8 * t`` of its ``8 * (t + 1)`` prompt tokens. One
    more request at turn 1 reports no cached count.

    ## WRITTEN BY AI ##
    """
    successful = _make_conversations(n_conversations=4, n_turns=3)
    for req in successful:
        req.input_metrics.cached_tokens = 8 * req.info.turn_index
    unreported = _make_turn_stats(
        request_id="unreported",
        conversation_id="c9",
        turn_index=1,
        request_start=SCHEDULE_BASE_TIME + 50.0,
        first_token=SCHEDULE_BASE_TIME + 50.1,
        request_end=SCHEDULE_BASE_TIME + 51.0,
    )
    return GenerativeMetrics.compile(
        _make_accumulator(
            [*successful, unreported], SCHEDULE_BASE_TIME, SCHEDULE_BASE_TIME + 100.0
        )
    )


class TestTurnMetrics:
    """
    Verify per-turn-position distributions for multi-turn workloads.

    ## WRITTEN BY AI ##
    """

    @pytest.mark.smoke
    def test_compile_builds_distribution_from_samples(self):
        """
        SchedulerMetrics.compile summarizes recorded generation delays.

        ## WRITTEN BY AI ##
        """
        accumulator = _make_accumulator([], SCHEDULE_BASE_TIME, SCHEDULE_BASE_TIME + 10)

        metrics = SchedulerMetrics.compile(
            accumulator,
            SchedulerState(
                start_scheduling_time=SCHEDULE_BASE_TIME,
                generation_delay_samples=[0.1, 0.2, 0.3],
            ),
        )

        assert metrics.generation_delay.count == 3
        assert metrics.generation_delay.mean == pytest.approx(0.2)
        assert metrics.generation_delay.min == pytest.approx(0.1)
        assert metrics.generation_delay.max == pytest.approx(0.3)

    @pytest.mark.smoke
    def test_compile_empty_samples_has_zero_count(self):
        """
        Missing generation delay samples compile to an empty distribution.

        ## WRITTEN BY AI ##
        """
        accumulator = _make_accumulator([], SCHEDULE_BASE_TIME, SCHEDULE_BASE_TIME + 10)

        metrics = SchedulerMetrics.compile(
            accumulator, SchedulerState(start_scheduling_time=SCHEDULE_BASE_TIME)
        )

        assert metrics.generation_delay.count == 0
        assert metrics.generation_delay.mean == 0.0


class TestSchedulerMetricsWorkerLoopLag:
    """Compile worker event-loop lag histograms into a distribution summary."""

    @pytest.mark.sanity
    def test_compile_weights_lag_by_count(self):
        """Weight each lag by how many samples fell in its bucket.

        ## WRITTEN BY AI ##
        """
        accumulator = _make_accumulator([], SCHEDULE_BASE_TIME, SCHEDULE_BASE_TIME + 10)

        metrics = SchedulerMetrics.compile(
            accumulator,
            SchedulerState(
                start_scheduling_time=SCHEDULE_BASE_TIME,
                worker_loop_lag_samples=[(0.001, 3.0), (0.01, 1.0)],
            ),
        )

        assert metrics.worker_loop_lag.count == 4
        assert metrics.worker_loop_lag.mean == pytest.approx(0.00325)
        assert metrics.worker_loop_lag.max == pytest.approx(0.01)

    @pytest.mark.smoke
    def test_worker_loop_lag_is_optional_for_existing_reports(self):
        """Validate scheduler metrics written before loop lag was recorded.

        ## WRITTEN BY AI ##
        """
        accumulator = _make_accumulator([], SCHEDULE_BASE_TIME, SCHEDULE_BASE_TIME + 10)
        payload = SchedulerMetrics.compile(
            accumulator, SchedulerState(start_scheduling_time=SCHEDULE_BASE_TIME)
        ).model_dump()
        del payload["worker_loop_lag"]

        assert SchedulerMetrics.model_validate(payload).worker_loop_lag.count == 0
