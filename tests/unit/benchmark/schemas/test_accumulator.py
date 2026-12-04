from __future__ import annotations

from unittest.mock import Mock

import pytest

from guidellm.benchmark.schemas.accumulator import GenerativeRequestsAccumulator
from guidellm.schemas import (
    GenerationRequest,
    GenerationResponse,
    GenerativeRequestStats,
    RequestInfo,
    UsageMetrics,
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


def _record(
    acc: GenerativeRequestsAccumulator,
    request_id: str,
    usage_tokens: int | None,
    prefer_response_metrics: bool = True,
) -> None:
    """Record one completed response whose request targets 30 output tokens."""
    request = GenerationRequest(
        request_id=request_id, output_metrics=UsageMetrics(text_tokens=30)
    )
    info = RequestInfo(request_id=request_id, status="completed")
    info.timings.request_start = 0.0
    info.timings.request_end = 1.0
    info.timings.resolve_end = 1.0
    response = GenerationResponse(
        request_id=request_id,
        request_args=None,
        text="three four",
        reasoning_text="one two ",
        output_metrics=UsageMetrics(text_tokens=usage_tokens),
    )
    acc.update_estimate(response, request, info, prefer_response_metrics)


def _counting_accumulator(**kwargs) -> tuple[GenerativeRequestsAccumulator, Mock]:
    acc = GenerativeRequestsAccumulator(**kwargs)
    counter = Mock(side_effect=lambda texts: [len(text.split()) for text in texts])
    acc.set_output_token_counter(counter)
    return acc, counter


class TestCountMissingOutputTokens:
    """
    Tests for counting output tokens of responses that arrive without usage.

    ## WRITTEN BY AI ##
    """

    @pytest.mark.sanity
    def test_counts_text_instead_of_target_when_usage_missing(self):
        """
        Without usage the stats start at the request target; counting replaces
        it with the token count of the reasoning and response text.

        ## WRITTEN BY AI ##
        """
        acc, _ = _counting_accumulator()
        _record(acc, "req-1", usage_tokens=None)
        assert acc.requests_stats[0].output_tokens == 30

        acc.count_missing_output_tokens()

        assert acc.requests_stats[0].output_tokens == 4

    @pytest.mark.sanity
    def test_counts_after_sampling_cleared_the_output(self):
        """
        The text is kept for counting even when sampling clears the output.

        ## WRITTEN BY AI ##
        """
        acc, _ = _counting_accumulator(sample_size=0)
        _record(acc, "req-1", usage_tokens=None)
        assert acc.requests_stats[0].output is None

        acc.count_missing_output_tokens()

        assert acc.requests_stats[0].output_tokens == 4

    @pytest.mark.sanity
    def test_server_usage_is_left_alone(self):
        """
        Responses that report usage are neither kept nor recounted.

        ## WRITTEN BY AI ##
        """
        acc, counter = _counting_accumulator()
        _record(acc, "req-1", usage_tokens=7)

        acc.count_missing_output_tokens()

        counter.assert_not_called()
        assert acc.requests_stats[0].output_tokens == 7

    @pytest.mark.sanity
    def test_preferring_request_metrics_keeps_the_request_count(self):
        """
        With prefer_response_metrics=False the request's count stands, so the
        response text is not counted.

        ## WRITTEN BY AI ##
        """
        acc, counter = _counting_accumulator()
        _record(acc, "req-1", usage_tokens=None, prefer_response_metrics=False)

        acc.count_missing_output_tokens()

        counter.assert_not_called()
        assert acc.requests_stats[0].output_tokens == 30

    @pytest.mark.sanity
    def test_without_a_counter_no_text_is_kept(self):
        """
        Without a counter (e.g. the tokenizer failed to load) nothing is kept,
        and the request target stays.

        ## WRITTEN BY AI ##
        """
        acc = GenerativeRequestsAccumulator(sample_size=0)
        _record(acc, "req-1", usage_tokens=None)

        acc.count_missing_output_tokens()

        assert acc.requests_stats[0].output_tokens == 30
        assert acc._uncounted_outputs == []

    @pytest.mark.sanity
    def test_kept_text_is_counted_once_it_exceeds_the_limit(self, monkeypatch):
        """
        Kept text is bounded: past the limit it is counted on the spot and
        released, and the final count covers the rest. Each response keeps 18
        characters, so the third one crosses a 40-character limit.

        ## WRITTEN BY AI ##
        """
        monkeypatch.setattr(
            GenerativeRequestsAccumulator, "max_uncounted_characters", 40
        )
        acc, counter = _counting_accumulator(sample_size=0)

        _record(acc, "req-1", usage_tokens=None)
        _record(acc, "req-2", usage_tokens=None)
        assert counter.call_count == 0
        _record(acc, "req-3", usage_tokens=None)
        assert counter.call_count == 1
        assert len(counter.call_args.args[0]) == 3
        assert acc._uncounted_outputs == []

        _record(acc, "req-4", usage_tokens=None)
        acc.count_missing_output_tokens()

        assert [s.output_tokens for s in acc.requests_stats] == [4, 4, 4, 4]

    @pytest.mark.sanity
    def test_counting_error_keeps_the_request_count_and_stops_counting(self):
        """
        If the tokenizer raises while counting, the benchmark goes on: the
        responses not counted yet keep the request target and counting stops.

        ## WRITTEN BY AI ##
        """
        acc = GenerativeRequestsAccumulator()
        counter = Mock(side_effect=RuntimeError("tokenizer broke"))
        acc.set_output_token_counter(counter)
        _record(acc, "req-1", usage_tokens=None)
        _record(acc, "req-2", usage_tokens=None)

        acc.count_missing_output_tokens()
        _record(acc, "req-3", usage_tokens=None)
        acc.count_missing_output_tokens()

        assert counter.call_count == 1
        assert [s.output_tokens for s in acc.requests_stats] == [30, 30, 30]
        assert acc._uncounted_outputs == []
