"""Numerical and availability contracts for runtime speculative definitions."""

from __future__ import annotations

import pytest

from guidellm.benchmark.metrics import speculative
from guidellm.benchmark.metrics.speculative import speculative_metric_definitions
from guidellm.schemas import (
    DistributionMetric,
    FloatMetric,
    GenerativeRequestStats,
    MetricFilter,
    UsageMetrics,
    VLLMRequestMetrics,
)
from guidellm.utils.metrics import metric_key, validate_metric_identity
from tests.unit.benchmark.schemas.test_metrics import (
    _make_scheduled_stats,
    _phase_stats,
    _speculative_stats,
)


def _compile(requests):
    # Delaying callbacks also checks that loop variables were bound correctly.
    definitions = list(speculative_metric_definitions(requests))
    entries = {}
    for definition in definitions:
        assert definition.key not in entries
        value = definition.compute()
        validate_metric_identity(definition.key, value)
        entries[definition.key] = value
    return entries


def _pair(entries, family, phase=None, position=None):
    filters = []
    if phase is not None:
        filters.append(MetricFilter(key="generation_phase", value=phase))
    if position is not None:
        filters.append(MetricFilter(key="draft_position", value=str(position)))
    distribution = entries[metric_key(f"speculative_decoding.{family}", filters)]
    pooled = entries[metric_key(f"speculative_decoding.pooled_{family}", filters)]
    assert isinstance(distribution, DistributionMetric)
    assert pooled is None or isinstance(pooled, FloatMetric)
    return distribution, pooled.value if pooled is not None else None


def _step(entries, family, phase=None):
    filters = (
        [MetricFilter(key="generation_phase", value=phase)] if phase is not None else []
    )
    distribution = entries[
        metric_key(f"speculative_decoding.per_step_{family}", filters)
    ]
    assert isinstance(distribution, DistributionMetric)
    return distribution


@pytest.mark.regression
def test_step_length_from_summary_histograms():
    """Histogram frequencies weight individual steps rather than request averages.

    ## WRITTEN BY AI ##
    """
    entries = _compile(
        [
            _speculative_stats("short", 2, 2, 4, [1, 0, 1]),
            _speculative_stats("long", 8, 0, 16, [8, 0]),
            _speculative_stats("no-histogram", 100, 100, 200, None),
        ]
    )
    length = _step(entries, "acceptance_length")
    assert length.count == 10
    assert length.mean == pytest.approx(1.2)
    assert length.total_sum == pytest.approx(12)
    assert length.variance == pytest.approx(0.36)
    assert (length.min, length.max, length.median, length.mode) == (1, 3, 1, 1)
    assert length.percentiles.p90 == 1
    assert length.percentiles.p95 == 3
    assert length.units == "tokens/step"
    assert length.mean_ci is None
    assert length.percentile_cis is None
    assert "speculative_decoding.per_step_acceptance_rate" not in entries


@pytest.mark.regression
@pytest.mark.parametrize("detailed", [False, True])
def test_step_histograms_remain_compressed(mocker, detailed):
    """Large step populations retain compressed acceptance and verification summaries.

    ## WRITTEN BY AI ##
    """
    summarize = mocker.spy(speculative.DistributionSummary, "from_values")
    request = _speculative_stats("large", 100_000, 200_000, 400_000, [0, 0, 100_000])
    raw = request.response_metrics.speculative_decoding
    raw.num_verified_draft_tokens = 300_000
    if detailed:
        raw.per_step_accepted = [2] * 100_000
        raw.per_step_drafted = [4] * 100_000
        raw.per_step_verified = [3] * 100_000
    entries = _compile([request])
    length = _step(entries, "acceptance_length")
    assert length.count == 100_000
    assert length.mean == length.min == length.max == 3
    assert length.variance == 0
    assert _pair(entries, "verification_length")[1] == 3
    if detailed:
        verified = _step(entries, "verification_length")
        assert verified.count == 100_000
        assert verified.mean == verified.min == verified.max == 3
        assert verified.variance == 0
    assert all(len(call.args[0]) <= 4 for call in summarize.call_args_list)


@pytest.mark.regression
@pytest.mark.parametrize("summary", [True, False])
def test_step_metrics_without_phase_usage(summary):
    """Detailed counters give overall step distributions without phase information.

    ## WRITTEN BY AI ##
    """
    request = _detailed_request(reasoning=None, output=None)
    if not summary:
        raw = request.response_metrics.speculative_decoding
        raw.num_spec_steps = raw.num_accepted_draft_tokens = raw.num_draft_tokens = None
        raw.acceptance_histogram = None
    before = request.model_dump()
    entries = _compile([request])
    length = _step(entries, "acceptance_length")
    assert length.count == 4
    assert length.mean == 2.5
    assert length.variance == 1.25
    assert length.percentiles.p50 == 2
    assert length.percentiles.p95 == 4
    rate = _step(entries, "acceptance_rate")
    assert rate.count == 4
    assert rate.mean == pytest.approx((200 / 3 + 0 + 50 + 100) / 4)
    assert rate.mean != pytest.approx(100 * 6 / 9)
    assert (rate.min, rate.max, rate.median) == (0, 100, 50)
    assert rate.units == "%"
    assert rate.mean_ci is None
    assert rate.percentile_cis is None
    assert all("generation_phase=" not in key for key in entries)
    assert request.model_dump() == before
    restored = GenerativeRequestStats.model_validate_json(request.model_dump_json())
    assert _compile([restored]) == entries


@pytest.mark.regression
def test_step_phase_distributions():
    """Phase distributions partition steps and retain their individual variability.

    ## WRITTEN BY AI ##
    """
    entries = _compile([_detailed_request()])
    reasoning = _step(entries, "acceptance_length", phase="reasoning")
    content = _step(entries, "acceptance_length", phase="content")
    overall = _step(entries, "acceptance_length")
    assert reasoning.count == 3
    assert reasoning.mean == 2
    assert reasoning.variance == pytest.approx(2 / 3)
    assert content.count == 1
    assert content.mean == 4
    assert reasoning.count + content.count == overall.count
    assert reasoning.total_sum + content.total_sum == overall.total_sum
    rate = _step(entries, "acceptance_rate", phase="reasoning")
    assert rate.count == 3
    assert rate.mean == pytest.approx((200 / 3 + 0 + 50) / 3)
    assert _step(entries, "acceptance_rate", phase="content").mean == 100
    assert [(f.key, f.value) for f in rate.filters] == [
        ("generation_phase", "reasoning")
    ]


@pytest.mark.regression
@pytest.mark.parametrize("drafted", [[0, 2, 1], [0, 0, 0], []])
def test_step_zero_denominators_and_empty_phases(drafted):
    """Zero-draft steps count toward length but cannot supply acceptance rates.

    ## WRITTEN BY AI ##
    """
    accepted = [int(value == 1) for value in drafted]
    entries = _compile(
        [_phase_stats("zero", accepted, drafted, 0, len(drafted) + sum(accepted) + 1)]
    )
    length = _step(entries, "acceptance_length")
    rate = _step(entries, "acceptance_rate")
    assert length.count == len(drafted)
    assert length.total_sum == len(drafted) + sum(accepted)
    assert rate.count == sum(value > 0 for value in drafted)
    assert rate.mean == (50 if any(drafted) else 0)
    for family in ("acceptance_length", "acceptance_rate"):
        assert _step(entries, family, phase="reasoning").count == 0
        assert (
            _step(entries, family, phase="content").count
            == _step(entries, family).count
        )


@pytest.mark.regression
def test_pooling_and_equal_request_means():
    """Unequal request exposures distinguish pooled ratios from request means.

    ## WRITTEN BY AI ##
    """
    entries = _compile(
        [
            _speculative_stats("a", 2, 2, 4, [1, 0, 1]),
            _speculative_stats("b", 8, 0, 16, [8, 0]),
        ]
    )
    length, pooled = _pair(entries, "acceptance_length")
    assert pooled == pytest.approx(1.2)
    assert length.mean == 1.5
    assert length.units == "tokens/step"
    rate, pooled = _pair(entries, "acceptance_rate")
    assert pooled == 10
    assert rate.mean == 25
    assert rate.units == "%"
    for position in (1, 2):
        cumulative, pooled = _pair(entries, "cumulative_acceptance", position=position)
        assert pooled == pytest.approx(0.1)
        assert cumulative.mean == 0.25
        assert cumulative.count == 2
        assert cumulative.units == "ratio"
    conditional, pooled = _pair(entries, "conditional_acceptance", position=2)
    assert pooled == 1
    assert conditional.mean == 1
    assert conditional.count == 1
    assert _pair(entries, "conditional_acceptance", position=1)[1] == pytest.approx(0.1)
    assert all(
        value.mean_ci is None
        for value in entries.values()
        if isinstance(value, DistributionMetric)
    )
    assert len(entries) == 13


@pytest.mark.regression
def test_conditional_weighting():
    """Conditional pooling weights requests by the preceding acceptance tail.

    ## WRITTEN BY AI ##
    """
    entries = _compile(
        [
            _speculative_stats("a", 2, 2, 4, [1, 0, 1]),
            _speculative_stats("b", 10, 8, 20, [2, 8, 0]),
        ]
    )
    conditional, pooled = _pair(entries, "conditional_acceptance", position=2)
    assert pooled == pytest.approx(1 / 9)
    assert conditional.mean == 0.5
    assert conditional.count == 2
    assert conditional.units == "ratio"


@pytest.mark.regression
def test_metric_specific_populations():
    """Missing inputs cannot contribute unmatched denominators or histogram samples.

    ## WRITTEN BY AI ##
    """
    valid = _speculative_stats("valid", 2, 2, 4, [1, 0, 1, 0])
    no_histogram = _speculative_stats("no-histogram", 100, 100, 100, None)
    no_accepted = _speculative_stats("no-accepted", 1000, 0, 1000, None)
    no_accepted.response_metrics.speculative_decoding.num_accepted_draft_tokens = None
    zero = _speculative_stats("zero", 0, 0, 0, [0, 0, 0, 0])
    missing = _make_scheduled_stats("missing", 11, 11, 12)
    entries = _compile([valid, no_histogram, no_accepted, zero, missing])
    assert _pair(entries, "acceptance_length")[1] == 2
    rate, pooled = _pair(entries, "acceptance_rate")
    assert pooled == pytest.approx(100 * 102 / 104)
    assert rate.count == 2
    cumulative, pooled = _pair(entries, "cumulative_acceptance", position=1)
    assert pooled == 0.5
    assert cumulative.count == 1
    assert _pair(entries, "cumulative_acceptance", position=3)[1] == 0
    assert _pair(entries, "conditional_acceptance", position=3)[1] == 0
    assert not _compile([missing])
    assert not _compile([])


@pytest.mark.regression
def test_histogram_and_scalar_measurements_are_independent():
    """Trust supplied histograms without reconciling their accepted totals.

    ## WRITTEN BY AI ##
    """
    entries = _compile([_speculative_stats("invalid", 2, 2, 4, [2, 0, 0])])
    assert _pair(entries, "acceptance_rate")[1] == 50
    assert _pair(entries, "acceptance_length")[1] == 2
    assert _step(entries, "acceptance_length").mean == 1
    assert _pair(entries, "cumulative_acceptance", position=1)[1] == 0


@pytest.mark.regression
def test_phase_populations_and_single_interpretation(mocker):
    """Keep independent phase populations, shared interpretation, and ordered filters.

    ## WRITTEN BY AI ##
    """
    requests = [
        _phase_stats("a", [2, 0], [2, 2], 4, 5),
        _phase_stats("b", [0, 0, 0], [2, 2, 2], 4, 4),
        _phase_stats("c", [1], [1], 0, 3),
        _speculative_stats("summary", 100, 100, 100, [0, 100]),
        _phase_stats("unknown", [1], [1], None, 3),
    ]
    interpret = mocker.spy(speculative, "_request_counts")
    entries = _compile(requests)
    assert interpret.call_count == len(requests)
    step_length = _step(entries, "acceptance_length")
    assert step_length.count == 107
    assert step_length.mean == pytest.approx(211 / 107)
    step_rate = _step(entries, "acceptance_rate")
    assert step_rate.count == 7
    assert step_rate.mean == pytest.approx(300 / 7)
    assert _step(entries, "acceptance_rate", phase="reasoning").count == 4
    assert _step(entries, "acceptance_rate", phase="reasoning").mean == 25
    assert _step(entries, "acceptance_rate", phase="content").count == 2
    assert _step(entries, "acceptance_rate", phase="content").mean == 50
    length, pooled = _pair(entries, "acceptance_length", phase="reasoning")
    assert pooled == 1.5
    assert length.mean == 2
    rate, pooled = _pair(entries, "acceptance_rate", phase="reasoning")
    assert pooled == 25
    assert rate.mean == 50
    assert rate.count == 2
    cumulative, pooled = _pair(
        entries, "cumulative_acceptance", phase="reasoning", position=2
    )
    assert pooled == 0.25
    assert cumulative.mean == 0.5
    assert [(f.key, f.value) for f in cumulative.filters] == [
        ("generation_phase", "reasoning"),
        ("draft_position", "2"),
    ]
    conditional, pooled = _pair(
        entries, "conditional_acceptance", phase="reasoning", position=2
    )
    assert pooled == 1
    assert conditional.count == 1
    assert _pair(entries, "acceptance_length", phase="content")[1] == 1.5
    rate, pooled = _pair(entries, "acceptance_rate", phase="content")
    assert pooled == pytest.approx(100 / 3)
    assert rate.mean == 50
    assert rate.count == 2
    assert _pair(entries, "cumulative_acceptance", phase="content", position=2)[1] == 0
    assert _pair(entries, "conditional_acceptance", phase="content", position=2)[1] == 0


@pytest.mark.regression
def test_zero_steps_and_detailed_only_phase_availability():
    """Distinguish unavailable groups, attributable empty phases, and measured zero.

    ## WRITTEN BY AI ##
    """
    entries = _compile([_speculative_stats("zero", 0, 0, 0, [0, 0, 0])])
    assert len(entries) == 13
    for value in entries.values():
        assert value is None or (value.count == 0 and value.mean == 0)
    detailed = _phase_stats("detailed", [0, 0], [2, 2], 0, 3)
    raw = detailed.response_metrics.speculative_decoding
    raw.num_spec_steps = raw.num_accepted_draft_tokens = raw.num_draft_tokens = None
    raw.acceptance_histogram = None
    entries = _compile([detailed])
    assert len(entries) == 34  # Existing entries plus two step metrics per group.
    assert _pair(entries, "acceptance_length")[1] is None
    empty, pooled = _pair(entries, "acceptance_length", phase="reasoning")
    assert empty.count == 0
    assert pooled is None
    assert _pair(entries, "acceptance_rate", phase="content")[1] == 0
    empty, pooled = _pair(
        entries, "conditional_acceptance", phase="content", position=2
    )
    assert empty.count == 0
    assert pooled is None


def _raw_request(metrics, *, reasoning=None, output=None):
    """Build request statistics with raw response data and optional phase usage."""
    request = _make_scheduled_stats("raw", 11, 11, 12)
    request.response_metrics = (
        VLLMRequestMetrics.model_validate(metrics) if metrics is not None else None
    )
    request.output_metrics = UsageMetrics(
        text_tokens=output, reasoning_tokens=reasoning
    )
    return request


def _detailed_request(*, reasoning=6, output=11, **overrides):
    """Four steps at reconstructed zero-based starts 1, 4, 5, and 7."""
    return _raw_request(
        {
            "speculative_decoding": {
                "num_spec_steps": 4,
                "num_accepted_draft_tokens": 6,
                "num_draft_tokens": 9,
                "num_spec_tokens": 3,
                "acceptance_histogram": [1, 1, 1, 1],
                "per_step_accepted": [2, 0, 1, 3],
                "per_step_drafted": [3, 1, 2, 3],
                **overrides,
            }
        },
        reasoning=reasoning,
        output=output,
    )


@pytest.mark.smoke
def test_vllm_histogram_semantics_and_raw_replay():
    """Compile the upstream example directly without changing captured counters.

    ## WRITTEN BY AI ##
    """
    raw = {
        "num_spec_steps": 43,
        "num_accepted_draft_tokens": 10,
        "num_draft_tokens": 129,
        "acceptance_histogram": [39, 1, 0, 3],
        "mean_acceptance_length": 999,
        "draft_acceptance_rate": 999,
    }
    request = _raw_request({"speculative_decoding": raw})
    before = request.response_metrics.model_dump()
    entries = _compile([request])
    assert _pair(entries, "acceptance_length")[1] == pytest.approx(1 + 10 / 43)
    assert _pair(entries, "acceptance_rate")[1] == pytest.approx(1000 / 129)
    for position, cumulative, conditional in (
        (1, 4 / 43, 4 / 43),
        (2, 3 / 43, 0.75),
        (3, 3 / 43, 1),
    ):
        assert _pair(entries, "cumulative_acceptance", position=position)[
            1
        ] == pytest.approx(cumulative)
        assert _pair(entries, "conditional_acceptance", position=position)[
            1
        ] == pytest.approx(conditional)
    # A wider empty request establishes positions beyond the shorter histogram.
    wide = _speculative_stats("wide", 0, 0, 0, [0] * 6)
    extended = _compile([request, wide])
    assert _pair(extended, "cumulative_acceptance", position=4)[1] == 0
    assert _pair(extended, "conditional_acceptance", position=4)[1] == 0
    empty, pooled = _pair(extended, "conditional_acceptance", position=5)
    assert pooled is None
    assert empty.count == 0
    assert request.response_metrics.model_dump() == before
    restored = GenerativeRequestStats.model_validate_json(request.model_dump_json())
    assert _compile([restored]) == entries


@pytest.mark.regression
@pytest.mark.parametrize(
    "raw",
    [
        None,
        {},
        {"queue_time_ms": 0},
        {"speculative_decoding": {}},
        {"speculative_decoding": None},
    ],
)
def test_missing_payload(raw):
    """Timing-only and unsupported payloads cannot create speculative entries.

    ## WRITTEN BY AI ##
    """
    assert not _compile([_raw_request(raw)])


@pytest.mark.regression
@pytest.mark.parametrize("histogram", [[], [1, 0], [0, 2]])
def test_inconsistent_histograms_preserve_scalar_ratios(histogram):
    """Use histogram frequencies even when they differ from supplied totals.

    ## WRITTEN BY AI ##
    """
    entries = _compile([_speculative_stats("invalid", 2, 0, 4, histogram)])
    assert _step(entries, "acceptance_length").count == sum(histogram)
    assert _pair(entries, "acceptance_length")[1] == 1
    assert _pair(entries, "acceptance_rate")[1] == 0


@pytest.mark.sanity
@pytest.mark.parametrize("steps", [0, 2])
def test_zero_denominators_and_unreachable_positions(steps):
    """Keep measured zero separate from undefined ratios and empty distributions.

    ## WRITTEN BY AI ##
    """
    entries = _compile([_speculative_stats("zero", steps, 0, 0, [steps, 0, 0])])
    assert _pair(entries, "acceptance_length")[1] == (1 if steps else None)
    assert _pair(entries, "acceptance_rate")[1] is None
    for position in (1, 2):
        assert _pair(entries, "cumulative_acceptance", position=position)[1] == (
            0 if steps else None
        )
    assert _pair(entries, "conditional_acceptance", position=1)[1] == (
        0 if steps else None
    )
    assert _pair(entries, "conditional_acceptance", position=2)[1] is None


@pytest.mark.regression
@pytest.mark.parametrize(("steps", "drafted"), [(0, 4), (2, 1)])
def test_server_accepted_counters_are_not_reconciled(steps, drafted):
    """Trust server counters while keeping division by zero undefined.

    ## WRITTEN BY AI ##
    """
    entries = _compile([_speculative_stats("invalid", steps, 2, drafted, None)])
    assert _pair(entries, "acceptance_rate")[1] == 200 / drafted
    assert _pair(entries, "acceptance_length")[1] == (1 + 2 / steps if steps else None)


@pytest.mark.regression
def test_phase_acceptance_preserves_raw_metrics_and_replay():
    """Crossing steps contribute wholly to their starting phase in final entries.

    ## WRITTEN BY AI ##
    """
    request = _detailed_request()
    before = request.response_metrics.model_dump()
    entries = _compile([request])
    assert _pair(entries, "acceptance_length", phase="reasoning")[1] == 2
    assert _pair(entries, "acceptance_rate", phase="reasoning")[1] == 50
    assert _pair(entries, "acceptance_length", phase="content")[1] == 4
    assert _pair(entries, "acceptance_rate", phase="content")[1] == 100
    for position, cumulative, conditional in (
        (1, 2 / 3, 2 / 3),
        (2, 1 / 3, 0.5),
        (3, 0, 0),
    ):
        assert _pair(
            entries, "cumulative_acceptance", phase="reasoning", position=position
        )[1] == pytest.approx(cumulative)
        assert _pair(
            entries, "conditional_acceptance", phase="reasoning", position=position
        )[1] == pytest.approx(conditional)
        assert (
            _pair(entries, "cumulative_acceptance", phase="content", position=position)[
                1
            ]
            == 1
        )
        assert (
            _pair(
                entries, "conditional_acceptance", phase="content", position=position
            )[1]
            == 1
        )
    assert request.response_metrics.model_dump() == before
    restored = GenerativeRequestStats.model_validate_json(request.model_dump_json())
    assert _compile([restored]) == entries


@pytest.mark.regression
@pytest.mark.parametrize(
    ("reasoning", "reasoning_length", "content_length"),
    [
        (0, None, 2.5),
        (1, None, 2.5),
        (2, 3, 7 / 3),
        (3, 3, 7 / 3),
        (4, 3, 7 / 3),
        (5, 2, 3),
        (6, 2, 4),
        (7, 2, 4),
        (11, 2.5, None),
        (12, 2.5, None),
    ],
)
def test_phase_boundaries(reasoning, reasoning_length, content_length):
    """Account for prefill and boundaries inside drafts, at bonuses, and at steps.

    ## WRITTEN BY AI ##
    """
    entries = _compile([_detailed_request(reasoning=reasoning)])
    for phase, expected in (
        ("reasoning", reasoning_length),
        ("content", content_length),
    ):
        length, pooled = _pair(entries, "acceptance_length", phase=phase)
        if expected is None:
            assert pooled is None
            assert length.count == 0
            assert _pair(entries, "acceptance_rate", phase=phase)[1] is None
            for position in range(1, 4):
                assert (
                    _pair(
                        entries, "cumulative_acceptance", phase=phase, position=position
                    )[1]
                    is None
                )
                assert (
                    _pair(
                        entries,
                        "conditional_acceptance",
                        phase=phase,
                        position=position,
                    )[1]
                    is None
                )
        else:
            assert pooled == pytest.approx(expected)


@pytest.mark.regression
def test_phase_terminal_truncation_and_optional_summary():
    """Detailed counters preserve phase results even when summary counters are absent.

    ## WRITTEN BY AI ##
    """
    full = _compile([_detailed_request()])
    assert _compile([_detailed_request(output=9)]) == full
    details_only = _compile(
        [
            _detailed_request(
                num_spec_steps=None,
                num_accepted_draft_tokens=None,
                num_draft_tokens=None,
                acceptance_histogram=None,
                num_spec_tokens=None,
            )
        ]
    )
    assert _pair(details_only, "acceptance_length")[1] is None
    for key, value in full.items():
        if "[generation_phase=" in key:
            assert details_only[key] == value


@pytest.mark.regression
@pytest.mark.parametrize(
    "overrides",
    [
        {"per_step_accepted": [2, 0, 1, 4]},
        {"per_step_drafted": [3, 0, 2, 3]},
        {"per_step_accepted": [1, 1, 1, 3]},
        {"num_spec_steps": 5},
        {"num_accepted_draft_tokens": 5},
        {"num_draft_tokens": 10},
        {"num_spec_tokens": 2},
        {"acceptance_histogram": []},
        {"acceptance_histogram": [0, 3, 0, 1]},
    ],
)
def test_detailed_measurements_are_not_reconciled(overrides):
    """Trust detailed measurements independently of summary and configured width.

    ## WRITTEN BY AI ##
    """
    overall = _compile([_detailed_request(reasoning=None, **overrides)])
    phased = _compile([_detailed_request(**overrides)])
    for key, value in overall.items():
        assert phased[key] == value
    assert _pair(phased, "acceptance_length")[1] is not None
    assert _pair(phased, "acceptance_rate")[1] is not None
    assert _step(phased, "acceptance_rate").count == (
        3 if overrides.get("per_step_drafted") == [3, 0, 2, 3] else 4
    )
    assert (
        sum(
            _step(phased, "acceptance_length", phase=phase).count
            for phase in ("reasoning", "content")
        )
        == 4
    )


@pytest.mark.regression
@pytest.mark.parametrize(
    "overrides",
    [
        {"per_step_drafted": [2, 2]},
        {"per_step_verified": [1]},
        {"per_step_accepted": [1]},
        {"per_step_accepted": None, "per_step_verified": []},
    ],
)
def test_misaligned_steps_preserve_summary_and_raw_response(overrides):
    """Skip inconsistent details without affecting another request in the same run.

    ## WRITTEN BY AI ##
    """
    valid = _detailed_request()
    mismatched = _detailed_request(**overrides)
    original = mismatched.response_metrics.model_dump()
    summary = _detailed_request(per_step_accepted=None, per_step_drafted=None)
    with pytest.warns(UserWarning, match="mismatched lengths"):
        entries = _compile([valid, mismatched])
    assert entries == _compile([valid, summary])
    assert mismatched.response_metrics.model_dump() == original


@pytest.mark.regression
@pytest.mark.parametrize("field", ["per_step_accepted", "per_step_drafted"])
def test_missing_details_preserve_available_metrics(field):
    """Missing arrays only omit computations that require their inputs.

    ## WRITTEN BY AI ##
    """
    entries = _compile([_detailed_request(**{field: None})])
    assert _pair(entries, "acceptance_rate")[1] == pytest.approx(200 / 3)
    assert "speculative_decoding.per_step_acceptance_rate" not in entries
    assert _step(entries, "acceptance_length").count == 4
    if field == "per_step_accepted":
        assert all("generation_phase=" not in key for key in entries)
    else:
        assert _pair(entries, "acceptance_length", phase="reasoning")[1] == 2


@pytest.mark.regression
@pytest.mark.parametrize(("reasoning", "output"), [(None, 11), (6, None)])
def test_unavailable_phase_usage(reasoning, output):
    """Missing usage never becomes an inferred zero reasoning count.

    ## WRITTEN BY AI ##
    """
    request = _detailed_request(reasoning=reasoning, output=output)
    entries = _compile([request])
    assert all("generation_phase=" not in key for key in entries)
    assert _pair(entries, "acceptance_length")[1] == 2.5
    assert _step(entries, "acceptance_length").count == 4
    assert _step(entries, "acceptance_rate").count == 4


@pytest.mark.sanity
@pytest.mark.parametrize("steps", [0, 2])
def test_phase_zero_acceptance(steps):
    """Empty phases remain undefined while accepted zero drafts remain measured zeros.

    ## WRITTEN BY AI ##
    """
    entries = _compile(
        [
            _detailed_request(
                reasoning=0,
                output=steps + 1,
                num_spec_steps=steps,
                num_accepted_draft_tokens=0,
                num_draft_tokens=steps,
                acceptance_histogram=[steps, 0, 0, 0],
                per_step_accepted=[0] * steps,
                per_step_drafted=[1] * steps,
            )
        ]
    )
    assert _pair(entries, "acceptance_rate", phase="content")[1] == (
        0 if steps else None
    )
    assert _pair(entries, "acceptance_length", phase="content")[1] == (
        1 if steps else None
    )
    assert _pair(entries, "cumulative_acceptance", phase="content", position=1)[1] == (
        0 if steps else None
    )
    assert (
        _pair(entries, "conditional_acceptance", phase="content", position=2)[1] is None
    )


@pytest.mark.regression
def test_terminal_truncation_and_boundary_crossing_keep_whole_steps():
    """Step-start attribution and full counters survive a short emitted completion.

    ## WRITTEN BY AI ##
    """
    entries = _compile([_phase_stats("truncated", [2], [2], 2, 2)])
    assert len(entries) == 42
    assert _pair(entries, "acceptance_length")[1] == 3
    assert _pair(entries, "acceptance_length", phase="reasoning")[1] == 3
    empty, pooled = _pair(entries, "acceptance_length", phase="content")
    assert empty.count == 0
    assert pooled is None
    assert _step(entries, "acceptance_length", phase="reasoning").mean == 3
    assert _step(entries, "acceptance_rate", phase="reasoning").mean == 100
    assert _step(entries, "acceptance_length", phase="content").count == 0


@pytest.mark.regression
def test_verified_summary_pooling_and_matched_populations():
    """Adaptive verification distinguishes both rates and each weighting scheme.

    ## WRITTEN BY AI ##
    """
    first = _raw_request(
        {
            "speculative_decoding": {
                "num_spec_steps": 1,
                "num_accepted_draft_tokens": 6,
                "num_draft_tokens": 16,
                "num_verified_draft_tokens": 8,
            }
        }
    )
    second = _raw_request(
        {
            "speculative_decoding": {
                "num_spec_steps": 3,
                "num_accepted_draft_tokens": 1,
                "num_draft_tokens": 6,
                "num_verified_draft_tokens": 2,
            }
        }
    )
    example = _compile([first])
    assert _pair(example, "acceptance_rate")[1] == 37.5
    assert _pair(example, "verified_acceptance_rate")[1] == 75
    assert _pair(example, "verification_length")[1] == 8
    assert "speculative_decoding.per_step_verification_length" not in example

    legacy = _speculative_stats("legacy", 100, 100, 200, None)
    missing_accepted = _raw_request(
        {"speculative_decoding": {"num_verified_draft_tokens": 1000}}
    )
    missing_verified = _raw_request(
        {
            "speculative_decoding": {
                "num_accepted_draft_tokens": 1000,
                "num_spec_steps": 1000,
            }
        }
    )
    entries = _compile([first, second, legacy, missing_accepted, missing_verified])
    rate, pooled_rate = _pair(entries, "verified_acceptance_rate")
    assert rate.count == 2
    assert rate.mean == 62.5
    assert pooled_rate == 70
    assert rate.units == "%"
    length, pooled_length = _pair(entries, "verification_length")
    assert length.count == 2
    assert length.mean == pytest.approx(13 / 3)
    assert pooled_length == 2.5
    assert length.units == "tokens/step"
    assert not any("verifi" in key for key in _compile([legacy]))


@pytest.mark.regression
@pytest.mark.parametrize("summary", [True, False])
@pytest.mark.parametrize("output", [9, 11])
def test_verified_steps_phases_and_replay(summary, output):
    """Verified counts share step-start phases and survive trimming and replay.

    ## WRITTEN BY AI ##
    """
    request = _detailed_request(
        output=output,
        num_verified_draft_tokens=8 if summary else None,
        per_step_verified=[3, 1, 1, 3],
    )
    before = request.model_dump()
    entries = _compile([request])
    if summary:
        assert _pair(entries, "verified_acceptance_rate")[1] == 75
        assert _pair(entries, "verification_length")[1] == 2
    else:
        assert "speculative_decoding.verified_acceptance_rate" not in entries
        assert "speculative_decoding.verification_length" not in entries
    rate = _step(entries, "verified_acceptance_rate")
    assert rate.count == 4
    assert rate.mean == pytest.approx(200 / 3)
    assert rate.percentiles.p95 == 100
    length = _step(entries, "verification_length")
    assert (length.count, length.total_sum, length.mean, length.variance) == (
        4,
        8,
        2,
        1,
    )
    assert length.percentiles.p50 == 1
    assert length.percentiles.p95 == 3
    assert _pair(entries, "verified_acceptance_rate", phase="reasoning")[1] == 60
    assert _pair(entries, "verification_length", phase="reasoning")[1] == pytest.approx(
        5 / 3
    )
    assert _pair(entries, "verified_acceptance_rate", phase="content")[1] == 100
    assert _pair(entries, "verification_length", phase="content")[1] == 3
    assert _step(entries, "verification_length", phase="reasoning").total_sum == 5
    assert _step(entries, "verification_length", phase="content").total_sum == 3
    assert request.model_dump() == before
    restored = GenerativeRequestStats.model_validate_json(request.model_dump_json())
    assert _compile([restored]) == entries


@pytest.mark.regression
@pytest.mark.parametrize("verified", [[], [0, 0], [0, 2]])
def test_verified_zero_denominators_and_empty_phases(verified):
    """Zero verification counts are length observations but undefined rate inputs.

    ## WRITTEN BY AI ##
    """
    accepted = [0] * len(verified)
    request = _phase_stats("zero", accepted, [2] * len(verified), 0, len(verified) + 1)
    raw = request.response_metrics.speculative_decoding
    raw.num_verified_draft_tokens = sum(verified)
    raw.per_step_verified = verified
    entries = _compile([request])
    rate, pooled = _pair(entries, "verified_acceptance_rate")
    assert pooled == (0 if sum(verified) else None)
    assert rate.count == int(sum(verified) > 0)
    length, pooled = _pair(entries, "verification_length")
    assert length.count == int(bool(verified))
    assert pooled == (sum(verified) / len(verified) if verified else None)
    assert _step(entries, "verification_length").count == len(verified)
    assert _step(entries, "verified_acceptance_rate").count == sum(
        v > 0 for v in verified
    )
    for family in ("verified_acceptance_rate", "verification_length"):
        assert _pair(entries, family, phase="reasoning")[1] is None
        assert _step(entries, family, phase="reasoning").count == 0


@pytest.mark.regression
@pytest.mark.parametrize(
    "missing", ["per_step_accepted", "per_step_drafted", "per_step_verified"]
)
def test_verified_detailed_input_availability(missing):
    """Optional arrays only supply computations with the necessary measurements.

    ## WRITTEN BY AI ##
    """
    request = _detailed_request(
        num_verified_draft_tokens=8,
        **{"per_step_verified": [3, 1, 1, 3], missing: None},
    )
    entries = _compile([request])
    assert _pair(entries, "verified_acceptance_rate")[1] == 75
    assert _pair(entries, "verification_length")[1] == 2
    if missing == "per_step_verified":
        assert "speculative_decoding.per_step_verification_length" not in entries
        assert all("generation_phase=" not in key for key in entries if "verifi" in key)
    else:
        assert _step(entries, "verification_length").mean == 2
    if missing == "per_step_drafted":
        assert _step(entries, "verified_acceptance_rate").count == 4
        assert _pair(entries, "verified_acceptance_rate", phase="reasoning")[1] == 60
    else:
        assert "speculative_decoding.per_step_verified_acceptance_rate" not in entries


@pytest.mark.regression
def test_verified_only_inputs_and_unknown_phase_usage():
    """Verification length needs neither accepted counters nor phase usage.

    ## WRITTEN BY AI ##
    """
    request = _raw_request(
        {
            "speculative_decoding": {
                "num_spec_steps": 2,
                "num_verified_draft_tokens": 3,
                "per_step_verified": [0, 3],
            }
        }
    )
    entries = _compile([request])
    assert _pair(entries, "verification_length")[1] == 1.5
    assert _pair(entries, "verified_acceptance_rate")[1] is None
    assert _step(entries, "verification_length").count == 2
    assert all("generation_phase=" not in key for key in entries)
    detailed = _compile(
        [_detailed_request(reasoning=None, output=None, per_step_verified=[3, 1, 1, 3])]
    )
    assert _step(detailed, "verified_acceptance_rate").count == 4
    assert all("generation_phase=" not in key for key in detailed)


@pytest.mark.regression
def test_verified_values_are_not_semantically_reconciled():
    """Trust parsed verified measurements even when server counters disagree.

    ## WRITTEN BY AI ##
    """
    request = _detailed_request(
        num_verified_draft_tokens=2,
        per_step_verified=[1, 0, 1, 4],
    )
    entries = _compile([request])
    assert _pair(entries, "verified_acceptance_rate")[1] == 300
    assert _pair(entries, "verification_length")[1] == 0.5
    assert _step(entries, "verified_acceptance_rate").mean == pytest.approx(125)
    assert _step(entries, "verification_length").mean == 1.5
    assert _pair(entries, "verified_acceptance_rate", phase="reasoning")[1] == 150
    assert _pair(entries, "verification_length", phase="content")[1] == 4
