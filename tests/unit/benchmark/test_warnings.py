"""Tests for post-benchmark warning checks."""

from __future__ import annotations

from io import StringIO
from types import SimpleNamespace
from typing import cast

import pytest
from logot import Logot
from logot.logged import warning
from pydantic import BaseModel

from guidellm.benchmark.outputs.console import GenerativeBenchmarkerConsole
from guidellm.benchmark.schemas import GenerativeBenchmarksReport
from guidellm.benchmark.schemas.metrics import (
    GenerativeMetrics,
    SchedulerMetrics,
    root_dispatch_delay_distribution,
)
from guidellm.benchmark.schemas.warnings import BenchmarkWarning
from guidellm.benchmark.warnings import BenchmarkWarningAnalyzer
from guidellm.scheduler.strategies import (
    AsyncConstantStrategy,
    AsyncPoissonStrategy,
    ConcurrentStrategy,
    TraceReplayStrategy,
    UsersStrategy,
)
from guidellm.schemas import (
    DistributionSummary,
    GenerativeRequestStats,
    RequestInfo,
    StatusBreakdown,
    UsageMetrics,
)
from guidellm.schemas.benchmark.warnings import (
    MetricRef,
    WarningCheckComparison,
    WarningCheckGroup,
    WarningCondition,
    WarningRuleArgs,
    default_warning_rules,
)
from guidellm.utils.console import Console


def _request(start: float, targeted: float, preceding_nodes: int = 0):
    """
    Build a request whose dispatch delay is ``start - targeted``.

    ## WRITTEN BY AI ##
    """
    info = RequestInfo(
        request_id="req",
        status="completed",
        preceding_nodes=preceding_nodes,
    )
    info.timings.targeted_start = targeted
    info.timings.request_start = start
    info.timings.request_end = start + 1.0
    return GenerativeRequestStats(
        request_id="req",
        info=info,
        input_metrics=UsageMetrics(text_tokens=1),
        output_metrics=UsageMetrics(text_tokens=1),
    )


class _LatencyBreakdown(BaseModel):
    """Status breakdown with the one segment the tests read."""

    total: DistributionSummary


class _SchedulerFixture(BaseModel):
    """Scheduler metrics fields the warning walker is asked to read."""

    generation_delay: DistributionSummary | None = None
    worker_loop_lag: DistributionSummary | None = None
    dataset_incomplete: bool = False
    strategy_type: str = ""


class _MetricsFixture(BaseModel):
    """Generative metrics fields the warning walker is asked to read."""

    request_latency: _LatencyBreakdown | None = None
    time_to_first_token_ms: _LatencyBreakdown | None = None
    root_dispatch_delay: DistributionSummary | None = None
    request_totals: StatusBreakdown[int, int, int, int] | None = None


def _distribution(values: list[float]) -> DistributionSummary | None:
    """
    :param values: Samples, or an empty list when the metric does not apply
    :return: A summary, or None when there are no samples

    ## WRITTEN BY AI ##
    """
    if not values:
        return None
    return DistributionSummary.from_values(values)


def _generation_delay_rule(
    target: float,
    *,
    enabled: bool = True,
    note: str = "",
) -> WarningRuleArgs:
    """
    :param target: Fraction of mean request latency
    :param enabled: Whether the rule is evaluated
    :param note: Supplementary text stored on the warning
    :return: A generation-delay rule with an explicit target

    ## WRITTEN BY AI ##
    """
    return WarningRuleArgs(
        enabled=enabled,
        code="generation_delay",
        metric=MetricRef(name="generation_delay", statistic="mean"),
        relative_to=MetricRef(name="request_latency.total", statistic="mean"),
        target=target,
        note=note,
    )


def _analyze(
    rules: list[WarningRuleArgs],
    strategy,
    generation_delay: list[float],
    request_latency: list[float],
    requests: list[GenerativeRequestStats] | None = None,
    time_to_first_token_ms: list[float] | None = None,
    dataset_incomplete: bool = False,
    worker_loop_lag: list[float] | None = None,
    request_totals: StatusBreakdown[int, int, int, int] | None = None,
):
    """
    Evaluate rules against the given generation and request-latency samples.

    Root dispatch delay is compiled the same way ``GenerativeMetrics.compile``
    compiles it, from the first turn of each conversation.

    ## WRITTEN BY AI ##
    """
    scheduler_metrics = _SchedulerFixture(
        generation_delay=_distribution(generation_delay),
        worker_loop_lag=_distribution(worker_loop_lag or []),
        dataset_incomplete=dataset_incomplete,
        strategy_type=strategy.type_,
    )
    metrics = _MetricsFixture(
        request_latency=(
            None
            if not request_latency
            else _LatencyBreakdown(
                total=DistributionSummary.from_values(request_latency)
            )
        ),
        time_to_first_token_ms=(
            None
            if not time_to_first_token_ms
            else _LatencyBreakdown(
                total=DistributionSummary.from_values(time_to_first_token_ms)
            )
        ),
        root_dispatch_delay=(
            root_dispatch_delay_distribution(requests or [])
            if strategy.defines_arrival_schedule
            else None
        ),
        request_totals=request_totals,
    )
    return BenchmarkWarningAnalyzer(rules).analyze(
        scheduler_metrics=cast("SchedulerMetrics", scheduler_metrics),
        metrics=cast("GenerativeMetrics", metrics),
    )


@pytest.mark.sanity
def test_generation_delay_warns_as_a_fraction_of_request_latency():
    """
    Mean generation delay above the configured fraction of mean request latency warns.

    The same generation delay against a slow request does not. Repeating the
    samples does not change the ratio. The rule's note is copied onto the warning.

    ## WRITTEN BY AI ##
    """
    rule = _generation_delay_rule(
        0.25,
        note="Slow the dataset or raise the request rate. https://example.com/warnings",
    )
    fast = _analyze(
        [rule],
        ConcurrentStrategy(streams=4),
        [0.04, 0.04],
        [0.10, 0.10],
    )
    slow_request = _analyze(
        [rule],
        ConcurrentStrategy(streams=4),
        [0.04, 0.04],
        [10.0, 10.0],
    )
    long_run = _analyze(
        [rule],
        ConcurrentStrategy(streams=4),
        [0.04] * 20,
        [0.10] * 20,
    )

    assert len(fast) == 1
    warning = fast[0]
    assert warning.code == "generation_delay"
    assert warning.unit == "ratio"
    assert warning.observed == pytest.approx(0.4)
    assert warning.target == pytest.approx(0.25)
    assert warning.note == rule.note
    assert warning.sample_count == 2
    assert "40%" in warning.message
    assert "0.040s" in warning.message
    assert "0.100s" in warning.message
    assert slow_request == []
    assert len(long_run) == 1
    assert long_run[0].observed == pytest.approx(0.4)


@pytest.mark.sanity
def test_generation_delay_is_quiet_at_the_target_and_when_disabled():
    """
    A ratio equal to the target, and a disabled rule, produce no warning.

    ## WRITTEN BY AI ##
    """
    at_target = _analyze(
        [_generation_delay_rule(0.25)],
        ConcurrentStrategy(streams=1),
        [0.025],
        [0.10],
    )
    disabled = _analyze(
        [_generation_delay_rule(0.25, enabled=False)],
        ConcurrentStrategy(streams=1),
        [5.0],
        [0.10],
        [_request(start=10.0, targeted=0.0)],
    )

    assert at_target == []
    assert disabled == []


@pytest.mark.sanity
def test_unknown_metric_path_is_logged(logot: Logot):
    """
    A path that is not on the compiled schemas is logged and reported.

    A disabled rule stays quiet and does not log.

    ## WRITTEN BY AI ##
    """
    disabled = _analyze(
        [
            WarningRuleArgs(
                enabled=False,
                code="disabled_rule",
                metric=MetricRef(name="generation_dealy", statistic="mean"),
                target=0.1,
            )
        ],
        ConcurrentStrategy(streams=1),
        [0.01],
        [1.0],
    )

    assert disabled == []
    logot.assert_not_logged(
        warning(
            "Metric 'generation_dealy' in rule 'disabled_rule' was not found "
            "on the compiled scheduler or generative metrics."
        )
    )

    logged = _analyze(
        [
            WarningRuleArgs(
                code="generation_delay",
                metric=MetricRef(name="generation_dealy", statistic="mean"),
                target=0.1,
                note="Time to first token is above 5 ms.",
            )
        ],
        ConcurrentStrategy(streams=1),
        [0.01],
        [1.0],
    )

    assert len(logged) == 1
    assert logged[0].code == "unknown_metric"
    assert "generation_dealy" in logged[0].message
    assert "generation_delay" in logged[0].message
    assert logged[0].note == ""
    logot.assert_logged(
        warning(
            "Metric 'generation_dealy' in rule 'generation_delay' was not found "
            "on the compiled scheduler or generative metrics."
        )
    )


@pytest.mark.sanity
def test_generation_delay_warns_as_a_fraction_of_ttft():
    """
    Mean generation delay above 1% of mean time to first token warns.

    Time to first token is stored in milliseconds and scaled to seconds.

    ## WRITTEN BY AI ##
    """
    warned = _analyze(
        [
            WarningRuleArgs(
                code="generation_delay_ttft",
                metric=MetricRef(name="generation_delay", statistic="mean"),
                relative_to=MetricRef(
                    name="time_to_first_token_ms.total",
                    statistic="mean",
                    scale=0.001,
                ),
                target=0.01,
            )
        ],
        ConcurrentStrategy(streams=1),
        [0.002],
        [],
        time_to_first_token_ms=[100.0],
    )
    quiet = _analyze(
        [
            WarningRuleArgs(
                code="generation_delay_ttft",
                metric=MetricRef(name="generation_delay", statistic="mean"),
                relative_to=MetricRef(
                    name="time_to_first_token_ms.total",
                    statistic="mean",
                    scale=0.001,
                ),
                target=0.01,
            )
        ],
        ConcurrentStrategy(streams=1),
        [0.0005],
        [],
        time_to_first_token_ms=[100.0],
    )

    assert len(warned) == 1
    warning = warned[0]
    assert warning.code == "generation_delay_ttft"
    assert warning.unit == "ratio"
    assert warning.observed == pytest.approx(0.02)
    assert warning.target == pytest.approx(0.01)
    assert "2%" in warning.message
    assert quiet == []


def _trace_attribution_rule() -> WarningRuleArgs:
    """
    :return: The built-in trace generation-delay attribution rule

    ## WRITTEN BY AI ##
    """
    for rule in default_warning_rules():
        if rule.code == "trace_generation_delay_root_late":
            return rule
    raise AssertionError(
        "trace_generation_delay_root_late not in default_warning_rules"
    )


def _root_late_rule() -> WarningRuleArgs:
    """
    :return: The built-in root dispatch delay rule

    ## WRITTEN BY AI ##
    """
    for rule in default_warning_rules():
        if rule.code == "root_late":
            return rule
    raise AssertionError("root_late not in default_warning_rules")


def _generation_delay_ttft_default_rule() -> WarningRuleArgs:
    """
    :return: The built-in generation-delay vs TTFT rule

    ## WRITTEN BY AI ##
    """
    for rule in default_warning_rules():
        if rule.code == "generation_delay_ttft":
            return rule
    raise AssertionError("generation_delay_ttft not in default_warning_rules")


@pytest.mark.sanity
def test_default_warning_rule_order_and_structure():
    """
    The default rules keep their order and use the expected check trees.

    ## WRITTEN BY AI ##
    """
    rules = default_warning_rules()
    assert [rule.code for rule in rules] == [
        "generation_delay_ttft",
        "trace_generation_delay_root_late",
        "worker_loop_lag_ttft",
        "root_late",
        "dataset_incomplete",
        "error_rate",
    ]
    by_code = {rule.code: rule for rule in rules}
    generation_delay_ttft = by_code["generation_delay_ttft"]
    assert generation_delay_ttft.when is not None
    assert generation_delay_ttft.when.operator == "ne"
    assert generation_delay_ttft.when.value == "trace"
    attribution = by_code["trace_generation_delay_root_late"]
    assert isinstance(attribution.checks, WarningCheckGroup)
    assert attribution.checks.match == "all"
    assert isinstance(attribution.checks.checks[0], WarningCheckComparison)
    assert attribution.checks.checks[0].operator == "gt"
    root_late = by_code["root_late"]
    assert isinstance(root_late.checks, WarningCheckGroup)
    assert root_late.checks.match == "any"
    assert by_code["worker_loop_lag_ttft"].target == pytest.approx(0.1)
    assert by_code["error_rate"].target == pytest.approx(0.05)
    dataset_incomplete = by_code["dataset_incomplete"]
    assert dataset_incomplete.operator == "eq"
    assert dataset_incomplete.target == pytest.approx(1)
    assert "root_late_p95" not in by_code
    assert "root_late_mean" not in by_code


@pytest.mark.sanity
def test_trace_attribution_warns_when_generation_and_root_delay_are_high():
    """
    Trace attribution fires when generation delay and root dispatch are both high.

    ## WRITTEN BY AI ##
    """
    warnings = _analyze(
        [_trace_attribution_rule()],
        TraceReplayStrategy(),
        [0.002],
        [],
        time_to_first_token_ms=[100.0],
        requests=[_request(start=1.0, targeted=0.0, preceding_nodes=0)],
    )

    assert len(warnings) == 1
    warning = warnings[0]
    assert warning.code == "trace_generation_delay_root_late"
    assert warning.unit == "ratio"
    assert warning.observed == pytest.approx(0.02)
    assert warning.target == pytest.approx(0.01)
    assert warning.sample_count == 1
    assert "2%" in warning.message
    assert "mean root dispatch delay was 1.000s" in warning.message
    assert "target 0.250s" in warning.message


@pytest.mark.sanity
def test_trace_attribution_quiet_when_only_generation_delay_is_high():
    """
    High generation delay alone does not fire the trace attribution rule.

    ## WRITTEN BY AI ##
    """
    warnings = _analyze(
        [_trace_attribution_rule()],
        TraceReplayStrategy(),
        [0.002],
        [],
        time_to_first_token_ms=[100.0],
        requests=[_request(start=0.01, targeted=0.0, preceding_nodes=0)],
    )

    assert warnings == []


@pytest.mark.sanity
def test_trace_attribution_quiet_when_only_root_dispatch_is_high():
    """
    High root dispatch delay alone does not fire the trace attribution rule.

    ## WRITTEN BY AI ##
    """
    warnings = _analyze(
        [_trace_attribution_rule()],
        TraceReplayStrategy(),
        [0.0001],
        [],
        time_to_first_token_ms=[100.0],
        requests=[_request(start=1.0, targeted=0.0, preceding_nodes=0)],
    )

    assert warnings == []


@pytest.mark.sanity
def test_generation_delay_ttft_default_skips_trace():
    """
    The default TTFT generation-delay rule does not run on trace replay.

    ## WRITTEN BY AI ##
    """
    warnings = _analyze(
        default_warning_rules(),
        TraceReplayStrategy(),
        [0.002],
        [],
        time_to_first_token_ms=[100.0],
        requests=[_request(start=1.0, targeted=0.0, preceding_nodes=0)],
    )

    assert [warning.code for warning in warnings] == [
        "trace_generation_delay_root_late",
        "root_late",
    ]


@pytest.mark.sanity
def test_generation_delay_ttft_default_runs_on_concurrent():
    """
    The default TTFT generation-delay rule still runs on concurrent profiles.

    ## WRITTEN BY AI ##
    """
    warnings = _analyze(
        [_generation_delay_ttft_default_rule()],
        ConcurrentStrategy(streams=1),
        [0.002],
        [],
        time_to_first_token_ms=[100.0],
    )

    assert len(warnings) == 1
    assert warnings[0].code == "generation_delay_ttft"


@pytest.mark.sanity
def test_when_ne_skips_matching_strategy():
    """
    A when.operator ne condition runs the rule on every other strategy type.

    ## WRITTEN BY AI ##
    """
    rule = _generation_delay_ttft_default_rule()
    quiet = _analyze(
        [rule],
        TraceReplayStrategy(),
        [0.002],
        [],
        time_to_first_token_ms=[100.0],
    )
    warned = _analyze(
        [rule],
        ConcurrentStrategy(streams=1),
        [0.002],
        [],
        time_to_first_token_ms=[100.0],
    )

    assert quiet == []
    assert len(warned) == 1


@pytest.mark.sanity
def test_root_late_warns_when_mean_exceeds_target():
    """
    root_late fires when mean root dispatch delay is high.

    ## WRITTEN BY AI ##
    """
    warnings = _analyze(
        [_root_late_rule()],
        TraceReplayStrategy(),
        [],
        [],
        requests=[_request(start=0.3, targeted=0.0, preceding_nodes=0)],
    )

    assert len(warnings) == 1
    warning = warnings[0]
    assert warning.code == "root_late"
    assert warning.unit == "seconds"
    assert warning.observed == pytest.approx(0.3)
    assert warning.sample_count == 1
    assert "mean root dispatch delay" in warning.message
    assert "p95 root dispatch delay" not in warning.message


@pytest.mark.sanity
def test_root_late_warns_when_p95_exceeds_target():
    """
    root_late fires when p95 root dispatch delay is high even if mean is low.

    ## WRITTEN BY AI ##
    """
    requests = [_request(start=0.0, targeted=0.0) for _ in range(18)]
    requests.extend(_request(start=1.0, targeted=0.0) for _ in range(2))

    warnings = _analyze(
        [_root_late_rule()],
        TraceReplayStrategy(),
        [],
        [],
        requests=requests,
    )

    assert len(warnings) == 1
    warning = warnings[0]
    assert warning.code == "root_late"
    assert warning.operator == "gt"
    assert warning.observed == pytest.approx(1.0)
    assert warning.target == pytest.approx(0.75)
    assert warning.sample_count == 20
    assert "p95 root dispatch delay" in warning.message
    assert "mean root dispatch delay" not in warning.message


@pytest.mark.sanity
def test_root_late_quiet_when_mean_and_p95_are_low():
    """
    root_late stays quiet when both statistics are under their bars.

    ## WRITTEN BY AI ##
    """
    warnings = _analyze(
        [_root_late_rule()],
        TraceReplayStrategy(),
        [],
        [],
        requests=[_request(start=0.01, targeted=0.0, preceding_nodes=0)],
    )

    assert warnings == []


@pytest.mark.sanity
def test_ratio_message_keeps_sub_millisecond_precision():
    """
    A duration below one millisecond is not rounded to 0.000s.

    ## WRITTEN BY AI ##
    """
    warnings = _analyze(
        [_generation_delay_rule(0.01)],
        ConcurrentStrategy(streams=1),
        [0.00024],
        [0.012],
    )

    assert len(warnings) == 1
    message = warnings[0].message
    assert "2%" in message
    assert "0.0002s" in message
    assert "0.012s" in message


def _error_rate_rule(target: float) -> WarningRuleArgs:
    """
    :param target: Fraction of all requests that errored
    :return: An error-rate rule with an explicit target

    ## WRITTEN BY AI ##
    """
    return WarningRuleArgs(
        code="error_rate",
        metric=MetricRef(name="request_totals.errored"),
        relative_to=MetricRef(name="request_totals.total"),
        target=target,
    )


def _totals(errored: int, total: int) -> StatusBreakdown[int, int, int, int]:
    """
    :param errored: Requests that errored
    :param total: Requests of every status
    :return: Request counts with the remainder successful

    ## WRITTEN BY AI ##
    """
    return StatusBreakdown(
        successful=total - errored, incomplete=0, errored=errored, total=total
    )


@pytest.mark.sanity
def test_error_rate_warns_as_a_fraction_of_requests():
    """
    Errored requests above the configured share of all requests warn, and the
    counts print as whole numbers without a statistic.

    ## WRITTEN BY AI ##
    """
    warned = _analyze(
        [_error_rate_rule(0.05)],
        ConcurrentStrategy(streams=1),
        [],
        [],
        request_totals=_totals(errored=10, total=10),
    )
    at_target = _analyze(
        [_error_rate_rule(0.05)],
        ConcurrentStrategy(streams=1),
        [],
        [],
        request_totals=_totals(errored=1, total=20),
    )
    quiet = _analyze(
        [_error_rate_rule(0.05)],
        ConcurrentStrategy(streams=1),
        [],
        [],
        request_totals=_totals(errored=0, total=10),
    )
    no_requests = _analyze(
        [_error_rate_rule(0.05)],
        ConcurrentStrategy(streams=1),
        [],
        [],
        request_totals=_totals(errored=0, total=0),
    )
    assert len(warned) == 1
    warning = warned[0]
    assert warning.code == "error_rate"
    assert warning.unit == "ratio"
    assert warning.observed == pytest.approx(1.0)
    assert warning.sample_count == 10
    assert warning.message == (
        "request totals.errored was 100% of request totals.total (10 / 10; target 5%)."
    )
    assert at_target == []
    assert quiet == []
    assert no_requests == []


@pytest.mark.sanity
def test_count_rule_compares_the_count_itself():
    """
    A rule on a count without a baseline prints the count and the target as
    configured, in the count unit.

    ## WRITTEN BY AI ##
    """
    rule = WarningRuleArgs(
        code="any_error",
        metric=MetricRef(name="request_totals.errored"),
        target=2.5,
    )
    warned = _analyze(
        [rule],
        ConcurrentStrategy(streams=1),
        [],
        [],
        request_totals=_totals(errored=3, total=10),
    )
    quiet = _analyze(
        [rule],
        ConcurrentStrategy(streams=1),
        [],
        [],
        request_totals=_totals(errored=2, total=10),
    )
    assert len(warned) == 1
    warning = warned[0]
    assert warning.unit == "count"
    assert warning.observed == pytest.approx(3.0)
    assert warning.sample_count == 3
    assert warning.message == "request totals.errored was 3 (target 2.5)."
    assert quiet == []


@pytest.mark.sanity
def test_checks_based_error_rate_matches_shorthand():
    """
    A checks-based ratio produces the same warning as the top-level shorthand.

    ## WRITTEN BY AI ##
    """
    explicit = WarningRuleArgs(
        code="error_rate",
        checks=WarningCheckComparison(
            metric=MetricRef(name="request_totals.errored"),
            relative_to=MetricRef(name="request_totals.total"),
            target=0.05,
        ),
    )
    shorthand = _analyze(
        [_error_rate_rule(0.05)],
        ConcurrentStrategy(streams=1),
        [],
        [],
        request_totals=_totals(errored=10, total=10),
    )
    checks_based = _analyze(
        [explicit],
        ConcurrentStrategy(streams=1),
        [],
        [],
        request_totals=_totals(errored=10, total=10),
    )

    assert len(checks_based) == 1
    assert checks_based[0] == shorthand[0]
    assert checks_based[0].message == (
        "request totals.errored was 100% of request totals.total (10 / 10; target 5%)."
    )


@pytest.mark.sanity
def test_checks_based_count_leaf_uses_the_count_unit():
    """
    A count leaf inside a check tree prints and counts like the shorthand.

    ## WRITTEN BY AI ##
    """
    rule = WarningRuleArgs(
        code="any_error",
        checks=WarningCheckComparison(
            metric=MetricRef(name="request_totals.errored"),
            target=2.5,
        ),
    )
    warned = _analyze(
        [rule],
        ConcurrentStrategy(streams=1),
        [],
        [],
        request_totals=_totals(errored=3, total=10),
    )

    assert len(warned) == 1
    warning = warned[0]
    assert warning.unit == "count"
    assert warning.observed == pytest.approx(3.0)
    assert warning.sample_count == 3
    assert warning.message == "request totals.errored was 3 (target 2.5)."


@pytest.mark.sanity
def test_mixed_units_in_one_group_use_the_first_passing_leaf():
    """
    Every passing leaf is described, but the record follows the first leaf.

    ## WRITTEN BY AI ##
    """
    rule = WarningRuleArgs(
        code="mixed",
        checks=WarningCheckGroup(
            match="any",
            checks=[
                WarningCheckComparison(
                    metric=MetricRef(name="generation_delay", statistic="mean"),
                    relative_to=MetricRef(
                        name="request_latency.total", statistic="mean"
                    ),
                    target=0.25,
                ),
                WarningCheckComparison(
                    metric=MetricRef(name="request_totals.errored"),
                    target=2,
                ),
            ],
        ),
    )
    warnings = _analyze(
        [rule],
        ConcurrentStrategy(streams=1),
        [0.04, 0.04],
        [0.10, 0.10],
        request_totals=_totals(errored=3, total=10),
    )

    assert len(warnings) == 1
    warning = warnings[0]
    assert warning.unit == "ratio"
    assert warning.observed == pytest.approx(0.4)
    assert warning.sample_count == 2
    assert "40%" in warning.message
    assert "request totals.errored was 3" in warning.message


@pytest.mark.sanity
def test_count_leaf_with_zero_count_is_skipped():
    """
    A count of zero does not pass even a target of zero.

    ## WRITTEN BY AI ##
    """
    rule = WarningRuleArgs(
        code="any_error",
        checks=WarningCheckComparison(
            metric=MetricRef(name="request_totals.errored"),
            target=0,
        ),
    )
    warnings = _analyze(
        [rule],
        ConcurrentStrategy(streams=1),
        [],
        [],
        request_totals=_totals(errored=0, total=10),
    )

    assert warnings == []


@pytest.mark.sanity
@pytest.mark.parametrize(
    ("operator", "warns"),
    [
        ("gt", False),
        ("ge", True),
        ("lt", False),
        ("le", True),
        ("eq", True),
        ("ne", False),
    ],
)
def test_comparison_operators_at_the_target(operator, warns):
    """
    Each operator decides a tie at the target as its name implies.

    ## WRITTEN BY AI ##
    """
    rule = WarningRuleArgs(
        code="at_target",
        metric=MetricRef(name="generation_delay", statistic="mean"),
        operator=operator,
        target=0.5,
    )
    warnings = _analyze([rule], ConcurrentStrategy(streams=1), [0.5], [])

    assert bool(warnings) is warns
    if warns:
        assert warnings[0].operator == operator
        assert warnings[0].observed == pytest.approx(0.5)
        assert warnings[0].target == pytest.approx(0.5)


@pytest.mark.sanity
def test_lt_comparison_reports_the_operator():
    """
    A non-default operator is named in the message and target phrase.

    ## WRITTEN BY AI ##
    """
    rule = WarningRuleArgs(
        code="low_generation_delay",
        metric=MetricRef(name="generation_delay", statistic="mean"),
        operator="lt",
        target=1.0,
    )
    warnings = _analyze([rule], ConcurrentStrategy(streams=1), [0.5], [])

    assert len(warnings) == 1
    warning = warnings[0]
    assert warning.operator == "lt"
    assert warning.unit == "seconds"
    assert warning.observed == pytest.approx(0.5)
    assert warning.target == pytest.approx(1.0)
    assert "operator lt" in warning.message
    assert "target 1.000s" in warning.message

    quiet = _analyze([rule], ConcurrentStrategy(streams=1), [1.5], [])
    assert quiet == []


@pytest.mark.sanity
def test_ratio_lt_comparison_reports_the_operator():
    """
    A ratio rule with a non-default operator names it in the message.

    ## WRITTEN BY AI ##
    """
    rule = WarningRuleArgs(
        code="low_ratio",
        metric=MetricRef(name="generation_delay", statistic="mean"),
        relative_to=MetricRef(name="request_latency.total", statistic="mean"),
        operator="lt",
        target=0.5,
    )
    warnings = _analyze([rule], ConcurrentStrategy(streams=1), [0.04], [0.10])

    assert len(warnings) == 1
    warning = warnings[0]
    assert warning.operator == "lt"
    assert warning.unit == "ratio"
    assert warning.observed == pytest.approx(0.4)
    assert warning.target == pytest.approx(0.5)
    assert "operator lt" in warning.message
    assert "target 50%" in warning.message


@pytest.mark.sanity
def test_eq_zero_on_a_count_fires():
    """
    A zero count is a value for eq, not missing data.

    ## WRITTEN BY AI ##
    """
    rule = WarningRuleArgs(
        code="no_errors",
        metric=MetricRef(name="request_totals.errored"),
        operator="eq",
        target=0,
    )
    warnings = _analyze(
        [rule],
        ConcurrentStrategy(streams=1),
        [],
        [],
        request_totals=_totals(errored=0, total=10),
    )

    assert len(warnings) == 1
    warning = warnings[0]
    assert warning.operator == "eq"
    assert warning.unit == "count"
    assert warning.observed == pytest.approx(0.0)
    assert warning.target == pytest.approx(0.0)
    assert warning.message == "request totals.errored was 0 (operator eq, target 0)."


@pytest.mark.sanity
@pytest.mark.parametrize("operator", ["ne", "lt"])
def test_unknown_metric_never_passes_an_inequality(operator):
    """
    An unresolved path reports unknown_metric even for ne or lt.

    ## WRITTEN BY AI ##
    """
    rule = WarningRuleArgs(
        code="bad_path",
        metric=MetricRef(name="generation_dealy", statistic="mean"),
        operator=operator,
        target=1,
    )
    warnings = _analyze([rule], ConcurrentStrategy(streams=1), [], [])

    assert [warning.code for warning in warnings] == ["unknown_metric"]


@pytest.mark.sanity
def test_boolean_comparisons_and_conditions_use_different_equality():
    """
    A comparison compares 1.0; a when value keeps strict boolean equality.

    ## WRITTEN BY AI ##
    """
    comparison = WarningRuleArgs(
        code="incomplete_comparison",
        metric=MetricRef(name="dataset_incomplete"),
        operator="eq",
        target=1,
    )
    compared = _analyze(
        [comparison],
        TraceReplayStrategy(),
        [],
        [],
        dataset_incomplete=True,
    )
    assert len(compared) == 1
    assert compared[0].operator == "eq"
    assert compared[0].unit == "boolean"
    assert "was true" in compared[0].message

    numeric_when = WarningRuleArgs(
        code="incomplete_when",
        metric=MetricRef(name="dataset_incomplete"),
        target=0,
        when=WarningCondition(name="dataset_incomplete", value=1),
    )
    strict = _analyze(
        [numeric_when],
        TraceReplayStrategy(),
        [],
        [],
        dataset_incomplete=True,
    )
    assert strict == []

    boolean_when = WarningRuleArgs(
        code="incomplete_when",
        metric=MetricRef(name="dataset_incomplete"),
        target=0,
        when=WarningCondition(name="dataset_incomplete", value=True),
    )
    matched = _analyze(
        [boolean_when],
        TraceReplayStrategy(),
        [],
        [],
        dataset_incomplete=True,
    )
    assert len(matched) == 1
    assert matched[0].unit == "boolean"


@pytest.mark.sanity
def test_unknown_metric_in_all_group_does_not_fire_rule():
    """
    One unknown branch fails an all group and is reported on its own.

    ## WRITTEN BY AI ##
    """
    rule = WarningRuleArgs(
        code="compound",
        checks=WarningCheckGroup(
            match="all",
            checks=[
                WarningCheckComparison(
                    metric=MetricRef(name="root_dispatch_delay", statistic="mean"),
                    target=0.1,
                ),
                WarningCheckComparison(
                    metric=MetricRef(name="generation_dealy", statistic="mean"),
                    target=0.1,
                ),
            ],
        ),
    )
    warnings = _analyze(
        [rule],
        TraceReplayStrategy(),
        [],
        [],
        requests=[_request(start=1.0, targeted=0.0, preceding_nodes=0)],
    )

    assert [warning.code for warning in warnings] == ["unknown_metric"]


@pytest.mark.sanity
def test_default_rules_warn_when_every_request_errors():
    """
    The built-in rules report the error rate of a run with no successful request.

    ## WRITTEN BY AI ##
    """
    warned = _analyze(
        default_warning_rules(),
        ConcurrentStrategy(streams=1),
        [],
        [],
        request_totals=_totals(errored=10, total=10),
    )
    assert [warning.code for warning in warned] == ["error_rate"]
    assert warned[0].observed == pytest.approx(1.0)


def _dataset_incomplete_rule() -> WarningRuleArgs:
    """
    :return: The incomplete-dataset rule limited to trace replay

    ## WRITTEN BY AI ##
    """
    return WarningRuleArgs(
        code="dataset_incomplete",
        metric=MetricRef(name="dataset_incomplete"),
        operator="eq",
        target=1,
        when=WarningCondition(name="strategy_type", value="trace"),
        note="The trace dataset was not fully loaded.",
    )


@pytest.mark.sanity
def test_dataset_incomplete_warns_only_for_trace():
    """
    A true dataset_incomplete value warns for trace and stays quiet otherwise.

    ## WRITTEN BY AI ##
    """
    warned = _analyze(
        [_dataset_incomplete_rule()],
        TraceReplayStrategy(),
        [],
        [],
        dataset_incomplete=True,
    )
    other_profile = _analyze(
        [_dataset_incomplete_rule()],
        ConcurrentStrategy(streams=1),
        [],
        [],
        dataset_incomplete=True,
    )
    finished = _analyze(
        [_dataset_incomplete_rule()],
        TraceReplayStrategy(),
        [],
        [],
        dataset_incomplete=False,
    )

    assert len(warned) == 1
    warning = warned[0]
    assert warning.code == "dataset_incomplete"
    assert warning.unit == "boolean"
    assert warning.observed == pytest.approx(1.0)
    assert "true" in warning.message
    assert warning.note == "The trace dataset was not fully loaded."
    assert other_profile == []
    assert finished == []


@pytest.mark.sanity
def test_trace_root_lateness_ignores_later_turns():
    """
    Only the first request of a trace conversation is compared with its target.

    ## WRITTEN BY AI ##
    """
    warnings = _analyze(
        [
            WarningRuleArgs(
                code="trace_root_late",
                metric=MetricRef(name="root_dispatch_delay", statistic="max"),
                target=0.1,
            )
        ],
        TraceReplayStrategy(),
        [0.01],
        [1.0],
        [
            _request(start=0.4, targeted=0.0, preceding_nodes=0),
            _request(start=20.0, targeted=0.0, preceding_nodes=1),
        ],
    )

    assert [warning.code for warning in warnings] == ["trace_root_late"]
    warning = warnings[0]
    assert warning.unit == "seconds"
    assert warning.observed == pytest.approx(0.4)
    assert warning.sample_count == 1
    assert "max root dispatch delay" in warning.message


@pytest.mark.sanity
def test_trace_root_lateness_uses_the_configured_statistic():
    """
    p95 is read from the root delays rather than the maximum.

    ## WRITTEN BY AI ##
    """
    requests = [_request(start=0.0, targeted=0.0) for _ in range(19)]
    requests.append(_request(start=5.0, targeted=0.0))
    p95_rule = WarningRuleArgs(
        code="trace_root_late",
        metric=MetricRef(name="root_dispatch_delay", statistic="p95"),
        target=0.1,
    )
    max_rule = WarningRuleArgs(
        code="trace_root_late",
        metric=MetricRef(name="root_dispatch_delay", statistic="max"),
        target=0.1,
    )

    quiet = _analyze(
        [p95_rule],
        TraceReplayStrategy(),
        [],
        [],
        requests,
    )
    warned = _analyze(
        [max_rule],
        TraceReplayStrategy(),
        [],
        [],
        requests,
    )

    assert quiet == []
    assert len(warned) == 1
    assert warned[0].observed == pytest.approx(5.0)
    assert warned[0].sample_count == 20


@pytest.mark.sanity
@pytest.mark.parametrize(
    "strategy",
    [
        AsyncConstantStrategy(rate=1.0),
        AsyncPoissonStrategy(rate=1.0),
        TraceReplayStrategy(),
    ],
    ids=["constant", "poisson", "trace"],
)
def test_first_turn_dispatch_delay_includes_every_arrival_schedule(strategy):
    """
    First-turn dispatch delay is measured for every arrival-schedule strategy.

    ## WRITTEN BY AI ##
    """
    warnings = _analyze(
        [
            WarningRuleArgs(
                code="trace_root_late",
                metric=MetricRef(name="root_dispatch_delay", statistic="max"),
                target=0.1,
            )
        ],
        strategy,
        [],
        [],
        [
            _request(start=10.0, targeted=0.0, preceding_nodes=0),
            _request(start=20.0, targeted=0.0, preceding_nodes=1),
        ],
    )

    assert len(warnings) == 1
    warning = warnings[0]
    assert warning.observed == pytest.approx(10.0)
    assert warning.sample_count == 1


@pytest.mark.sanity
@pytest.mark.parametrize(
    "strategy",
    [ConcurrentStrategy(streams=1), UsersStrategy(users=1)],
    ids=["concurrent", "users"],
)
def test_closed_loop_profiles_have_no_root_dispatch_delay(strategy):
    """
    ASAP-style targets do not produce a root dispatch delay warning.

    ## WRITTEN BY AI ##
    """
    warnings = _analyze(
        [
            WarningRuleArgs(
                code="trace_root_late",
                metric=MetricRef(name="root_dispatch_delay", statistic="max"),
                target=0.1,
            )
        ],
        strategy,
        [],
        [],
        [
            _request(start=10.0, targeted=0.0, preceding_nodes=0),
            _request(start=20.0, targeted=0.0, preceding_nodes=1),
        ],
    )

    assert warnings == []


@pytest.mark.smoke
def test_warning_serializes_its_measurement():
    """
    The warning model dumps the fields needed to explain why it fired.

    ## WRITTEN BY AI ##
    """
    warning = BenchmarkWarning(
        code="generation_delay",
        message="mean generation delay was 40% of mean request latency.",
        observed=0.4,
        operator="lt",
        target=0.25,
        unit="ratio",
        sample_count=4,
    )
    dumped = warning.model_dump()

    assert dumped == {
        "code": "generation_delay",
        "message": "mean generation delay was 40% of mean request latency.",
        "observed": 0.4,
        "operator": "lt",
        "target": 0.25,
        "unit": "ratio",
        "sample_count": 4,
        "note": "",
    }
    assert BenchmarkWarning.model_validate(dumped) == warning


@pytest.mark.sanity
def test_console_prints_warnings_grouped_by_strategy():
    """
    Console output lists each warning under the strategy that produced it.

    ## WRITTEN BY AI ##
    """
    buffer = StringIO()
    output = GenerativeBenchmarkerConsole(
        console=Console(
            file=buffer,
            width=120,
            force_terminal=True,
            color_system="truecolor",
            no_color=False,
        )
    )
    warning = BenchmarkWarning(
        code="generation_delay",
        message="mean generation delay was 40% of mean request latency.",
        observed=0.4,
        target=0.25,
        unit="ratio",
        sample_count=1,
        note="See https://example.com/warnings",
    )
    report = SimpleNamespace(
        benchmarks=[
            SimpleNamespace(
                warnings=[warning],
                config=SimpleNamespace(strategy=AsyncConstantStrategy(rate=2.0)),
            )
        ]
    )

    output.print_warnings(cast("GenerativeBenchmarksReport", report))

    printed = buffer.getvalue()
    assert "Warnings" in printed
    assert "\x1b[38;2;253;181;22mWarnings" in printed
    assert "constant@2.00" in printed
    assert "\x1b[38;2;253;181;22m⚠" in printed
    assert "mean generation delay was 40% of mean request latency." in printed
    assert "See https://example.com/warnings" in printed


@pytest.mark.regression
def test_default_loop_lag_rule_warns_on_the_95th_percentile():
    """
    The built-in loop-lag rule warns when p95 lag exceeds 10% of mean TTFT.

    ## WRITTEN BY AI ##
    """
    rules = [
        rule for rule in default_warning_rules() if rule.code == "worker_loop_lag_ttft"
    ]
    warned = _analyze(
        rules,
        ConcurrentStrategy(streams=1),
        [],
        [],
        time_to_first_token_ms=[100.0],
        worker_loop_lag=[0.001] * 90 + [0.012] * 10,
    )
    quiet = _analyze(
        rules,
        ConcurrentStrategy(streams=1),
        [],
        [],
        time_to_first_token_ms=[100.0],
        worker_loop_lag=[0.008] * 100,
    )

    assert [warning.code for warning in warned] == ["worker_loop_lag_ttft"]
    assert warned[0].observed == pytest.approx(0.12)
    assert quiet == []
