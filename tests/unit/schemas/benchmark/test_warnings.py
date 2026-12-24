"""Tests for post-benchmark warning configuration schemas."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from guidellm.benchmark.schemas.warnings import BenchmarkWarning
from guidellm.schemas.benchmark.warnings import (
    MetricRef,
    WarningCheckComparison,
    WarningCheckGroup,
    WarningCondition,
    WarningRuleArgs,
    default_warning_rules,
)


def _comparison(
    name: str = "generation_delay",
    target: float = 0.1,
    operator: str | None = None,
) -> dict:
    """
    :param name: Dotted metric path
    :param target: Target the comparison tests against
    :param operator: Optional comparison operator
    :return: A comparison in the shape a YAML or JSON config provides

    ## WRITTEN BY AI ##
    """
    comparison = {"metric": {"name": name}, "target": target}
    if operator is not None:
        comparison["operator"] = operator
    return comparison


@pytest.mark.sanity
def test_warning_condition_uses_an_operator_and_value():
    """
    A condition defaults to eq and accepts ne with any scalar value.

    ## WRITTEN BY AI ##
    """
    matching = WarningCondition(name="strategy_type", value="trace")
    differing = WarningCondition(name="strategy_type", operator="ne", value="trace")
    boolean = WarningCondition(name="flag", operator="ne", value=False)

    assert matching.operator == "eq"
    assert matching.value == "trace"
    assert differing.operator == "ne"
    assert differing.value == "trace"
    assert boolean.value is False

    with pytest.raises(ValidationError):
        WarningCondition(name="strategy_type")
    with pytest.raises(ValidationError):
        WarningCondition(name="strategy_type", operator="gt", value="trace")
    with pytest.raises(ValidationError):
        WarningCondition.model_validate({"name": "strategy_type", "equals": "trace"})


@pytest.mark.sanity
def test_legacy_threshold_key_is_rejected():
    """
    The renamed comparison value no longer accepts the old threshold key.

    ## WRITTEN BY AI ##
    """
    with pytest.raises(ValidationError):
        WarningRuleArgs.model_validate(
            {
                "code": "legacy",
                "metric": {"name": "generation_delay"},
                "threshold": 0.1,
            }
        )
    with pytest.raises(ValidationError):
        WarningCheckComparison.model_validate(
            {"metric": {"name": "generation_delay"}, "threshold": 0.1}
        )
    with pytest.raises(ValidationError):
        BenchmarkWarning.model_validate(
            {
                "code": "legacy",
                "message": "legacy",
                "observed": 0.1,
                "threshold": 0.1,
                "unit": "seconds",
                "sample_count": 1,
            }
        )


@pytest.mark.sanity
def test_rule_requires_checks_or_shorthand():
    """
    A rule sets either a check tree or the top-level metric and target.

    ## WRITTEN BY AI ##
    """
    shorthand = WarningRuleArgs(code="code", **_comparison())
    assert shorthand.checks is None
    assert shorthand.metric is not None

    with_operator = WarningRuleArgs(
        code="code",
        operator="lt",
        **_comparison(target=-1),
    )
    assert with_operator.effective_checks().operator == "lt"

    with_checks = WarningRuleArgs(
        code="code",
        checks=WarningCheckComparison(
            metric=MetricRef(name="generation_delay"),
            target=0.1,
        ),
    )
    assert with_checks.metric is None
    assert with_checks.checks is not None

    with pytest.raises(ValidationError):
        WarningRuleArgs(code="code")
    with pytest.raises(ValidationError):
        WarningRuleArgs(code="code", metric=MetricRef(name="generation_delay"))
    with pytest.raises(ValidationError):
        WarningRuleArgs(
            code="code",
            metric=MetricRef(name="generation_delay"),
            target=0.1,
            checks=WarningCheckComparison(
                metric=MetricRef(name="generation_delay"),
                target=0.1,
            ),
        )
    with pytest.raises(ValidationError):
        WarningRuleArgs(
            code="code",
            operator="lt",
            checks=WarningCheckComparison(
                metric=MetricRef(name="generation_delay"),
                target=0.1,
            ),
        )


@pytest.mark.sanity
def test_shorthand_is_not_mutated_and_serializes_stably():
    """
    The shorthand stays in the config and does not gain a checks field.

    ## WRITTEN BY AI ##
    """
    rule = WarningRuleArgs(
        code="code",
        metric=MetricRef(name="generation_delay"),
        relative_to=MetricRef(name="request_latency.total"),
        operator="le",
        target=0.1,
    )
    dumped = rule.model_dump()

    assert "checks" not in dumped
    assert dumped["metric"]["name"] == "generation_delay"
    assert dumped["relative_to"]["name"] == "request_latency.total"
    assert dumped["operator"] == "le"
    assert dumped["target"] == pytest.approx(0.1)

    revalidated = WarningRuleArgs.model_validate(dumped)
    assert revalidated.checks is None
    assert revalidated.operator == "le"
    assert revalidated.metric == rule.metric
    assert revalidated.relative_to == rule.relative_to

    effective = revalidated.effective_checks()
    assert isinstance(effective, WarningCheckComparison)
    assert effective.metric == rule.metric
    assert effective.relative_to == rule.relative_to
    assert effective.operator == "le"
    assert revalidated.checks is None
    assert revalidated.metric == rule.metric


@pytest.mark.sanity
def test_checks_tree_parses_and_round_trips():
    """
    Nested all and any groups validate and survive a JSON round-trip.

    ## WRITTEN BY AI ##
    """
    rule = WarningRuleArgs.model_validate(
        {
            "code": "compound",
            "checks": {
                "match": "all",
                "checks": [
                    _comparison(operator="ge"),
                    {
                        "match": "any",
                        "checks": [
                            _comparison("root_dispatch_delay", 0.25),
                            _comparison("root_dispatch_delay", 0.75),
                        ],
                    },
                ],
            },
        }
    )

    assert isinstance(rule.checks, WarningCheckGroup)
    outer = rule.checks
    assert outer.match == "all"
    assert len(outer.checks) == 2
    assert isinstance(outer.checks[0], WarningCheckComparison)
    assert outer.checks[0].operator == "ge"
    assert isinstance(outer.checks[1], WarningCheckGroup)

    dumped = rule.model_dump(mode="json")
    assert WarningRuleArgs.model_validate(dumped) == rule


@pytest.mark.sanity
def test_group_requires_at_least_one_check():
    """
    An empty group is rejected rather than treated as vacuously true.

    ## WRITTEN BY AI ##
    """
    with pytest.raises(ValidationError):
        WarningCheckGroup(checks=[])


@pytest.mark.sanity
def test_check_models_reject_extra_keys():
    """
    A mixed comparison and group dict fails instead of dropping one half.

    ## WRITTEN BY AI ##
    """
    with pytest.raises(ValidationError):
        WarningCheckComparison.model_validate(
            {**_comparison(), "checks": [_comparison()]}
        )
    with pytest.raises(ValidationError):
        WarningCheckGroup.model_validate(
            {
                "checks": [_comparison()],
                "metric": {"name": "generation_delay"},
                "target": 0.1,
            }
        )


@pytest.mark.sanity
def test_comparison_operator_defaults_and_validates():
    """
    A comparison defaults to gt and accepts every named operator.

    ## WRITTEN BY AI ##
    """
    default = WarningCheckComparison(
        metric=MetricRef(name="generation_delay"),
        target=1,
    )
    assert default.operator == "gt"

    for operator in ["eq", "ne", "gt", "ge", "lt", "le"]:
        comparison = WarningCheckComparison(
            metric=MetricRef(name="generation_delay"),
            operator=operator,
            target=1,
        )
        assert comparison.operator == operator

    with pytest.raises(ValidationError):
        WarningCheckComparison(
            metric=MetricRef(name="generation_delay"),
            operator="bogus",
            target=1,
        )


@pytest.mark.sanity
def test_targets_accept_negative_values():
    """
    Comparison and shorthand targets allow negatives for lt and le rules.

    ## WRITTEN BY AI ##
    """
    comparison = WarningCheckComparison(
        metric=MetricRef(name="generation_delay"),
        operator="lt",
        target=-1,
    )
    rule = WarningRuleArgs(
        code="code",
        metric=MetricRef(name="generation_delay"),
        operator="lt",
        target=-1,
    )

    assert comparison.target == -1
    assert rule.target == -1


@pytest.mark.smoke
def test_default_rules_round_trip_and_build_schema():
    """
    Every built-in rule round-trips and the recursive schema resolves.

    ## WRITTEN BY AI ##
    """
    assert WarningRuleArgs.model_json_schema()
    for rule in default_warning_rules():
        assert WarningRuleArgs.model_validate(rule.model_dump(mode="json")) == rule
