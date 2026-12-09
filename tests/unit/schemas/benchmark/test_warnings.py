"""Tests for post-benchmark warning configuration schemas."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from guidellm.schemas.benchmark.warnings import (
    MetricRef,
    WarningCheckComparison,
    WarningCheckGroup,
    WarningCondition,
    WarningRuleArgs,
    default_warning_rules,
)


def _comparison(name: str = "generation_delay", threshold: float = 0.1) -> dict:
    """
    :param name: Dotted metric path
    :param threshold: Threshold above which the comparison passes
    :return: A comparison in the shape a YAML or JSON config provides

    ## WRITTEN BY AI ##
    """
    return {"metric": {"name": name}, "threshold": threshold}


@pytest.mark.sanity
def test_warning_condition_requires_exactly_one_comparison():
    """
    A condition sets equals or not_equals, and only one of them.

    ## WRITTEN BY AI ##
    """
    WarningCondition(name="strategy_type", equals="trace")
    WarningCondition(name="strategy_type", not_equals="trace")
    WarningCondition(name="flag", not_equals=False)

    with pytest.raises(ValidationError):
        WarningCondition(name="strategy_type")
    with pytest.raises(ValidationError):
        WarningCondition(
            name="strategy_type",
            equals="trace",
            not_equals="concurrent",
        )


@pytest.mark.sanity
def test_rule_requires_checks_or_shorthand():
    """
    A rule sets either a check tree or the top-level metric and threshold.

    ## WRITTEN BY AI ##
    """
    shorthand = WarningRuleArgs(code="code", **_comparison())
    assert shorthand.checks is None
    assert shorthand.metric is not None

    with_checks = WarningRuleArgs(
        code="code",
        checks=WarningCheckComparison(
            metric=MetricRef(name="generation_delay"),
            threshold=0.1,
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
            threshold=0.1,
            checks=WarningCheckComparison(
                metric=MetricRef(name="generation_delay"),
                threshold=0.1,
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
        threshold=0.1,
    )
    dumped = rule.model_dump()

    assert "checks" not in dumped
    assert dumped["metric"]["name"] == "generation_delay"
    assert dumped["relative_to"]["name"] == "request_latency.total"
    assert dumped["threshold"] == pytest.approx(0.1)

    revalidated = WarningRuleArgs.model_validate(dumped)
    assert revalidated.checks is None
    assert revalidated.metric == rule.metric
    assert revalidated.relative_to == rule.relative_to

    effective = revalidated.effective_checks()
    assert isinstance(effective, WarningCheckComparison)
    assert effective.metric == rule.metric
    assert effective.relative_to == rule.relative_to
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
                    _comparison(),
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
                "threshold": 0.1,
            }
        )


@pytest.mark.sanity
def test_thresholds_must_be_non_negative():
    """
    Comparison and shorthand thresholds reject negative values.

    ## WRITTEN BY AI ##
    """
    with pytest.raises(ValidationError):
        WarningCheckComparison(
            metric=MetricRef(name="generation_delay"),
            threshold=-1,
        )
    with pytest.raises(ValidationError):
        WarningRuleArgs(
            code="code",
            metric=MetricRef(name="generation_delay"),
            threshold=-1,
        )


@pytest.mark.smoke
def test_default_rules_round_trip_and_build_schema():
    """
    Every built-in rule round-trips and the recursive schema resolves.

    ## WRITTEN BY AI ##
    """
    assert WarningRuleArgs.model_json_schema()
    for rule in default_warning_rules():
        assert WarningRuleArgs.model_validate(rule.model_dump(mode="json")) == rule
