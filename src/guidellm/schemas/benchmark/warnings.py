"""Configuration for post-benchmark warning checks."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from guidellm.schemas.base.base import StandardBaseModel, standard_model_config

__all__ = [
    "MetricRef",
    "WarningCheckComparison",
    "WarningCheckGroup",
    "WarningCheckNode",
    "WarningCondition",
    "WarningOperator",
    "WarningRuleArgs",
]

WarningStatistic = Literal["mean", "max", "p95", "sum"]
WarningCheckMatch = Literal["all", "any"]
WarningOperator = Literal["eq", "ne", "gt", "ge", "lt", "le"]


class MetricRef(StandardBaseModel):
    """A dotted path into the compiled metric schemas, and which summary to read.

    The path is resolved against scheduler metrics and then generative metrics.
    A status breakdown needs the status in the path, such as
    ``request_latency.total``. ``statistic`` selects ``mean``, ``max``,
    ``p95``, or ``sum`` when the path ends on a distribution. A path that
    already ends on a number is used as that number.
    """

    name: str = Field(
        description=(
            "Dotted path to a metric on the compiled scheduler or generative "
            "metrics, such as generation_delay or request_latency.total"
        ),
    )
    statistic: WarningStatistic = Field(
        default="mean",
        description=(
            "Summary compared or combined. mean is the typical sample and does "
            "not grow with the length of the run; max catches a single sample; "
            "p95 warns from the tail; sum is the total."
        ),
    )
    scale: float = Field(
        default=1.0,
        description=(
            "Multiply the statistic by this before comparing. Use 0.001 when "
            "the metric is in milliseconds and the other metric is in seconds."
        ),
    )


class WarningCondition(StandardBaseModel):
    """Require a compiled metric path to match a value before the rule runs.

    The path is the same dotted path as a metric reference. The comparison is
    the value itself, not a distribution statistic, so it can match text such
    as a strategy type. ``operator`` is ``eq`` (the default) or ``ne``.
    """

    model_config = standard_model_config(extra="forbid")

    name: str = Field(description="Dotted path compared to the configured value")
    operator: Literal["eq", "ne"] = Field(
        default="eq",
        exclude_if=lambda value: value == "eq",
        description="Whether the path must equal or not equal the value",
    )
    value: str | float | int | bool = Field(
        description="Value the path is compared with for the rule to run",
    )


class WarningCheckComparison(StandardBaseModel):
    """One metric compared with an optional baseline and a threshold."""

    model_config = standard_model_config(extra="forbid")

    metric: MetricRef = Field(description="Metric the comparison reads")
    relative_to: MetricRef | None = Field(
        default=None,
        description=(
            "When set, the comparison uses metric / relative_to instead of the "
            "metric alone"
        ),
    )
    operator: WarningOperator = Field(
        default="gt",
        exclude_if=lambda value: value == "gt",
        description=(
            "How the observed value is compared with the threshold: eq, ne, "
            "gt, ge, lt, or le. Compares the resolved number, so a boolean "
            "metric is 1.0 or 0.0."
        ),
    )
    threshold: float = Field(
        description=(
            "Comparison passes when the operator holds between the observed "
            "value and this number. A ratio when relative_to is set, otherwise "
            "the metric's own units."
        ),
    )


class WarningCheckGroup(StandardBaseModel):
    """Combine child checks with ``all`` or ``any``."""

    model_config = standard_model_config(extra="forbid")

    match: WarningCheckMatch = Field(
        default="all",
        description="Whether every child check must pass, or any one child",
    )
    checks: list[WarningCheckNode] = Field(
        min_length=1,
        description="Nested comparisons or groups",
    )


WarningCheckNode = WarningCheckComparison | WarningCheckGroup
WarningCheckGroup.model_rebuild()


class WarningRuleArgs(StandardBaseModel):
    """Post-benchmark warning defined by a tree of metric comparisons.

    Set ``checks`` to a comparison or a group. Alternatively set ``metric``,
    ``operator`` (default ``gt``), and ``threshold`` (and optional
    ``relative_to``) at the top level for a single comparison.
    """

    enabled: bool = Field(
        default=True,
        description="Whether this rule is reported when its comparison passes",
    )
    code: str = Field(
        description=(
            "Free-form tag stored on the warning. Any string is accepted. "
            "Short snake_case tags are the convention, and the tag does not "
            "have to match the metric name."
        ),
    )
    metric: MetricRef | None = Field(
        default=None,
        description="Top-level metric when ``checks`` is omitted",
    )
    relative_to: MetricRef | None = Field(
        default=None,
        description="Top-level baseline when ``checks`` is omitted",
    )
    operator: WarningOperator | None = Field(
        default=None,
        exclude_if=lambda value: value is None or value == "gt",
        description="Top-level comparison operator when ``checks`` is omitted",
    )
    threshold: float | None = Field(
        default=None,
        description="Top-level threshold when ``checks`` is omitted",
    )
    checks: WarningCheckNode | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description="Comparison or group that defines when the rule fires",
    )
    note: str = Field(
        default="",
        description=(
            "Extra context printed with the warning, such as what to change "
            "or a link to follow"
        ),
    )
    when: WarningCondition | None = Field(
        default=None,
        description=(
            "When set, the rule runs only if this path matches the given value"
        ),
    )

    @model_validator(mode="after")
    def _validate_checks_or_shorthand(self) -> WarningRuleArgs:
        has_shorthand = any(
            value is not None
            for value in (self.metric, self.relative_to, self.operator, self.threshold)
        )
        if self.checks is not None:
            if has_shorthand:
                raise ValueError(
                    "Set checks or top-level metric/operator/threshold, not both"
                )
            return self
        if self.metric is None or self.threshold is None:
            raise ValueError("metric and threshold are required when checks is omitted")
        return self

    def effective_checks(self) -> WarningCheckNode | None:
        """
        Return the check tree the analyzer should evaluate.

        :return: The explicit ``checks`` tree, or a comparison built from the
            top-level shorthand. None when neither form is set, which only
            happens for an instance built without validation.
        """
        if self.checks is not None:
            return self.checks
        if self.metric is None or self.threshold is None:
            return None
        return WarningCheckComparison(
            metric=self.metric,
            relative_to=self.relative_to,
            operator=self.operator or "gt",
            threshold=self.threshold,
        )


def default_warning_rules() -> list[WarningRuleArgs]:
    """
    :return: Generation delay and worker loop lag as fractions of time to
        first token, a trace-only attribution of late first turns to data
        generation, late first turns measured in seconds, an incomplete
        dataset for trace replay, and errored requests as a fraction of all
        requests
    """
    return [
        WarningRuleArgs(
            code="generation_delay_ttft",
            metric=MetricRef(name="generation_delay", statistic="mean"),
            relative_to=MetricRef(
                name="time_to_first_token_ms.total",
                statistic="mean",
                scale=0.001,
            ),
            threshold=0.01,
            when=WarningCondition(name="strategy_type", operator="ne", value="trace"),
            note=(
                "This means that the benchmark was likely bottlenecked by the "
                "data generation. See the troubleshooting guide for more information."
            ),
        ),
        WarningRuleArgs(
            code="trace_generation_delay_root_late",
            when=WarningCondition(name="strategy_type", value="trace"),
            checks=WarningCheckGroup(
                match="all",
                checks=[
                    WarningCheckComparison(
                        metric=MetricRef(name="generation_delay", statistic="mean"),
                        relative_to=MetricRef(
                            name="time_to_first_token_ms.total",
                            statistic="mean",
                            scale=0.001,
                        ),
                        threshold=0.01,
                    ),
                    WarningCheckGroup(
                        match="any",
                        checks=[
                            WarningCheckComparison(
                                metric=MetricRef(
                                    name="root_dispatch_delay", statistic="mean"
                                ),
                                threshold=0.25,
                            ),
                            WarningCheckComparison(
                                metric=MetricRef(
                                    name="root_dispatch_delay", statistic="p95"
                                ),
                                threshold=0.75,
                            ),
                        ],
                    ),
                ],
            ),
            note=(
                "Late first turns coincide with slow dataset generation, so "
                "root dispatch delay is likely due to data loading. See the "
                "troubleshooting guide for more information."
            ),
        ),
        WarningRuleArgs(
            code="worker_loop_lag_ttft",
            metric=MetricRef(name="worker_loop_lag", statistic="p95"),
            relative_to=MetricRef(
                name="time_to_first_token_ms.total",
                statistic="mean",
                scale=0.001,
            ),
            threshold=0.1,
            note=(
                "This means that GuideLLM's worker event loops ran late, which "
                "may overstate time to first token."
            ),
        ),
        WarningRuleArgs(
            code="root_late",
            checks=WarningCheckGroup(
                match="any",
                checks=[
                    WarningCheckComparison(
                        metric=MetricRef(name="root_dispatch_delay", statistic="mean"),
                        threshold=0.25,
                    ),
                    WarningCheckComparison(
                        metric=MetricRef(name="root_dispatch_delay", statistic="p95"),
                        threshold=0.75,
                    ),
                ],
            ),
            note=(
                "This means that conversations were loaded late. See the "
                "troubleshooting guide for more information."
            ),
        ),
        WarningRuleArgs(
            code="dataset_incomplete",
            metric=MetricRef(name="dataset_incomplete"),
            operator="eq",
            threshold=1,
            when=WarningCondition(name="strategy_type", value="trace"),
            note=(
                "The trace dataset was not fully loaded. This could result in "
                "late arrivals of trace conversations if you didn't limit the "
                "trace session concurrency. See the troubleshooting guide for "
                "more information."
            ),
        ),
        WarningRuleArgs(
            code="error_rate",
            metric=MetricRef(name="request_totals.errored"),
            relative_to=MetricRef(name="request_totals.total"),
            threshold=0.05,
            note=(
                "The latency tables cover only successful requests, while the "
                "throughput table counts errored requests too. Check the "
                "backend logs for the cause of the errors."
            ),
        ),
    ]
