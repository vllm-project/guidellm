"""Registered metric payloads and structural validation."""

from __future__ import annotations

import subprocess
import sys
import textwrap

import pytest
from pydantic import TypeAdapter, ValidationError

from guidellm.schemas import (
    ConfidenceInterval,
    DistributionMetric,
    DistributionSummary,
    FloatMetric,
    Metric,
    MetricFilter,
    PercentileIntervals,
)
from guidellm.utils.metrics import metric_key


@pytest.mark.smoke
def test_registered_payloads_preserve_complete_statistics():
    """Registry dispatch retains every inherited statistical field and nulls.

    ## WRITTEN BY AI ##
    """
    summary = DistributionSummary.from_values([0.0, 0.5], include_pdf=True)
    summary.mean_ci = ConfidenceInterval(lower=0, upper=0.5)
    summary.percentile_cis = PercentileIntervals(
        p50=ConfidenceInterval(lower=0, upper=0.5)
    )
    filters = [
        MetricFilter(key="phase", value="first"),
        MetricFilter(key="position", value="10"),
    ]
    distribution = DistributionMetric.from_summary(
        summary, name="example.samples", units="s", filters=filters
    )
    scalar = FloatMetric(name="another.scalar", units="s", filters=[], value=-3.0)
    values = {
        metric_key(distribution.name, filters): distribution,
        scalar.name: scalar,
        "example.undefined": None,
    }
    adapter = TypeAdapter(dict[str, Metric | None])
    for mode in ("python", "json"):
        dumped = adapter.dump_python(values, mode=mode, warnings="error")
        restored = adapter.validate_python(dumped)
        assert type(restored[scalar.name]) is FloatMetric
        assert (
            type(restored[metric_key(distribution.name, filters)]) is DistributionMetric
        )
        assert restored == values
    restored = adapter.validate_json(adapter.dump_json(values, warnings="error"))
    result = restored[metric_key(distribution.name, filters)]
    assert (
        result.model_dump(exclude={"name", "kind", "units", "filters"})
        == summary.model_dump()
    )
    assert result.filters == filters
    assert "example.undefined" in restored
    assert restored["example.undefined"] is None
    assert type(Metric.model_validate(distribution.model_dump())) is DistributionMetric


@pytest.mark.sanity
@pytest.mark.parametrize("value", [None, float("nan"), float("inf"), -float("inf")])
def test_float_requires_finite_non_null_value(value):
    """Undefined scalars cannot masquerade as measured float payloads.

    ## WRITTEN BY AI ##
    """
    with pytest.raises(ValidationError):
        FloatMetric(name="example.scalar", units="s", filters=[], value=value)


@pytest.mark.sanity
@pytest.mark.parametrize(
    "changes",
    [
        {"kind": "unknown"},
        {"filters": {}},
        {"filters": [{"key": "position", "value": 1}]},
        {"filters": [{"key": 1, "value": "1"}]},
        {"filters": [{"key": "position", "value": "1", "extra": "no"}]},
        {"name": "invalid-name"},
        {"unexpected": 1},
    ],
)
def test_malformed_registered_payloads_fail(changes):
    """Reject malformed kinds, envelope identities, and non-string dimensions.

    ## WRITTEN BY AI ##
    """
    payload = {
        "name": "example.scalar",
        "kind": "float",
        "units": "s",
        "filters": [],
        "value": 0.0,
        **changes,
    }
    with pytest.raises(ValidationError):
        TypeAdapter(Metric).validate_python(payload)


@pytest.mark.sanity
@pytest.mark.parametrize("missing", ["kind", "value", "name", "units", "filters"])
def test_payload_fields_are_required(missing):
    """Serialized payloads must contain the discriminator and complete envelope.

    ## WRITTEN BY AI ##
    """
    payload = FloatMetric(
        name="example.zero", units="s", filters=[], value=0
    ).model_dump()
    del payload[missing]
    with pytest.raises(ValidationError):
        TypeAdapter(Metric).validate_python(payload)


@pytest.mark.regression
def test_new_registered_kind_and_fresh_report_import():
    """Eager registration extends actual containers without a payload union.

    ## WRITTEN BY AI ##
    """
    program = textwrap.dedent("""
        from typing import Literal
        from guidellm.schemas import (
            Metric, FloatMetric, DistributionMetric, DistributionSummary,
        )
        from guidellm.schemas.benchmark.random import RandomArgs
        original_random = dict(RandomArgs.registry)

        @Metric.register("test_count")
        class CountMetric(Metric):
            kind: Literal["test_count"] = "test_count"
            count: int

        from guidellm.benchmark.schemas import (
            GenerativeBenchmarksReport, GenerativeMetrics,
        )
        from tests.unit.benchmark.html_report_fixtures import empty_metrics_base
        entries = [
            CountMetric(name="example.count", units="requests", filters=[], count=2),
            FloatMetric(name="example.zero", units="s", filters=[], value=0),
            DistributionMetric.from_summary(
                DistributionSummary.from_values([1, 2]), name="example.samples",
                units="s", filters=[],
            ),
        ]
        payload = {**empty_metrics_base().model_dump(), **{v.name: v for v in entries}}
        metrics = GenerativeMetrics.model_validate(payload)
        restored = GenerativeMetrics.model_validate_json(
            metrics.model_dump_json(warnings="error")
        )
        for value in entries:
            assert type(restored.metric_entries[value.name]) is type(value)
        schema = GenerativeMetrics.model_json_schema()
        mapping = schema["additionalProperties"]["anyOf"][0]["discriminator"]["mapping"]
        assert set(mapping) == {"float", "distribution", "test_count"}
        assert RandomArgs.registry == original_random
        try:
            Metric.register("test_count")(CountMetric)
        except ValueError:
            pass
        else:
            raise AssertionError("duplicate registration accepted")
        try:
            Metric(name="example.base", kind="float", units="s", filters=[])
        except TypeError:
            pass
        else:
            raise AssertionError("abstract registry root instantiated")
    """)
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", program], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
