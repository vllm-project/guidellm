"""Flat registered metrics at the actual report persistence boundary."""

from __future__ import annotations

import json

import pytest
import yaml
from pydantic import ValidationError

from guidellm.benchmark.schemas import GenerativeBenchmarksReport, GenerativeMetrics
from guidellm.scheduler import ConcurrentStrategy
from guidellm.schemas import DistributionMetric, FloatMetric
from tests.unit.benchmark.html_report_fixtures import make_benchmark, report
from tests.unit.benchmark.schemas.test_metrics import (
    _make_accumulator,
    _phase_stats,
    _speculative_stats,
)


@pytest.mark.regression
@pytest.mark.parametrize("format_", ["json", "yaml"])
@pytest.mark.parametrize("available", [True, False])
@pytest.mark.parametrize("verified", [True, False])
def test_registered_metrics_report_round_trip(
    tmp_path, mocker, format_, available, verified
):
    """Persist concrete payloads, null identities, legacy fields, and schema version.

    ## WRITTEN BY AI ##
    """
    requests = [_phase_stats("phase", [0, 0], [2, 2], 0, 3)] if available else []
    if available and verified:
        raw_metrics = requests[0].response_metrics.speculative_decoding
        raw_metrics.num_verified_draft_tokens = 3
        raw_metrics.per_step_verified = [1, 2]
    metrics = GenerativeMetrics.compile(_make_accumulator(requests, 10, 20))
    benchmark = make_benchmark(strategy=ConcurrentStrategy(streams=1), rps=1, tps=10)
    benchmark.metrics = metrics
    original = report(benchmark)
    compile_ = mocker.patch.object(
        GenerativeMetrics,
        "_compile_dynamic_metrics",
        side_effect=AssertionError("loading must not calculate metrics"),
    )
    path = tmp_path / f"benchmarks.{format_}"
    original.save_file(path, format_)
    raw = (
        json.loads(path.read_text())
        if format_ == "json"
        else yaml.safe_load(path.read_text())
    )
    serialized = raw["benchmarks"][0]["metrics"]
    assert "speculative_decoding" not in serialized
    assert raw["metadata"]["version"] == 2
    assert {k: v for k, v in serialized.items() if k not in metrics.metric_entries} == (
        metrics.model_dump(mode="json", exclude=set(metrics.metric_entries))
    )
    restored = GenerativeBenchmarksReport.load_file(path)
    assert restored.model_dump(mode="json", warnings="error") == original.model_dump(
        mode="json", warnings="error"
    )
    assert (
        GenerativeBenchmarksReport.model_validate(original.model_dump()).model_dump(
            mode="json"
        )
        == raw
    )
    if available:
        entries = restored.benchmarks[0].metrics.metric_entries
        assert (
            type(entries["speculative_decoding.acceptance_length"])
            is DistributionMetric
        )
        assert (
            type(entries["speculative_decoding.pooled_acceptance_rate"]) is FloatMetric
        )
        assert entries["speculative_decoding.pooled_acceptance_rate"].value == 0
        for family, expected_mean in (("acceptance_length", 1), ("acceptance_rate", 0)):
            step = entries[f"speculative_decoding.per_step_{family}"]
            assert isinstance(step, DistributionMetric)
            assert step.count == 2
            assert step.mean == expected_mean
        null_key = (
            "speculative_decoding.pooled_acceptance_length[generation_phase=reasoning]"
        )
        assert null_key in entries
        assert entries[null_key] is None
        position_key = (
            "speculative_decoding.cumulative_acceptance"
            "[generation_phase=reasoning,draft_position=2]"
        )
        assert [(f.key, f.value) for f in entries[position_key].filters] == [
            ("generation_phase", "reasoning"),
            ("draft_position", "2"),
        ]
        assert entries[position_key].count == 0
        if verified:
            assert (
                entries["speculative_decoding.pooled_verified_acceptance_rate"].value
                == 0
            )
            assert (
                entries["speculative_decoding.pooled_verification_length"].value == 1.5
            )
            assert (
                entries["speculative_decoding.per_step_verification_length"].count == 2
            )
            assert (
                entries[
                    "speculative_decoding.pooled_verification_length[generation_phase=reasoning]"
                ]
                is None
            )
        else:
            assert not any("verifi" in key for key in entries)
    else:
        assert not restored.benchmarks[0].metrics.metric_entries
    compile_.assert_not_called()


@pytest.mark.regression
def test_typed_extra_schema_and_validation():
    """Reject invalid loaded identities/payloads and describe nullable registered kinds.

    ## WRITTEN BY AI ##
    """
    metrics = GenerativeMetrics.compile(
        _make_accumulator([_speculative_stats("zero", 0, 0, 0, [0, 0])], 10, 20)
    )
    schema = GenerativeMetrics.model_json_schema()
    additional = schema["additionalProperties"]["anyOf"]
    assert {"type": "null"} in additional
    assert set(additional[0]["discriminator"]["mapping"]) == {"float", "distribution"}
    assert "metric_entries" not in schema["properties"]
    assert "speculative_decoding" not in schema["properties"]
    assert len(schema["properties"]) == 38
    legacy = metrics.model_dump(exclude=set(metrics.metric_entries))
    assert GenerativeMetrics.model_validate(legacy).model_dump() == legacy
    payload = FloatMetric(name="example.valid", units="s", filters=[], value=0)
    for extras in (
        {"example.wrong": payload},
        {"example.invalid[]": None},
        {"external_extension": 7},
        {"example.unknown": {"kind": "unknown", "name": "example.unknown"}},
    ):
        with pytest.raises(ValidationError):
            GenerativeMetrics.model_validate({**legacy, **extras})
    assert "speculative_decoding.pooled_acceptance_rate" in metrics.model_dump()
    assert "speculative_decoding.pooled_acceptance_rate" not in metrics.model_dump(
        exclude_none=True
    )
