"""
Unit tests for the self-contained HTML benchmark report output.

## WRITTEN BY AI ##
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from guidellm.benchmark.outputs.html import (
    GenerativeBenchmarkerHTML,
    HTMLBenchmarkOutputArgs,
    build_report_view,
    render_html_report,
)
from guidellm.benchmark.schemas import GenerativeAudioMetricsSummary
from guidellm.benchmark.schemas.accumulator import GenerativeRequestsAccumulator
from guidellm.benchmark.schemas.metrics import GenerativeTurnMetrics
from guidellm.benchmark.schemas.warnings import BenchmarkWarning
from guidellm.scheduler import (
    AsyncConstantStrategy,
    ConcurrentStrategy,
    ThroughputStrategy,
)
from guidellm.schemas import (
    DistributionSummary,
    GenerativeRequestStats,
    RequestInfo,
    RequestTimings,
    StatusBreakdown,
    UsageMetrics,
)
from guidellm.schemas.backends import OpenAIWebSocketBackendArgs
from guidellm.schemas.benchmark import BenchmarkOutputArgs
from tests.unit.benchmark.html_report_fixtures import (
    make_benchmark as _make_benchmark,
)
from tests.unit.benchmark.html_report_fixtures import (
    make_request as _make_request,
)
from tests.unit.benchmark.html_report_fixtures import (
    make_scenario as _scenario,
)
from tests.unit.benchmark.html_report_fixtures import (
    report as _report,
)


def test_audio_html_report_exposes_quality_metrics_and_zero_values():
    """Render audio quality distributions, retaining a measured zero value.

    :return: None.
    ## WRITTEN BY AI ##
    """
    stats = GenerativeRequestStats(
        request_id="audio-report",
        info=RequestInfo(
            request_id="audio-report",
            status="completed",
            timings=RequestTimings(request_start=1, request_end=2, resolve_end=2),
        ),
        input_metrics=UsageMetrics(),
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
    benchmark = _make_benchmark(strategy=ConcurrentStrategy(streams=1), rps=1, tps=0)
    benchmark.metrics.audio = GenerativeAudioMetricsSummary.compile([stats], [], [])
    benchmark.metrics.audio.audio_throughput = 0.01
    benchmark.metrics.audio.aggregate_rtf = 0.5

    view = build_report_view(_report(benchmark))
    audio_view = view["details"]["modality_sections"]["audio"]
    frame_metric = next(
        metric for metric in audio_view["metrics"] if metric["key"] == "samples"
    )
    assert frame_metric["label"] == "Frames"
    assert frame_metric["rows"][0]["output_mean"] == 2400
    summary_row = audio_view["summary_rows"][0]
    assert summary_row["generated_audio_s"] == pytest.approx(0.1)
    assert summary_row["audio_throughput"] == pytest.approx(0.01)
    assert summary_row["aggregate_rtf"] == pytest.approx(0.5)

    html = render_html_report(view)

    assert "Frames" in html
    assert "TTFP (ms)" in html
    assert "Underrun (seconds)" in html
    assert "Continuity OK rate (0-1)" in html


@pytest.mark.smoke
def test_from_args_creates_instance():
    """
    HTML args should construct a GenerativeBenchmarkerHTML instance.

    ## WRITTEN BY AI ##
    """
    args = HTMLBenchmarkOutputArgs(path=Path("report.html"))
    output = GenerativeBenchmarkerHTML.from_args(args)
    assert output.output_path == Path("report.html")


@pytest.mark.smoke
def test_from_args_rejects_wrong_type():
    """
    Non-HTML args should raise TypeError.

    ## WRITTEN BY AI ##
    """

    class DummyArgs(BenchmarkOutputArgs):
        kind: str = "dummy"

    with pytest.raises(TypeError, match="Expected HTMLBenchmarkOutputArgs"):
        GenerativeBenchmarkerHTML.from_args(DummyArgs(kind="dummy"))


@pytest.mark.sanity
def test_build_report_view_single_and_multi_run():
    """
    Compact view should expose p95/p99 values and peak-throughput KPIs.

    ## WRITTEN BY AI ##
    """
    single_report = _report(
        _make_benchmark(
            strategy=AsyncConstantStrategy(rate=2.0),
            rps=2.0,
            tps=40.0,
        )
    )
    single_view = build_report_view(single_report)
    assert single_view["header"]["multi_run"] is False
    assert single_view["header"]["has_multi_turn"] is False
    assert single_view["runs"][0]["ttft_p95_ms"] == 150.0
    assert single_view["runs"][0]["ttft_p99_ms"] == 180.0
    assert single_view["runs"][0]["label"] == "constant@2.00"
    assert single_view["runs"][0]["configured_request_rate"] == 2.0
    assert "kpis" not in single_view
    assert "modalities" not in single_view["runs"][0]
    assert single_view["runs"][0]["total_tps"] == 40.0
    assert single_view["runs"][0]["interactivity"] == pytest.approx(
        1.0 / (14.0 / 1000.0)
    )

    multi_report = _report(
        _make_benchmark(
            strategy=ConcurrentStrategy(streams=2),
            rps=1.0,
            tps=20.0,
            measure_start=1_700_000_000.0,
            itl_median_ms=10.0,
        ),
        _make_benchmark(
            strategy=ConcurrentStrategy(streams=4),
            rps=2.0,
            tps=50.0,
            measure_start=1_700_000_010.0,
            itl_median_ms=28.0,
        ),
    )
    multi_view = build_report_view(multi_report)
    assert multi_view["header"]["multi_run"] is True
    assert multi_view["header"]["peak_index"] == 1
    assert "kpis" not in multi_view
    assert multi_view["runs"][1]["total_tps"] == 50.0
    assert multi_view["runs"][1]["label"] == "concurrent@4"
    assert multi_view["runs"][1]["concurrency"] == 4.0
    assert multi_view["runs"][1]["configured_concurrency"] == 4
    assert multi_view["runs"][0]["configured_concurrency"] == 2
    assert multi_view["runs"][0]["configured_request_rate"] is None
    assert multi_view["runs"][1]["configured_request_rate"] is None
    assert multi_view["runs"][0]["interactivity"] == pytest.approx(100.0)
    assert multi_view["runs"][1]["interactivity"] == pytest.approx(
        1.0 / (28.0 / 1000.0)
    )

    throughput_report = _report(
        _make_benchmark(
            strategy=ThroughputStrategy(max_concurrency=8),
            rps=3.0,
            tps=60.0,
        )
    )
    throughput_view = build_report_view(throughput_report)
    assert throughput_view["runs"][0]["strategy"] == "throughput"
    assert throughput_view["runs"][0]["configured_concurrency"] == 8
    assert throughput_view["runs"][0]["configured_request_rate"] is None

    unlimited_throughput = _report(
        _make_benchmark(
            strategy=ThroughputStrategy(),
            rps=4.0,
            tps=80.0,
        )
    )
    unlimited_view = build_report_view(unlimited_throughput)
    assert unlimited_view["runs"][0]["configured_concurrency"] is None
    assert unlimited_view["runs"][0]["configured_request_rate"] is None


@pytest.mark.sanity
def test_build_report_view_omits_interactivity_without_compiled_metric():
    """
    The view omits interactivity when the compiled distribution is absent.

    ## WRITTEN BY AI ##
    """
    benchmark = _make_benchmark(
        strategy=AsyncConstantStrategy(rate=2.0),
        rps=2.0,
        tps=40.0,
        itl_median_ms=20.0,
    )
    benchmark.metrics.interactivity = None

    row = build_report_view(_report(benchmark))["runs"][0]

    assert row["interactivity"] is None


@pytest.mark.sanity
def test_header_model_prefers_resolved_backend_info():
    """
    Header model should prefer the resolved per-run backend model.

    ## WRITTEN BY AI ##
    """
    report = _report(
        _make_benchmark(
            strategy=ConcurrentStrategy(streams=4),
            rps=2.0,
            tps=50.0,
            backend_model="Qwen/Qwen3-0.6B",
        ),
        scenario=_scenario(model=""),
    )
    view = build_report_view(report)
    assert view["header"]["model"] == "Qwen/Qwen3-0.6B"


@pytest.mark.regression
def test_header_target_masks_url_password():
    """The header target hides a password given in the backend target URL."""
    scenario = _scenario()
    scenario.spec.backend.target = "http://user:url-secret@localhost:8000"
    report = _report(
        _make_benchmark(strategy=ConcurrentStrategy(streams=4), rps=2.0, tps=50.0),
        scenario=scenario,
    )

    view = build_report_view(report)

    assert view["header"]["target"] == "http://user:**********@localhost:8000"


@pytest.mark.regression
def test_header_ignores_non_json_backend_fields():
    """Only the target is dumped, so a non-JSON probe value does not break it."""
    scenario = _scenario()
    scenario.spec.backend = OpenAIWebSocketBackendArgs(
        target="user:url-secret@localhost:8000",
        validate_backend={"url": "http://localhost:8000/health", "x": object()},
    )
    report = _report(
        _make_benchmark(strategy=ConcurrentStrategy(streams=4), rps=2.0, tps=50.0),
        scenario=scenario,
    )

    view = build_report_view(report)

    assert view["header"]["target"] == "user:**********@localhost:8000"


@pytest.mark.sanity
def test_build_report_view_multi_turn():
    """
    Multi-turn requests should produce per-turn aggregates with latency percentiles.

    ## WRITTEN BY AI ##
    """
    requests = [
        _make_request(
            0,
            latency_s=0.2,
            ttft_ms=80.0,
            itl_ms=10.0,
            prompt_tokens=50,
            history_len=0,
            start_time=10.0,
        ),
        _make_request(
            0,
            latency_s=0.22,
            ttft_ms=85.0,
            itl_ms=11.0,
            prompt_tokens=55,
            history_len=0,
            start_time=11.0,
        ),
        _make_request(
            1,
            latency_s=0.4,
            ttft_ms=120.0,
            itl_ms=14.0,
            prompt_tokens=120,
            history_len=1,
            start_time=12.0,
        ),
        _make_request(
            1,
            latency_s=0.45,
            ttft_ms=130.0,
            itl_ms=15.0,
            prompt_tokens=130,
            history_len=1,
            start_time=13.0,
        ),
        _make_request(
            2,
            latency_s=0.7,
            ttft_ms=180.0,
            itl_ms=18.0,
            prompt_tokens=220,
            history_len=2,
            start_time=14.0,
        ),
    ]
    report = _report(
        _make_benchmark(
            strategy=AsyncConstantStrategy(rate=1.0),
            rps=1.5,
            tps=30.0,
            requests=requests,
        )
    )
    view = build_report_view(report)
    assert view["header"]["has_multi_turn"] is True
    assert view["by_turn"] is not None
    assert [row["turn_index"] for row in view["by_turn"]] == [0, 1, 2]
    assert view["by_turn"][2]["prompt_tokens_median"] == 220.0
    assert view["by_turn"][2]["request_latency_p95_ms"] is not None
    # Single-agent multi-turn: no agent filter note; picker not needed.
    assert view["turn_note"] is None
    assert view["turn_agents"] is not None
    assert len(view["turn_agents"]) == 1
    assert view["turn_agents"][0]["is_subagent"] is False
    assert view["turn_samples"] is not None
    assert len(view["turn_samples"]) == 5
    assert all("use_history_axis" not in row for row in view["by_turn"])
    # Turn P95 matches DistributionSummary for the single turn-2 sample.
    turn2_latency_ms = float(requests[4].request_latency) * 1000.0
    expected = DistributionSummary.from_values([turn2_latency_ms]).percentiles.p95
    assert view["by_turn"][2]["request_latency_p95_ms"] == expected


def _benchmark_with_turns(measured, retained, errored=()):
    """
    Build per-turn metrics from ``measured`` and saved records from ``retained``.

    ## WRITTEN BY AI ##
    """
    benchmark = _make_benchmark(
        strategy=AsyncConstantStrategy(rate=1.0),
        rps=1.5,
        tps=30.0,
        requests=retained,
    )
    benchmark.metrics.request_totals = StatusBreakdown(
        successful=len(measured),
        incomplete=0,
        errored=len(errored),
        total=len(measured) + len(errored),
    )
    completed = GenerativeRequestsAccumulator(requests_stats=list(measured))
    failed = GenerativeRequestsAccumulator(requests_stats=list(errored))

    def window(**event):
        return (
            completed.get_within_range(0.0, 100.0, **event),
            [],
            failed.get_within_range(0.0, 100.0, **event),
        )

    benchmark.metrics.turns = GenerativeTurnMetrics.compile_by_turn(
        requests=window(),
        first_token_requests=window(end_func=lambda req: req.first_token_iteration),
        after_first_token_requests=window(
            start_func=lambda req: req.first_token_iteration
        ),
    )
    return benchmark


def _turn_request(turn_index, latency_s, itl_ms=10.0, output_tokens=4):
    """
    Build one successful request at the given turn position.

    ## WRITTEN BY AI ##
    """
    return _make_request(
        turn_index,
        latency_s=latency_s,
        ttft_ms=100.0,
        itl_ms=itl_ms,
        prompt_tokens=100 * (turn_index + 1),
        output_tokens=output_tokens,
        history_len=turn_index,
        start_time=10.0 + latency_s,
    )


@pytest.mark.sanity
@pytest.mark.parametrize(
    "retained_indices",
    [
        # sample_size keeps a subset, here none from turn 0
        [2, 5],
        # warmup requests are saved as records but are not measured
        [0, 1, 2, 3, 4, 5, 6],
        # only one turn survives sampling
        [2],
    ],
    ids=["sampled", "warmup", "sampled-one-turn"],
)
def test_build_report_view_by_turn_uses_compiled_metrics(retained_indices):
    """
    Counts, latency and first-token times come from the measured requests.

    History length still comes from the saved records.

    ## WRITTEN BY AI ##
    """
    records = [
        _turn_request(0, 0.2),
        _turn_request(0, 0.3),
        _turn_request(1, 0.4),
        _turn_request(1, 0.5),
        _turn_request(2, 0.6),
        _turn_request(2, 0.7),
        _turn_request(0, 9.0),  # warmup: saved, but outside the measured set
    ]
    benchmark = _benchmark_with_turns(
        measured=records[:6], retained=[records[i] for i in retained_indices]
    )

    rows = build_report_view(_report(benchmark))["by_turn"]

    assert [row["turn_index"] for row in rows] == [0, 1, 2]
    assert [row["count"] for row in rows] == [2, 2, 2]
    for row, turn in zip(rows, benchmark.metrics.turns, strict=True):
        latency = turn.request_latency.successful.percentiles
        assert row["request_latency_p95_ms"] == latency.p95 * 1000.0
        assert (
            row["ttft_p99_ms"] == turn.time_to_first_token_ms.successful.percentiles.p99
        )
    assert rows[1]["history_len_median"] == 1.0
    assert rows[1]["prompt_tokens_median"] == 200.0


@pytest.mark.sanity
def test_build_report_view_by_turn_blank_without_first_token_times():
    """
    A turn with no first-token timing is blank rather than zero.

    ## WRITTEN BY AI ##
    """
    records = [_turn_request(0, 0.2), _turn_request(1, 0.4)]
    timings = records[1].info.timings
    timings.first_token_iteration = None
    timings.first_output_token_iteration = None
    timings.last_token_iteration = None
    benchmark = _benchmark_with_turns(records, records)

    rows = build_report_view(_report(benchmark))["by_turn"]

    assert rows[0]["ttft_p95_ms"] == pytest.approx(100.0)
    for key in ("ttft_p95_ms", "ttft_p99_ms", "itl_p95_ms", "itl_p99_ms"):
        assert rows[1][key] is None, key


@pytest.mark.sanity
def test_build_report_view_by_turn_weights_itl_by_output_tokens():
    """
    Inter-token latency percentiles weight each request by its output tokens.

    ## WRITTEN BY AI ##
    """
    records = [
        _turn_request(0, 0.2),
        _turn_request(1, 0.4, itl_ms=10.0, output_tokens=100),
        _turn_request(1, 0.5, itl_ms=50.0, output_tokens=2),
    ]
    benchmark = _benchmark_with_turns(records, records)

    rows = build_report_view(_report(benchmark))["by_turn"]

    # Without the weights this would be 50.
    assert rows[1]["itl_p95_ms"] == pytest.approx(10.0)


@pytest.mark.sanity
@pytest.mark.parametrize(
    ("prompt_tokens", "expected"),
    [([None, None], None), ([100, None, None], 100.0), ([0, 0], 0.0)],
    ids=["all-missing", "some-missing", "zero"],
)
def test_build_report_view_by_turn_prompt_tokens_skip_missing(prompt_tokens, expected):
    """
    Missing prompt token counts are left out and a real zero is kept.

    ## WRITTEN BY AI ##
    """
    records = [_turn_request(0, 0.2)]
    for position, count in enumerate(prompt_tokens):
        record = _turn_request(1, 0.4 + position / 10)
        record.input_metrics.text_tokens = count
        records.append(record)
    benchmark = _benchmark_with_turns(records, records)

    rows = build_report_view(_report(benchmark))["by_turn"]

    assert rows[1]["prompt_tokens_median"] == expected
    assert rows[1]["prompt_tokens_p95"] == expected


@pytest.mark.sanity
def test_build_report_view_by_turn_counts_successful_requests_only():
    """
    Failed requests do not add rows or change values.

    ## WRITTEN BY AI ##
    """

    def request(turn, scale, start):
        return _make_request(
            turn,
            latency_s=0.2 * scale,
            ttft_ms=100.0 * scale,
            itl_ms=10.0 * scale,
            prompt_tokens=100 * scale,
            history_len=turn,
            start_time=start,
        )

    ok = [request(turn, turn + 1, 10.0 + turn) for turn in (0, 1, 2)]
    failed = [request(turn, 9, 20.0 + turn) for turn in (1, 3)]
    benchmark = _benchmark_with_turns(ok, ok, failed)

    rows = build_report_view(_report(benchmark))["by_turn"]

    assert [row["turn_index"] for row in rows] == [0, 1, 2]
    assert [row["count"] for row in rows] == [1, 1, 1]
    for key, expected in {
        "request_latency_p95_ms": [200.0, 400.0, 600.0],
        "request_latency_p99_ms": [200.0, 400.0, 600.0],
        "ttft_p95_ms": [100.0, 200.0, 300.0],
        "itl_p95_ms": [10.0, 20.0, 30.0],
        "prompt_tokens_median": [100.0, 200.0, 300.0],
        "prompt_tokens_p95": [100.0, 200.0, 300.0],
    }.items():
        assert [row[key] for row in rows] == pytest.approx(expected), key


@pytest.mark.sanity
@pytest.mark.parametrize(
    "retained_indices",
    [[0, 1], [0, 1, 4, 5], [0, 1, 2, 3]],
    ids=["sampled", "sampled-with-warmup", "all"],
)
def test_build_report_view_by_turn_notes_measured_requests(retained_indices):
    """
    The note gives the measured request count whichever records were saved.

    ## WRITTEN BY AI ##
    """
    # The last two are warmup: saved, but outside the measured set.
    records = [_turn_request(turn % 2, 0.2 + turn / 10) for turn in range(6)]
    benchmark = _benchmark_with_turns(
        measured=records[:4], retained=[records[i] for i in retained_indices]
    )

    note = build_report_view(_report(benchmark))["turn_note"]

    assert "all 4 measured" in note


@pytest.mark.sanity
def test_build_report_view_by_turn_kept_when_only_subagents_have_turns():
    """
    Single-turn parents with multi-turn sub-agents still show the By turn section.

    ## WRITTEN BY AI ##
    """
    requests = [
        _make_request(
            turn_index,
            latency_s=0.2,
            ttft_ms=100.0,
            itl_ms=10.0,
            prompt_tokens=50,
            history_len=turn_index,
            start_time=10.0 + position,
            agent_id=agent_id,
        )
        for position, (turn_index, agent_id) in enumerate(
            [(0, "default"), (0, "worker"), (1, "worker")]
        )
    ]
    benchmark = _benchmark_with_turns(measured=requests, retained=requests)

    view = build_report_view(_report(benchmark))

    assert view["turn_samples"] is not None
    assert [row["turn_index"] for row in view["by_turn"]] == [0]


@pytest.mark.sanity
def test_build_report_view_multi_turn_subagents_only_defaults_to_all():
    """
    When every agent is a subagent, default by_turn uses all requests.

    ## WRITTEN BY AI ##
    """
    requests = [
        _make_request(
            0,
            agent_id="primary",
            latency_s=0.2,
            ttft_ms=80.0,
            itl_ms=10.0,
            prompt_tokens=50,
            history_len=0,
            start_time=10.0,
        ),
        _make_request(
            1,
            agent_id="primary",
            latency_s=0.3,
            ttft_ms=90.0,
            itl_ms=11.0,
            prompt_tokens=60,
            history_len=1,
            start_time=11.0,
        ),
        _make_request(
            2,
            agent_id="primary",
            latency_s=0.4,
            ttft_ms=100.0,
            itl_ms=12.0,
            prompt_tokens=70,
            history_len=2,
            start_time=12.0,
        ),
        _make_request(
            0,
            agent_id="other",
            latency_s=0.9,
            ttft_ms=200.0,
            itl_ms=20.0,
            prompt_tokens=40,
            history_len=0,
            start_time=13.0,
        ),
    ]
    report = _report(
        _make_benchmark(
            strategy=AsyncConstantStrategy(rate=1.0),
            rps=1.0,
            tps=20.0,
            requests=requests,
        )
    )
    view = build_report_view(report)
    assert view["by_turn"] is not None
    assert [row["turn_index"] for row in view["by_turn"]] == [0, 1, 2]
    # Turn 0 mixes primary + other when defaulting to all requests.
    assert view["by_turn"][0]["count"] == 2
    assert view["turn_note"] is not None
    assert "all requests" in view["turn_note"]
    assert "4/4 requests" in view["turn_note"]

    agents = view["turn_agents"]
    assert agents is not None
    assert len(agents) == 2
    assert agents[0]["id"] == "primary"
    assert agents[0]["count"] == 3
    assert agents[0]["is_subagent"] is True
    assert agents[1]["id"] == "other"
    assert agents[1]["count"] == 1
    assert agents[1]["is_subagent"] is True

    samples = view["turn_samples"]
    assert samples is not None
    assert len(samples) == 4
    assert {s["agent_id"] for s in samples} == {"primary", "other"}
    assert all(
        set(s)
        >= {
            "turn_index",
            "agent_id",
            "latency_ms",
            "ttft_ms",
            "itl_ms",
            "prompt_tokens",
            "history_len",
        }
        for s in samples
    )


@pytest.mark.sanity
def test_build_report_view_turn_agents_marks_default_vs_subagent():
    """
    Parent+subagent runs default by_turn to parent agents only.

    ## WRITTEN BY AI ##
    """
    requests = [
        _make_request(
            0,
            agent_id="default",
            latency_s=0.2,
            ttft_ms=80.0,
            itl_ms=10.0,
            prompt_tokens=50,
            history_len=0,
            start_time=10.0,
        ),
        _make_request(
            1,
            agent_id="default",
            latency_s=0.3,
            ttft_ms=90.0,
            itl_ms=11.0,
            prompt_tokens=60,
            history_len=1,
            start_time=11.0,
        ),
        _make_request(
            0,
            agent_id="worker",
            latency_s=0.5,
            ttft_ms=110.0,
            itl_ms=14.0,
            prompt_tokens=40,
            history_len=0,
            start_time=12.0,
        ),
        _make_request(
            1,
            agent_id="worker",
            latency_s=0.55,
            ttft_ms=120.0,
            itl_ms=15.0,
            prompt_tokens=45,
            history_len=1,
            start_time=13.0,
        ),
    ]
    view = build_report_view(
        _report(
            _make_benchmark(
                strategy=AsyncConstantStrategy(rate=1.0),
                rps=1.0,
                tps=20.0,
                requests=requests,
            )
        )
    )
    agents = {a["id"]: a for a in (view["turn_agents"] or [])}
    assert agents["default"]["label"] == "default"
    assert agents["default"]["is_subagent"] is False
    assert agents["worker"]["is_subagent"] is True
    assert agents["default"]["count"] == 2
    assert agents["worker"]["count"] == 2
    # Tie on count: lexicographic label puts default before worker.
    assert [a["id"] for a in view["turn_agents"]] == ["default", "worker"]
    assert view["turn_note"] is not None
    assert "parent agents only" in view["turn_note"]
    assert "2/4 requests" in view["turn_note"]
    # Default by_turn uses parent agents only.
    assert [row["turn_index"] for row in view["by_turn"]] == [0, 1]
    assert all(row["count"] == 1 for row in view["by_turn"])
    assert view["by_turn"][0]["prompt_tokens_median"] == 50.0
    assert view["by_turn"][1]["prompt_tokens_median"] == 60.0


@pytest.mark.asyncio
@pytest.mark.sanity
async def test_finalize_writes_self_contained_html(tmp_path: Path):
    """
    Finalize should write a standalone HTML file with embedded metrics.

    ## WRITTEN BY AI ##
    """
    report = _report(
        _make_benchmark(
            strategy=AsyncConstantStrategy(rate=1.0),
            rps=1.0,
            tps=20.0,
        ),
        _make_benchmark(
            strategy=AsyncConstantStrategy(rate=2.0),
            rps=2.0,
            tps=45.0,
            measure_start=1_700_000_010.0,
        ),
    )
    output_file = tmp_path / "benchmarks.html"
    path = await GenerativeBenchmarkerHTML(output_path=output_file).finalize(report)
    assert path == output_file
    assert path.exists()
    content = path.read_text(encoding="utf-8")

    assert "GuideLLM" in content
    assert "window.GUIDELLM_REPORT" in content
    assert "ttft_p95_ms" in content
    assert "ttft_p99_ms" in content
    assert "total_tps" in content
    assert re.search(r'<link[^>]+href=["\']https?://', content) is None
    assert re.search(r'<script[^>]+src=["\']https?://', content) is None
    assert "vllm-project.github.io" not in content


@pytest.mark.sanity
def test_render_html_includes_embedded_assets():
    """
    Rendered HTML should inline CSS and JS without template placeholders.

    ## WRITTEN BY AI ##
    """
    report = _report(
        _make_benchmark(
            strategy=AsyncConstantStrategy(rate=1.5),
            rps=1.5,
            tps=30.0,
        )
    )
    html = render_html_report(build_report_view(report))
    assert "<style>" in html
    assert "function" in html
    assert "__GUIDELLM_REPORT_CSS__" not in html
    assert "__GUIDELLM_REPORT_JS__" not in html
    assert "__GUIDELLM_REPORT_JSON__" not in html
    assert "__GUIDELLM_STATIC_TABLE__" not in html
    assert "__GUIDELLM_WARNINGS__" not in html
    assert "__GUIDELLM_KPI_RPS__" not in html
    assert "static-summary" in html
    assert "<noscript>" not in html
    assert "require JavaScript" in html
    assert 'id="kpi-rps">' in html
    assert "constant@1.50" in html
    # Peak-run defaults are embedded for no-JS viewers.
    assert re.search(r'id="kpi-rps">[^<—]+</div>', html)
    assert re.search(r'id="meta-model">[^<—]+</span>', html)
    assert 'class="help-q"' in html
    assert "Time to First Token (TTFT)" in html
    assert "var HELP" in html
    assert "help-tip-also" in html
    assert 'also: ["p95", "p99"]' in html
    assert 'role="tablist"' in html
    assert "Latency components" in html
    assert "prompt_vs_turn" not in html
    assert "function niceNum" not in html
    assert "function drawStackedBars" not in html
    assert "function drawGroupedBars" not in html
    assert "COLORS.itl" in html
    assert "card-spaced" in html
    assert "modality-sections" in html
    assert 'style="margin-top:16px"' not in html
    assert 'id="turn-agent-filter"' in html
    assert "setupTurnAgentFilter" in html
    assert "turn-agent-mode" in html
    assert "All Requests" in html
    assert "Parent agents only" in html
    assert "Subagents only" in html
    assert "Specific agents" not in html
    assert "turn-agent-checks" not in html
    assert 'class="warning-card"' not in html


def _sample_warning(*, message: str | None = None) -> BenchmarkWarning:
    """
    Build one warning record for HTML report fixtures.

    ## WRITTEN BY AI ##
    """
    return BenchmarkWarning(
        code="generation_delay",
        message=message or "mean generation delay was 40% of mean request latency.",
        observed=0.4,
        target=0.25,
        unit="ratio",
        sample_count=1,
        note="See https://example.com/warnings",
    )


@pytest.mark.sanity
def test_warning_cards_include_message_and_note():
    """
    A warning becomes a card under the header with its message and note.

    ## WRITTEN BY AI ##
    """
    benchmark = _make_benchmark(
        strategy=AsyncConstantStrategy(rate=2.0),
        rps=2.0,
        tps=40.0,
    ).model_copy(update={"warnings": [_sample_warning()]})
    view = build_report_view(_report(benchmark))
    html = render_html_report(view)

    assert view["warnings"] == [
        {
            "strategy": "constant@2.00",
            "code": "generation_delay",
            "message": "mean generation delay was 40% of mean request latency.",
            "observed": 0.4,
            "operator": "gt",
            "target": 0.25,
            "unit": "ratio",
            "sample_count": 1,
            "note": "See https://example.com/warnings",
        }
    ]
    assert 'class="warnings"' in html
    assert 'class="warning-card"' in html
    assert "mean generation delay was 40% of mean request latency." in html
    assert "See https://example.com/warnings" in html
    assert 'class="warning-card-context"' not in html


@pytest.mark.sanity
def test_warning_cards_label_each_run_in_a_multi_run_report():
    """
    Multi-run reports name the strategy on each warning card.

    ## WRITTEN BY AI ##
    """
    first = _make_benchmark(
        strategy=ConcurrentStrategy(streams=2),
        rps=1.0,
        tps=20.0,
    ).model_copy(update={"warnings": [_sample_warning()]})
    second = _make_benchmark(
        strategy=ConcurrentStrategy(streams=4),
        rps=2.0,
        tps=50.0,
        measure_start=1_700_000_010.0,
    )
    html = render_html_report(build_report_view(_report(first, second)))

    assert "concurrent@2" in html
    assert 'class="warning-card-context"' in html


@pytest.mark.sanity
def test_warning_card_escapes_message_html():
    """
    Warning text is escaped so it cannot inject markup into the report.

    ## WRITTEN BY AI ##
    """
    benchmark = _make_benchmark(
        strategy=AsyncConstantStrategy(rate=2.0),
        rps=2.0,
        tps=40.0,
    ).model_copy(
        update={
            "warnings": [
                _sample_warning(message='delay <script>alert("x")</script>'),
            ]
        }
    )
    html = render_html_report(build_report_view(_report(benchmark)))

    assert "<script>alert" not in html
    assert "&lt;script&gt;" in html
