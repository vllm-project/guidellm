import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from guidellm.benchmark.outputs.csv import GenerativeBenchmarkerCSV
from guidellm.benchmark.schemas.accumulator import GenerativeBenchmarkAccumulator
from guidellm.benchmark.schemas.metrics import (
    GenerativeAudioMetricsSummary,
    GenerativeMetrics,
    SLOAttainmentSummary,
)
from guidellm.benchmark.schemas.warnings import BenchmarkWarning
from guidellm.scheduler import (
    AsyncConstantStrategy,
    ConcurrentStrategy,
    ThroughputStrategy,
)
from guidellm.schemas import (
    GenerativeRequestStats,
    RequestInfo,
    RequestTimings,
    SampleUncertainty,
    StatusDistributionSummary,
    UsageMetrics,
)
from guidellm.schemas.base.statistics import PERCENTILE_PROBABILITIES
from guidellm.schemas.benchmark import GoodputSLO
from tests.unit.benchmark.html_report_fixtures import (
    make_benchmark,
    metric_summary,
    report,
)


class TestAlignColumns:
    """
    Tests for _align_columns ensuring correct column merging and alignment
    when benchmarks have different sets of metrics.

    ## WRITTEN BY AI ##
    """

    @pytest.mark.regression
    def test_headers_merge_in_first_seen_order(self):
        """
        Headers from multiple benchmarks are merged preserving first-seen order,
        producing the union of all columns.

        ## WRITTEN BY AI ##
        """
        headers_b1 = [["GroupA", "Field1", ""], ["GroupB", "Field2", ""]]
        headers_b2 = [["GroupA", "Field1", ""], ["GroupC", "Field3", ""]]
        values_b1 = ["v1", "v2"]
        values_b2 = ["v1_b2", "v3"]

        headers, rows = GenerativeBenchmarkerCSV._align_columns(
            [headers_b1, headers_b2], [values_b1, values_b2]
        )

        assert headers == [
            ["GroupA", "Field1", ""],
            ["GroupB", "Field2", ""],
            ["GroupC", "Field3", ""],
        ]
        assert rows[0] == ["v1", "v2", ""]
        assert rows[1] == ["v1_b2", "", "v3"]

    @pytest.mark.regression
    def test_missing_columns_filled_with_empty_string(self):
        """
        When the second benchmark is missing a column the first has, that
        position is filled with an empty string.

        ## WRITTEN BY AI ##
        """
        headers_b1 = [["G", "A", ""], ["G", "B", ""]]
        headers_b2 = [["G", "A", ""]]
        values_b1 = ["a", "b"]
        values_b2 = ["a2"]

        headers, rows = GenerativeBenchmarkerCSV._align_columns(
            [headers_b1, headers_b2], [values_b1, values_b2]
        )

        assert headers == [["G", "A", ""], ["G", "B", ""]]
        assert rows[0] == ["a", "b"]
        assert rows[1] == ["a2", ""]

    @pytest.mark.regression
    def test_first_benchmark_missing_columns(self):
        """
        When the first benchmark lacks columns that the second has, those
        columns are appended and the first row gets empty strings.

        ## WRITTEN BY AI ##
        """
        headers_b1 = [["G", "A", ""]]
        headers_b2 = [["G", "A", ""], ["G", "B", ""]]
        values_b1 = ["a1"]
        values_b2 = ["a2", "b2"]

        headers, rows = GenerativeBenchmarkerCSV._align_columns(
            [headers_b1, headers_b2], [values_b1, values_b2]
        )

        assert headers == [["G", "A", ""], ["G", "B", ""]]
        assert rows[0] == ["a1", ""]
        assert rows[1] == ["a2", "b2"]

    @pytest.mark.regression
    def test_identical_columns_no_padding(self):
        """
        When all benchmarks have the same columns, no padding is needed.

        ## WRITTEN BY AI ##
        """
        headers_b1 = [["G", "X", ""], ["G", "Y", ""]]
        headers_b2 = [["G", "X", ""], ["G", "Y", ""]]
        values_b1 = ["1", "2"]
        values_b2 = ["3", "4"]

        headers, rows = GenerativeBenchmarkerCSV._align_columns(
            [headers_b1, headers_b2], [values_b1, values_b2]
        )

        assert headers == [["G", "X", ""], ["G", "Y", ""]]
        assert rows[0] == ["1", "2"]
        assert rows[1] == ["3", "4"]

    @pytest.mark.smoke
    def test_empty_benchmarks_list(self):
        """
        No benchmarks produces empty headers and no data rows.

        ## WRITTEN BY AI ##
        """
        headers, rows = GenerativeBenchmarkerCSV._align_columns([], [])
        assert headers == []
        assert rows == []

    @pytest.mark.smoke
    def test_single_benchmark(self):
        """
        A single benchmark returns its headers and values unchanged.

        ## WRITTEN BY AI ##
        """
        headers_b1 = [["A", "B", "C"], ["D", "E", "F"]]
        values_b1 = [10, 20]

        headers, rows = GenerativeBenchmarkerCSV._align_columns(
            [headers_b1], [values_b1]
        )

        assert headers == [["A", "B", "C"], ["D", "E", "F"]]
        assert rows == [[10, 20]]

    @pytest.mark.regression
    def test_three_benchmarks_disjoint_columns(self):
        """
        Three benchmarks each with unique columns produces the full union
        with correct empty-fill for each row.

        ## WRITTEN BY AI ##
        """
        headers_b1 = [["G", "A", ""]]
        headers_b2 = [["G", "B", ""]]
        headers_b3 = [["G", "C", ""]]
        values_b1 = ["a"]
        values_b2 = ["b"]
        values_b3 = ["c"]

        headers, rows = GenerativeBenchmarkerCSV._align_columns(
            [headers_b1, headers_b2, headers_b3],
            [values_b1, values_b2, values_b3],
        )

        assert headers == [["G", "A", ""], ["G", "B", ""], ["G", "C", ""]]
        assert rows[0] == ["a", "", ""]
        assert rows[1] == ["", "b", ""]
        assert rows[2] == ["", "", "c"]


class TestHasDistributionData:
    """
    Tests for _has_distribution_data on GenerativeBenchmarkerCSV.

    ## WRITTEN BY AI ##
    """

    @pytest.mark.smoke
    def test_returns_true_for_zero_valued_distribution(self):
        """
        _has_distribution_data returns True when a status has count > 0
        but total_sum == 0 (e.g. errored tool-call requests with count=0).

        ## WRITTEN BY AI ##
        """
        dist = StatusDistributionSummary.from_values(
            successful=[],
            incomplete=[],
            errored=[0.0, 0.0, 0.0],
        )
        csv_out = GenerativeBenchmarkerCSV.__new__(GenerativeBenchmarkerCSV)
        assert csv_out._has_distribution_data(dist) is True

    @pytest.mark.smoke
    def test_returns_false_for_empty_distribution(self):
        """
        _has_distribution_data returns False when all statuses have
        count == 0 (no data at all).

        ## WRITTEN BY AI ##
        """
        dist = StatusDistributionSummary.from_values(
            successful=[],
            incomplete=[],
            errored=[],
        )
        csv_out = GenerativeBenchmarkerCSV.__new__(GenerativeBenchmarkerCSV)
        assert csv_out._has_distribution_data(dist) is False

    @pytest.mark.smoke
    def test_returns_true_for_positive_distribution(self):
        """
        _has_distribution_data returns True for a normal positive distribution.

        ## WRITTEN BY AI ##
        """
        dist = StatusDistributionSummary.from_values(
            successful=[5.0, 10.0],
            incomplete=[],
            errored=[],
        )
        csv_out = GenerativeBenchmarkerCSV.__new__(GenerativeBenchmarkerCSV)
        assert csv_out._has_distribution_data(dist) is True


@pytest.mark.asyncio
@pytest.mark.regression
@pytest.mark.parametrize("status", ["successful", "incomplete", "errored"])
async def test_finalize_exports_zero_observations_and_intervals(tmp_path: Path, status):
    """Measured zeros retain statistics and intervals; empty statuses stay absent.

    ## WRITTEN BY AI ##
    """
    benchmark = make_benchmark(strategy=ThroughputStrategy(), rps=1.0, tps=10.0)
    observations = {name: [] for name in ("successful", "incomplete", "errored")}
    observations[status] = [0.0] * 200
    benchmark.metrics.time_to_first_token_ms = StatusDistributionSummary.from_values(
        **observations,
        uncertainty=SampleUncertainty(confidence=0.95),
    )

    output = GenerativeBenchmarkerCSV(output_path=tmp_path / "zero_metrics.csv")
    path = await output.finalize(report(benchmark))
    rows = list(csv.reader(path.open()))
    columns = {
        (group, name, stat): value
        for group, name, stat, value in zip(*rows, strict=True)
    }
    label = f"{status.capitalize()} ms"

    for statistic in ("Mean", "Median", "Std Dev"):
        assert columns[("Time to First Token", label, statistic)] == "0.0"
    assert columns[("Time to First Token", label, "Mean CI")] == "[0.0, 0.0]"
    percentile_cis = json.loads(
        columns[("Time to First Token", label, "Percentile CIs")]
    )
    assert percentile_cis["p50"] == [0.0, 0.0]
    assert {name for group, name, _ in columns if group == "Time to First Token"} == {
        label
    }


@pytest.mark.asyncio
@pytest.mark.regression
@pytest.mark.parametrize("record_sends", [False, True])
async def test_finalize_distinguishes_missing_and_zero_round_trips(
    tmp_path: Path, record_sends: bool
):
    """Compile request timings before exporting missing or measured zero round trips.

    ## WRITTEN BY AI ##
    """
    benchmark = make_benchmark(strategy=ThroughputStrategy(), rps=1.0, tps=10.0)
    accumulator = GenerativeBenchmarkAccumulator(config=benchmark.config)
    accumulator.timings.measure_start = 1.0
    accumulator.timings.measure_end = 3.0
    accumulator.completed.requests_stats = [
        GenerativeRequestStats(
            request_id=str(index),
            info=RequestInfo(
                request_id=str(index),
                status="completed",
                timings=RequestTimings(
                    resolve_start=1.0,
                    resolve_end=2.0,
                    request_start=1.0,
                    request_end=2.0,
                    first_token_iteration=1.5,
                    last_token_iteration=1.5,
                    last_request_sent=1.5 if record_sends else None,
                    request_sent_sum=1.5 if record_sends else 0.0,
                    request_sent_count=1 if record_sends else 0,
                    token_received_sum=1.5,
                    token_received_count=1,
                ),
            ),
            input_metrics=UsageMetrics(text_tokens=8),
            output_metrics=UsageMetrics(text_tokens=8),
        )
        for index in range(200)
    ]
    benchmark.metrics = GenerativeMetrics.compile(accumulator)
    serialized = benchmark.metrics.model_dump(mode="json")
    for metric in ("time_to_last_round_trip_ms", "avg_round_trip_time_ms"):
        assert serialized[metric]["successful"]["count"] == (200 if record_sends else 0)

    output = GenerativeBenchmarkerCSV(output_path=tmp_path / "round_trip_metrics.csv")
    path = await output.finalize(report(benchmark))
    rows = list(csv.reader(path.open()))
    columns = {
        (group, name, stat): value
        for group, name, stat, value in zip(*rows, strict=True)
    }
    for group in ("Time To Last Round Trip", "Avg Round Trip Time"):
        if record_sends:
            assert columns[(group, "Successful ms", "Mean")] == "0.0"
            assert columns[(group, "Successful ms", "Mean CI")] == "[0.0, 0.0]"
        else:
            assert not any(column_group == group for column_group, _, _ in columns)


@pytest.mark.asyncio
@pytest.mark.sanity
async def test_finalize_aligns_columns_in_written_csv(tmp_path: Path):
    """
    Integration test: finalize writes a CSV where all rows (headers + data)
    have the same column count, even when benchmarks produce different columns.

    Uses patching to control the column shape without constructing full
    benchmark objects.

    ## WRITTEN BY AI ##
    """
    report = SimpleNamespace(
        benchmarks=[
            SimpleNamespace(_test_fields=[(("G", "A", ""), "a1")]),
            SimpleNamespace(
                _test_fields=[(("G", "A", ""), "a2"), (("G", "B", ""), "b2")]
            ),
        ],
        metadata=SimpleNamespace(model_dump_json=lambda: "{}"),
        args=SimpleNamespace(model_dump_json=lambda: "{}"),
    )

    out = GenerativeBenchmarkerCSV(output_path=tmp_path)

    # Stub all emitters except _add_run_info so we control column shape
    for name in [
        "_add_benchmark_info",
        "_add_timing_info",
        "_add_request_counts",
        "_add_request_latency_metrics",
        "_add_server_throughput_metrics",
        "_add_slo_attainment_metrics",
        "_add_modality_metrics",
        "_add_audio_summary_metrics",
        "_add_scheduler_info",
        "_add_runtime_info",
        "_add_warnings",
        "_add_interval_columns",
    ]:
        setattr(out, name, lambda *a, **k: None)

    def _add_run_info(self, benchmark, headers, values):
        for key, val in benchmark._test_fields:
            headers.append(list(key))
            values.append(val)

    out._add_run_info = _add_run_info.__get__(out, out.__class__)

    path = await out.finalize(report)

    rows = list(csv.reader(path.open()))
    assert len(rows) == 5  # 3 header rows + 2 data rows

    # All rows must have the same column count
    col_counts = {len(row) for row in rows}
    assert len(col_counts) == 1, f"Expected uniform column count, got {col_counts}"

    # Data row for first benchmark should have blank in column B
    data_rows = rows[3:]
    assert data_rows[0] == ["a1", ""]
    assert data_rows[1] == ["a2", "b2"]


@pytest.mark.asyncio
@pytest.mark.regression
async def test_finalize_exports_audio_frames_metrics_and_summary(
    tmp_path: Path,
) -> None:
    """Check Frames labeling, audio measurements, and aggregate CSV fields.

    :param tmp_path: Temporary directory for the generated CSV.
    :return: None.
    :raises AssertionError: If an exported field or value differs.
    :raises OSError: If the CSV cannot be written.
    ## WRITTEN BY AI ##
    """
    stats = GenerativeRequestStats(
        request_id="audio-csv",
        info=RequestInfo(
            request_id="audio-csv",
            status="completed",
            timings=RequestTimings(
                request_start=1,
                request_end=2,
                resolve_end=2,
                first_audio_iteration=1.1,
            ),
        ),
        input_metrics=UsageMetrics(audio_tokens=5, audio_seconds=10),
        output_metrics=UsageMetrics(
            audio_tokens=7,
            audio_samples=2400,
            audio_seconds=0.1,
            audio_bytes=4800,
            audio_ttfp_ms=100,
            audio_rtf=0.5,
            audio_underrun_seconds=0.02,
            audio_continuity_ok=1,
        ),
    )
    benchmark = make_benchmark(
        strategy=ConcurrentStrategy(streams=1),
        rps=1.0,
        tps=0.0,
    )
    audio = GenerativeAudioMetricsSummary.compile([stats], [], [])
    audio.audio_throughput = 0.01
    audio.aggregate_rtf = 0.5
    benchmark.metrics.audio = audio

    path = await GenerativeBenchmarkerCSV(output_path=tmp_path / "audio.csv").finalize(
        report(benchmark)
    )
    rows = list(csv.reader(path.open()))
    columns = {
        (group, name, units): value
        for group, name, units, value in zip(*rows, strict=True)
    }

    assert float(columns[("Audio Frames", "Successful Output", "Mean")]) == 2400
    assert float(
        columns[("Audio Seconds", "Successful Output", "Mean")]
    ) == pytest.approx(0.1)
    assert float(columns[("Audio TTFP (ms)", "Successful Output", "Mean")]) == 100
    assert float(columns[("Audio RTF", "Successful Output", "Mean")]) == 0.5
    assert float(
        columns[("Audio Underrun (seconds)", "Successful Output", "Mean")]
    ) == pytest.approx(0.02)
    assert (
        float(columns[("Audio Continuity OK rate (0-1)", "Successful Output", "Mean")])
        == 1
    )
    assert columns[("Audio Summary", "Generated Output Audio", "Sec")] == "0.1"
    assert float(
        columns[("Audio Summary", "Audio Throughput", "audio sec / wall sec")]
    ) == pytest.approx(0.01)
    assert float(columns[("Audio Summary", "Aggregate RTF", "Ratio")]) == 0.5


@pytest.mark.asyncio
@pytest.mark.regression
async def test_finalize_exports_tool_call_metrics(tmp_path: Path):
    """Tool call token and count metrics are included in the CSV output.

    ## WRITTEN BY AI ##
    """
    benchmark = make_benchmark(
        strategy=ThroughputStrategy(),
        rps=1.0,
        tps=10.0,
    )
    benchmark.metrics.tool_call.tokens = metric_summary(32.0, count=2)
    benchmark.metrics.tool_call.mixed_tokens = metric_summary(8.0, count=2)
    benchmark.metrics.tool_call.count = metric_summary(2.0, count=2)

    output = GenerativeBenchmarkerCSV(output_path=tmp_path / "tool_calls.csv")
    path = await output.finalize(report(benchmark))
    rows = list(csv.reader(path.open()))

    expected_means = {
        "Tool Call Tokens": "32.0",
        "Tool Call Mixed Tokens": "8.0",
        "Tool Call Count": "2.0",
    }
    for group, expected_mean in expected_means.items():
        column_index = next(
            index
            for index, header in enumerate(rows[0])
            if header == group
            and rows[1][index] == "Successful Output"
            and rows[2][index] == "Mean"
        )
        assert rows[3][column_index] == expected_mean


@pytest.mark.asyncio
@pytest.mark.regression
async def test_finalize_keeps_parameterized_strategy_label(tmp_path: Path):
    """The Strategy column keeps the concurrent stream count (concurrent@N).

    Exporting the discriminator (``strategy.type_``) instead would write a bare
    ``concurrent`` for every concurrent row, so the rows of a multi-stream sweep
    could not be told apart in the CSV.

    ## WRITTEN BY AI ##
    """
    benchmark = make_benchmark(
        strategy=ConcurrentStrategy(streams=5),
        rps=1.0,
        tps=10.0,
    )

    output = GenerativeBenchmarkerCSV(output_path=tmp_path / "strategy.csv")
    path = await output.finalize(report(benchmark))
    rows = list(csv.reader(path.open()))

    strategy_index = next(
        index
        for index, (group, name) in enumerate(zip(rows[0], rows[1], strict=True))
        if group == "Benchmark" and name == "Strategy"
    )
    assert rows[3][strategy_index] == "concurrent@5"


# Metrics read by GenerativeBenchmarkerCSV._add_request_latency_metrics.
_LATENCY_CSV_METRICS = (
    "request_latency",
    "request_dispatch_delay",
    "turn_predecessor_delay",
    "turn_scheduling_delay",
    "request_scheduled_latency",
    "request_streaming_iterations_count",
    "time_to_first_token_ms",
    "time_to_first_output_token_ms",
    "time_per_output_token_ms",
    "inter_token_latency_ms",
    "time_to_last_round_trip_ms",
    "avg_round_trip_time_ms",
)


def _latency_metric_groups(
    tmp_path: Path, schedule_metrics_missing: bool = False
) -> list[str]:
    """Emit the latency CSV section and return its column group names in order.

    ## WRITTEN BY AI ##
    """
    distribution = StatusDistributionSummary.from_values([1.0, 2.0, 3.0], [], [])
    metrics = dict.fromkeys(_LATENCY_CSV_METRICS, distribution)
    if schedule_metrics_missing:
        for name in (
            "request_dispatch_delay",
            "turn_predecessor_delay",
            "turn_scheduling_delay",
            "request_scheduled_latency",
        ):
            metrics[name] = None
    benchmark = SimpleNamespace(metrics=SimpleNamespace(**metrics))

    output = GenerativeBenchmarkerCSV(output_path=tmp_path)
    headers: list[list[str]] = []
    values: list[str | int | float] = []
    output._add_request_latency_metrics(benchmark, headers, values)

    groups: list[str] = []
    for header in headers:
        if header[0] not in groups:
            groups.append(header[0])

    return groups


class TestRequestLatencyCSVMetrics:
    """
    Verify the latency section of the CSV export.

    ## WRITTEN BY AI ##
    """

    @pytest.mark.sanity
    def test_exports_schedule_relative_metrics(self, tmp_path: Path):
        """
        Dispatch delay and scheduled latency reach the CSV even though they are
        omitted from the console table.

        ## WRITTEN BY AI ##
        """
        groups = _latency_metric_groups(tmp_path)

        assert "Dispatch Delay" in groups
        assert "Turn Predecessor Delay" in groups
        assert "Turn Scheduling Delay" in groups
        assert "Scheduled Latency" in groups

    @pytest.mark.regression
    def test_preserves_existing_column_order(self, tmp_path: Path):
        """
        Pre-existing latency columns keep their relative order, so the new
        groups are additions rather than a reshuffle.

        ## WRITTEN BY AI ##
        """
        groups = _latency_metric_groups(tmp_path)
        existing = [
            group
            for group in groups
            if group
            not in {
                "Dispatch Delay",
                "Turn Predecessor Delay",
                "Turn Scheduling Delay",
                "Scheduled Latency",
            }
        ]

        assert existing == [
            "Request Latency",
            "Streaming Iterations",
            "Time to First Token",
            "Time to First Output Token",
            "Time per Output Token",
            "Inter Token Latency",
            "Time To Last Round Trip",
            "Avg Round Trip Time",
        ]

    @pytest.mark.regression
    def test_omits_schedule_metrics_when_not_applicable(self, tmp_path: Path):
        """
        Schedule-relative metrics set to None produce no CSV columns.

        GenerativeMetrics.compile leaves these None for strategies without an
        arrival schedule, so a throughput row carries no misleading values.

        ## WRITTEN BY AI ##
        """
        groups = _latency_metric_groups(tmp_path, schedule_metrics_missing=True)

        assert "Dispatch Delay" not in groups
        assert "Turn Predecessor Delay" not in groups
        assert "Turn Scheduling Delay" not in groups
        assert "Scheduled Latency" not in groups
        assert "Request Latency" in groups


class TestServerThroughputGoodputColumns:
    """
    Tests for goodput columns in the CSV server throughput section.

    ## WRITTEN BY AI ##
    """

    @staticmethod
    def _render(attainment, goodput_mean, token_goodput_mean=None):
        """Render the throughput section for one benchmark and return headers.

        ## WRITTEN BY AI ##
        """
        goodput = (
            None
            if goodput_mean is None
            else StatusDistributionSummary.from_values(
                successful=[goodput_mean], incomplete=[], errored=[]
            )
        )
        distribution = StatusDistributionSummary.from_values([1.0, 2.0], [], [])
        # Every distribution the throughput section reads, so the stub does not
        # need updating when unrelated columns are added.
        metric_names = (
            "iter_tokens_per_iteration",
            "output_token_count",
            "output_tokens_per_iteration",
            "output_tokens_per_second",
            "prompt_token_count",
            "prompt_tokens_per_second",
            "request_concurrency",
            "requests_per_second",
            "tokens_per_second",
            "total_token_count",
        )
        benchmark = SimpleNamespace(
            config=SimpleNamespace(slo=object()),
            metrics=SimpleNamespace(
                **dict.fromkeys(metric_names, distribution),
                slo_attainment=attainment,
                request_goodput=goodput,
                output_token_goodput=(
                    None
                    if token_goodput_mean is None
                    else StatusDistributionSummary.from_values(
                        [token_goodput_mean], [], []
                    )
                ),
            ),
        )
        csv_out = GenerativeBenchmarkerCSV.__new__(GenerativeBenchmarkerCSV)
        headers: list[list[str]] = []
        values: list[str | int | float] = []
        csv_out._add_server_throughput_metrics(benchmark, headers, values)

        return headers, values

    @pytest.mark.regression
    @pytest.mark.parametrize("token_rate", [0.0, 12.5, None])
    def test_output_token_goodput_keeps_zero_and_blank_values(self, token_rate):
        """Write numeric zero for no good tokens and blank for unavailable goodput.

        ## WRITTEN BY AI ##
        """
        headers, values = self._render(0.5, 1.0, token_rate)
        flat = [header[1] for header in headers]
        assert values[flat.index("Output Token Goodput/Sec")] == (
            "" if token_rate is None else token_rate
        )

    @pytest.mark.regression
    def test_columns_present_when_nothing_conforms(self):
        """
        The goodput columns are written even when no request met the
        objectives.

        ## WRITTEN BY AI ##
        """
        headers, values = self._render(attainment=0.0, goodput_mean=0.0)
        flat = [h[1] for h in headers]

        assert "Successful Goodput/Sec" in flat
        assert "SLO Attainment" in flat
        assert values[flat.index("Successful Goodput/Sec")] == 0.0
        assert values[flat.index("SLO Attainment")] == 0.0

    @pytest.mark.regression
    def test_columns_match_between_conforming_and_non_conforming_runs(self):
        """
        A run that conforms to nothing produces the same columns as one that
        conforms, so rows stay aligned across a multi-benchmark report.

        ## WRITTEN BY AI ##
        """
        conforming, _ = self._render(attainment=0.9, goodput_mean=9.0)
        failing, _ = self._render(attainment=0.0, goodput_mean=0.0)

        assert conforming == failing

    @pytest.mark.regression
    def test_columns_empty_when_objectives_cannot_be_evaluated(self):
        """
        Objectives that no request can be evaluated against still produce the
        columns, with empty values.

        ## WRITTEN BY AI ##
        """
        headers, values = self._render(attainment=None, goodput_mean=None)
        flat = [h[1] for h in headers]

        assert "Successful Goodput/Sec" in flat
        assert values[flat.index("Successful Goodput/Sec")] == ""
        assert values[flat.index("SLO Attainment")] == ""


@pytest.mark.asyncio
@pytest.mark.regression
async def test_written_goodput_columns_align_across_objectives(tmp_path: Path):
    """Keep counts, fractions, zero rates and blanks aligned in the actual CSV.

    ## WRITTEN BY AI ##
    """
    benchmarks = [
        make_benchmark(strategy=ThroughputStrategy(), rps=1.0, tps=10.0)
        for _ in range(4)
    ]
    for index, objective, passing, evaluated in (
        (1, "ttft_ms", 2, 3),
        (2, "e2el_ms", 0, 0),
        (3, "ttft_ms", 0, 2),
    ):
        benchmarks[index].config.slo = GoodputSLO(**{objective: 200})
        benchmarks[index].metrics.slo_attainment_by_metric = {
            objective: SLOAttainmentSummary(
                conforming_requests=passing, determined_requests=evaluated
            )
        }
    for index, rate in ((1, 12.5), (3, 0.0)):
        benchmarks[
            index
        ].metrics.output_token_goodput = StatusDistributionSummary.from_values(
            [rate], [], []
        )
    path = await GenerativeBenchmarkerCSV(
        output_path=tmp_path / "goodput.csv"
    ).finalize(report(*benchmarks))
    with path.open() as file:
        rows = list(csv.reader(file))
    headers = list(zip(*rows[:3], strict=True))

    assert len({len(row) for row in rows}) == 1
    for header, expected in (
        (
            ("Server Throughput", "Output Token Goodput/Sec", "mean"),
            ["", "12.5", "", "0.0"],
        ),
        (("SLO Attainment", "ttft_ms", "Conforming Requests"), ["", "2", "", "0"]),
        (("SLO Attainment", "ttft_ms", "Determined Requests"), ["", "3", "", "2"]),
        (("SLO Attainment", "e2el_ms", "Determined Requests"), ["", "", "0", ""]),
        (("SLO Attainment", "e2el_ms", "Attainment"), ["", "", "", ""]),
        (("SLO Attainment", "ttft_ms", "Threshold (ms)"), ["", "200.0", "", "200.0"]),
    ):
        assert [row[headers.index(header)] for row in rows[3:]] == expected
    ttft = headers.index(("SLO Attainment", "ttft_ms", "Attainment"))
    assert float(rows[4][ttft]) == pytest.approx(2 / 3)
    assert rows[6][ttft] == "0.0"


async def _write_interval_csv(tmp_path: Path, *benchmarks) -> list[list[str]]:
    """Write benchmarks through the CSV output and read the rows back.

    ## WRITTEN BY AI ##
    """
    output = GenerativeBenchmarkerCSV(output_path=tmp_path / "intervals.csv")
    path = await output.finalize(report(*benchmarks))

    return list(csv.reader(path.open()))


def _interval_benchmark():
    """Build a benchmark whose TTFT carries intervals from 200 observations.

    ## WRITTEN BY AI ##
    """
    benchmark = make_benchmark(strategy=ThroughputStrategy(), rps=1.0, tps=10.0)
    benchmark.metrics.time_to_first_token_ms = StatusDistributionSummary.from_values(
        [float(index) for index in range(200)],
        [],
        [],
        uncertainty=SampleUncertainty(confidence=0.95),
    )

    return benchmark


def _is_interval_column(group: str, stat: str) -> bool:
    """Report whether a CSV column belongs to the interval section.

    ## WRITTEN BY AI ##
    """
    return group == "Measurement Uncertainty" or stat in ("Mean CI", "Percentile CIs")


class TestIntervalColumns:
    """
    Tests for the confidence interval section of the CSV output.

    ## WRITTEN BY AI ##
    """

    @pytest.mark.asyncio
    @pytest.mark.regression
    async def test_follow_every_existing_column(self, tmp_path: Path):
        """
        The interval section is written after every other column.

        Every column the file emitted before intervals existed keeps its
        position, so readers that index by column number still work.

        ## WRITTEN BY AI ##
        """
        first_run = _interval_benchmark()
        second_run = make_benchmark(
            strategy=AsyncConstantStrategy(rate=1), rps=1, tps=10
        )
        second_run.metrics.request_dispatch_delay = (
            StatusDistributionSummary.from_values(
                [0.25, 0.75], [], [], uncertainty=SampleUncertainty(confidence=0.95)
            )
        )
        rows = await _write_interval_csv(tmp_path, first_run, second_run)

        headers = list(zip(*rows[:3], strict=True))
        column = headers.index(("Dispatch Delay", "Successful Sec", "Mean"))
        assert [row[column] for row in rows[3:]] == ["", "0.5"]

        flags = [
            _is_interval_column(group, stat)
            for group, stat in zip(rows[0], rows[2], strict=True)
        ]
        first = flags.index(True)
        assert all(flags[first:])
        assert not any(flags[:first])

    @pytest.mark.asyncio
    @pytest.mark.regression
    async def test_labels_match_the_metric_columns(self, tmp_path: Path):
        """
        Each interval column shares its labels with a metric column in the row.

        The section lists its metrics separately from the columns written for
        them earlier in the row, so this fails if a label is renamed in one
        place and not the other.

        ## WRITTEN BY AI ##
        """
        rows = await _write_interval_csv(tmp_path, _interval_benchmark())

        metric_columns = {
            (group, name)
            for group, name, stat in zip(rows[0], rows[1], rows[2], strict=True)
            if stat == "Mean"
        }
        interval_columns = [
            (group, name)
            for group, name, stat in zip(rows[0], rows[1], rows[2], strict=True)
            if stat in ("Mean CI", "Percentile CIs")
        ]

        assert interval_columns
        assert set(interval_columns) <= metric_columns

    @pytest.mark.asyncio
    @pytest.mark.sanity
    async def test_metrics_without_intervals_get_no_columns(self, tmp_path: Path):
        """
        Metrics that never carry an interval add no interval columns.

        Token-weighted and rate metrics are reported without intervals, so
        columns for them would always be empty.

        ## WRITTEN BY AI ##
        """
        rows = await _write_interval_csv(tmp_path, _interval_benchmark())

        interval_groups = {
            group
            for group, stat in zip(rows[0], rows[2], strict=True)
            if stat in ("Mean CI", "Percentile CIs")
        }
        for group in (
            "Inter Token Latency",
            "Time per Output Token",
            "Server Throughput",
            "Token Throughput",
            "Token Streaming",
        ):
            assert group not in interval_groups

    @pytest.mark.asyncio
    @pytest.mark.smoke
    async def test_values_hold_the_intervals(self, tmp_path: Path):
        """
        The mean and percentile intervals reach their columns.

        Percentile intervals are one JSON object keyed by percentile, so a
        reader does not need the ordering the Percentiles column uses, and a
        percentile without an interval is explicitly null.

        ## WRITTEN BY AI ##
        """
        benchmark = _interval_benchmark()
        distribution = benchmark.metrics.time_to_first_token_ms.successful
        rows = await _write_interval_csv(tmp_path, benchmark)

        def cell(stat: str) -> str:
            index = next(
                index
                for index, (group, name, leaf) in enumerate(
                    zip(rows[0], rows[1], rows[2], strict=True)
                )
                if group == "Time to First Token"
                and name == "Successful ms"
                and leaf == stat
            )
            return rows[3][index]

        assert cell("Mean CI") == (
            f"[{distribution.mean_ci.lower}, {distribution.mean_ci.upper}]"
        )
        percentile_cis = json.loads(cell("Percentile CIs"))
        assert set(percentile_cis) == set(PERCENTILE_PROBABILITIES)
        assert percentile_cis["p50"] == [
            distribution.percentile_cis.p50.lower,
            distribution.percentile_cis.p50.upper,
        ]
        # 200 observations cannot bound p99, which needs 368.
        assert percentile_cis["p99"] is None

    @pytest.mark.asyncio
    @pytest.mark.sanity
    async def test_cells_are_empty_without_intervals(self, tmp_path: Path):
        """
        A supported metric compiled without an estimator leaves its cells blank.

        An empty cell reads as unavailable in a spreadsheet, where a zero or a
        repeated mean would read as a measurement.

        ## WRITTEN BY AI ##
        """
        rows = await _write_interval_csv(
            tmp_path, make_benchmark(strategy=ThroughputStrategy(), rps=1.0, tps=10.0)
        )

        cells = [
            value
            for stat, value in zip(rows[2], rows[3], strict=True)
            if stat in ("Mean CI", "Percentile CIs")
        ]
        assert cells
        assert all(value == "" for value in cells)

    @pytest.mark.asyncio
    @pytest.mark.sanity
    async def test_records_the_confidence_level(self, tmp_path: Path):
        """
        The confidence level the intervals were computed at is exported.

        ## WRITTEN BY AI ##
        """
        benchmark = _interval_benchmark()
        benchmark.config.confidence = 0.9
        rows = await _write_interval_csv(tmp_path, benchmark)

        index = next(
            index
            for index, (group, name) in enumerate(zip(rows[0], rows[1], strict=True))
            if group == "Measurement Uncertainty" and name == "Confidence Level"
        )
        assert rows[3][index] == "0.9"


@pytest.mark.asyncio
@pytest.mark.sanity
async def test_warnings_column_is_a_json_list(tmp_path: Path):
    """
    Each run stores its warnings in one JSON list before the interval columns.

    A run with no warnings stores an empty list. The list uses the same fields
    as the JSON report.

    ## WRITTEN BY AI ##
    """
    warning = BenchmarkWarning(
        code="generation_delay",
        message="mean generation delay was 40% of mean request latency.",
        observed=0.4,
        target=0.25,
        unit="ratio",
        sample_count=1,
        note="See https://example.com/warnings",
    )
    quiet = make_benchmark(strategy=ThroughputStrategy(), rps=1.0, tps=10.0)
    warned = make_benchmark(
        strategy=ThroughputStrategy(), rps=2.0, tps=20.0
    ).model_copy(update={"warnings": [warning]})
    output = GenerativeBenchmarkerCSV(output_path=tmp_path / "warnings.csv")
    path = await output.finalize(report(quiet, warned))
    rows = list(csv.reader(path.open()))

    index = next(
        column
        for column, (group, name) in enumerate(zip(rows[0], rows[1], strict=True))
        if group == "Warnings" and name == "Warnings"
    )
    interval_index = rows[0].index("Measurement Uncertainty")

    assert index < interval_index
    assert json.loads(rows[3][index]) == []
    records = json.loads(rows[4][index])
    assert records == [warning.model_dump()]
    assert records[0]["operator"] == "gt"
    assert records[0]["target"] == 0.25
    assert "threshold" not in records[0]
