"""Tests for the console benchmark output tables."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from rich.highlighter import ReprHighlighter
from rich.text import Text

from guidellm.benchmark.outputs.console import (
    UNSUPPORTED_PERCENTILE_FOOTNOTE,
    UNSUPPORTED_PERCENTILE_MARKER,
    ConsoleTableColumnsCollection,
    GenerativeBenchmarkerConsole,
)
from guidellm.benchmark.schemas.metrics import SLOAttainmentSummary
from guidellm.scheduler import ConcurrentStrategy
from guidellm.schemas import (
    ConfidenceInterval,
    DistributionSummary,
    Percentiles,
    SampleUncertainty,
    StatusBreakdown,
    StatusDistributionSummary,
)
from guidellm.schemas.benchmark import GoodputSLO

# Metrics read by GenerativeBenchmarkerConsole.print_server_throughput_table.
THROUGHPUT_TABLE_METRICS = (
    "request_concurrency",
    "requests_per_second",
    "prompt_tokens_per_second",
    "output_tokens_per_second",
    "tokens_per_second",
)

# Metrics read by GenerativeBenchmarkerConsole.print_request_latency_table.
LATENCY_TABLE_METRICS = (
    "request_latency",
    "time_to_first_token_ms",
    "time_to_first_output_token_ms",
    "inter_token_latency_ms",
    "time_per_output_token_ms",
)

# Metrics read by GenerativeBenchmarkerConsole.print_request_counts_table.
TOKEN_TABLE_METRICS = (
    "prompt_token_count",
    "output_token_count",
    "total_token_count",
    "request_streaming_iterations_count",
    "output_tokens_per_iteration",
)


def _make_benchmark() -> SimpleNamespace:
    """Build a benchmark stub exposing every metric the latency table reads.

    ## WRITTEN BY AI ##
    """
    distribution = StatusDistributionSummary.from_values([1.0, 2.0, 3.0], [], [])
    metrics = SimpleNamespace(
        **dict.fromkeys(LATENCY_TABLE_METRICS, distribution),
        request_dispatch_delay=distribution,
        request_scheduled_latency=distribution,
    )

    return SimpleNamespace(
        config=SimpleNamespace(strategy=SimpleNamespace(type_="constant")),
        metrics=metrics,
    )


def _render_latency_table_headers() -> str:
    """Render the latency table and return its headers flattened to text.

    ## WRITTEN BY AI ##
    """
    captured: dict[str, object] = {}
    output = GenerativeBenchmarkerConsole()
    output.console.print = lambda *args, **kwargs: None
    output.console.print_table = lambda headers, values, title=None: captured.update(
        headers=headers
    )
    output.print_request_latency_table(SimpleNamespace(benchmarks=[_make_benchmark()]))

    return " ".join(str(header) for header in captured["headers"])  # type: ignore[union-attr]


def test_audio_tables_include_audio_quality_distributions(monkeypatch):
    """Wire audio latency and continuity summaries into the console output.

    :param monkeypatch: Pytest monkeypatch fixture for capturing table settings.
    :return: None.
    ## WRITTEN BY AI ##
    """
    output = GenerativeBenchmarkerConsole()
    calls: list[dict[str, object]] = []

    def capture_table(**kwargs: object) -> None:
        """Capture one modality table's configuration."""
        calls.append(kwargs)

    monkeypatch.setattr(output, "_print_modality_table", capture_table)
    output.print_audio_table(SimpleNamespace(benchmarks=[]))

    assert len(calls) == 2
    assert calls[0]["modality"] == "audio"
    assert calls[0]["metric_groups"] == [
        ("tokens", "Tokens"),
        ("samples", "Frames"),
        ("seconds", "Seconds"),
        ("bytes", "Bytes"),
    ]
    assert calls[1]["modality"] == "audio"
    assert calls[1]["metric_groups"] == [
        ("ttfp_ms", "Audio TTFP"),
        ("rtf", "Audio RTF"),
        ("underrun_seconds", "Audio Underrun"),
        ("continuity_ok_rate", "Continuity OK"),
    ]
    assert calls[1]["output_statistics"]["continuity_ok_rate"] == (
        "Rate 0-1",
        ("mean",),
    )


@pytest.mark.regression
def test_audio_summary_table_includes_aggregate_fields_and_preserves_frames(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check summary fields and the Frames display label in Console output.

    :param monkeypatch: Fixture for capturing Console table calls.
    :return: None.
    :raises AssertionError: If labels or displayed summary values differ.
    ## WRITTEN BY AI ##
    """
    frames = StatusDistributionSummary.from_values([2400], [], [])
    seconds = StatusDistributionSummary.from_values([0.1], [], [])
    audio = SimpleNamespace(
        samples=SimpleNamespace(output=frames),
        seconds=SimpleNamespace(output=seconds),
        audio_throughput=0.9,
        aggregate_rtf=7 / 6,
    )
    benchmark = SimpleNamespace(
        metrics=SimpleNamespace(audio=audio),
        duration=10.0,
        config=SimpleNamespace(strategy="concurrent@1"),
    )
    report = SimpleNamespace(benchmarks=[benchmark])
    output = GenerativeBenchmarkerConsole()
    modality_calls: list[dict[str, object]] = []
    summary_tables: list[tuple[list[list[str]], list[list[str]], str | None]] = []

    monkeypatch.setattr(
        output,
        "_print_modality_table",
        lambda **kwargs: modality_calls.append(kwargs),
    )
    monkeypatch.setattr(output.console, "print", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        output.console,
        "print_table",
        lambda headers, values, title=None: summary_tables.append(
            (headers, values, title)
        ),
    )
    output.print_audio_table(report)

    assert modality_calls[0]["report"] is report
    assert modality_calls[0]["metric_groups"][1] == ("samples", "Frames")
    assert report.benchmarks[0].metrics.audio.samples.output.successful.mean == 2400
    assert len(summary_tables) == 1

    headers, values, title = summary_tables[0]
    assert title == "Audio Benchmark Summary"
    assert ["Audio summary", "Audio throughput", "audio s / wall s"] in headers
    assert ["Audio summary", "Aggregate RTF", "Ratio"] in headers
    flattened_values = [value for row in values for value in row]
    assert "0.900" in flattened_values
    assert "1.167" in flattened_values


class TestRequestLatencyTable:
    """
    Verify which metrics the final console latency table exposes.

    ## WRITTEN BY AI ##
    """

    @pytest.mark.regression
    def test_omits_schedule_relative_metrics(self):
        """
        Dispatch delay and scheduled latency are absent from the console table.

        They are derived from targeted_start, which is an ASAP-style value under
        the synchronous, concurrent, and throughput profiles, so they are not
        meaningful in a table shared across every profile.

        ## WRITTEN BY AI ##
        """
        headers = _render_latency_table_headers()

        assert "Dispatch Delay" not in headers
        assert "Scheduled Latency" not in headers

    @pytest.mark.regression
    def test_retains_existing_latency_columns(self):
        """
        The pre-existing latency columns are still rendered unchanged.

        ## WRITTEN BY AI ##
        """
        headers = _render_latency_table_headers()

        for group in ("Request Latency", "TTFT", "TTFOT", "ITL", "TPOT"):
            assert group in headers


def _make_throughput_benchmark(
    attainment: float | None, goodput: StatusDistributionSummary | None
) -> SimpleNamespace:
    """Build a benchmark stub exposing every metric the throughput table reads.

    ## WRITTEN BY AI ##
    """
    distribution = StatusDistributionSummary.from_values([1.0, 2.0, 3.0], [], [])
    metrics = SimpleNamespace(
        **dict.fromkeys(THROUGHPUT_TABLE_METRICS, distribution),
        slo_attainment=attainment,
        request_goodput=goodput,
        output_token_goodput=None,
        slo_attainment_by_metric=None,
    )

    return SimpleNamespace(
        config=SimpleNamespace(
            strategy=SimpleNamespace(type_="concurrent"),
            slo=None if attainment is None and goodput is None else object(),
        ),
        metrics=metrics,
    )


def _render_throughput_table(benchmarks) -> tuple[str, list]:
    """Render the throughput table, returning flattened headers and value columns.

    ## WRITTEN BY AI ##
    """
    captured: dict[str, object] = {}
    output = GenerativeBenchmarkerConsole()
    output.console.print = lambda *args, **kwargs: None
    output.console.print_table = lambda headers, values, title=None: captured.update(
        headers=headers, values=values
    )
    output.print_server_throughput_table(SimpleNamespace(benchmarks=benchmarks))

    return (
        " ".join(str(header) for header in captured["headers"]),  # type: ignore[union-attr]
        captured["values"],  # type: ignore[return-value]
    )


class TestServerThroughputTableGoodput:
    """
    Verify goodput columns appear only when latency objectives were configured.

    ## WRITTEN BY AI ##
    """

    @pytest.mark.regression
    @pytest.mark.parametrize("token_rate", [0.0, 12.5, None])
    def test_output_token_goodput_renders_zero_and_unavailable(self, token_rate):
        """Distinguish a zero token rate from unavailable goodput metrics.

        ## WRITTEN BY AI ##
        """
        benchmark = _make_throughput_benchmark(attainment=0.5, goodput=None)
        if token_rate is not None:
            benchmark.metrics.output_token_goodput = (
                StatusDistributionSummary.from_values([token_rate], [], [])
            )
        headers, values = _render_throughput_table([benchmark])

        assert "Output Tok/Sec" in headers
        assert values[-1] == ["--" if token_rate is None else f"{token_rate:.1f}"]

    @pytest.mark.regression
    def test_individual_objective_table_keeps_counts_and_missing_results(self, mocker):
        """Group objectives by benchmark, including duplicate strategy labels.

        ## WRITTEN BY AI ##
        """
        measured = _make_throughput_benchmark(attainment=0.5, goodput=None)
        measured.config.slo = GoodputSLO(ttft_ms=200, tpot_ms=10)
        measured.metrics.slo_attainment_by_metric = {
            "ttft_ms": SLOAttainmentSummary(
                conforming_requests=2, determined_requests=3
            ),
            "tpot_ms": SLOAttainmentSummary(),
        }
        legacy = _make_throughput_benchmark(attainment=0.5, goodput=None)
        legacy.config.slo = GoodputSLO(e2el_ms=2000)
        no_objectives = _make_throughput_benchmark(attainment=None, goodput=None)
        output = GenerativeBenchmarkerConsole()
        mocker.patch.object(output.console, "print")
        table = mocker.patch.object(output.console, "print_table")

        output.print_slo_attainment_table(
            SimpleNamespace(benchmarks=[measured, legacy, no_objectives])
        )

        headers, values = table.call_args.args
        columns = {
            header[1]: column for header, column in zip(headers, values, strict=True)
        }
        assert [header[0] for header in headers] == [
            "Benchmark",
            "SLO",
            "SLO",
            "SLO",
            "Requests",
            "Requests",
            "Requests",
        ]
        strategy = str(measured.config.strategy)
        assert str(legacy.config.strategy) == strategy
        assert columns["Strategy"] == [strategy, "", strategy]
        assert columns["Objective"] == ["TTFT", "TPOT", "E2EL"]
        assert columns["Passing"] == ["2", "0", "--"]
        assert columns["Evaluated"] == ["3", "0", "--"]
        assert columns["Attainment"] == ["66.7", "--", "--"]
        assert columns["Units"] == ["ms", "ms/token", "ms"]

    @pytest.mark.regression
    def test_individual_objective_table_is_omitted_without_slos(self, mocker):
        """Leave the console output unchanged for runs without objectives.

        ## WRITTEN BY AI ##
        """
        output = GenerativeBenchmarkerConsole()
        table = mocker.patch.object(output.console, "print_table")
        output.print_slo_attainment_table(
            SimpleNamespace(benchmarks=[_make_throughput_benchmark(None, None)])
        )
        table.assert_not_called()

    @pytest.mark.regression
    def test_omits_goodput_columns_without_objectives(self):
        """
        A run with no configured objectives renders the table unchanged.

        ## WRITTEN BY AI ##
        """
        headers, _ = _render_throughput_table(
            [_make_throughput_benchmark(attainment=None, goodput=None)]
        )

        assert "Goodput" not in headers
        assert "Attainment" not in headers

    @pytest.mark.regression
    def test_renders_goodput_columns_with_objectives(self):
        """
        A run with objectives adds attainment as a percentage and goodput rate.

        ## WRITTEN BY AI ##
        """
        distribution = StatusDistributionSummary.from_values([1.0, 2.0, 3.0], [], [])
        headers, values = _render_throughput_table(
            [_make_throughput_benchmark(attainment=0.954, goodput=distribution)]
        )

        assert "Goodput" in headers
        assert "Attainment" in headers
        assert any("95.4" in str(column) for column in values)

    @pytest.mark.regression
    def test_shows_columns_when_objectives_cannot_be_evaluated(self):
        """
        Render the goodput columns with empty cells when objectives were
        configured but no request could be evaluated against them.

        Gating on the compiled metric instead would render the table exactly
        as if no objectives had been set, hiding an objective the workload
        cannot measure, such as time to first token without streaming.

        ## WRITTEN BY AI ##
        """
        benchmark = _make_throughput_benchmark(attainment=None, goodput=None)
        benchmark.config.slo = object()
        headers, values = _render_throughput_table([benchmark])

        assert "Goodput" in headers
        assert any("--" in column for column in values)

    @pytest.mark.regression
    def test_keeps_columns_aligned_across_mixed_benchmarks(self):
        """
        Every column holds one value per benchmark even when only some report
        goodput, so rows cannot shift relative to their headers.

        ## WRITTEN BY AI ##
        """
        distribution = StatusDistributionSummary.from_values([1.0, 2.0, 3.0], [], [])
        headers, values = _render_throughput_table(
            [
                _make_throughput_benchmark(attainment=0.99, goodput=distribution),
                _make_throughput_benchmark(attainment=None, goodput=None),
            ]
        )

        # The columns must be present when any benchmark reports goodput, not
        # only when all of them do.
        assert "Goodput" in headers
        assert all(len(column) == 2 for column in values)
        attainment_column = next(column for column in values if "99.0" in column)
        assert attainment_column[1] == "--"


def _token_status_totals(total_sum: float) -> SimpleNamespace:
    """Build a minimal status breakdown stub with only total_sum populated.

    ## WRITTEN BY AI ##
    """
    return SimpleNamespace(
        successful=SimpleNamespace(total_sum=total_sum),
        incomplete=SimpleNamespace(total_sum=0.0),
        errored=SimpleNamespace(total_sum=0.0),
    )


def _make_run_summary_benchmark(
    *,
    successful: int = 8,
    incomplete: int = 2,
    errored: int = 1,
    strategy: object | None = None,
) -> SimpleNamespace:
    """Build a benchmark stub exposing every metric the run summary table reads.

    ## WRITTEN BY AI ##
    """
    return SimpleNamespace(
        config=SimpleNamespace(
            strategy=strategy
            if strategy is not None
            else SimpleNamespace(type_="constant")
        ),
        start_time=1_700_000_000.0,
        end_time=1_700_000_060.0,
        duration=60.0,
        warmup_duration=5.0,
        cooldown_duration=2.0,
        metrics=SimpleNamespace(
            request_totals=StatusBreakdown(
                successful=successful,
                incomplete=incomplete,
                errored=errored,
                total=successful + incomplete + errored,
            ),
            prompt_token_count=_token_status_totals(100.0),
            output_token_count=_token_status_totals(200.0),
        ),
    )


def _render_run_summary_table(benchmarks) -> tuple[str, list]:
    """Render the run summary table, returning flattened headers and value columns.

    ## WRITTEN BY AI ##
    """
    captured: dict[str, object] = {}
    output = GenerativeBenchmarkerConsole()
    output.console.print = lambda *args, **kwargs: None
    output.console.print_table = lambda headers, values, title=None: captured.update(
        headers=headers, values=values
    )
    output.print_run_summary_table(SimpleNamespace(benchmarks=benchmarks))

    return (
        " ".join(str(header) for header in captured["headers"]),  # type: ignore[union-attr]
        captured["values"],  # type: ignore[return-value]
    )


class TestRunSummaryTable:
    """
    Verify request totals appear in the console run summary table.

    ## WRITTEN BY AI ##
    """

    @pytest.mark.regression
    def test_renders_request_totals_by_status(self):
        """
        Successful, incomplete, and errored request counts are shown in the
        first console table alongside existing timing and token columns.

        ## WRITTEN BY AI ##
        """
        headers, values = _render_run_summary_table([_make_run_summary_benchmark()])

        assert "Requests" in headers
        for name in ("Comp", "Inc", "Err"):
            assert name in headers
        assert "Timings" in headers
        assert "Input Tokens" in headers
        assert "Output Tokens" in headers
        assert any("8" in column for column in values)
        assert any("2" in column for column in values)
        assert any("1" in column for column in values)


class TestRunSummaryTableStrategyLabel:
    """
    Verify the run summary Strategy column keeps its parameterized label.

    ## WRITTEN BY AI ##
    """

    @pytest.mark.regression
    def test_concurrent_rows_keep_their_stream_count(self):
        """
        Each concurrent sub-benchmark renders as ``concurrent@<streams>`` so the
        rows stay distinguishable, instead of collapsing to a bare ``concurrent``.

        Rendering the discriminator (``strategy.type_``) would label every
        concurrent row ``concurrent`` in the final tables, even though the live
        progress display tells them apart as ``concurrent@1`` / ``concurrent@2``.
        The Strategy column must use ``str(strategy)`` to match.

        ## WRITTEN BY AI ##
        """
        _, values = _render_run_summary_table(
            [
                _make_run_summary_benchmark(strategy=ConcurrentStrategy(streams=1)),
                _make_run_summary_benchmark(strategy=ConcurrentStrategy(streams=2)),
            ]
        )

        cells = [cell for column in values for cell in column]
        assert "concurrent@1" in cells
        assert "concurrent@2" in cells
        assert "concurrent" not in cells


def _make_token_benchmark(
    successful: list[float],
    incomplete: list[float] | None = None,
    errored: list[float] | None = None,
) -> SimpleNamespace:
    """Build a benchmark stub exposing every metric the token table reads.

    The arguments are the prefix cache hit rates of the requests by status.
    The hit rate summary carries intervals, as it does in a real report.

    ## WRITTEN BY AI ##
    """
    distribution = StatusDistributionSummary.from_values([1.0, 2.0, 3.0], [], [])
    metrics = SimpleNamespace(
        **dict.fromkeys(TOKEN_TABLE_METRICS, distribution),
        prefix_cache_hit_rate=StatusDistributionSummary.from_values(
            successful,
            incomplete or [],
            errored or [],
            uncertainty=SampleUncertainty(confidence=0.95),
        ),
    )

    return SimpleNamespace(
        config=SimpleNamespace(strategy=SimpleNamespace(type_="constant")),
        metrics=metrics,
    )


def _render_token_table(benchmarks) -> tuple[list[list[str]], list[list[str]]]:
    """Render the token table and return its headers and value columns.

    ## WRITTEN BY AI ##
    """
    captured: dict[str, object] = {}
    output = GenerativeBenchmarkerConsole()
    output.console.print = lambda *args, **kwargs: None
    output.console.print_table = lambda headers, values, title=None: captured.update(
        headers=headers, values=values
    )
    output.print_request_counts_table(SimpleNamespace(benchmarks=benchmarks))

    return captured["headers"], captured["values"]  # type: ignore[return-value]


class TestRequestTokenTablePrefixCache:
    """
    Verify the prefix cache hit rate columns of the token table.

    ## WRITTEN BY AI ##
    """

    HIT_RATE_HEADERS = [
        ["Prefix Cache", "Hit Rate", "Mean"],
        ["Prefix Cache", "Hit Rate", "Mdn"],
        ["Prefix Cache", "Hit Rate", "p95"],
    ]

    @pytest.mark.smoke
    def test_renders_hit_rate_stats_after_input_tokens(self):
        """
        The mean, median and p95 hit rate of the completed requests follow the
        input token columns, as plain numbers.

        ## WRITTEN BY AI ##
        """
        headers, values = _render_token_table(
            [_make_token_benchmark([0.1, 0.1, 0.1, 0.9], [1.0], [1.0])]
        )

        index = headers.index(self.HIT_RATE_HEADERS[0])
        assert headers[index : index + 3] == self.HIT_RATE_HEADERS
        assert headers[index - 1][0] == "Input Tok"
        assert headers[index + 3][0] == "Output Tok"
        assert values[index : index + 3] == [["0.300"], ["0.100"], ["0.900"]]

    @pytest.mark.sanity
    def test_renders_a_measured_zero(self):
        """
        A server that reported zero cached tokens shows 0.000, not a missing value.

        ## WRITTEN BY AI ##
        """
        headers, values = _render_token_table([_make_token_benchmark([0.0, 0.0])])

        index = headers.index(self.HIT_RATE_HEADERS[0])
        assert values[index : index + 3] == [["0.000"], ["0.000"], ["0.000"]]

    @pytest.mark.regression
    @pytest.mark.parametrize(
        ("incomplete", "errored"), [([], []), ([0.5], []), ([], [0.5])]
    )
    def test_shows_missing_without_a_completed_measurement(self, incomplete, errored):
        """
        A report with no hit rate on a completed request keeps the columns and
        shows them as missing.

        The distribution is then empty and its statistics of 0.0 would read as a
        measured zero. The table covers completed requests, so a rate that only
        incomplete or errored requests reported is missing as well.

        ## WRITTEN BY AI ##
        """
        measured_headers, _ = _render_token_table([_make_token_benchmark([0.5])])
        headers, values = _render_token_table(
            [
                _make_token_benchmark([], incomplete, errored),
                _make_token_benchmark([], incomplete, errored),
            ]
        )

        index = headers.index(self.HIT_RATE_HEADERS[0])
        assert headers == measured_headers
        assert values[index : index + 3] == [["--", "--"]] * 3

    @pytest.mark.regression
    @pytest.mark.parametrize("measured_first", [True, False])
    def test_shows_a_benchmark_without_a_hit_rate_as_missing(self, measured_first):
        """
        A benchmark without a hit rate shows missing values next to one that
        measured it on a single request, and every column still holds one value
        per benchmark.

        ## WRITTEN BY AI ##
        """
        benchmarks = [_make_token_benchmark([0.5]), _make_token_benchmark([])]
        if not measured_first:
            benchmarks.reverse()
        headers, values = _render_token_table(benchmarks)

        index = headers.index(self.HIT_RATE_HEADERS[0])
        expected = ["0.500", "--"] if measured_first else ["--", "0.500"]
        assert all(len(column) == 2 for column in values)
        assert values[index : index + 3] == [expected] * 3


def _render_latency_table_values(
    with_intervals: bool = True,
) -> tuple[list[list[str]], list[list[str]]]:
    """Render the latency table and return its headers and cell values.

    ## WRITTEN BY AI ##
    """
    uncertainty = SampleUncertainty(confidence=0.95) if with_intervals else None
    samples = [float(index) for index in range(200)]
    per_request = StatusDistributionSummary.from_values(
        samples, [], [], uncertainty=uncertainty
    )
    # Weighted values stand in for ITL and TPOT, which carry an exposure weight
    # and so are reported without an interval.
    weighted = StatusDistributionSummary.from_values(
        [(value, 1.0 + index % 5) for index, value in enumerate(samples)],
        [],
        [],
        uncertainty=uncertainty,
    )
    metrics = SimpleNamespace(
        request_latency=per_request,
        time_to_first_token_ms=per_request,
        time_to_first_output_token_ms=per_request,
        inter_token_latency_ms=weighted,
        time_per_output_token_ms=weighted,
    )
    benchmark = SimpleNamespace(
        config=SimpleNamespace(strategy=SimpleNamespace(type_="constant")),
        metrics=metrics,
    )

    captured: dict[str, object] = {}
    output = GenerativeBenchmarkerConsole()
    output.console.print = lambda *args, **kwargs: None
    output.console.print_table = lambda headers, values, title=None: captured.update(
        headers=headers, values=values
    )
    output.print_request_latency_table(SimpleNamespace(benchmarks=[benchmark]))

    return captured["headers"], captured["values"]  # type: ignore[return-value]


class TestRequestLatencyTableIntervals:
    """
    Verify how the latency table renders a mean alongside its margin.

    ## WRITTEN BY AI ##
    """

    @pytest.mark.smoke
    def test_mean_column_carries_a_margin(self):
        """
        A per-request metric renders as a mean followed by its margin.

        ## WRITTEN BY AI ##
        """
        headers, values = _render_latency_table_values()

        mean_columns = [
            index for index, header in enumerate(headers) if header[-1] == "Mean"
        ]
        assert mean_columns
        rendered = [values[index][0] for index in mean_columns]
        assert any("±" in cell for cell in rendered)

    @pytest.mark.sanity
    def test_weighted_metrics_render_without_a_margin(self):
        """
        ITL and TPOT show the mean alone, since they carry no interval.

        ## WRITTEN BY AI ##
        """
        headers, values = _render_latency_table_values()

        for index, header in enumerate(headers):
            if header[0] in ("ITL", "TPOT") and header[-1] == "Mean":
                assert "±" not in values[index][0]

    @pytest.mark.sanity
    def test_margin_is_omitted_when_no_interval_was_estimated(self):
        """
        Without an estimator the column shows the bare mean.

        ## WRITTEN BY AI ##
        """
        headers, values = _render_latency_table_values(with_intervals=False)

        for index, header in enumerate(headers):
            if header[-1] == "Mean":
                assert "±" not in values[index][0]

    @pytest.mark.regression
    def test_margin_sign_is_followed_by_a_space(self):
        """
        The plus-minus sign has a space after it.

        The sign has ambiguous East Asian width, and some fonts draw it wider
        than one cell. Without the space it covers the first digit of the margin.

        ## WRITTEN BY AI ##
        """
        _, values = _render_latency_table_values()

        margins = [cell for column in values for cell in column if "±" in cell]
        assert margins
        assert all("± " in cell for cell in margins)

    @pytest.mark.regression
    def test_margin_is_highlighted_like_the_mean(self):
        """
        Rich highlights the margin as a number, the same as the mean.

        An ASCII +/- is read by Rich's highlighter as a path, which colours the
        margin differently from the value it qualifies.

        ## WRITTEN BY AI ##
        """
        _, values = _render_latency_table_values()

        margins = [cell for column in values for cell in column if "±" in cell]
        assert margins
        for cell in margins:
            text = Text(cell)
            ReprHighlighter().highlight(text)
            assert {str(span.style) for span in text.spans} == {"repr.number"}

    @pytest.mark.regression
    def test_margin_keeps_enough_precision_to_be_visible(self):
        """
        A margin smaller than the column precision is not rendered as zero.

        Rounding it away would present an imprecise measurement as an exact one.

        ## WRITTEN BY AI ##
        """
        distribution = DistributionSummary(
            mean=1.0,
            median=1.0,
            mode=1.0,
            variance=0.0,
            std_dev=0.0,
            min=1.0,
            max=1.0,
            count=10,
            total_sum=10.0,
            percentiles=Percentiles(
                **dict.fromkeys(
                    [
                        "p001",
                        "p01",
                        "p05",
                        "p10",
                        "p25",
                        "p50",
                        "p75",
                        "p90",
                        "p95",
                        "p99",
                        "p999",
                    ],
                    1.0,
                )
            ),
            mean_ci=ConfidenceInterval(lower=0.98, upper=1.02),
        )

        rendered = ConsoleTableColumnsCollection._format_mean_with_margin(
            distribution, precision=1
        )

        assert rendered == "1.0 ± 0.02"


def _render_latency_table_with_footnote(
    sample_size: int,
) -> tuple[list[list[str]], list[list[str]], list[str]]:
    """Render the latency table for a sample of the given size.

    ## WRITTEN BY AI ##
    """
    samples = [float(index) for index in range(sample_size)]
    distribution = StatusDistributionSummary.from_values(
        samples, [], [], uncertainty=SampleUncertainty(confidence=0.95)
    )
    metrics = SimpleNamespace(
        **dict.fromkeys(LATENCY_TABLE_METRICS, distribution),
    )
    benchmark = SimpleNamespace(
        config=SimpleNamespace(strategy=SimpleNamespace(type_="constant")),
        metrics=metrics,
    )

    captured: dict[str, object] = {}
    printed: list[str] = []
    output = GenerativeBenchmarkerConsole()
    output.console.print = lambda *args, **kwargs: printed.extend(
        str(arg) for arg in args
    )
    output.console.print_table = lambda headers, values, title=None: captured.update(
        headers=headers, values=values
    )
    output.print_request_latency_table(SimpleNamespace(benchmarks=[benchmark]))

    return captured["headers"], captured["values"], printed  # type: ignore[return-value]


class TestUnsupportedPercentileMarker:
    """
    Verify the console marks a percentile the sample cannot bound.

    ## WRITTEN BY AI ##
    """

    @staticmethod
    def _p95_cells(headers, values) -> list[str]:
        """Collect the rendered p95 cells.

        ## WRITTEN BY AI ##
        """
        return [
            values[index][0]
            for index, header in enumerate(headers)
            if header[-1] == "p95"
        ]

    @pytest.mark.smoke
    def test_marks_p95_below_the_supporting_sample_size(self):
        """
        A sample too small to bound p95 renders the value with a marker.

        Seventy-one observations cannot place an observation above the 95th
        percentile often enough to form a two-sided interval, so the point
        estimate stands alone and says so.

        ## WRITTEN BY AI ##
        """
        headers, values, printed = _render_latency_table_with_footnote(71)

        cells = self._p95_cells(headers, values)
        assert cells
        assert all(cell.endswith(UNSUPPORTED_PERCENTILE_MARKER) for cell in cells)
        assert UNSUPPORTED_PERCENTILE_FOOTNOTE in printed

    @pytest.mark.sanity
    def test_leaves_p95_unmarked_once_the_sample_supports_it(self):
        """
        One more observation removes the marker and the footnote.

        ## WRITTEN BY AI ##
        """
        headers, values, printed = _render_latency_table_with_footnote(72)

        cells = self._p95_cells(headers, values)
        assert cells
        assert not any(cell.endswith(UNSUPPORTED_PERCENTILE_MARKER) for cell in cells)
        assert UNSUPPORTED_PERCENTILE_FOOTNOTE not in printed

    @pytest.mark.regression
    def test_metrics_without_intervals_are_not_marked(self):
        """
        A metric reported without intervals is not marked as sample-limited.

        ITL and TPOT carry no interval by design rather than for want of
        observations, so marking them would misattribute the reason.

        ## WRITTEN BY AI ##
        """
        headers, values = _render_latency_table_values(with_intervals=True)

        for index, header in enumerate(headers):
            if header[0] in ("ITL", "TPOT") and header[-1] == "p95":
                assert not values[index][0].endswith(UNSUPPORTED_PERCENTILE_MARKER)


def _make_turn(turn_index: int, latency: float, completed: int) -> SimpleNamespace:
    """Build a per-turn metrics stub with request latency `latency` seconds.

    Each distribution holds a different multiple of `latency`, so a column
    showing the wrong metric fails the assertions.

    ## WRITTEN BY AI ##
    """

    def distribution(value: float) -> StatusDistributionSummary:
        return StatusDistributionSummary.from_values([value] * completed, [], [])

    return SimpleNamespace(
        turn_index=turn_index,
        request_totals=SimpleNamespace(successful=completed),
        prompt_token_count=distribution(100.0 * latency),
        request_latency=distribution(latency),
        time_to_first_token_ms=distribution(10.0 * latency),
        inter_token_latency_ms=distribution(latency / 2.0),
    )


def _make_turn_benchmark(
    turns: list[SimpleNamespace] | None, strategy: object | None = None
) -> SimpleNamespace:
    """Build a benchmark stub exposing only the per-turn metrics.

    ## WRITTEN BY AI ##
    """
    return SimpleNamespace(
        config=SimpleNamespace(
            strategy=strategy
            if strategy is not None
            else SimpleNamespace(type_="constant")
        ),
        metrics=SimpleNamespace(turns=turns),
    )


def _render_turn_table(benchmarks) -> dict[str, object]:
    """Render the per-turn table, returning what was passed to print_table.

    ## WRITTEN BY AI ##
    """
    captured: dict[str, object] = {}
    output = GenerativeBenchmarkerConsole()
    output.console.print = lambda *args, **kwargs: None
    output.console.print_table = lambda headers, values, title=None: captured.update(
        headers=headers, values=values, title=title
    )
    output.print_turn_latency_table(SimpleNamespace(benchmarks=benchmarks))

    return captured


def _turn_column(captured: dict[str, object], group: str, name: str) -> list[str]:
    """Return the values of the column whose header starts with group and name.

    ## WRITTEN BY AI ##
    """
    for header, values in zip(
        captured["headers"],  # type: ignore[arg-type]
        captured["values"],  # type: ignore[arg-type]
        strict=True,
    ):
        if header[:2] == [group, name]:
            return values
    raise AssertionError(f"no column {group} / {name}")


class TestTurnLatencyTable:
    """
    Verify the per-turn latency table for multi-turn workloads.

    ## WRITTEN BY AI ##
    """

    @pytest.mark.smoke
    def test_single_turn_workload_prints_nothing(self):
        """
        Without per-turn metrics in any benchmark the table is not printed.

        ## WRITTEN BY AI ##
        """
        captured = _render_turn_table([_make_turn_benchmark(None)])

        assert captured == {}

    @pytest.mark.sanity
    def test_one_row_per_turn_of_each_benchmark(self):
        """
        Rows follow each benchmark's turns in order, with their own counts and
        latencies.

        ## WRITTEN BY AI ##
        """
        captured = _render_turn_table(
            [
                _make_turn_benchmark([_make_turn(0, 1.0, 4), _make_turn(1, 2.0, 3)]),
                _make_turn_benchmark(
                    [
                        _make_turn(0, 3.0, 2),
                        _make_turn(1, 4.0, 2),
                        _make_turn(2, 5.0, 1),
                    ]
                ),
            ]
        )

        assert captured["title"] == "Per-Turn Latency Statistics (Completed Requests)"
        assert _turn_column(captured, "Benchmark", "Turn") == ["0", "1", "0", "1", "2"]
        assert _turn_column(captured, "Requests", "Comp") == ["4", "3", "2", "2", "1"]
        assert _turn_column(captured, "Request Latency", "Sec") == [
            "1.0",
            "2.0",
            "3.0",
            "4.0",
            "5.0",
        ]
        assert _turn_column(captured, "TTFT", "ms") == [
            "10.0",
            "20.0",
            "30.0",
            "40.0",
            "50.0",
        ]
        assert _turn_column(captured, "ITL", "ms") == [
            "0.5",
            "1.0",
            "1.5",
            "2.0",
            "2.5",
        ]
        assert _turn_column(captured, "Input Tok", "Per Req") == [
            "100.0",
            "200.0",
            "300.0",
            "400.0",
            "500.0",
        ]

    @pytest.mark.sanity
    def test_benchmarks_without_turns_add_no_rows(self):
        """
        A benchmark without per-turn metrics adds no rows next to one with them.

        ## WRITTEN BY AI ##
        """
        captured = _render_turn_table(
            [
                _make_turn_benchmark(None),
                _make_turn_benchmark([_make_turn(0, 1.0, 1), _make_turn(1, 2.0, 1)]),
            ]
        )

        assert _turn_column(captured, "Benchmark", "Turn") == ["0", "1"]

    @pytest.mark.regression
    def test_strategy_column_keeps_parameterized_label(self):
        """
        Rows of each concurrent sub-benchmark are labeled ``concurrent@<streams>``,
        so turns from different stream counts stay distinguishable, matching the
        other tables and the live progress display.

        ## WRITTEN BY AI ##
        """
        captured = _render_turn_table(
            [
                _make_turn_benchmark(
                    [_make_turn(0, 1.0, 1), _make_turn(1, 2.0, 1)],
                    strategy=ConcurrentStrategy(streams=1),
                ),
                _make_turn_benchmark(
                    [_make_turn(0, 1.0, 1), _make_turn(1, 2.0, 1)],
                    strategy=ConcurrentStrategy(streams=2),
                ),
            ]
        )

        assert _turn_column(captured, "Benchmark", "Strategy") == [
            "concurrent@1",
            "concurrent@1",
            "concurrent@2",
            "concurrent@2",
        ]
