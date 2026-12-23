"""
Console output formatter for generative benchmarker results.

This module provides console-based output formatting for benchmark reports, organizing
metrics into structured tables that display request statistics, latency measurements,
throughput data, and modality-specific metrics (text, image, video, audio). It uses
the Console utility to render multi-column tables with proper alignment and formatting
for terminal display.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal, cast

from pydantic import Field
from rich.table import Table
from rich.text import Text

from guidellm.benchmark.analysis import KneeDetectionConclusion
from guidellm.benchmark.outputs.output import GenerativeBenchmarkerOutput
from guidellm.benchmark.schemas import (
    GenerativeBenchmarksReport,
    GenerativeMetricsSummary,
)
from guidellm.benchmark.schemas.warnings import BenchmarkWarning
from guidellm.schemas import (
    DistributionMetric,
    DistributionSummary,
    FloatMetric,
    Metric,
    MetricFilter,
    StatusDistributionSummary,
)
from guidellm.schemas.benchmark import BenchmarkOutputArgs
from guidellm.utils.console import Colors, Console, StatusIcons
from guidellm.utils.functions import safe_format_number, safe_format_timestamp
from guidellm.utils.metrics import metric_key

__all__ = [
    "GenerativeBenchmarkerConsole",
]


StatTypesAlias = Literal["mean", "mean_moe", "median", "p95", "p95_ci"]

_MAX_EXTRA_MARGIN_PRECISION = 3
"""Extra decimal places a margin may use before it is shown as rounded away."""

UNSUPPORTED_PERCENTILE_MARKER = "*"
"""Suffix marking a percentile the sample cannot bound at both ends."""

UNSUPPORTED_PERCENTILE_FOOTNOTE = (
    f"{UNSUPPORTED_PERCENTILE_MARKER} confidence interval unavailable at this "
    "sample size"
)
"""Footnote explaining the marker, printed only when a marked value appears."""


@dataclass
class ConsoleTableColumn:
    """
    Data structure for a single console table column.

    Stores column metadata (group, name, units, type) and accumulated values for
    rendering formatted table output with proper type-specific formatting and precision.

    :cvar group: Optional group header for related columns
    :cvar name: Column name displayed in header
    :cvar units: Optional unit label for numeric values
    :cvar type_: Data type determining formatting (number, text, timestamp)
    :cvar precision: Decimal precision for numeric formatting
    :cvar values: Accumulated values for this column across rows
    """

    group: str | None = None
    name: str | None = None
    units: str | None = None
    type_: Literal["number", "text", "timestamp"] = "number"
    precision: int = 1
    values: list[str | float | int | None] = field(default_factory=list)


class ConsoleTableColumnsCollection(dict[str, ConsoleTableColumn]):
    """
    Collection manager for console table columns.

    Extends dict to provide specialized methods for adding values and statistics to
    columns, automatically creating columns as needed and organizing them by composite
    keys for consistent table rendering.
    """

    def add_value(
        self,
        value: str | float | int | None,
        group: str | None = None,
        name: str | None = None,
        units: str | None = None,
        type_: Literal["number", "text", "timestamp"] = "number",
        precision: int = 1,
    ):
        """
        Add a value to a column, creating the column if it doesn't exist.

        :param value: The value to add to the column
        :param group: Optional group header for the column
        :param name: Column name for display
        :param units: Optional unit label
        :param type_: Data type for formatting
        :param precision: Decimal precision for numbers
        """
        key = f"{group}_{name}_{units}"

        if key not in self:
            self[key] = ConsoleTableColumn(
                group=group, name=name, units=units, type_=type_, precision=precision
            )

        self[key].values.append(value)

    def add_stats(
        self,
        stats: StatusDistributionSummary | None,
        status: Literal["successful", "incomplete", "errored", "total"] = "successful",
        group: str | None = None,
        name: str | None = None,
        precision: int = 1,
        types: Sequence[StatTypesAlias] = ("median", "p95"),
    ):
        """
        Add statistical summary columns (mean and p95) for a metric.

        Creates paired mean/p95 columns automatically and appends values from the
        specified status category of the distribution summary.

        :param stats: Distribution summary containing status-specific statistics
        :param status: Status category to extract statistics from
        :param group: Optional group header for the columns
        :param name: Column name for display
        :param precision: Decimal precision for numbers
        """
        key = f"{group}_{name}"
        status_stats: DistributionSummary | None = (
            getattr(stats, status) if stats else None
        )

        for stat_type in types:
            col_key = f"{key}_{stat_type}"
            col_name, col_value = self._get_stat_type_name_val(
                stat_type, status_stats, precision
            )
            if col_key not in self:
                self[col_key] = ConsoleTableColumn(
                    group=group,
                    name=name,
                    units=col_name,
                    # Rendered as text where a value carries a suffix: the
                    # mean is followed by its margin, and a percentile the
                    # sample cannot bound is marked.
                    type_=("text" if stat_type in ("mean_moe", "p95_ci") else "number"),
                    precision=precision,
                )
            self[col_key].values.append(col_value)

    def get_table_data(self) -> tuple[list[list[str]], list[list[str]]]:
        """
        Convert column collection to formatted table data.

        Transforms stored columns and values into header and value lists suitable for
        console table rendering, applying type-specific formatting.

        :return: Tuple of (headers, values) where each is a list of column string lists
        """
        headers: list[list[str]] = []
        values: list[list[str]] = []

        for column in self.values():
            headers.append([column.group or "", column.name or "", column.units or ""])
            formatted_values: list[str] = []
            for value in column.values:
                if column.type_ == "text":
                    formatted_values.append(str(value))
                    continue

                if not isinstance(value, float | int) and value is not None:
                    raise ValueError(
                        f"Expected numeric value for column '{column.name}', "
                        f"got: {value}"
                    )

                if column.type_ == "timestamp":
                    formatted_values.append(
                        safe_format_timestamp(cast("float | None", value))
                    )
                elif column.type_ == "number":
                    formatted_values.append(
                        safe_format_number(
                            value,
                            precision=column.precision,
                        )
                    )
                else:
                    raise ValueError(f"Unsupported column type: {column.type_}")
            values.append(formatted_values)

        return headers, values

    @classmethod
    def _get_stat_type_name_val(
        cls,
        stat_type: StatTypesAlias,
        stats: DistributionSummary | None,
        precision: int = 1,
    ) -> tuple[str, str | float | None]:
        if stat_type == "mean":
            return "Mean", stats.mean if stats else None
        elif stat_type == "mean_moe":
            return "Mean", cls._format_mean_with_margin(stats, precision)
        elif stat_type == "median":
            return "Mdn", stats.median if stats else None
        elif stat_type == "p95":
            return "p95", stats.percentiles.p95 if stats else None
        elif stat_type == "p95_ci":
            return "p95", cls._format_percentile_with_marker(stats, precision)
        else:
            raise ValueError(f"Unsupported stat type: {stat_type}")

    @classmethod
    def _format_mean_with_margin(
        cls, stats: DistributionSummary | None, precision: int
    ) -> str:
        """
        Render a mean alongside the half-width of its confidence interval.

        :param stats: Distribution summary to render, or None when unavailable
        :param precision: Decimal precision for both numbers
        :return: Formatted mean, suffixed with its margin when one was estimated
        """
        if stats is None:
            return safe_format_number(None, precision=precision)

        mean = safe_format_number(stats.mean, precision=precision)
        if stats.mean_ci is None:
            return mean

        margin = (stats.mean_ci.upper - stats.mean_ci.lower) / 2.0

        # A margin that rounds away at the column's precision would read as an
        # exact measurement, so give it enough places to show one digit.
        margin_precision = precision
        while (
            margin > 0.0
            and margin_precision < precision + _MAX_EXTRA_MARGIN_PRECISION
            and float(safe_format_number(margin, precision=margin_precision)) == 0.0
        ):
            margin_precision += 1

        # The space after the sign gives it room where a font draws it wider than
        # one cell. An ASCII +/- avoids the width question, but Rich highlights
        # it as a path and colours the margin differently from the mean.
        return f"{mean} ± {safe_format_number(margin, precision=margin_precision)}"

    @classmethod
    def _format_percentile_with_marker(
        cls, stats: DistributionSummary | None, precision: int
    ) -> str:
        """
        Render the 95th percentile, marked when the sample cannot bound it.

        The percentile is an order statistic, so a sample too small to place
        observations either side of it reports the value without an interval.
        Marking that case keeps the console from presenting the two alike.

        :param stats: Distribution summary to render, or None when unavailable
        :param precision: Decimal precision for the value
        :return: Formatted percentile, suffixed when it has no interval
        """
        if stats is None:
            return safe_format_number(None, precision=precision)

        value = safe_format_number(stats.percentiles.p95, precision=precision)
        if stats.percentile_cis is None or stats.percentile_cis.p95 is not None:
            return value

        return f"{value}{UNSUPPORTED_PERCENTILE_MARKER}"


@GenerativeBenchmarkerOutput.register("console")
class GenerativeBenchmarkerConsole(GenerativeBenchmarkerOutput):
    """
    Console output formatter for benchmark reports.

    Renders benchmark results as formatted tables in the terminal, organizing metrics
    by category (run summary, request counts, latency, throughput, modality-specific)
    and displaying profile conclusions with proper alignment and formatting.
    """

    @classmethod
    def from_args(cls, _args: BenchmarkOutputArgs) -> GenerativeBenchmarkerConsole:
        """
        Create a console output formatter from output arguments.

        :param _args: Output configuration (unused for console output)
        :return: Configured console output formatter
        """
        return cls()

    console: Console = Field(
        default_factory=Console,
        description="Console utility for rendering formatted tables",
    )

    async def finalize(self, report: GenerativeBenchmarksReport) -> str:
        """
        Print the complete benchmark report to the console.

        Renders metric tables and profile conclusions to the console.

        :param report: The completed benchmark report
        :return: Status message indicating output location
        """
        self.print_run_summary_table(report)
        self.print_text_table(report)
        self.print_image_table(report)
        self.print_video_table(report)
        self.print_audio_table(report)
        self.print_tool_call_table(report)
        self.print_request_counts_table(report)
        self.print_speculative_decoding_table(report)
        self.print_speculative_positions_table(report)
        self.print_request_latency_table(report)
        self.print_turn_latency_table(report)
        self.print_server_throughput_table(report)
        self.print_slo_attainment_table(report)
        self.print_knee_profile_results(report)
        self.print_warnings(report)

        return "printed to console"

    def print_knee_profile_results(self, report: GenerativeBenchmarksReport) -> None:
        """
        Print the final knee and adaptive plan from profile conclusions.

        :param report: Completed report with optional knee profile conclusions
        """
        for entry in report.conclusions:
            if entry.get("kind") != "knee_detection":
                continue

            conclusion = KneeDetectionConclusion.model_validate(entry)
            result = conclusion.final.throughput
            details: list[str] = []
            status: Literal["success", "info"]
            if result.status == "ok" and result.knee is not None:
                title = (
                    "Throughput knee: "
                    f"{safe_format_number(result.knee, precision=2)} concurrent streams"
                )
                if result.saturation_concurrency is not None:
                    saturation = safe_format_number(
                        result.saturation_concurrency, precision=0
                    )
                    details.append(
                        "First measured point at/above knee: "
                        f"{saturation} concurrent streams"
                    )
                status = "success"
            else:
                title = "Throughput knee: not detected"
                details.append(f"Reason: {result.reason}")
                status = "info"

            plan = conclusion.adaptive_plan
            if plan.status == "ready":
                details.append(
                    "Adaptive points selected: "
                    + ", ".join(str(value) for value in plan.concurrencies)
                )
            else:
                details.append(f"Adaptive refinement skipped: {plan.reason}")

            self.console.print("\n")
            self.console.print_update(title, "\n".join(details), status=status)

    @staticmethod
    def _warning_row(warning: BenchmarkWarning) -> Table:
        """
        Place the warning icon in a gutter and the text in the column beside it.

        The note stays in the text column, so a wrapped message and the note share
        the same left edge.

        :param warning: Warning to render
        :return: A borderless two-column row
        """
        body = Text(warning.message)
        if warning.note:
            body.append(f"\n{warning.note}")
        row = Table.grid(padding=(0, 1))
        row.add_column(no_wrap=True)
        row.add_column()
        row.add_row(Text(StatusIcons["warning"], style=Colors.warning), body)
        return row

    def print_warnings(self, report: GenerativeBenchmarksReport):
        """
        Print post-benchmark warnings, grouped by strategy.

        :param report: The benchmark report containing per-benchmark warnings
        """
        for benchmark in report.benchmarks:
            if not benchmark.warnings:
                continue
            self.console.print("\n")
            self.console.print(
                Text.assemble(
                    ("Warnings", Colors.warning),
                    f" ({benchmark.config.strategy})",
                )
            )
            for warning in benchmark.warnings:
                self.console.print(self._warning_row(warning))

    def print_run_summary_table(self, report: GenerativeBenchmarksReport):
        """
        Print the run summary table with timing and token information.

        :param report: The benchmark report containing run metadata
        """
        columns = ConsoleTableColumnsCollection()

        for benchmark in report.benchmarks:
            columns.add_value(
                str(benchmark.config.strategy),
                group="Benchmark",
                name="Strategy",
                type_="text",
            )
            columns.add_value(
                benchmark.start_time, group="Timings", name="Start", type_="timestamp"
            )
            columns.add_value(
                benchmark.end_time, group="Timings", name="End", type_="timestamp"
            )
            columns.add_value(
                benchmark.duration, group="Timings", name="Dur", units="Sec"
            )
            columns.add_value(
                benchmark.warmup_duration, group="Timings", name="Warm", units="Sec"
            )
            columns.add_value(
                benchmark.cooldown_duration, group="Timings", name="Cool", units="Sec"
            )

            request_totals = benchmark.metrics.request_totals
            for count, name in (
                (request_totals.successful, "Comp"),
                (request_totals.incomplete, "Inc"),
                (request_totals.errored, "Err"),
            ):
                columns.add_value(
                    count,
                    group="Requests",
                    name=name,
                    units="Tot",
                    precision=0,
                )

            for token_metrics, group in [
                (benchmark.metrics.prompt_token_count, "Input Tokens"),
                (benchmark.metrics.output_token_count, "Output Tokens"),
            ]:
                columns.add_value(
                    token_metrics.successful.total_sum,
                    group=group,
                    name="Comp",
                    units="Tot",
                )
                columns.add_value(
                    token_metrics.incomplete.total_sum,
                    group=group,
                    name="Inc",
                    units="Tot",
                )
                columns.add_value(
                    token_metrics.errored.total_sum,
                    group=group,
                    name="Err",
                    units="Tot",
                )

        headers, values = columns.get_table_data()
        self.console.print("\n")
        self.console.print_table(headers, values, title="Run Summary Info")

    def print_text_table(self, report: GenerativeBenchmarksReport):
        """
        Print text-specific metrics table if any text data exists.

        :param report: The benchmark report containing text metrics
        """
        self._print_modality_table(
            report=report,
            modality="text",
            title="Text Metrics Statistics (Completed Requests)",
            metric_groups=[
                ("tokens", "Tokens"),
                ("words", "Words"),
                ("characters", "Characters"),
            ],
        )

    def print_image_table(self, report: GenerativeBenchmarksReport):
        """
        Print image-specific metrics table if any image data exists.

        :param report: The benchmark report containing image metrics
        """
        self._print_modality_table(
            report=report,
            modality="image",
            title="Image Metrics Statistics (Completed Requests)",
            metric_groups=[
                ("tokens", "Tokens"),
                ("images", "Images"),
                ("pixels", "Pixels"),
                ("bytes", "Bytes"),
            ],
        )

    def print_video_table(self, report: GenerativeBenchmarksReport):
        """
        Print video-specific metrics table if any video data exists.

        :param report: The benchmark report containing video metrics
        """
        self._print_modality_table(
            report=report,
            modality="video",
            title="Video Metrics Statistics (Completed Requests)",
            metric_groups=[
                ("tokens", "Tokens"),
                ("frames", "Frames"),
                ("seconds", "Seconds"),
                ("bytes", "Bytes"),
            ],
        )

    def print_audio_table(self, report: GenerativeBenchmarksReport):
        """
        Print audio usage and generation statistics for completed requests.

        Usage metrics include per-request values and throughput. Generation
        statistics show output distributions without throughput columns.

        :param report: The benchmark report containing audio metrics
        """
        self._print_modality_table(
            report=report,
            modality="audio",
            title="Audio Metrics Statistics (Completed Requests)",
            metric_groups=[
                ("tokens", "Tokens"),
                ("samples", "Frames"),
                ("seconds", "Seconds"),
                ("bytes", "Bytes"),
            ],
        )

        distribution_types: tuple[StatTypesAlias, ...] = (
            "median",
            "mean",
            "p95",
        )
        self._print_modality_table(
            report=report,
            modality="audio",
            title="Audio Generation Statistics (Completed Requests)",
            metric_groups=[
                ("ttfp_ms", "Audio TTFP"),
                ("rtf", "Audio RTF"),
                ("underrun_seconds", "Audio Underrun"),
                ("continuity_ok_rate", "Continuity OK"),
            ],
            output_statistics={
                "ttfp_ms": ("ms", distribution_types),
                "rtf": ("Ratio", distribution_types),
                "underrun_seconds": ("Sec", distribution_types),
                "continuity_ok_rate": ("Rate 0-1", ("mean",)),
            },
        )
        self._print_audio_benchmark_summary(report)

    def print_tool_call_table(self, report: GenerativeBenchmarksReport):
        """
        Print tool-call-specific metrics table if any tool call data exists.

        :param report: The benchmark report containing tool call metrics
        """
        self._print_modality_table(
            report=report,
            modality="tool_call",
            title="Tool Call Metrics Statistics (Completed Requests)",
            metric_groups=[
                ("tokens", "Tokens"),
                ("mixed_tokens", "Mixed Tokens"),
                ("count", "Count"),
            ],
        )

    def print_request_counts_table(self, report: GenerativeBenchmarksReport):
        """
        Print request token count statistics table.

        :param report: The benchmark report containing request count metrics
        """
        columns = ConsoleTableColumnsCollection()

        for benchmark in report.benchmarks:
            columns.add_value(
                str(benchmark.config.strategy),
                group="Benchmark",
                name="Strategy",
                type_="text",
            )
            columns.add_stats(
                benchmark.metrics.prompt_token_count,
                group="Input Tok",
                name="Per Req",
            )
            # A hit rate distribution without observations reports 0.0, which
            # would read as a measured zero, so it is shown as missing.
            hit_rate = benchmark.metrics.prefix_cache_hit_rate
            columns.add_stats(
                hit_rate if hit_rate.successful.count > 0 else None,
                group="Prefix Cache",
                name="Hit Rate",
                precision=3,
                types=("mean", "median", "p95"),
            )
            columns.add_stats(
                benchmark.metrics.output_token_count,
                group="Output Tok",
                name="Per Req",
            )
            columns.add_stats(
                benchmark.metrics.total_token_count,
                group="Total Tok",
                name="Per Req",
            )
            columns.add_stats(
                benchmark.metrics.request_streaming_iterations_count,
                group="Stream Iter",
                name="Per Req",
            )
            columns.add_stats(
                benchmark.metrics.output_tokens_per_iteration,
                group="Output Tok",
                name="Per Stream Iter",
            )

        headers, values = columns.get_table_data()
        self.console.print("\n")
        self.console.print_table(
            headers,
            values,
            title="Request Token Statistics (Completed Requests)",
        )

    @staticmethod
    def _add_speculative_metric_columns(
        columns: ConsoleTableColumnsCollection,
        entries: Mapping[str, Metric | None],
        family: str,
        filters: Sequence[MetricFilter],
        group: str,
        units: str,
        scale: float = 1.0,
    ) -> None:
        distribution = entries.get(
            metric_key(f"speculative_decoding.{family}", filters)
        )
        pooled = entries.get(
            metric_key(f"speculative_decoding.pooled_{family}", filters)
        )
        stats = (
            distribution
            if isinstance(distribution, DistributionMetric) and distribution.count
            else None
        )
        for label, value in (
            ("Pooled", pooled.value if isinstance(pooled, FloatMetric) else None),
            ("Mean", stats.mean if stats is not None else None),
            ("Mdn", stats.median if stats is not None else None),
            ("p95", stats.percentiles.p95 if stats is not None else None),
        ):
            columns.add_value(
                None if value is None else value * scale,
                group=group,
                name=units,
                units=label,
                precision=2,
            )

    def print_speculative_decoding_table(
        self, report: GenerativeBenchmarksReport
    ) -> None:
        """
        Print overall and phase speculative decoding metrics for completed requests.

        :param report: The benchmark report containing optional speculative summaries
        """
        columns = ConsoleTableColumnsCollection()
        for benchmark in report.benchmarks:
            entries = benchmark.metrics.metric_entries
            first_row = True
            for phase, phase_value in (
                ("Reasoning", "reasoning"),
                ("Output", "content"),
                ("Total", None),
            ):
                # Checking the acceptance length metric is sufficient to determine
                # whether any speculative decoding metrics were collected
                filters = (
                    []
                    if phase_value is None
                    else [MetricFilter(key="generation_phase", value=phase_value)]
                )
                if not isinstance(
                    entries.get(
                        metric_key("speculative_decoding.acceptance_length", filters)
                    ),
                    DistributionMetric,
                ):
                    continue
                columns.add_value(
                    str(benchmark.config.strategy) if first_row else "",
                    group="Benchmark",
                    name="Strategy",
                    type_="text",
                )
                columns.add_value(phase, group="Benchmark", name="Phase", type_="text")
                self._add_speculative_metric_columns(
                    columns,
                    entries,
                    "acceptance_length",
                    filters,
                    "Acceptance Length",
                    "tok/step",
                )
                self._add_speculative_metric_columns(
                    columns,
                    entries,
                    "acceptance_rate",
                    filters,
                    "Draft Acceptance Rate",
                    "%",
                )
                first_row = False
        if not columns:
            return
        headers, values = columns.get_table_data()
        self.console.print("\n")
        self.console.print_table(
            headers,
            values,
            title="Speculative Decoding Summary (Completed Requests)",
        )

    def print_speculative_positions_table(
        self, report: GenerativeBenchmarksReport
    ) -> None:
        """
        Print overall cumulative and conditional acceptance by draft position.

        :param report: The benchmark report containing optional speculative summaries
        """
        columns = ConsoleTableColumnsCollection()
        for benchmark in report.benchmarks:
            entries = benchmark.metrics.metric_entries
            positions = sorted(
                {
                    int(item.value)
                    for metric in entries.values()
                    if isinstance(metric, DistributionMetric)
                    and metric.name == "speculative_decoding.cumulative_acceptance"
                    and len(metric.filters) == 1
                    for item in metric.filters
                    if item.key == "draft_position"
                    and item.value.isascii()
                    and item.value.isdecimal()
                    and int(item.value) > 0
                }
            )
            for index, position in enumerate(positions):
                filters = [MetricFilter(key="draft_position", value=str(position))]
                columns.add_value(
                    str(benchmark.config.strategy) if index == 0 else "",
                    group="Benchmark",
                    name="Strategy",
                    type_="text",
                )
                columns.add_value(position, group="Draft", name="Position", precision=0)
                self._add_speculative_metric_columns(
                    columns,
                    entries,
                    "cumulative_acceptance",
                    filters,
                    "Cumulative Acceptance",
                    "%",
                    scale=100.0,
                )
                self._add_speculative_metric_columns(
                    columns,
                    entries,
                    "conditional_acceptance",
                    filters,
                    "Conditional Acceptance",
                    "%",
                    scale=100.0,
                )
        if not columns:
            return
        headers, values = columns.get_table_data()
        self.console.print("\n")
        self.console.print_table(
            headers,
            values,
            title="Speculative Acceptance by Draft Position (Completed Requests)",
        )

    def print_request_latency_table(self, report: GenerativeBenchmarksReport):
        """
        Print request latency metrics table.

        :param report: The benchmark report containing latency metrics
        """
        columns = ConsoleTableColumnsCollection()

        for benchmark in report.benchmarks:
            columns.add_value(
                str(benchmark.config.strategy),
                group="Benchmark",
                name="Strategy",
                type_="text",
            )
            # ITL and TPOT are reported without a margin because their mean is
            # a ratio over output tokens rather than a mean over requests; the
            # column shows the value alone for them.
            latency_stats: tuple[StatTypesAlias, ...] = (
                "mean_moe",
                "median",
                "p95_ci",
            )
            columns.add_stats(
                benchmark.metrics.request_latency,
                group="Request Latency",
                name="Sec",
                types=latency_stats,
            )
            columns.add_stats(
                benchmark.metrics.time_to_first_token_ms,
                group="TTFT",
                name="ms",
                types=latency_stats,
            )
            columns.add_stats(
                benchmark.metrics.time_to_first_output_token_ms,
                group="TTFOT",
                name="ms",
                types=latency_stats,
            )
            columns.add_stats(
                benchmark.metrics.inter_token_latency_ms,
                group="ITL",
                name="ms",
                types=latency_stats,
            )
            columns.add_stats(
                benchmark.metrics.time_per_output_token_ms,
                group="TPOT",
                name="ms",
                types=latency_stats,
            )
        headers, values = columns.get_table_data()
        self.console.print("\n")
        self.console.print_table(
            headers,
            values,
            title="Request Latency Statistics (Completed Requests)",
        )
        if any(
            isinstance(value, str) and value.endswith(UNSUPPORTED_PERCENTILE_MARKER)
            for column in values
            for value in column
        ):
            self.console.print(UNSUPPORTED_PERCENTILE_FOOTNOTE)

    def print_turn_latency_table(self, report: GenerativeBenchmarksReport):
        """
        Print per-turn latency metrics for multi-turn workloads.

        Each row covers one turn position of one benchmark, so the rows show how
        latency changes as conversation history grows. Nothing is printed when
        no benchmark has per-turn metrics, as for single-turn workloads.

        :param report: The benchmark report containing per-turn metrics
        """
        if not any(benchmark.metrics.turns for benchmark in report.benchmarks):
            return

        columns = ConsoleTableColumnsCollection()

        for benchmark in report.benchmarks:
            for turn in benchmark.metrics.turns or []:
                columns.add_value(
                    str(benchmark.config.strategy),
                    group="Benchmark",
                    name="Strategy",
                    type_="text",
                )
                columns.add_value(
                    turn.turn_index, group="Benchmark", name="Turn", precision=0
                )
                columns.add_value(
                    turn.request_totals.successful,
                    group="Requests",
                    name="Comp",
                    precision=0,
                )
                columns.add_stats(
                    turn.prompt_token_count, group="Input Tok", name="Per Req"
                )
                columns.add_stats(
                    turn.request_latency, group="Request Latency", name="Sec"
                )
                columns.add_stats(turn.time_to_first_token_ms, group="TTFT", name="ms")
                columns.add_stats(turn.inter_token_latency_ms, group="ITL", name="ms")

        headers, values = columns.get_table_data()
        self.console.print("\n")
        self.console.print_table(
            headers,
            values,
            title="Per-Turn Latency Statistics (Completed Requests)",
        )

    def print_server_throughput_table(self, report: GenerativeBenchmarksReport):
        """
        Print server throughput metrics table.

        :param report: The benchmark report containing throughput metrics
        """
        columns = ConsoleTableColumnsCollection()
        # Widen the table whenever objectives were configured, not only when
        # they could be evaluated. A workload that cannot measure an objective,
        # such as time to first token without streaming, then shows empty cells
        # instead of the table silently looking as though none were set.
        report_has_goodput = any(
            benchmark.config.slo is not None for benchmark in report.benchmarks
        )

        for benchmark in report.benchmarks:
            columns.add_value(
                str(benchmark.config.strategy),
                group="Benchmark",
                name="Strategy",
                type_="text",
            )
            columns.add_stats(
                benchmark.metrics.request_concurrency,
                status="total",
                group="Requests",
                name="Concurrency",
                types=("median", "mean"),
            )
            columns.add_stats(
                benchmark.metrics.requests_per_second,
                status="total",
                group="Requests",
                name="Per Sec",
                types=("mean",),
            )
            columns.add_stats(
                benchmark.metrics.prompt_tokens_per_second,
                status="total",
                group="Input Tokens",
                name="Per Sec",
                types=("mean",),
            )
            columns.add_stats(
                benchmark.metrics.output_tokens_per_second,
                status="total",
                group="Output Tokens",
                name="Per Sec",
                types=("mean",),
            )
            columns.add_stats(
                benchmark.metrics.tokens_per_second,
                status="total",
                group="Total Tokens",
                name="Per Sec",
                types=("mean",),
            )
            if report_has_goodput:
                attainment = benchmark.metrics.slo_attainment
                columns.add_value(
                    None if attainment is None else attainment * 100.0,
                    group="Goodput",
                    name="Attainment",
                    units="%",
                    precision=1,
                )
                columns.add_stats(
                    benchmark.metrics.request_goodput,
                    status="total",
                    group="Goodput",
                    name="Per Sec",
                    types=("mean",),
                )
                columns.add_stats(
                    benchmark.metrics.output_token_goodput,
                    status="successful",
                    group="Goodput",
                    name="Output Tok/Sec",
                    types=("mean",),
                )

        headers, values = columns.get_table_data()
        self.console.print("\n")
        self.console.print_table(
            headers, values, title="Server Throughput Statistics (All Requests)"
        )

    def print_slo_attainment_table(self, report: GenerativeBenchmarksReport):
        """
        Print independent objective attainment with its evaluated population.

        :param report: The benchmark report containing objectives and metrics
        """
        columns = ConsoleTableColumnsCollection()
        for benchmark in report.benchmarks:
            if benchmark.config.slo is None:
                continue
            by_metric = benchmark.metrics.slo_attainment_by_metric or {}
            for index, (name, threshold) in enumerate(
                benchmark.config.slo.model_dump(exclude_none=True).items()
            ):
                summary = by_metric.get(name)
                attainment = None if summary is None else summary.attainment
                columns.add_value(
                    str(benchmark.config.strategy) if index == 0 else "",
                    group="Benchmark",
                    name="Strategy",
                    type_="text",
                )
                columns.add_value(
                    name.removesuffix("_ms").upper(),
                    group="SLO",
                    name="Objective",
                    type_="text",
                )
                columns.add_value(threshold, group="SLO", name="Limit")
                columns.add_value(
                    "ms/token" if name == "tpot_ms" else "ms",
                    group="SLO",
                    name="Units",
                    type_="text",
                )
                columns.add_value(
                    None if summary is None else summary.conforming_requests,
                    group="Requests",
                    name="Passing",
                    precision=0,
                )
                columns.add_value(
                    None if summary is None else summary.determined_requests,
                    group="Requests",
                    name="Evaluated",
                    precision=0,
                )
                columns.add_value(
                    None if attainment is None else attainment * 100.0,
                    group="Requests",
                    name="Attainment",
                    units="%",
                )
        if not columns:
            return
        headers, values = columns.get_table_data()
        self.console.print("\n")
        self.console.print_table(headers, values, title="Per-Objective SLO Attainment")

    def _print_modality_table(
        self,
        report: GenerativeBenchmarksReport,
        modality: Literal["text", "image", "video", "audio", "tool_call"],
        title: str,
        metric_groups: list[tuple[str, str]],
        *,
        output_statistics: dict[str, tuple[str, tuple[StatTypesAlias, ...]]]
        | None = None,
    ):
        """
        Print modality metrics using shared table renderer.

        Metrics normally include input/output values and throughput. Metrics
        configured in output_statistics show only output distributions, using
        completed-request samples.

        :param report: The benchmark report containing metric summaries
        :param modality: Modality whose metrics are displayed
        :param title: Table title
        :param metric_groups: Ordered metric attribute names and display labels
        :param output_statistics: Optional mapping from metric names to
            (unit label, statistic types). These metrics omit input and
            throughput columns and exclude missing completed-request samples.
        :return: None.
        """
        columns: dict[str, ConsoleTableColumnsCollection] = defaultdict(
            ConsoleTableColumnsCollection
        )

        for benchmark in report.benchmarks:
            columns["labels"].add_value(
                str(benchmark.config.strategy),
                group="Benchmark",
                name="Strategy",
                type_="text",
            )

            modality_metrics = dict(benchmark.metrics)[modality]
            metric_summaries = dict(modality_metrics)

            for metric_attr, display_name in metric_groups:
                metric_obj: GenerativeMetricsSummary | None = metric_summaries.get(
                    metric_attr
                )
                output_stats = metric_obj.output if metric_obj is not None else None

                if output_statistics and metric_attr in output_statistics:
                    units, types = output_statistics[metric_attr]
                    if output_stats is not None and output_stats.successful.count == 0:
                        output_stats = None

                    columns[f"{metric_attr}.output"].add_stats(
                        output_stats,
                        group=display_name,
                        name=units,
                        types=types,
                    )
                    continue

                for direction, stats, per_second_stats in (
                    (
                        "input",
                        metric_obj.input if metric_obj is not None else None,
                        (
                            metric_obj.input_per_second
                            if metric_obj is not None
                            else None
                        ),
                    ),
                    (
                        "output",
                        output_stats,
                        (
                            metric_obj.output_per_second
                            if metric_obj is not None
                            else None
                        ),
                    ),
                ):
                    group = f"{direction.title()} {display_name}"
                    metric_columns = columns[f"{metric_attr}.{direction}"]
                    metric_columns.add_stats(
                        stats,
                        group=group,
                        name="Per Request",
                    )
                    metric_columns.add_stats(
                        per_second_stats,
                        group=group,
                        name="Per Second",
                        types=("median", "mean"),
                    )

        self._print_inp_out_tables(
            title=title,
            labels=columns["labels"],
            groups=[
                (columns[f"{metric_attr}.input"], columns[f"{metric_attr}.output"])
                for metric_attr, _ in metric_groups
            ],
        )

    def _print_audio_benchmark_summary(
        self, report: GenerativeBenchmarksReport
    ) -> None:
        summary_columns = ConsoleTableColumnsCollection()
        has_audio_summary = False

        for benchmark in report.benchmarks:
            audio = benchmark.metrics.audio

            successful_output_seconds = None
            if audio.seconds is not None and audio.seconds.output is not None:
                successful_output_seconds = audio.seconds.output.successful

            generated_audio_s = (
                successful_output_seconds.total_sum
                if successful_output_seconds is not None
                and successful_output_seconds.count > 0
                else None
            )
            measured_duration_s = (
                benchmark.duration if generated_audio_s is not None else None
            )

            has_audio_summary = has_audio_summary or any(
                value is not None
                for value in (
                    generated_audio_s,
                    audio.audio_throughput,
                    audio.aggregate_rtf,
                )
            )

            summary_columns.add_value(
                str(benchmark.config.strategy),
                group="Benchmark",
                name="Strategy",
                type_="text",
            )
            summary_columns.add_value(
                generated_audio_s,
                group="Audio summary",
                name="Generated output audio",
                units="Sec",
                precision=3,
            )
            summary_columns.add_value(
                measured_duration_s,
                group="Audio summary",
                name="Measured duration",
                units="Sec",
                precision=3,
            )
            summary_columns.add_value(
                audio.audio_throughput,
                group="Audio summary",
                name="Audio throughput",
                units="audio s / wall s",
                precision=3,
            )
            summary_columns.add_value(
                audio.aggregate_rtf,
                group="Audio summary",
                name="Aggregate RTF",
                units="Ratio",
                precision=3,
            )

        if not has_audio_summary:
            return

        headers, values = summary_columns.get_table_data()
        self.console.print("\n")
        self.console.print_table(
            headers,
            values,
            title="Audio Benchmark Summary",
        )

    def _print_inp_out_tables(
        self,
        title: str,
        labels: ConsoleTableColumnsCollection,
        groups: list[
            tuple[ConsoleTableColumnsCollection, ConsoleTableColumnsCollection]
        ],
    ):
        input_headers, input_values = [], []
        output_headers, output_values = [], []
        input_has_data = False
        output_has_data = False

        for input_columns, output_columns in groups:
            # Check if columns have any non-None values
            type_input_has_data = any(
                any(value is not None for value in column.values)
                for column in input_columns.values()
            )
            type_output_has_data = any(
                any(value is not None for value in column.values)
                for column in output_columns.values()
            )

            if not (type_input_has_data or type_output_has_data):
                continue

            input_has_data = input_has_data or type_input_has_data
            output_has_data = output_has_data or type_output_has_data

            input_type_headers, input_type_columns = input_columns.get_table_data()
            output_type_headers, output_type_columns = output_columns.get_table_data()

            input_headers.extend(input_type_headers)
            input_values.extend(input_type_columns)
            output_headers.extend(output_type_headers)
            output_values.extend(output_type_columns)

        if not (input_has_data or output_has_data):
            return

        labels_headers, labels_values = labels.get_table_data()
        header_cols_groups = []
        value_cols_groups = []

        if input_has_data:
            header_cols_groups.append(labels_headers + input_headers)
            value_cols_groups.append(labels_values + input_values)
        if output_has_data:
            header_cols_groups.append(labels_headers + output_headers)
            value_cols_groups.append(labels_values + output_values)

        if header_cols_groups and value_cols_groups:
            self.console.print("\n")
            self.console.print_tables(
                header_cols_groups=header_cols_groups,
                value_cols_groups=value_cols_groups,
                title=title,
            )
