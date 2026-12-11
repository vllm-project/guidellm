"""
Benchmark execution and performance analysis framework.

Provides comprehensive benchmarking capabilities for LLM inference workloads,
including profile-based execution strategies, metrics collection and aggregation,
progress tracking, and multi-format output generation. Supports various profiles
for evaluating model performance that load the server in different ways.
"""

from __future__ import annotations

from guidellm.schemas.benchmark import (
    BenchmarkArgs,
    BenchmarkScenario,
    get_builtin_scenarios,
)

from .benchmarker import Benchmarker
from .entrypoints import (
    LiveResponseCallback,
    benchmark_generative_text,
    reimport_benchmarks_report,
)
from .outputs import (
    GenerativeBenchmarkerConsole,
    GenerativeBenchmarkerCSV,
    GenerativeBenchmarkerHTML,
    GenerativeBenchmarkerOutput,
)
from .profiles import (
    AsyncProfile,
    ConcurrentProfile,
    Profile,
    SweepProfile,
    SynchronousProfile,
    ThroughputProfile,
)
from .progress import (
    BenchmarkerProgress,
    CompositeBenchmarkerProgress,
    GenerativeConsoleBenchmarkerProgress,
    GenerativeLoggingBenchmarkerProgress,
)
from .schemas import (
    Benchmark,
    BenchmarkAccumulator,
    BenchmarkAccumulatorT,
    BenchmarkConfig,
    BenchmarkT,
    GenerativeAudioMetricsSummary,
    GenerativeBenchmark,
    GenerativeBenchmarkAccumulator,
    GenerativeBenchmarkMetadata,
    GenerativeBenchmarksReport,
    GenerativeBenchmarkTimings,
    GenerativeImageMetricsSummary,
    GenerativeLiveResponse,
    GenerativeMetrics,
    GenerativeMetricsAccumulator,
    GenerativeMetricsSummary,
    GenerativeRequestsAccumulator,
    GenerativeTextMetricsSummary,
    GenerativeVideoMetricsSummary,
    RunningMetricStats,
    SchedulerMetrics,
    SchedulerMetricsAccumulator,
)

# Rebuild schemas one more time before
# export to catch any nested field changes
BenchmarkArgs.reload_schema()
BenchmarkScenario.reload_schema()

__all__ = [
    "AsyncProfile",
    "Benchmark",
    "BenchmarkAccumulator",
    "BenchmarkAccumulatorT",
    "BenchmarkConfig",
    "BenchmarkT",
    "Benchmarker",
    "BenchmarkerProgress",
    "CompositeBenchmarkerProgress",
    "ConcurrentProfile",
    "GenerativeAudioMetricsSummary",
    "GenerativeBenchmark",
    "GenerativeBenchmarkAccumulator",
    "GenerativeBenchmarkMetadata",
    "GenerativeBenchmarkTimings",
    "GenerativeBenchmarkerCSV",
    "GenerativeBenchmarkerConsole",
    "GenerativeBenchmarkerHTML",
    "GenerativeBenchmarkerOutput",
    "GenerativeBenchmarksReport",
    "GenerativeConsoleBenchmarkerProgress",
    "GenerativeImageMetricsSummary",
    "GenerativeLiveResponse",
    "GenerativeLoggingBenchmarkerProgress",
    "GenerativeMetrics",
    "GenerativeMetricsAccumulator",
    "GenerativeMetricsSummary",
    "GenerativeRequestsAccumulator",
    "GenerativeTextMetricsSummary",
    "GenerativeVideoMetricsSummary",
    "LiveResponseCallback",
    "Profile",
    "RunningMetricStats",
    "SchedulerMetrics",
    "SchedulerMetricsAccumulator",
    "SweepProfile",
    "SynchronousProfile",
    "ThroughputProfile",
    "benchmark_generative_text",
    "get_builtin_scenarios",
    "reimport_benchmarks_report",
]
