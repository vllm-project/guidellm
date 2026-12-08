"""Tests for default benchmark logging and Rich progress."""

import asyncio
import sys
from io import StringIO

import pytest
from logot import Logot
from logot.logged import info
from rich.console import Console

from guidellm.benchmark import progress as progress_module
from guidellm.benchmark.profiles import ProfileFactory
from guidellm.benchmark.progress import (
    CompositeBenchmarkerProgress,
    GenerativeConsoleBenchmarkerProgress,
    GenerativeLoggingBenchmarkerProgress,
    _GenerativeProgressTaskState,
)
from guidellm.benchmark.schemas import (
    BenchmarkConfig,
    GenerativeBenchmark,
    GenerativeBenchmarkAccumulator,
)
from guidellm.scheduler import ConcurrentStrategy, SchedulerState, SynchronousStrategy
from guidellm.schemas import (
    GenerativeRequestStats,
    RequestInfo,
    RequestTimings,
    UsageMetrics,
)
from guidellm.schemas.benchmark.profiles import SynchronousProfileArgs


@pytest.fixture
def accumulator():
    """Create a real accumulator without a model server."""
    result = GenerativeBenchmarkAccumulator(
        config=BenchmarkConfig(
            run_id="progress-test",
            run_index=0,
            strategy=SynchronousStrategy(),
            constraints={},
            profile={},
            requests={},
            backend={},
            environment={},
        )
    )
    result.timings.request_start = 1.0
    result.timings.measure_start = 1.0
    result.timings.measure_end = 3.0
    result.timings.request_end = 3.0
    result.timings.current_update = 2.0
    return result


@pytest.mark.regression
@pytest.mark.asyncio
async def test_rich_lifecycle_still_renders(accumulator):
    """The existing Rich display still initializes, updates, and cleans up.

    ## WRITTEN BY AI ##
    """
    progress = GenerativeConsoleBenchmarkerProgress(cleanup=False)
    profile = ProfileFactory.create(SynchronousProfileArgs(), random_seed=0)
    state = SchedulerState()
    with progress.console.capture() as captured:
        await progress.on_initialize(profile)
        try:
            await progress.on_benchmark_start(SynchronousStrategy())
            await progress.on_benchmark_update(accumulator, state)
            await progress.on_benchmark_complete(
                GenerativeBenchmark.compile(accumulator, state)
            )
        finally:
            await progress.on_finalize()
    assert "Benchmarks" in captured.get()
    assert progress.tasks_progress is None


@pytest.mark.regression
@pytest.mark.asyncio
@pytest.mark.parametrize("last_update", [1.0, 2.0, 4.0])
async def test_compile_is_visible_before_compilation(
    monkeypatch, accumulator, last_update, logot: Logot
):
    """Refresh compile immediately from any execution phase, then complete.

    ## WRITTEN BY AI ##
    """
    monkeypatch.setattr(progress_module, "monotonic", lambda: 100.0)
    accumulator.timings.current_update = last_update
    display = GenerativeConsoleBenchmarkerProgress(cleanup=False)
    display.console = Console(file=StringIO(), force_terminal=True, width=200)
    progress = CompositeBenchmarkerProgress(
        [display, GenerativeLoggingBenchmarkerProgress(interval=10)]
    )
    profile = ProfileFactory.create(SynchronousProfileArgs(), random_seed=0)
    scheduler_state = SchedulerState(successful_requests=12, errored_requests=2)
    try:
        await progress.on_initialize(profile)
        await progress.on_benchmark_start(SynchronousStrategy())
        await progress.on_benchmark_update(accumulator, scheduler_state)
        assert display.tasks_progress is not None
        task_state = display.tasks_progress.benchmark_task_states[0]
        assert task_state.benchmark_status == accumulator.timings.status
        requests_summary = task_state.formatted_requests_summary

        await progress.on_benchmark_compile()

        assert task_state.benchmark_status == "compile"
        assert task_state.formatted_requests_summary == requests_summary
        logot.assert_logged(
            info("Benchmark 1 (%s): started | %s")
            >> info("Benchmark 1 (%s): compile | %s")
        )

        benchmark = GenerativeBenchmark.compile(accumulator, scheduler_state)
        await progress.on_benchmark_complete(benchmark)
        assert task_state.benchmark_status == "completed"
        logot.assert_logged(info("Benchmark 1 (%s): completed | %s"))
    finally:
        await progress.on_finalize()


@pytest.mark.regression
@pytest.mark.asyncio
@pytest.mark.parametrize("with_rich", [True, False])
async def test_logs_are_periodic_with_or_without_rich(
    monkeypatch, accumulator, with_rich
):
    """Keep Rich rendering and queued log records independent.

    ## WRITTEN BY AI ##
    """
    now = [100.0]
    monkeypatch.setattr(progress_module, "monotonic", lambda: now[0])
    records = []
    sink = progress_module.logger.add(
        lambda message: records.append(message.record),
        enqueue=True,
        filter=lambda record: "progress_status" in record["extra"],
    )
    display = GenerativeConsoleBenchmarkerProgress() if with_rich else None
    output = StringIO()
    if display:
        display.console = Console(file=output, force_terminal=True, width=120)
    progress = GenerativeLoggingBenchmarkerProgress(interval=10)
    trackers = [progress, *([display] if display else [])]
    profile = ProfileFactory.create(SynchronousProfileArgs(), random_seed=0)
    state = SchedulerState(successful_requests=12, errored_requests=2)
    try:
        await asyncio.gather(*(p.on_initialize(profile) for p in trackers))
        await asyncio.gather(
            *(p.on_benchmark_start(SynchronousStrategy()) for p in trackers)
        )
        for timestamp in (100.0, 101.0, 109.9, 110.0):
            now[0] = timestamp
            await asyncio.gather(
                *(p.on_benchmark_update(accumulator, state) for p in trackers)
            )
        await asyncio.gather(
            *(
                p.on_benchmark_complete(GenerativeBenchmark.compile(accumulator, state))
                for p in trackers
            )
        )
    finally:
        await asyncio.gather(*(p.on_finalize() for p in trackers))
        progress_module.logger.remove(sink)
    assert [r["extra"]["progress_status"] for r in records] == [
        "started",
        "active",
        "completed",
    ]
    assert "successful=12 errored=2" in records[1]["message"]
    assert "elapsed=10.0s" in records[1]["message"]
    if display:
        assert "Benchmarks" in output.getvalue()
        assert display.tasks_progress is None


@pytest.mark.sanity
@pytest.mark.parametrize("interval", [0, -1, float("nan"), float("inf")])
def test_invalid_log_intervals(interval):
    """Reject non-finite or non-positive logging intervals.

    ## WRITTEN BY AI ##
    """
    with pytest.raises(ValueError):
        GenerativeLoggingBenchmarkerProgress(interval=interval)


@pytest.mark.regression
@pytest.mark.asyncio
async def test_queued_logs_share_rich_terminal(monkeypatch, accumulator):
    """Queued stderr records coexist with Rich and restore its stream on exit.

    ## WRITTEN BY AI ##
    """
    output = StringIO()
    monkeypatch.setattr(sys, "stderr", output)
    monkeypatch.setattr(progress_module, "stderr_eq_stdout", lambda: True)
    display = GenerativeConsoleBenchmarkerProgress()
    display.console = Console(file=output, force_terminal=True, width=160)
    sink = progress_module.logger.add(
        lambda message: sys.stderr.write(str(message)),
        enqueue=True,
        format="{message}",
        filter=lambda record: "progress_status" in record["extra"],
    )
    progress = GenerativeLoggingBenchmarkerProgress()
    trackers = [progress, *([display] if display else [])]
    profile = ProfileFactory.create(SynchronousProfileArgs(), random_seed=0)
    try:
        await asyncio.gather(*(p.on_initialize(profile) for p in trackers))
        await asyncio.gather(
            *(p.on_benchmark_start(SynchronousStrategy()) for p in trackers)
        )
        await asyncio.gather(
            *(
                p.on_benchmark_complete(
                    GenerativeBenchmark.compile(accumulator, SchedulerState())
                )
                for p in trackers
            )
        )
    finally:
        await asyncio.gather(*(p.on_finalize() for p in trackers))
        progress_module.logger.remove(sink)
    assert "Benchmarks" in output.getvalue()
    assert ": started |" in output.getvalue()
    assert ": completed |" in output.getvalue()
    assert sys.stderr is output


@pytest.mark.smoke
def test_prefetch_shows_loading_until_update(accumulator):
    """
    Prefetch renders loading with the loaded request count until the first update.

    ## WRITTEN BY AI ##
    """
    task_state = _GenerativeProgressTaskState(strategy_type="concurrent")
    task_state.start(ConcurrentStrategy(streams=4, prefetch=4))

    assert task_state.benchmark_status == "loading"
    assert "loading" in task_state.formatted_progress_status
    assert task_state.formatted_requests_summary.endswith("0/4")
    assert task_state.completed == 0
    assert task_state.formatted_tokens_summary == " "
    assert task_state.formatted_scheduler_stats == " "

    task_state.note_prefetch(2, 4)

    assert task_state.formatted_requests_summary.endswith("2/4")
    assert task_state.completed == 0
    assert task_state.progress == 0.0

    task_state.update(accumulator, SchedulerState())

    assert task_state.benchmark_status == "active"

    loading_all = _GenerativeProgressTaskState(strategy_type="synchronous")
    loading_all.start(SynchronousStrategy(prefetch="all"))

    assert loading_all.benchmark_status == "loading"
    assert loading_all.formatted_requests_summary.endswith("0")
    assert loading_all.prefetch_target is None
    loading_all.note_prefetch(3, None)
    assert loading_all.formatted_requests_summary.endswith("3")
    assert loading_all.completed == 0


@pytest.mark.regression
def test_live_update_shows_output_tokens(accumulator):
    """The live "Gen" figure is the mean output tokens, not the mean total tokens.

    ## WRITTEN BY AI ##
    """
    for index in range(4):
        timings = RequestTimings(
            resolve_start=1.0 + index,
            resolve_end=2.0 + index,
            request_start=1.0 + index,
            request_end=2.0 + index,
        )
        accumulator.completed_metrics.update_estimate(
            GenerativeRequestStats(
                request_id=f"req-{index}",
                info=RequestInfo(
                    request_id=f"req-{index}", status="completed", timings=timings
                ),
                input_metrics=UsageMetrics(text_tokens=100),
                output_metrics=UsageMetrics(text_tokens=10),
            ),
            duration=10.0,
        )

    state = _GenerativeProgressTaskState(strategy_type="synchronous")
    state.update(accumulator, SchedulerState(start_scheduling_time=1.0))

    assert state.prompt_tokens == 100
    assert state.output_tokens == 10


@pytest.mark.sanity
def test_prefetch_logs_loaded_count_then_waits_for_the_interval(monkeypatch):
    """
    The first prefetch update is logged, and the next waits for the log interval.

    ## WRITTEN BY AI ##
    """
    now = [100.0]
    monkeypatch.setattr(progress_module, "monotonic", lambda: now[0])
    records = []
    sink = progress_module.logger.add(
        lambda message: records.append(message.record),
        enqueue=False,
        filter=lambda record: "progress_status" in record["extra"],
    )
    progress = GenerativeLoggingBenchmarkerProgress(interval=10)
    try:
        progress._index = 1
        progress._state = _GenerativeProgressTaskState(strategy_type="synchronous")
        progress._state.start(SynchronousStrategy(prefetch=4))
        progress._started_at = 100.0
        progress.on_requests_prefetched(2, 4)
        now[0] = 105.0
        progress.on_requests_prefetched(3, 4)
        now[0] = 110.0
        progress.on_requests_prefetched(4, 4)
    finally:
        progress_module.logger.remove(sink)

    assert [record["extra"]["progress_status"] for record in records] == [
        "loading",
        "loading",
    ]
    assert "prefetched=2/4" in records[0]["message"]
    assert "prefetched=4/4" in records[1]["message"]


@pytest.mark.regression
@pytest.mark.asyncio
async def test_suppressed_prefetch_logs_before_first_benchmark_status(
    monkeypatch, accumulator
):
    """
    Suppressed prefetch updates are logged before the first benchmark status.

    ## WRITTEN BY AI ##
    """
    now = [100.0]
    monkeypatch.setattr(progress_module, "monotonic", lambda: now[0])
    records = []
    sink = progress_module.logger.add(
        lambda message: records.append(message.record),
        enqueue=False,
        filter=lambda record: "progress_status" in record["extra"],
    )
    progress = GenerativeLoggingBenchmarkerProgress(interval=10)
    profile = ProfileFactory.create(SynchronousProfileArgs(), random_seed=0)
    try:
        await progress.on_initialize(profile)
        await progress.on_benchmark_start(SynchronousStrategy(prefetch=4))
        now[0] = 101.0
        progress.on_requests_prefetched(1, 4)
        now[0] = 102.0
        progress.on_requests_prefetched(2, 4)
        now[0] = 103.0
        progress.on_requests_prefetched(3, 4)
        now[0] = 104.0
        progress.on_requests_prefetched(4, 4)
        now[0] = 105.0
        await progress.on_benchmark_update(accumulator, SchedulerState())
    finally:
        await progress.on_finalize()
        progress_module.logger.remove(sink)

    assert [record["extra"]["progress_status"] for record in records] == [
        "started",
        "loading",
        "loading",
    ]
    assert "prefetched=1/4" in records[1]["message"]
    assert "prefetched=4/4" in records[2]["message"]
