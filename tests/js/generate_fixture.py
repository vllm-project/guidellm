"""
Generate a multi-run HTML fixture for the Node/jsdom smoke test.

## WRITTEN BY AI ##
"""

from __future__ import annotations

import sys
from pathlib import Path

from guidellm.benchmark.outputs.html import build_report_view, render_html_report
from guidellm.scheduler import ConcurrentStrategy
from tests.unit.benchmark.html_report_fixtures import (
    make_benchmark,
    metric_summary,
    report,
)


def main() -> None:
    """
    Write a multi-run HTML fixture to the path given on the command line.

    ## WRITTEN BY AI ##
    """
    if len(sys.argv) != 2:
        raise SystemExit("usage: generate_fixture.py <output.html>")
    out = Path(sys.argv[1])
    audio_benchmark = make_benchmark(
        strategy=ConcurrentStrategy(streams=2),
        rps=1.0,
        tps=20.0,
        output_tps=20.0,
        itl_median_ms=10.0,
        measure_start=1_700_000_000.0,
    )
    audio_benchmark.metrics.audio.samples = metric_summary(2400, count=1)
    audio_benchmark.metrics.audio.seconds = metric_summary(2.0, count=1)
    audio_benchmark.metrics.audio.audio_throughput = 0.2
    audio_benchmark.metrics.audio.aggregate_rtf = 7 / 6

    built = report(
        audio_benchmark,
        make_benchmark(
            strategy=ConcurrentStrategy(streams=4),
            rps=2.0,
            tps=50.0,
            output_tps=20.0,
            itl_median_ms=14.0,
            measure_start=1_700_000_010.0,
        ),
        make_benchmark(
            strategy=ConcurrentStrategy(streams=8),
            rps=2.0,
            tps=50.0,
            output_tps=30.0,
            itl_median_ms=40.0,
            measure_start=1_700_000_020.0,
        ),
    )
    out.write_text(render_html_report(build_report_view(built)), encoding="utf-8")


if __name__ == "__main__":
    main()
