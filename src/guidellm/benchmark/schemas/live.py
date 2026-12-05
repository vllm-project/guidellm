"""
Live response schema for streaming individual request results during benchmarking.

Provides the structured payload exported to external callers as each generative
request reaches a terminal state, enabling real-time analysis pipelines without
waiting for the full benchmark run to finish.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from guidellm.schemas import (
    GenerationRequest,
    GenerationResponse,
    GenerativeRequestStats,
    StandardBaseModel,
)

__all__ = ["GenerativeLiveResponse"]


class GenerativeLiveResponse(StandardBaseModel):
    """
    Live per-request payload exported during generative benchmark execution.

    Captures compiled request statistics (retaining full request and response
    payloads even when ``sample_size`` limits report retention), the originating
    request, the raw backend response, and benchmark identifiers linking the
    event back to its sub-benchmark in the final report.
    """

    type_: Literal["generative_live_response"] = "generative_live_response"
    benchmark_id: str = Field(
        description=(
            "Unique identifier of the sub-benchmark (matches BenchmarkConfig.id_)"
        ),
    )
    run_id: str = Field(
        description=(
            "Identifier grouping related sub-benchmarks in a run "
            "(matches BenchmarkConfig.run_id)"
        ),
    )
    run_index: int = Field(
        description=(
            "Zero-based index of the sub-benchmark within the run "
            "(matches BenchmarkConfig.run_index)"
        ),
    )
    stats: GenerativeRequestStats = Field(
        description=(
            "Compiled request statistics including timings, metrics, and full "
            "request/response payloads unaffected by report sample_size"
        ),
    )
    request: GenerationRequest = Field(
        description="Original generation request submitted to the backend",
    )
    response: GenerationResponse | None = Field(
        default=None,
        description=(
            "Raw backend generation response, or None if no response was produced "
            "(for example, on error or cancellation before output)"
        ),
    )
