"""Mock server command for testing."""

from __future__ import annotations

from typing import Literal

import click

import guidellm.entrypoints as entry
from guidellm.schemas.mock_server import MockServerConfig
from guidellm.utils.console import Console

__all__ = ["mock_server"]


def _parse_spec_acceptance(
    _ctx: click.Context, _param: click.Parameter, value: str
) -> list[int]:
    try:
        pattern = [int(item) for item in value.split(",")]
    except ValueError as exc:
        raise click.BadParameter("expected comma-separated integers") from exc
    if any(count < 0 for count in pattern):
        raise click.BadParameter("accepted token counts must be non-negative")
    return pattern


@click.command(
    "mock-server",
    help=(
        "Start a mock OpenAI/vLLM-compatible server for testing. "
        "Simulates model inference with configurable latency and token generation."
    ),
)
@click.option(
    "--host",
    default="127.0.0.1",
    help="Host address to bind the server to.",
)
@click.option(
    "--port",
    default=8000,
    type=int,
    help="Port number to bind the server to.",
)
@click.option(
    "--workers",
    default=1,
    type=int,
    help="Number of worker processes.",
)
@click.option(
    "--model",
    default="llama-3.1-8b-instruct",
    help="Name of the model to mock.",
)
@click.option(
    "--processor",
    default=None,
    help="Processor or tokenizer to use for requests.",
)
@click.option(
    "--request-latency",
    default=3,
    type=float,
    help="Request latency in seconds for non-streaming requests.",
)
@click.option(
    "--request-latency-std",
    default=0,
    type=float,
    help="Request latency standard deviation in seconds (normal distribution).",
)
@click.option(
    "--ttft-ms",
    default=150,
    type=float,
    help="Time to first token in milliseconds for streaming requests.",
)
@click.option(
    "--ttft-ms-std",
    default=0,
    type=float,
    help="Time to first token standard deviation in milliseconds.",
)
@click.option(
    "--itl-ms",
    default=10,
    type=float,
    help="Inter-token latency in milliseconds for streaming requests.",
)
@click.option(
    "--itl-ms-std",
    default=0,
    type=float,
    help="Inter-token latency standard deviation in milliseconds.",
)
@click.option(
    "--output-tokens",
    default=128,
    type=int,
    help="Number of output tokens for streaming requests.",
)
@click.option(
    "--output-tokens-std",
    default=0,
    type=float,
    help="Output tokens standard deviation (normal distribution).",
)
@click.option(
    "--enable-per-request-metrics",
    is_flag=True,
    help="Include per-request timing metrics in completion responses.",
)
@click.option(
    "--per-request-spec-decode-metrics",
    type=click.Choice(["none", "summary", "detailed"]),
    default="none",
    help="Level of speculative decoding metrics to report per request.",
)
@click.option(
    "--num-speculative-tokens",
    type=click.IntRange(min=1),
    default=3,
    help="Draft tokens per step with --per-request-spec-decode-metrics.",
)
@click.option(
    "--spec-acceptance",
    default="0,1,3,2",
    callback=_parse_spec_acceptance,
    help=(
        "Repeating comma-separated counts of accepted draft tokens per step "
        "with --per-request-spec-decode-metrics."
    ),
)
@click.option(
    "--image-tokens",
    default=576,
    type=int,
    help="Prompt tokens charged per image content part in multimodal requests.",
)
@click.option(
    "--video-tokens",
    default=1024,
    type=int,
    help="Prompt tokens charged per video content part in multimodal requests.",
)
@click.option(
    "--audio-tokens-per-second",
    default=25.0,
    type=float,
    help="Prompt tokens charged per estimated second of audio input.",
)
@click.option(
    "--fail-after-requests",
    default=None,
    type=int,
    help=(
        "After this many generation requests, return HTTP 500 for subsequent "
        "generation requests. Useful for testing error-rate constraints."
    ),
)
@click.option(
    "--max-concurrent-requests",
    default=None,
    type=int,
    help=(
        "Limit in-flight generation requests (others wait). Useful for testing "
        "over-saturation detection."
    ),
)
@click.option(
    "--log-request-received",
    is_flag=True,
    default=False,
    help=(
        "Log each request when it arrives, in addition to Sanic's access log "
        "written when the response is sent."
    ),
)
def mock_server(
    host: str,
    port: int,
    workers: int,
    model: str,
    processor: str | None,
    request_latency: float,
    request_latency_std: float,
    ttft_ms: float,
    ttft_ms_std: float,
    itl_ms: float,
    itl_ms_std: float,
    output_tokens: int,
    output_tokens_std: float,
    enable_per_request_metrics: bool,
    per_request_spec_decode_metrics: Literal["none", "summary", "detailed"],
    num_speculative_tokens: int,
    spec_acceptance: list[int],
    image_tokens: int,
    video_tokens: int,
    audio_tokens_per_second: float,
    fail_after_requests: int | None,
    max_concurrent_requests: int | None,
    log_request_received: bool,
):
    config = MockServerConfig(
        host=host,
        port=port,
        workers=workers,
        model=model,
        processor=processor,
        request_latency=request_latency,
        request_latency_std=request_latency_std,
        ttft_ms=ttft_ms,
        ttft_ms_std=ttft_ms_std,
        itl_ms=itl_ms,
        itl_ms_std=itl_ms_std,
        output_tokens=output_tokens,
        output_tokens_std=output_tokens_std,
        enable_per_request_metrics=enable_per_request_metrics,
        per_request_spec_decode_metrics=per_request_spec_decode_metrics,
        num_speculative_tokens=num_speculative_tokens,
        spec_acceptance=spec_acceptance,
        image_tokens=image_tokens,
        video_tokens=video_tokens,
        audio_tokens_per_second=audio_tokens_per_second,
        fail_after_requests=fail_after_requests,
        max_concurrent_requests=max_concurrent_requests,
        log_request_received=log_request_received,
    )

    server = entry.MockServer(config)
    console = Console()
    console.print_update(
        title="GuideLLM mock server starting...",
        details=f"Listening on http://{host}:{port} for model {model}",
        status="success",
    )
    server.run()
