"""
Configuration settings for the mock server component.

Provides centralized configuration management for mock server behavior including
network binding, model identification, response timing characteristics, and token
generation parameters. Supports environment variable configuration for deployment
flexibility with automatic validation through Pydantic settings.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field, NonNegativeInt
from pydantic_settings import BaseSettings

__all__ = ["MockServerConfig"]


class MockServerConfig(BaseSettings):
    """
    Configuration settings for mock server behavior and deployment.

    Centralizes all configurable parameters for mock server operation including
    network settings, model identification, response timing characteristics, and
    token generation behavior. Environment variables with GUIDELLM_MOCK_SERVER_
    prefix override default values for deployment flexibility.

    Example:
    ::
        config = MockServerConfig(host="0.0.0.0", port=8080, model="custom-model")
        # Use with environment variables:
        # GUIDELLM_MOCK_SERVER_HOST=127.0.0.1 GUIDELLM_MOCK_SERVER_PORT=9000
    """

    host: str = Field(
        default="127.0.0.1", description="Host address to bind the server to"
    )
    port: int = Field(default=8000, description="Port number to bind the server to")
    workers: int = Field(default=1, description="Number of worker processes to spawn")
    model: str = Field(
        default="llama-3.1-8b-instruct",
        description="Model name to present in API responses",
    )
    processor: str | None = Field(
        default=None,
        description=(
            "Processor type to use for token stats, tokenize, and detokenize. "
            "If None, a mock one is created."
        ),
    )
    request_latency: float = Field(
        default=3.0,
        description="Base request latency in seconds for non-streaming responses",
    )
    request_latency_std: float = Field(
        default=0.0,
        description="Standard deviation for request latency variation",
    )
    ttft_ms: float = Field(
        default=150.0,
        description="Time to first token in milliseconds for streaming responses",
    )
    ttft_ms_std: float = Field(
        default=0.0,
        description="Standard deviation for time to first token variation",
    )
    itl_ms: float = Field(
        default=10.0,
        description="Inter-token latency in milliseconds for streaming responses",
    )
    itl_ms_std: float = Field(
        default=0.0,
        description="Standard deviation for inter-token latency variation",
    )
    output_tokens: int = Field(
        default=128, description="Number of output tokens to generate in responses"
    )
    output_tokens_std: float = Field(
        default=0.0,
        description="Standard deviation for output token count variation",
    )
    enable_per_request_metrics: bool = Field(
        default=False,
        description="Include per-request timing metrics in completion responses",
    )
    per_request_spec_decode_metrics: Literal["none", "summary", "detailed"] = Field(
        default="none",
        description="Level of speculative decoding metrics to report per request",
    )
    num_speculative_tokens: int = Field(
        default=3,
        ge=1,
        description="Number of draft tokens proposed per speculative decoding step",
    )
    spec_acceptance: list[NonNegativeInt] = Field(
        default=[0, 1, 3, 2],
        min_length=1,
        description="Repeating pattern of accepted draft token counts per step",
    )
    image_tokens: int = Field(
        default=576,
        ge=0,
        description=(
            "Prompt tokens charged per image content part in multimodal chat "
            "requests. Flat heuristic; the default matches a 336px ViT-L/14 "
            "vision encoder."
        ),
    )
    video_tokens: int = Field(
        default=1024,
        ge=0,
        description=(
            "Prompt tokens charged per video content part in multimodal chat "
            "requests. Flat heuristic."
        ),
    )
    audio_tokens_per_second: float = Field(
        default=25.0,
        ge=0,
        description=(
            "Prompt tokens charged per estimated second of audio input for "
            "multimodal chat requests and audio endpoints. Duration is "
            "estimated from payload size assuming PCM16 mono 16 kHz for WAV "
            "and 64 kbit/s for lossy formats."
        ),
    )
    fail_after_requests: int | None = Field(
        default=None,
        ge=0,
        description=(
            "After this many generation requests have been accepted, subsequent "
            "generation requests return HTTP 500. None disables the limit."
        ),
    )
    max_concurrent_requests: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Maximum number of in-flight generation requests. Additional requests "
            "wait for a slot. None disables the concurrency limit."
        ),
    )
    log_request_received: bool = Field(
        default=False,
        description=(
            "Log each request when it arrives, in addition to Sanic's access log "
            "written when the response is sent. Disabled by default."
        ),
    )

    class Config:
        env_prefix = "GUIDELLM_MOCK_SERVER_"
        case_sensitive = False
