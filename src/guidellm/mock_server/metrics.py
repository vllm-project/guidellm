"""Per-request metrics for mock OpenAI completion responses."""

from __future__ import annotations

from typing import Any

from guidellm.schemas.mock_server import MockServerConfig

__all__ = ["build_request_metrics"]


def build_request_metrics(
    config: MockServerConfig,
    output_tokens: int,
    ttft_ms: float,
    generation_time_ms: float,
    streamed_content: bool,
) -> dict[str, Any] | None:
    """
    Build the vLLM metrics payload for one completion.

    :param config: Mock server settings
    :param output_tokens: Completion token count reported in usage
    :param ttft_ms: Sampled time to first token in milliseconds
    :param generation_time_ms: Sum of inter-token delays in milliseconds
    :param streamed_content: Whether the server streamed text content
    :return: Enabled metrics, or None when both options are disabled
    """
    metrics: dict[str, Any] = {}
    if config.enable_per_request_metrics:
        elapsed_ms = ttft_ms + generation_time_ms
        metrics = {
            "time_to_first_token_ms": ttft_ms if output_tokens else None,
            "time_to_first_content_token_ms": (
                ttft_ms if output_tokens and streamed_content else None
            ),
            "generation_time_ms": generation_time_ms if output_tokens else None,
            "queue_time_ms": 0.0,
            "mean_itl_ms": (
                generation_time_ms / (output_tokens - 1) if output_tokens > 1 else None
            ),
            "tokens_per_second": (
                output_tokens / elapsed_ms * 1000
                if output_tokens and elapsed_ms
                else None
            ),
        }
    if config.per_request_spec_decode_metrics != "none":
        metrics["speculative_decoding"] = _speculative_decoding(config, output_tokens)
    return metrics or None


def _speculative_decoding(
    config: MockServerConfig, output_tokens: int
) -> dict[str, Any]:
    k = config.num_speculative_tokens
    pattern = config.spec_acceptance
    histogram = [0] * (k + 1)
    per_step: list[int] = []
    remaining = output_tokens - 1  # Prefill produces the first token.
    while remaining > 0:
        # Reserve one bonus token, including on the final step.
        count = min(pattern[len(per_step) % len(pattern)], k, remaining - 1)
        per_step.append(count)
        histogram[count] += 1
        remaining -= count + 1

    steps = len(per_step)
    accepted = sum(per_step)
    drafted = k * steps
    spec: dict[str, Any] = {
        "mean_acceptance_length": 1 + accepted / steps if steps else 1.0,
        "draft_acceptance_rate": accepted / drafted if drafted else 0.0,
        "acceptance_histogram": histogram,
        "num_spec_steps": steps,
        "num_accepted_draft_tokens": accepted,
        "num_draft_tokens": drafted,
        "num_spec_tokens": k,
        "num_verified_draft_tokens": drafted,
    }
    if config.per_request_spec_decode_metrics == "detailed" and steps:
        spec["per_step_accepted"] = per_step
        spec["per_step_drafted"] = [k] * steps
        spec["per_step_verified"] = [k] * steps
    return spec
