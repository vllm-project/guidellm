"""OpenAI common."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from guidellm.schemas import (
    GenerationRequest,
    GenerationRequestArguments,
    GenerationResponse,
    ToolCall,
    UsageMetrics,
    VLLMRequestMetrics,
)


class StreamAbortedError(ValueError):
    """A completed stream contains an explicitly aborted choice."""


def _check_streaming_error(data: Any) -> None:
    """Raise when a streaming SSE payload conveys a server-side error.

    Some OpenAI-compatible servers (e.g. vLLM's
    ``create_streaming_error_response``) return HTTP 200 and report failures
    through the stream body as ``data: {"error": {...}}`` followed by
    ``data: [DONE]``. Without this check the error payload is ignored, the
    request is recorded as a successful but empty generation, and timing
    metrics (TTFT, ITL) are reported as zero. Raising ``ValueError`` follows
    the same convention as other request-level failures so the worker marks
    the request as errored.

    :param data: Parsed JSON payload from a single streaming line.
    :raises ValueError: If the payload contains a non-empty ``error`` field.
    """
    if not isinstance(data, dict):
        return
    error = data.get("error")
    if not error:
        return
    if isinstance(error, dict):
        message = (
            error.get("message") or error.get("type") or error.get("code") or str(error)
        )
    else:
        message = str(error)
    raise ValueError(f"Streaming response returned an error: {message}")


def _apply_tool_call_metrics(
    output_metrics: UsageMetrics,
    tool_call_count: int,
    text: str | None,
) -> None:
    """Set tool-call-related fields on *output_metrics* in place.

    Shared by both chat completions and responses handlers so the logic for
    deciding between ``tool_call_tokens`` (tool-only turn) and
    ``mixed_content_tool_tokens`` (mixed turn) lives in one place.

    :param output_metrics: The mutable output metrics to update.
    :param tool_call_count: Number of tool calls in the response.
    :param text: The generated text, or ``None`` for tool-only turns.
    """
    if not tool_call_count:
        return
    output_metrics.tool_call_count = tool_call_count
    if text is None:  # tool-only turn
        output_metrics.tool_call_tokens = output_metrics.text_tokens
    else:  # mixed content + tool call turn
        output_metrics.mixed_content_tool_tokens = output_metrics.text_tokens


def _validate_text_response(response: GenerationResponse) -> None:
    """Reject a compiled response that has no usable output.

    A response is considered usable if it has non-empty text, tool calls,
    or output tokens. Used by text/chat completions and responses handlers.

    :param response: The compiled generation response to validate.
    :raises ValueError: If the response contains no usable output.
    """
    has_text = bool(response.text and response.text.strip())
    has_tool_calls = bool(response.tool_calls)
    output_tokens = response.output_metrics.total_tokens or 0
    if (
        not has_text
        and not has_tool_calls
        and not response.output_media
        and output_tokens <= 0
    ):
        raise ValueError(
            "[UNUSABLE_BACKEND_RESPONSE] backend resolved with empty response payload"
        )


_DEFAULT_REASONING_TEMPLATE = "<think>{reasoning}</think>"


def _wrap_reasoning(reasoning_text: str | None, mode: bool | str) -> str | None:
    """Apply the configured reasoning format to reasoning text.

    :param reasoning_text: Raw reasoning text from the model response.
    :param mode: Wrapping mode — False disables, True uses the default
        ``<think>...</think>`` template, a string is used as a format
        template containing ``{reasoning}``.
    :return: Formatted reasoning string, or None when disabled or no text.
    """
    if not mode or not reasoning_text:
        return None
    template = _DEFAULT_REASONING_TEMPLATE if mode is True else mode
    return template.format(reasoning=reasoning_text)


def _compile_streaming_response(
    request: GenerationRequest,
    arguments: GenerationRequestArguments,
    streaming_texts: list[str],
    streaming_tool_calls: dict[int, ToolCall],
    streaming_tool_call_arguments: dict[int, list[str]],
    streaming_usage: dict[str, int | dict[str, int]] | None,
    streaming_response_id: str | None,
    extract_metrics: Callable[
        [dict[str, int | dict[str, int]] | None, str | None],
        tuple[UsageMetrics, UsageMetrics],
    ],
    streaming_reasoning_texts: list[str] | None = None,
    response_metrics: VLLMRequestMetrics | None = None,
) -> GenerationResponse:
    """Compile accumulated streaming state into a final response.

    Shared by both chat completions and responses handlers so the logic for
    assembling text, tool calls, and metrics from streaming state lives in one
    place.

    :param request: Original generation request.
    :param arguments: The request arguments that were sent.
    :param streaming_texts: Text chunks accumulated during streaming.
    :param streaming_tool_calls: Tool calls keyed by stream index.
    :param streaming_tool_call_arguments: Argument fragments keyed by stream index.
    :param streaming_usage: Usage dict from the final streaming event.
    :param streaming_response_id: Server-assigned response ID, if any.
    :param extract_metrics: Handler-specific metric extraction callable.
    :param streaming_reasoning_texts: Reasoning text chunks, if any.
    :param response_metrics: Per-request metrics the backend reported, if any.
    :return: Standardized GenerationResponse with extracted metrics.
    """
    text = "".join(streaming_texts) or None
    reasoning_text = (
        "".join(streaming_reasoning_texts) if streaming_reasoning_texts else None
    ) or None
    for index, fragments in streaming_tool_call_arguments.items():
        streaming_tool_calls[index].function.arguments = "".join(fragments)
    tool_calls: list[ToolCall] | None = (
        [streaming_tool_calls[i] for i in sorted(streaming_tool_calls)]
        if streaming_tool_calls
        else None
    )
    if text is None and not tool_calls:
        text = ""
    input_metrics, output_metrics = extract_metrics(streaming_usage, text)
    _apply_tool_call_metrics(output_metrics, len(tool_calls) if tool_calls else 0, text)

    return GenerationResponse(
        request_id=request.request_id,
        request_args=arguments.model_dump_json(),
        response_id=streaming_response_id,
        text=text,
        reasoning_text=reasoning_text,
        tool_calls=tool_calls,
        input_metrics=input_metrics,
        output_metrics=output_metrics,
        response_metrics=response_metrics,
    )


_FUNCTION_DETAIL_KEYS = ("name", "description", "parameters", "strict")


def _constrain_tool_call_body(
    body: dict[str, Any],
    data: GenerationRequest,
    *token_limit_keys: str,
) -> None:
    """Set tool_choice and drop sampling keys that break constrained tool decoding.

    Tools must already be present in ``body``. An injection that also carries
    ``tools_column`` is a multi-step loop: keep ``tool_choice=required`` and
    drop the same sampling keys as ``client_tool_call``. ``token_limit_keys``
    are API-specific caps such as ``max_completion_tokens``.
    """
    if "tools" not in body:
        body.pop("tool_choice", None)
        return

    injection_requests_tools = data.turn_type == "tool_response_injection" and bool(
        data.columns.get("tools_column")
    )
    if data.turn_type == "standard" or (
        data.turn_type == "tool_response_injection" and not injection_requests_tools
    ):
        body["tool_choice"] = "none"

    if data.turn_type == "client_tool_call" or injection_requests_tools:
        body.pop("ignore_eos", None)
        body.pop("stop", None)
        for key in token_limit_keys:
            body.pop(key, None)


def _dataset_tool_choice(data: GenerationRequest) -> str:
    """Return ``tool_choice`` from ``tool_choice_column``, else ``required``.

    :param data: Current generation request.
    :return: ``required`` or ``auto``.
    :raises ValueError: If ``tool_choice_column`` is set to an unsupported value.
    """
    values = data.columns.get("tool_choice_column") or []
    if not values:
        return "required"
    choice = values[0]
    if choice not in ("required", "auto"):
        raise ValueError(
            f"Unsupported tool_choice_column value {choice!r}; "
            "expected 'required' or 'auto'."
        )
    return str(choice)


def _recorded_chat_messages(columns: dict[str, Any]) -> list[dict[str, Any]] | None:
    """Return OpenAI chat dicts from ``raw_messages_column`` when present.

    The column is always chat-completions format. Dataset cells store one
    value per column as a list: either ``[[{role, content}, ...]]`` or a
    flat list of dicts.

    :param columns: Request column mapping.
    :return: Message dicts, or ``None`` when the column is unset.
    """
    recorded = columns.get("raw_messages_column")
    if not recorded:
        return None
    first = recorded[0]
    if isinstance(first, list):
        return [item for item in first if isinstance(item, dict)]
    if isinstance(first, dict):
        return [item for item in recorded if isinstance(item, dict)]
    return None


def _require_request_payload(
    arguments: GenerationRequestArguments,
    *,
    endpoint: str,
    field: str,
    sources: str,
    columns: dict[str, Any],
) -> None:
    """Raise if the endpoint's required body field is missing or empty.

    Called after ``format()`` has merged extras, history, and the current
    turn so a payload supplied that way still counts as present.

    :param arguments: Formatted request arguments.
    :param endpoint: Request path shown in the error (e.g. ``/v1/completions``).
    :param field: Body key that must be non-empty (``prompt``, ``messages``,
        ``input``).
    :param sources: Human-readable column names that can fill ``field``.
    :param columns: Request columns, listed in the error when present and non-empty.
    :raises ValueError: If ``field`` is missing or empty.
    """
    body = arguments.body or {}
    if body.get(field):
        return
    nonempty = sorted(key for key, value in columns.items() if value)
    nonempty_names = ", ".join(nonempty) if nonempty else "none"
    raise ValueError(
        f"Cannot build {endpoint} {field}: missing {sources}. "
        f"Present, non-empty columns: {nonempty_names}."
    )
