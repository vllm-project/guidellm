"""OpenAI chat completions."""

from __future__ import annotations

import base64
import io
import wave
from typing import Any, ClassVar, cast

from more_itertools import roundrobin

from guidellm.backends.openai.modality_parsers import (
    ModalityOutputParser,
    ModalityParserRegistry,
)
from guidellm.backends.openai.request_handlers.audio_helpers import (
    PCM16_BYTES_PER_SAMPLE,
    _apply_audio_metadata,
    _pcm16_layout,
)
from guidellm.backends.openai.request_handlers.common import (
    _FUNCTION_DETAIL_KEYS,
    _apply_tool_call_metrics,
    _compile_streaming_response,
    _constrain_tool_call_body,
    _dataset_tool_choice,
    _recorded_chat_messages,
    _require_request_payload,
    _wrap_reasoning,
)
from guidellm.backends.openai.request_handlers.completions import (
    TextCompletionsRequestHandler,
)
from guidellm.backends.openai.request_handlers.request_handler import (
    OpenAIRequestHandlerFactory,
)
from guidellm.scheduler import HistoryT
from guidellm.schemas import (
    GenerationRequest,
    GenerationRequestArguments,
    GenerationResponse,
    ToolCall,
    UsageMetrics,
)
from guidellm.settings import settings
from guidellm.utils.audio import (
    AudioContinuityStats,
    compute_audio_continuity,
    decode_audio_with_metadata,
)
from guidellm.utils.imports import json


@OpenAIRequestHandlerFactory.register("/v1/chat/completions")
class ChatCompletionsRequestHandler(TextCompletionsRequestHandler):
    """
    Request handler for OpenAI-style chat completion endpoints.

    Extends TextCompletionsResponseHandler to handle chat completion requests where
    generated text is nested within message objects in the choices array. Processes
    both streaming and non-streaming chat completion responses, including tool call
    responses where the model outputs ``tool_calls`` instead of text content.
    """

    audio_rtf_uses_last_audio_payload: ClassVar[bool] = True

    def __init__(self):
        super().__init__()
        # Tool call metadata and argument fragments keyed by the delta index.
        self.streaming_tool_calls: dict[int, ToolCall] = {}
        self.streaming_tool_call_arguments: dict[int, list[str]] = {}
        self.streaming_reasoning_texts: list[str] = []
        self._last_iteration_had_content: bool = False
        self._last_iteration_had_audio = False
        self.streaming_media_packets: list[
            tuple[int, dict[str, Any], float | None]
        ] = []
        self._streaming_arrival_time: float | None = None
        self.streaming_audio_ids: dict[int, str] = {}
        self.streaming_audio_expirations: dict[int, int | float] = {}
        self.streaming_audio_transcripts: dict[int, list[str]] = {}
        self._output_sample_rate_hint: int | None = None
        self._output_channels_hint: int | None = None
        self._requested_audio_format = "wav"
        self._streaming_response: bool = False
        self._audio_requested: bool = False
        self._transport_complete: bool = False
        self._stream_done_received: bool = False
        self._stream_choice_finished: bool = False

    def set_streaming_arrival_time(self, timestamp_s: float) -> None:
        """
        Update the arrival timestamp.
        :param timestamp_s: Unix timestamp of the current stream item.
        :return: None.
        """
        self._streaming_arrival_time = timestamp_s

    def mark_stream_complete(self) -> None:
        """
        Record HTTP transport EOF separately from chat protocol completion.

        :return: None.
        """
        self._transport_complete = True

    def _append_streaming_media_item(
        self, choice_index: int, item: dict[str, Any]
    ) -> None:

        item["choice_index"] = choice_index
        if item.get("modality") == "audio":
            self._last_iteration_had_audio = True
        self.streaming_media_packets.append(
            (choice_index, item, self._streaming_arrival_time)
        )

    @property
    def _stream_protocol_complete(self) -> bool:
        """
        Return whether a choice finished and the SSE [DONE] marker arrived.

        :return: True when both protocol markers were received.
        """
        return self._stream_choice_finished and self._stream_done_received

    @property
    def last_iteration_had_content(self) -> bool:
        """
        :return: True if the last chunk carried output (text/tool-call) tokens,
            not solely reasoning tokens.
        """
        return self._last_iteration_had_content

    @property
    def last_iteration_had_audio(self) -> bool:
        """
        :return: Return True if current chat delta contained audio.
        """
        return self._last_iteration_had_audio

    @staticmethod
    def _ensure_tool_format(tool: dict[str, Any]) -> dict[str, Any]:
        """Normalise a single tool definition to Chat Completions format.

        Chat Completions expects
        ``{"type": "function", "function": {"name": ..., ...}}``.
        If the tool is already in that format it is returned as-is.  If it is in the
        flat Responses API format (top-level ``name``, no ``function`` key) the detail
        fields are wrapped into a nested ``function`` dict.

        :param tool: A single tool definition dict in either format.
        :return: The tool in Chat Completions format.
        """
        if "name" in tool and "function" not in tool:
            fn = {k: tool[k] for k in _FUNCTION_DETAIL_KEYS if k in tool}
            return {"type": tool.get("type", "function"), "function": fn}
        return tool

    def _format_prompts(
        self,
        column_data: list,
        column_type: str,
        content_extras: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Helper method to format different types of data columns
        into the appropriate structure for chat messages.
        """
        formatted_data = []
        for item in column_data:
            if column_type == "text_column":
                content = {"type": "text", "text": item}
                if content_extras:
                    content.update(content_extras)
                formatted_data.append(content)
            elif column_type == "image_column":
                formatted_data.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": item.get("image")},
                    }
                )
            elif column_type == "video_column":
                formatted_data.append(
                    {
                        "type": "video_url",
                        "video_url": {"url": item.get("video")},
                    }
                )
            elif column_type == "audio_column":
                formatted_data.append(
                    {
                        "type": "input_audio",
                        "input_audio": {
                            "data": base64.b64encode(item.get("audio", b"")).decode(
                                "utf-8"
                            ),
                            "format": item.get("format"),
                        },
                    }
                )
            else:
                raise ValueError(f"Unsupported column type: {column_type}")

        return formatted_data

    def _parse_output_media_from_content(  # noqa: C901
        self, content: Any
    ) -> tuple[str | None, list[dict[str, Any]]]:
        """
        Split a message's ``content`` into (text, output_media items), trying
        every registered modality parser on each list item.
        If content is a plain string, it returned unchanged.

        :param content: Raw message["content"] or delta["content"] value.
        :return: Tuple of (joined text or None, output_media items found).
        """
        if content is None:
            return None, []
        if isinstance(content, str):
            return content, []  # input is string
        if not isinstance(content, list):
            return None, []

        text_parts: list[str] = []
        media: list[dict[str, Any]] = []

        try:
            parser_names = ModalityParserRegistry.registered_names()
        except ValueError:
            parser_names = ()

        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "text":
                if text := part.get("text"):
                    text_parts.append(text)
                continue
            """
            Try each registered modality parser; unregistered/unrecognized part
            types (e.g. a future modality with no parser landed yet) are
            silently skipped (maybe should raise?)
            """
            for parser_name in parser_names:
                parser_cls = ModalityParserRegistry.create(parser_name)
                if (item := parser_cls.parse_content_part(part)) is not None:
                    media.append(item)
                    break

        return ("".join(text_parts) if text_parts else None), media

    def _augment_media_output_metrics(
        self, output_metrics: UsageMetrics, items: list[dict[str, Any]]
    ) -> None:
        """
        Add audio output_metrics measurements.

        :param output_metrics: Response metrics updated in place.
        :param items: Encoded output media packets.
        :return: None.
        :raises ValueError: If audio packet is malformed or undecodable.
        """
        audio_items = [item for item in items if item.get("modality") == "audio"]
        if not audio_items:
            return

        output_metrics.audio_bytes = sum(len(item["data"]) for item in audio_items)
        total_samples = 0
        total_seconds = 0.0
        complete_samples = True
        complete_seconds = True

        for audio_item in audio_items:
            audio_format, samples, seconds, rate, channels = (
                self._retrieve_audio_item_metrics(audio_item)
            )

            audio_item["format"] = audio_format
            audio_item["audio_samples"] = samples
            audio_item["audio_seconds"] = seconds
            audio_item["sample_rate"] = rate
            audio_item["channels"] = channels

            if samples is None:
                complete_samples = False
            else:
                total_samples += samples
            if seconds is None:
                complete_seconds = False
            else:
                total_seconds += seconds

        if output_metrics.audio_samples is None and complete_samples:
            output_metrics.audio_samples = total_samples
        if output_metrics.audio_seconds is None and complete_seconds:
            output_metrics.audio_seconds = total_seconds

    def _retrieve_audio_item_metrics(
        self,
        audio_item: dict[str, Any],
    ) -> tuple[str | None, int | None, float | None, int | None, int | None]:
        """
        Get metrics for one audio packet without modifying it.

        :param audio_item: audio packet with the supplied metadata.
        :return: Metadata format,sample count, duration, sample rate and channel count.
        :raises ValueError: If the packet is malformed or cannot be decoded.
        """
        audio_format = audio_item.get("format") or self._requested_audio_format
        samples = audio_item.get("audio_samples")
        seconds = audio_item.get("audio_seconds")
        rate = audio_item.get("sample_rate") or self._output_sample_rate_hint
        channels = audio_item.get("channels") or self._output_channels_hint

        if audio_format in ("pcm", "pcm16", "wav"):
            layout = _pcm16_layout(
                audio_item["data"],
                audio_format,
                rate,
                channels,
                complete=True,
                allow_unknown_length=self._streaming_response,
            )
        else:
            layout = None

        if layout is not None:
            rate, channels, _, frames = layout
            if samples is None:
                samples = frames
            if seconds is None:
                seconds = frames / rate
        elif samples is None or seconds is None:
            if audio_format in ("pcm", "pcm16"):
                audio_len = len(audio_item["data"])
                pcm_len = PCM16_BYTES_PER_SAMPLE * (channels or 1)
                if (audio_len - int(audio_len / pcm_len) * pcm_len) > 0:
                    raise ValueError(
                        "[UNUSABLE_BACKEND_RESPONSE] incomplete PCM16 frame"
                    )
            else:
                try:
                    decoded, rate, seconds = decode_audio_with_metadata(
                        audio_item["data"]
                    )
                except Exception as exc:
                    raise ValueError(
                        "[UNUSABLE_BACKEND_RESPONSE] chat audio decoding failed"
                    ) from exc
                samples = int(decoded.shape[-1])
                channels = int(decoded.shape[0]) if decoded.ndim > 1 else 1

        if samples == 0 or seconds == 0:
            raise ValueError("[UNUSABLE_BACKEND_RESPONSE] empty chat audio packet")

        return audio_format, samples, seconds, rate, channels

    @staticmethod
    def _build_tool_response_messages(
        tool_calls: list[ToolCall],
        tool_response_columns: list[Any],
    ) -> list[dict[str, Any]]:
        """Build synthetic ``role: "tool"`` messages for each tool call.

        Uses per-request tool response content from ``tool_response_columns``
        when available, falling back to
        :attr:`settings.default_synthetic_tool_response`.

        :param tool_calls: The tool call objects from the prior assistant response.
        :param tool_response_columns: Per-tool-call response content from the
            dataset, which may be ``str`` or ``bytes`` (orjson).
        :return: List of tool-role message dicts ready to append to messages.
        """
        messages: list[dict[str, Any]] = []
        for idx, tc in enumerate(tool_calls):
            # The OpenAI spec allows the server to do multiple tool calls.
            # If the quantity of calls exceeds those in the dataset, inject the
            # default synthetic tool response.
            raw_content = (
                tool_response_columns[idx]
                if idx < len(tool_response_columns)
                else settings.default_synthetic_tool_response
            )
            # The project JSON utils can return bytes or string; ensure string.
            content = (
                raw_content.decode("utf-8")
                if isinstance(raw_content, bytes)
                else raw_content
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": content,
                }
            )
        return messages

    @staticmethod
    def _apply_tool_call_overrides(
        body: dict[str, Any],
        data: GenerationRequest,
    ) -> None:
        """Inject tool definitions and constrain the request body for tool calling.

        Handles three concerns:

        1. Deserializes and injects tool definitions from dataset columns.
        2. Sets ``tool_choice`` from ``tool_choice_column`` when present,
           otherwise ``"required"``, or ``"none"`` on turns that must not
           emit tool calls.
        3. Removes body keys that are incompatible with tool calling
           (``ignore_eos``, ``stop``, and token-limit keys on tool-call turns).

        :param body: The mutable request body dict being built.
        :param data: The current generation request.
        """
        tools_column = data.columns.get("tools_column", [])
        if tools_column:
            tools_value = tools_column[0]
            # JSON-serialized tool definitions (e.g. from synthetic data
            # generators that store tools as strings for HuggingFace Features
            # compatibility). The project JSON utils can return bytes or str.
            if isinstance(tools_value, str | bytes):
                tools_value = json.loads(tools_value)
            if isinstance(tools_value, list):
                body["tools"] = [
                    ChatCompletionsRequestHandler._ensure_tool_format(t)
                    for t in tools_value
                ]
                body.setdefault("tool_choice", _dataset_tool_choice(data))

        _constrain_tool_call_body(body, data, "max_completion_tokens")

    def _append_request_content_messages(
        self,
        messages: list[dict[str, Any]],
        req: GenerationRequest,
        **kwargs,
    ) -> None:
        """Append current-turn content: recorded chat dicts or text/multimodal.

        When ``raw_messages_column`` is set, those dicts are extended as-is so
        multi-turn replay can send user, assistant, and tool messages without
        wrapping them as a single user string.

        :param messages: Message list to extend in place.
        :param req: Request whose columns supply the current turn.
        :param kwargs: Forwarded format kwargs (``extras`` for multimodal).
        """
        recorded = _recorded_chat_messages(req.columns)
        if recorded is not None:
            messages.extend(recorded)
            return

        prefix = " ".join(req.columns.get("prefix_column", []))
        if prefix:
            messages.append({"role": "system", "content": prefix})

        extras = kwargs.get("extras")
        content_extras = extras.content if extras is not None else None
        prompts = [
            self._format_prompts(
                req.columns.get(col, []),
                col,
                content_extras,
            )
            for col in (
                "text_column",
                "image_column",
                "video_column",
                "audio_column",
            )
        ]
        user_content = list(roundrobin(*prompts))
        if user_content:
            messages.append({"role": "user", "content": user_content})

    def _build_history_messages(
        self,
        history: HistoryT[GenerationRequest, GenerationResponse],
        **kwargs,
    ) -> list[dict[str, Any]]:
        """Build the messages array from completed conversation turns.

        :param history: Completed (request, response) pairs.
        :param kwargs: Forwarded config (``multiturn_reasoning``, etc.).
        :return: Flat list of message dicts ready to extend into the body.
        """
        messages: list[dict[str, Any]] = []
        for idx, (req, res) in enumerate(history):
            # Passes in the prior response so that past data can be included,
            # like for tool calling.
            prior_response = history[idx - 1][1] if idx > 0 else None
            messages.extend(
                self._build_turn_messages(req, res, prior_response, **kwargs)
            )
        return messages

    def _audio_history_content(
        self, items: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """
        Convert generated audio packets into replayable content parts.

        :param items: Audio packets belonging to one assistant choice.
        :return: Input-audio content parts preserving packet order.
        :raises ValueError: If raw PCM lacks the layout needed for replay.
        """
        columns: list[dict[str, Any]] = []
        for item in items:
            data = item["data"]
            audio_format = item.get("format") or "wav"
            if audio_format in ("pcm", "pcm16"):
                rate = item.get("sample_rate")
                channels = item.get("channels")
                if (
                    type(rate) is not int
                    or rate <= 0
                    or type(channels) is not int
                    or channels <= 0
                ):
                    raise ValueError(
                        "Cannot replay PCM audio without sample rate and channels"
                    )
                buffer = io.BytesIO()
                with wave.open(buffer, "wb") as writer:
                    writer.setnchannels(channels)
                    writer.setsampwidth(2)
                    writer.setframerate(rate)
                    writer.writeframes(data)
                data = buffer.getvalue()
                audio_format = "wav"
            columns.append({"audio": data, "format": audio_format})

        return self._format_prompts(columns, "audio_column")

    def _build_turn_messages(
        self,
        req: GenerationRequest,
        res: GenerationResponse | None,
        prior_response: GenerationResponse | None,
        **kwargs,
    ) -> list[dict[str, Any]]:
        """Build messages for a single history turn.

        Dispatches on ``req.turn_type``:

        * ``"client_tool_call"``: user content + assistant tool_calls (no tool
          response messages — those come from the following injection turn).
        * ``"tool_response_injection"``: tool-role messages built from
          ``prior_response.tool_calls`` IDs + this turn's
          ``tool_response_column``, then the assistant response (text and/or
          follow-up tool_calls in multi-step tool loops).
        * ``"standard"``: user content + assistant text response.

        :param req: The request for this history turn.
        :param res: The response the server gave for this turn.
        :param prior_response: The response from the immediately preceding
            history turn (used by injection turns for ``tool_call_id``s).
        :param kwargs: Forwarded config (``multiturn_reasoning``, etc.).
        :return: List of message dicts for this turn.
        """
        messages: list[dict[str, Any]] = []
        multiturn_reasoning = kwargs.get("multiturn_reasoning", False)

        if req.turn_type == "tool_response_injection":
            # Injection turn: tool-role messages for prior tool calls.
            if prior_response and prior_response.tool_calls:
                tool_response_columns = req.columns.get("tool_response_column", [])
                messages.extend(
                    self._build_tool_response_messages(
                        prior_response.tool_calls, tool_response_columns
                    )
                )
        else:
            # Standard or tool_call turn: recorded messages, or system + user content.
            self._append_request_content_messages(messages, req, **kwargs)

        # Assistant response for history replay (text and/or tool_calls, including
        # multi-step tool loops where an injection turn returns follow-up tool_calls).
        wrapped = _wrap_reasoning(
            res.reasoning_text if res else None, multiturn_reasoning
        )
        if res is not None:
            if res.tool_calls:
                # Tool-call response: assistant with tool_calls.
                # Tool response messages come from the following injection turn.
                assistant_content = res.text
                if wrapped:
                    assistant_content = wrapped + (assistant_content or "")
                messages.append(
                    {
                        "role": "assistant",
                        "content": assistant_content,
                        "tool_calls": [tc.model_dump() for tc in res.tool_calls],
                    }
                )
            elif res.text is not None or wrapped:
                content = res.text or ""
                if wrapped:
                    content = wrapped + content
                messages.append({"role": "assistant", "content": content})

        if res is not None and not res.text:
            self._append_audio_content(messages, res)

        return messages

    def _append_audio_content(
        self,
        messages: list[dict[str, Any]],
        response: GenerationResponse,
    ) -> None:
        """
        Append generated audio to the assistant message.
        """
        audio_items = [
            item
            for item in response.output_media or []
            if item.get("modality") == "audio"
        ]
        if not audio_items:
            return

        choice_index = audio_items[0].get("choice_index", 0)
        audio_items = [
            item for item in audio_items if item.get("choice_index", 0) == choice_index
        ]

        if messages and messages[-1]["role"] == "assistant":
            assistant = messages[-1]
        else:
            assistant = {"role": "assistant", "content": None}
            messages.append(assistant)

        transcripts: list[str] = []
        for item in audio_items:
            transcript = item.get("transcript")
            if isinstance(transcript, str) and transcript:
                transcripts.append(transcript)

        if transcripts:
            assistant["content"] = (assistant.get("content") or "") + "".join(
                transcripts
            )
            return

        content = self._audio_history_content(audio_items)
        existing_content = assistant.get("content")
        if existing_content:
            content.insert(0, {"type": "text", "text": existing_content})
        assistant["content"] = content

    def format(  # noqa: C901
        self,
        data: GenerationRequest,
        history: HistoryT[GenerationRequest, GenerationResponse] | None = None,
        **kwargs,
    ) -> GenerationRequestArguments:
        """
        Format the chat completion generation request into the appropriate structure.

        :param data: The generation request to format
        :param history: Prior (request, response) pairs in the conversation
        :param **kwargs: Additional keyword arguments for request formatting
        :return: The formatted request arguments
        :raises ValueError: If ``messages`` cannot be built from columns, extras,
            history, or a tool-injection turn.
        """
        arguments = GenerationRequestArguments()
        arguments.body = {}  # The type checker works best with body assigned here

        # Add model
        if kwargs.get("model") is not None:
            arguments.body["model"] = kwargs["model"]

        # Configure streaming
        if kwargs.get("stream"):
            arguments.stream = True
            arguments.body["stream"] = True
            arguments.body["stream_options"] = {
                "include_usage": True,
                "continuous_usage_stats": True,
            }

        # Handle output tokens
        if data.output_metrics.text_tokens:
            arguments.body.update(
                {
                    "max_completion_tokens": data.output_metrics.text_tokens,
                    "stop": None,
                    "ignore_eos": True,
                }
            )
        elif kwargs.get("max_tokens") is not None:
            arguments.body["max_completion_tokens"] = kwargs["max_tokens"]

        # Apply extra arguments
        if kwargs.get("extras"):
            arguments.model_combine(kwargs["extras"])

        # Build messages from history
        arguments.body["messages"] = (
            self._build_history_messages(history, **kwargs) if history else []
        )

        # Build the current turn's messages
        if data.turn_type == "tool_response_injection":
            # Injection turn: send tool results back to the server.
            # tool_call_ids come from the last history entry's response.
            prior_response = history[-1][1] if history else None
            if prior_response and prior_response.tool_calls:
                tool_response_columns = data.columns.get("tool_response_column", [])
                arguments.body["messages"].extend(
                    self._build_tool_response_messages(
                        prior_response.tool_calls, tool_response_columns
                    )
                )
        else:
            # Standard or tool_call turn: recorded messages, or system + user content.
            self._append_request_content_messages(
                arguments.body["messages"], data, **kwargs
            )

        # Inject tool definitions and apply tool-call-specific overrides.
        self._apply_tool_call_overrides(arguments.body, data)

        self._output_sample_rate_hint = kwargs.get("audio_output_sample_rate")
        self._output_channels_hint = kwargs.get("audio_output_channels")
        self._streaming_response = arguments.stream is True
        modalities = arguments.body.get("modalities")
        self._audio_requested = isinstance(modalities, list) and "audio" in modalities
        self._requested_audio_format = "wav"
        if isinstance(arguments.body, dict):
            audio_settings = arguments.body.get("audio")
            if isinstance(audio_settings, dict):
                audio_format = audio_settings.get("format")
                if isinstance(audio_format, str):
                    self._requested_audio_format = audio_format

        _require_request_payload(
            arguments,
            endpoint="/v1/chat/completions",
            field="messages",
            sources=(
                "raw_messages_column, text_column, prefix_column, or media columns"
            ),
            columns=data.columns,
        )
        return arguments

    def compile_non_streaming(
        self,
        request: GenerationRequest,
        arguments: GenerationRequestArguments,
        response: dict,
    ) -> GenerationResponse:
        """
        Process a complete chat completion response.

        Extracts content from the message object within choices, handling the nested
        structure specific to chat completion endpoints.

        :param request: Original generation request
        :param arguments: The request arguments that were sent
        :param response: Complete API response containing choices and usage data
        :return: Standardized GenerationResponse with extracted content and metrics
        """
        choices, usage = self.extract_choices_and_usage(response)

        text: str | None = None
        reasoning_text: str | None = None
        raw_tool_calls: list[dict] | None = None
        output_media: list[dict[str, Any]] = []

        for choice in choices:
            message = choice.get("message", {})
            content_text, content_media = self._parse_output_media_from_content(
                message.get("content")
            )
            if text is None:
                text = content_text
            output_media.extend(content_media)
            if reasoning_text is None:
                reasoning_text = (
                    message.get("reasoning") or message.get("reasoning_content") or None
                )
            if raw_tool_calls is None:
                raw_tool_calls = message.get("tool_calls")

            audio_parser = ModalityParserRegistry.create("audio")
            if (
                item := audio_parser.parse_dedicated_field(message.get("audio"))
            ) is not None:
                _apply_audio_metadata(item, choice.get("audio_metadata"))
                item["choice_index"] = choice.get("index", 0)
                output_media.append(item)

        if text is None and not raw_tool_calls and not output_media:
            text = ""  # Edge case: null content, no tools, no media
        input_metrics, output_metrics = self.extract_metrics(usage, text)

        if output_media:
            self._augment_media_output_metrics(output_metrics, output_media)

        tool_calls: list[ToolCall] | None = None
        if raw_tool_calls:
            tool_calls = [ToolCall.model_validate(tc) for tc in raw_tool_calls]
        _apply_tool_call_metrics(
            output_metrics, len(tool_calls) if tool_calls else 0, text
        )

        # if audio_only case - verify that text metrics reflect this
        audio_only = bool(output_media) and not (text or reasoning_text or tool_calls)
        if audio_only:
            text = None
            output_metrics.text_tokens = None
            output_metrics.text_words = None
            output_metrics.text_characters = None

        return GenerationResponse(
            request_id=request.request_id,
            request_args=arguments.model_dump_json(),
            response_id=response.get("id"),  # use vLLM ID if available
            text=text,
            use_request_output_metrics=not audio_only,
            reasoning_text=reasoning_text,
            tool_calls=tool_calls,
            input_metrics=input_metrics,
            output_metrics=output_metrics,
            response_metrics=self.response_metrics,
            output_media=output_media or None,
        )

    def add_streaming_line(self, line: str) -> int | None:
        """
        Process a single line from a chat completion streaming response.

        Handles the chat completion specific delta structure where content is nested
        within delta objects in the streaming response chunks. Also accumulates
        ``tool_calls`` deltas when the model streams function call output.

        :param line: Raw SSE line from the streaming response
        :return: 1 if content was extracted, 0 if line ignored, None if done
        """

        self._last_iteration_had_audio = False
        stripped_line = line.strip()
        if (
            stripped_line.startswith("data:")
            and stripped_line[len("data:") :].strip() == "[DONE]"
        ):
            self._stream_done_received = True
            return None

        if not (data := self.extract_line_data(line)):
            return None if data is None else 0

        if "id" in data and self.streaming_response_id is None:
            self.streaming_response_id = data["id"]

        # Tracks whether this iteration produced user-visible content (not
        # reasoning-only). Used by the HTTP layer to set TTFOT timing.
        updated = False
        had_content = False
        choices, usage = self.extract_choices_and_usage(data)

        for choice in choices:
            if choice.get("finish_reason") is not None:
                self._stream_choice_finished = True
            if choice.get("finish_reason") == "abort":
                self._stream_aborted = True
            audio_parser = ModalityParserRegistry.create("audio")
            choice_updated, choice_had_content = self._process_streaming_choice(
                data, choice, audio_parser
            )
            updated |= choice_updated
            had_content |= choice_had_content

        if usage:
            self.streaming_usage = usage

        # Only update the flag when we processed a token-bearing iteration;
        # non-updating lines should not reset the flag.
        if updated:
            self._last_iteration_had_content = had_content
        return 1 if updated else 0

    def _process_streaming_choice(
        self,
        data: dict[str, Any],
        choice: dict[str, Any],
        audio_parser: ModalityOutputParser,
    ) -> tuple[bool, bool]:
        """
        Process one choice delta and return its update and content flags.
        """
        updated = False
        had_content = False
        index = choice.get("index", 0)
        delta = choice.get("delta") or {}

        # Reasoning tokens trigger TTFT (updated=True) but are not
        # considered "content" for the TTFOT metric.
        if reasoning := (delta.get("reasoning") or delta.get("reasoning_content")):
            self.streaming_reasoning_texts.append(reasoning)
            updated = True

        content_updated, content_had_content = self._process_streaming_choice_content(
            data, choice, index, delta, audio_parser
        )
        updated |= content_updated
        had_content |= content_had_content

        # Accumulate streamed tool_calls deltas.  Each tool call may be split
        # across multiple chunks; we reassemble by ``index``.
        # ``tool_calls`` could be either missing or ``null`` in the delta
        # (some OpenAI-compatible servers emit this), handle both cases
        for tc_delta in delta.get("tool_calls") or []:
            self._accumulate_tool_call_delta(tc_delta)
            updated = True
            had_content = True

        return updated, had_content

    def _process_streaming_choice_content(
        self,
        data: dict[str, Any],
        choice: dict[str, Any],
        index: int,
        delta: dict[str, Any],
        audio_parser: ModalityOutputParser,
    ) -> tuple[bool, bool]:
        """
        Process text and audio content for one choice.
        """

        content = delta.get("content")
        content_was_audio = False
        if data.get("modality") == "audio" and content and isinstance(content, str):
            audio_item = audio_parser.parse_dedicated_field({"data": content})
            if audio_item is not None:
                _apply_audio_metadata(audio_item, choice.get("audio_metadata"))
                self._append_streaming_media_item(index, audio_item)
                content_was_audio = True

        content_updated = False
        choice_had_content = False
        if not content_was_audio:
            content_text, content_media = self._parse_output_media_from_content(content)
            if content_text:
                self.streaming_texts.append(content_text)
                content_updated = True
                choice_had_content = True

            for media_item in content_media:
                if media_item.get("modality") == "audio":
                    _apply_audio_metadata(media_item, choice.get("audio_metadata"))
                self._append_streaming_media_item(index, media_item)

            self._process_streaming_audio_delta(delta, choice, index, audio_parser)

        return content_updated, choice_had_content

    def _process_streaming_audio_delta(
        self,
        delta: dict[str, Any],
        choice: dict[str, Any],
        index: int,
        audio_parser: ModalityOutputParser,
    ) -> None:
        """
        Capture audio metadata and append a payload if delta has one.
        """
        audio_data = delta.get("audio")
        if isinstance(audio_data, dict):
            audio_id = audio_data.get("id")
            if isinstance(audio_id, str) and audio_id:
                self.streaming_audio_ids[index] = audio_id

            transcript = audio_data.get("transcript")
            if isinstance(transcript, str) and transcript:
                self.streaming_audio_transcripts.setdefault(index, []).append(
                    transcript
                )

            expiration_time = audio_data.get("expires_at")
            if isinstance(expiration_time, (int, float)) and not isinstance(
                expiration_time, bool
            ):
                self.streaming_audio_expirations[index] = expiration_time

            # Metadata-only and transcript-only updates are valid events,
            # but they do not contain an audio payload to parse.
            if not audio_data.get("data"):
                audio_data = None

        audio_item = audio_parser.parse_dedicated_field(audio_data)
        if audio_item is not None:
            _apply_audio_metadata(audio_item, choice.get("audio_metadata"))
            self._append_streaming_media_item(index, audio_item)

    def _accumulate_tool_call_delta(self, tc_delta: dict[str, Any]) -> None:
        """Merge a single streaming tool_call delta into accumulated state.

        Each tool call is split across multiple SSE chunks.  This method
        creates or updates the :class:`ToolCall` entry keyed by the
        delta's ``index`` field.

        :param tc_delta: A single element from the ``tool_calls`` array in a
            streaming chat completion delta.
        """
        idx = tc_delta["index"]

        if idx not in self.streaming_tool_calls:
            self.streaming_tool_calls[idx] = ToolCall(
                id=tc_delta.get("id", ""),
                type=tc_delta.get("type", "function"),
            )
            self.streaming_tool_call_arguments[idx] = []

        tc = self.streaming_tool_calls[idx]
        fn_delta = tc_delta.get("function", {})

        if fn_id := tc_delta.get("id"):
            tc.id = fn_id
        if fn_name := fn_delta.get("name"):
            tc.function.name += fn_name
        if fn_args := fn_delta.get("arguments"):
            self.streaming_tool_call_arguments[idx].append(fn_args)

    def _add_streaming_audio_metadata(
        self, output_media: list[dict[str, Any]]
    ) -> list[str]:
        """
        Attach streamed audio metadata (IDs, expiration times, transcripts)
        to the packets.

        :param output_media: Compiled output media items.
        :return: Transcripts for choices that had no audio packet.
        """
        audio_items_by_choice: dict[int, list[dict[str, Any]]] = {}
        for item in output_media:
            if item.get("modality") == "audio":
                choice_index = item.get("choice_index", 0)
                audio_items_by_choice.setdefault(choice_index, []).append(item)

        for choice_index, audio_items in audio_items_by_choice.items():
            audio_id = self.streaming_audio_ids.get(choice_index)
            expiration_time = self.streaming_audio_expirations.get(choice_index)

            for item in audio_items:
                if audio_id is not None and not item.get("id"):
                    item["id"] = audio_id
                if expiration_time is not None and (
                    audio_id is None or item.get("id") == audio_id
                ):
                    item["expires_at"] = expiration_time

            transcript = "".join(self.streaming_audio_transcripts.get(choice_index, []))
            if transcript:
                # The response-level transcript spans the audio packets; store
                # it once so replay does not duplicate it.
                for item in audio_items:
                    item.pop("transcript", None)
                audio_items[0]["transcript"] = transcript

        return [
            transcript
            for choice_index, parts in self.streaming_audio_transcripts.items()
            if choice_index not in audio_items_by_choice
            and (transcript := "".join(parts))
        ]

    def _preserve_aborted_audio_total(self, response: GenerationResponse) -> None:
        metrics = response.output_metrics
        if not self._stream_aborted:
            metrics.text_tokens = None
            return
        usage = self.streaming_usage or {}
        details = usage.get("completion_tokens_details")
        has_breakdown = any(
            count is not None
            for count in (
                metrics.audio_tokens,
                metrics.image_tokens,
                metrics.video_tokens,
                metrics.reasoning_tokens,
            )
        )
        has_text_count = isinstance(usage.get("completion_tokens"), int) or (
            isinstance(details, dict)
            and isinstance(details.get("completion_tokens"), int)
        )
        total = usage.get("completion_tokens")
        if has_breakdown and isinstance(total, int):
            modality_tokens = sum(
                count or 0
                for count in (
                    metrics.audio_tokens,
                    metrics.image_tokens,
                    metrics.video_tokens,
                )
            )
            if modality_tokens > total:
                raise ValueError(
                    "[UNUSABLE_BACKEND_RESPONSE] output modality token counts "
                    "exceed the reported total completion_tokens"
                )
            metrics.text_tokens = total - modality_tokens
        elif not (has_breakdown and has_text_count):
            metrics.text_tokens = None
        if metrics.total_tokens is None and isinstance(total, int):
            metrics.unclassified_total_tokens = total

    def compile_streaming(
        self, request: GenerationRequest, arguments: GenerationRequestArguments
    ) -> GenerationResponse:
        """
        Compile accumulated streaming chat completion content into a final response.

        :param request: Original generation request
        :param arguments: Additional arguments for complete request definition
        :return: Standardized GenerationResponse with concatenated content and metrics
        """
        response = _compile_streaming_response(
            request,
            arguments,
            self.streaming_texts,
            self.streaming_tool_calls,
            self.streaming_tool_call_arguments,
            self.streaming_usage,
            self.streaming_response_id,
            self.extract_metrics,
            streaming_reasoning_texts=self.streaming_reasoning_texts,
            response_metrics=self.response_metrics,
        )

        # Each upstream audio packet is independently encoded. Preserve
        # packet order and its own valid container instead of joining WAVs.
        output_media: list[dict[str, Any]] = [
            item for _, item, _ in self.streaming_media_packets
        ]
        unattached_transcripts = self._add_streaming_audio_metadata(output_media)
        if unattached_transcripts and not response.text:
            transcript_text = "".join(unattached_transcripts)
            response.text = transcript_text
            _, response.output_metrics = self.extract_metrics(
                self.streaming_usage, transcript_text
            )

        if output_media:
            response.output_media = output_media
            self._augment_media_output_metrics(response.output_metrics, output_media)
            if not (response.text or response.reasoning_text or response.tool_calls):
                response.text = None
                response.use_request_output_metrics = False
                response.output_metrics.text_words = None
                response.output_metrics.text_characters = None
                self._preserve_aborted_audio_total(response)

        if self._transport_complete and self._stream_protocol_complete:
            by_choice: dict[int, list[tuple[dict[str, Any], float | None]]] = {}
            for index, item, arrival in self.streaming_media_packets:
                if item.get("modality") == "audio":
                    by_choice.setdefault(index, []).append((item, arrival))

            continuity: list[AudioContinuityStats] = []
            for packets in by_choice.values():
                first_packet = packets[0][0]
                sample_rate = first_packet.get("sample_rate")
                channels = first_packet.get("channels")
                if (
                    type(sample_rate) is not int
                    or sample_rate <= 0
                    or type(channels) is not int
                    or channels <= 0
                    or any(
                        arrival is None
                        or item.get("sample_rate") != sample_rate
                        or item.get("channels") != channels
                        or type(item.get("audio_samples")) is not int
                        or item["audio_samples"] <= 0
                        for item, arrival in packets
                    )
                ):
                    continuity = []
                    break

                arrival_times: list[float] = [
                    cast("float", time_s) for _, time_s in packets
                ]
                chunks_bytes: list[int] = [
                    item["audio_samples"] * channels * 2 for item, _ in packets
                ]
                continuity.append(
                    compute_audio_continuity(
                        chunk_arrival_times_s=arrival_times,
                        chunk_bytes=chunks_bytes,
                        sample_rate=sample_rate,
                        channels=channels,
                    )
                )

            if continuity:
                response.output_metrics.audio_underrun_seconds = max(
                    result.max_underrun_seconds for result in continuity
                )
                response.output_metrics.audio_continuity_ok = int(
                    all(result.is_continuous for result in continuity)
                )
        return response

    def post_validation(self, response: GenerationResponse) -> None:
        """
        Reject chat audio streams without complete SSE termination.

        :param response: Compiled chat completion response.
        :return: None.
        :raises ValueError: If an audio stream ended without both protocol markers.
        """
        if self._stream_aborted:
            super().post_validation(response)
        has_audio_output = any(
            item.get("modality") == "audio" for item in (response.output_media or [])
        )
        if (
            self._streaming_response
            and (self._audio_requested or has_audio_output)
            and not (self._transport_complete and self._stream_protocol_complete)
        ):
            raise ValueError(
                "[UNUSABLE_BACKEND_RESPONSE] chat audio stream ended without "
                "both a choice finish_reason and the [DONE] marker"
            )

        super().post_validation(response)
