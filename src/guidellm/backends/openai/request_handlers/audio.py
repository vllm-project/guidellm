"""OpenAI audio."""

from __future__ import annotations

from typing import Any

from guidellm.backends.openai.request_handlers.chat_completions import (
    ChatCompletionsRequestHandler,
)
from guidellm.backends.openai.request_handlers.request_handler import (
    OpenAIRequestHandlerFactory,
)
from guidellm.scheduler import HistoryT
from guidellm.schemas import (
    GenerationRequest,
    GenerationRequestArguments,
    GenerationResponse,
    UsageMetrics,
)


@OpenAIRequestHandlerFactory.register(
    ["/v1/audio/transcriptions", "/v1/audio/translations"]
)
class AudioRequestHandler(ChatCompletionsRequestHandler):
    """
    Request handler for audio transcription and translation endpoints.

    Processes responses from audio processing APIs that convert speech to text,
    handling both transcription and translation services. Manages audio-specific
    usage metrics including audio tokens and processing duration.

    Example:
    ::
        handler = AudioResponseHandler()
        response = handler.compile_non_streaming(request, api_response)
    """

    def __init__(self):
        """
        Initialize the audio response handler.

        Sets up internal state for accumulating streaming response data including
        audio buffers, text chunks, and usage metrics.
        """
        super().__init__()
        self.streaming_buffer: bytearray = bytearray()

    def format(
        self,
        data: GenerationRequest,
        history: HistoryT[GenerationRequest, GenerationResponse] | None = None,
        **kwargs,
    ) -> GenerationRequestArguments:
        """
        Format the audio transcription generation request into the
        appropriate structure.

        :param data: The generation request to format
        :param **kwargs: Additional keyword arguments for request formatting
        :return: The formatted request arguments
        """
        if history:
            raise ValueError("AudioRequestHandler does not support multiturn.")

        arguments = GenerationRequestArguments(files={})
        arguments.body = {}

        # Add model
        if kwargs.get("model") is not None:
            arguments.body["model"] = kwargs["model"]

        # Configure streaming
        if kwargs.get("stream"):
            arguments.stream = True
            arguments.body["stream"] = True
            # NOTE: File upload endpoints use flattened stream options
            arguments.body["stream_include_usage"] = True
            arguments.body["stream_continuous_usage_stats"] = True

        # Apply extra arguments
        if kwargs.get("extras"):
            arguments.model_combine(kwargs["extras"])

        # Build audio input
        audio_columns = data.columns.get("audio_column", [])
        if len(audio_columns) != 1:
            raise ValueError(
                f"GenerativeAudioTranscriptionRequestFormatter expects exactly "
                f"one audio column, but got {len(audio_columns)}."
            )

        arguments.files = {
            "file": (
                audio_columns[0].get("file_name") or "audio_input",
                audio_columns[0].get("audio"),
                audio_columns[0].get("mimetype"),
            )
        }

        return arguments

    def compile_non_streaming(
        self,
        request: GenerationRequest,
        arguments: GenerationRequestArguments,
        response: dict,
    ) -> GenerationResponse:
        """
        Process a complete audio transcription or translation response.

        :param request: Original generation request
        :param arguments: The request arguments that were sent
        :param response: Complete API response containing top-level text and usage
        :return: Standardized GenerationResponse with extracted text and metrics
        """
        text = response.get("text")
        input_metrics, output_metrics = self.extract_metrics(
            response.get("usage"), text
        )

        return GenerationResponse(
            request_id=request.request_id,
            request_args=arguments.model_dump_json(),
            response_id=response.get("id"),
            text=text,
            input_metrics=input_metrics,
            output_metrics=output_metrics,
            response_metrics=self.response_metrics,
        )

    def post_validation(self, response: GenerationResponse) -> None:
        """Reject audio responses that omit the transcription text field.

        An empty string is a valid transcription for silent or VAD-filtered audio.

        :param response: The compiled audio response to validate.
        :raises ValueError: If the response has no transcription text field.
        """
        if response.text is None:
            raise ValueError(
                "[UNUSABLE_BACKEND_RESPONSE] backend resolved with empty response "
                "payload"
            )

    @staticmethod
    def _align_audio_usage_for_chat_completions(  # noqa: C901
        audio_usage: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Align Audio/Realtime usage fields with the Chat Completions usage metrics.

        :param audio_usage: Usage data using Audio / Realtime keys.
        :return: A copy with Chat Completions keys added where needed.
        :raises ValueError: If keys aliases are conflicting or usage details are
                invalid.
        """
        chat_usage = dict(audio_usage)

        for audio_key, chat_key in (
            ("input_tokens", "prompt_tokens"),
            ("output_tokens", "completion_tokens"),
        ):
            audio_value = audio_usage.get(audio_key)
            chat_value = audio_usage.get(chat_key)
            # check that values are not both exist and contradict
            if (
                audio_value is not None
                and chat_value is not None
                and audio_value != chat_value
            ):
                raise ValueError(
                    "[UNUSABLE_BACKEND_RESPONSE] conflicting usage fields "
                    f"'{audio_key}' and '{chat_key}'"
                )

            if chat_value is None and audio_value is not None:
                chat_usage[chat_key] = audio_value

        for audio_key, chat_key, chat_text_key in (
            ("input_token_details", "prompt_tokens_details", "prompt_tokens"),
            ("output_token_details", "completion_tokens_details", "completion_tokens"),
        ):
            audio_details = audio_usage.get(audio_key)
            chat_details = audio_usage.get(chat_key)

            if audio_details is not None and not isinstance(audio_details, dict):
                raise ValueError(
                    f"[UNUSABLE_BACKEND_RESPONSE] invalid usage details '{audio_key}'"
                )
            if chat_details is not None and not isinstance(chat_details, dict):
                raise ValueError(
                    f"[UNUSABLE_BACKEND_RESPONSE] invalid usage details '{chat_key}'"
                )
            if audio_details is None:
                continue

            aligned_details = dict(chat_details or {})
            for key, value in audio_details.items():
                chat_detail_key = chat_text_key if key == "text_tokens" else key
                chat_value = aligned_details.get(chat_detail_key)

                if value is not None and chat_value is not None and value != chat_value:
                    raise ValueError(
                        "[UNUSABLE_BACKEND_RESPONSE] conflicting usage fields "
                        f"'{audio_key}.{key}' and '{chat_key}.{chat_detail_key}'"
                    )

                if chat_value is None and value is not None:
                    aligned_details[chat_detail_key] = value

            chat_usage[chat_key] = aligned_details

        return chat_usage

    def extract_metrics(
        self, usage: dict[str, Any] | None, text: str | None
    ) -> tuple[UsageMetrics, UsageMetrics]:
        """
        Extract input and output usage metrics using the parent's metrics extractor.
        Handle input audio duration and text/audio token counts without double-counting.
        Input text/audio counts remain unknown if they cannot be determined from the
        reported usage.

        :param usage: Prompt/completion token usage or duration-only audio usage
        :param text: Generated text, or None when text is not applicable
        :return: Separate input text/audio metrics and output text metrics
        :raises ValueError: If input token counts are negative or exceed the total.
        """
        chat_usage = (
            self._align_audio_usage_for_chat_completions(usage) if usage else usage
        )
        input_metrics, output_metrics = super().extract_metrics(chat_usage, text)
        if not usage or chat_usage is None:
            return input_metrics, output_metrics

        input_details = chat_usage.get("prompt_tokens_details") or {}
        output_details = chat_usage.get("completion_tokens_details") or {}
        input_total_tokens = chat_usage.get("prompt_tokens")

        # The parent's text fallback cannot classify an unsplit ASR input total.
        if input_details.get("prompt_tokens") is None and (
            input_total_tokens is None or input_metrics.audio_tokens is None
        ):
            input_metrics.text_tokens = None

        if input_metrics.audio_tokens is None and input_total_tokens is not None:
            if input_metrics.text_tokens is not None:
                input_metrics.audio_tokens = (
                    input_total_tokens - input_metrics.text_tokens
                )
            elif input_total_tokens == 0:
                input_metrics.text_tokens = 0
                input_metrics.audio_tokens = 0

        input_counts = (
            input_metrics.text_tokens,
            input_metrics.audio_tokens,
        )
        if any(count is not None and count < 0 for count in input_counts) or (
            input_total_tokens is not None
            and sum(count for count in input_counts if count is not None)
            > input_total_tokens
        ):
            raise ValueError(
                "[UNUSABLE_BACKEND_RESPONSE] input token counts are negative "
                "or exceed the reported prompt_tokens total"
            )

        if chat_usage.get("seconds") is not None:
            input_metrics.audio_seconds = chat_usage["seconds"]

        # Duration-only usage must not inherit the parent's missing-count zero.
        if (
            output_details.get("completion_tokens") is None
            and chat_usage.get("completion_tokens") is None
        ):
            output_metrics.text_tokens = None

        if input_total_tokens is not None and all(
            count is None
            for count in (
                input_metrics.text_tokens,
                input_metrics.image_tokens,
                input_metrics.video_tokens,
                input_metrics.audio_tokens,
            )
        ):
            input_metrics.unclassified_total_tokens = input_total_tokens

        return input_metrics, output_metrics
