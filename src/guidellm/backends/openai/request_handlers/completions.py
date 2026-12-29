"""OpenAI completions."""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from guidellm.backends.openai.request_handlers.common import (
    StreamAbortedError,
    _check_streaming_error,
    _require_request_payload,
    _validate_text_response,
)
from guidellm.backends.openai.request_handlers.request_handler import (
    OpenAIRequestHandler,
    OpenAIRequestHandlerFactory,
)
from guidellm.logger import logger
from guidellm.scheduler import HistoryT
from guidellm.schemas import (
    GenerationRequest,
    GenerationRequestArguments,
    GenerationResponse,
    UsageMetrics,
    VLLMRequestMetrics,
)
from guidellm.utils.imports import json


@OpenAIRequestHandlerFactory.register("/v1/completions")
class TextCompletionsRequestHandler(OpenAIRequestHandler):
    """
    Request handler for OpenAI-style legacy completion endpoints.

    Processes responses from text completion APIs that return generated text in the
    'choices' array with 'text' fields. Handles both streaming and non-streaming
    responses, extracting usage metrics for input and output tokens.

    Example:
    ::
        handler = TextCompletionsResponseHandler()
        response = handler.compile_non_streaming(request, api_response)
    """

    def __init__(self):
        """
        Initialize the text completions response handler.

        Sets up internal state for accumulating streaming response data including
        text chunks and usage metrics.
        """
        self.streaming_texts: list[str] = []
        self.streaming_usage: dict[str, int | dict[str, int]] | None = None
        self.streaming_response_id: str | None = None
        self.response_metrics: VLLMRequestMetrics | None = None
        self._stream_aborted = False

    @property
    def last_iteration_had_content(self) -> bool:
        """
        Text completions (``/v1/completions``) have no reasoning concept, so
        every token is content. ChatCompletionsRequestHandler and
        ResponsesRequestHandler override this with a tracked flag that starts
        ``False`` and only becomes ``True`` when a content or tool call delta
        arrives.

        :return: Always True for the text completions base class
        """
        return True

    def format(
        self,
        data: GenerationRequest,
        history: HistoryT[GenerationRequest, GenerationResponse] | None = None,
        **kwargs,
    ) -> GenerationRequestArguments:
        """
        Format the text completion generation request into the appropriate structure.

        :param data: The generation request to format
        :param **kwargs: Additional keyword arguments for request formatting
        :return: The formatted request arguments
        :raises ValueError: If ``prompt`` cannot be built from columns, extras,
            or history.
        """
        arguments: GenerationRequestArguments = GenerationRequestArguments()
        arguments.body = {}  # The type checker works better setting this field here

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
            arguments.body["max_tokens"] = data.output_metrics.text_tokens
            arguments.body["stop"] = None
            arguments.body["ignore_eos"] = True
        elif kwargs.get("max_tokens") is not None:
            arguments.body["max_tokens"] = kwargs["max_tokens"]

        # Apply extra arguments
        if kwargs.get("extras"):
            arguments.model_combine(kwargs["extras"])

        ## Build prompt ##
        prompts: list[str] = []

        # Include history: previous prompts and their responses
        if history:
            for req, res in history:
                prompts.extend(req.columns.get("prefix_column", []))
                prompts.extend(req.columns.get("text_column", []))
                if res and res.text:
                    prompts.append(res.text)

        # Include prefix
        prompts.extend(data.columns.get("prefix_column", []))
        # Include text column
        prompts.extend(data.columns.get("text_column", []))

        if prompts:
            arguments.body["prompt"] = " ".join(prompts)

        _require_request_payload(
            arguments,
            endpoint="/v1/completions",
            field="prompt",
            sources="text_column or prefix_column",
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
        Process a complete text completion response.

        :param request: Original generation request
        :param response: Complete API response containing choices and usage data
        :return: Standardized GenerationResponse with extracted text and metrics
        """
        choices, usage = self.extract_choices_and_usage(response)
        choice = choices[0] if choices else {}
        text = choice.get("text", "")
        input_metrics, output_metrics = self.extract_metrics(usage, text)

        return GenerationResponse(
            request_id=request.request_id,
            request_args=arguments.model_dump_json(),
            response_id=response.get("id"),  # use vLLM ID if available
            text=text,
            input_metrics=input_metrics,
            output_metrics=output_metrics,
            response_metrics=self.response_metrics,
        )

    def add_streaming_chunk(self, chunk: bytes) -> int | None:
        """
        Reject to process raw-byte requests for line-based completion handlers.

        :param chunk: Raw response bytes.
        :return: Zero for an empty chunk.
        :raises ValueError: If a non-empty raw chunk is received.
        """
        if not chunk:
            return 0
        raise ValueError(
            "[UNUSABLE_BACKEND_RESPONSE] raw-byte streaming is not supported "
            "by this request handler"
        )

    def add_streaming_line(self, line: str) -> int | None:
        """
        Process a single line from a text completion streaming response.

        Parses Server-Sent Events (SSE) formatted lines, extracting text content
        and usage metrics. Accumulates text chunks for final response compilation.

        :param line: Raw SSE line from the streaming response
        :return: 1 if text content was extracted, 0 if line ignored, None if done
        """
        if not (data := self.extract_line_data(line)):
            return None if data is None else 0

        if "id" in data and self.streaming_response_id is None:
            self.streaming_response_id = data["id"]

        updated = False
        choices, usage = self.extract_choices_and_usage(data)
        choice = choices[0] if choices else {}

        if choice.get("finish_reason") == "abort":
            self._stream_aborted = True

        if choices and (text := choice.get("text")):
            self.streaming_texts.append(text)
            updated = True

        if usage:
            self.streaming_usage = usage

        return 1 if updated else 0

    def compile_streaming(
        self, request: GenerationRequest, arguments: GenerationRequestArguments
    ) -> GenerationResponse:
        """
        Compile accumulated streaming text chunks into a final response.

        :param request: Original generation request
        :return: Standardized GenerationResponse with concatenated text and metrics
        """
        text = "".join(self.streaming_texts)
        input_metrics, output_metrics = self.extract_metrics(self.streaming_usage, text)

        return GenerationResponse(
            request_id=request.request_id,
            request_args=arguments.model_dump_json(),
            response_id=self.streaming_response_id,  # use vLLM ID if available
            text=text,
            input_metrics=input_metrics,
            output_metrics=output_metrics,
            response_metrics=self.response_metrics,
        )

    def post_validation(self, response: GenerationResponse) -> None:
        """Reject responses with no text, tool calls, or output tokens."""
        if self._stream_aborted:
            raise StreamAbortedError(
                "[UNUSABLE_BACKEND_RESPONSE] stream ended with finish_reason='abort'"
            )
        _validate_text_response(response)

    def extract_line_data(self, line: str) -> dict[str, Any] | None:
        """
        Extract JSON data from a streaming response line.

        :param line: Raw line from the streaming response
        :return: Parsed JSON data as dictionary, or None if line indicates completion
        """
        if not line or not (line := line.strip()) or not line.startswith("data:"):
            return {}

        line = line[len("data:") :].strip()
        if line == "[DONE]":
            return None

        data = json.loads(line)
        _check_streaming_error(data)
        return data

    def extract_choices_and_usage(
        self, response: dict
    ) -> tuple[list[dict], dict[str, int | dict[str, int]]]:
        """
        Extract choices and usage data from the API response.

        A backend may report its own per-request metrics beside `usage`; vLLM does,
        under `metrics`. Those are recorded here rather than returned, so every handler
        picks them up without widening this signature.

        :param response: Complete API response containing choices and usage data
        :return: Tuple of choices list and usage dictionary
        :raises NotImplementedError: If the response contains multiple choices.
        """
        if isinstance(metrics := response.get("metrics"), dict):
            try:
                # TODO: Improve this handling if we end up supporting
                #       multiple different response formats
                self.response_metrics = VLLMRequestMetrics.model_validate(metrics)
            except ValidationError as e:
                self.response_metrics = None
                logger.warning("Failed to parse vLLM metrics: {}", e)

        choices = response.get("choices", [])
        # vLLM may stream each alternative in a separate event. Check only the
        # first index to keep this shared parsing path constant-time.
        if choices and (len(choices) > 1 or choices[0].get("index", 0) != 0):
            raise NotImplementedError("Multiple completion choices are not supported")
        return choices, response.get("usage", {})

    @staticmethod
    def _get_usage_details(
        usage: dict[str, int | dict[str, int]],
        key: str,
    ) -> dict[str, Any]:
        """Return a validated detail object from usage data.

        :param usage: API usage data.
        :param key: Name of the detail field to retrieve.
        :return: The detail object, or an empty dictionary if it is absent.
        :raises ValueError: If the field is present but is not an object.
        """
        details = usage.get(key)
        if not details:
            return {}
        if isinstance(details, dict):
            return details
        raise ValueError(f"[UNUSABLE_BACKEND_RESPONSE] {key} must be an object")

    @staticmethod
    def _extract_input_metrics(
        usage: dict[str, int | dict[str, int]],
        usage_metrics: dict[str, int | None],
    ) -> UsageMetrics:
        """
        Extract input text and modality metrics (all that exist)

        :param usage: Usage data to get detailed input token usage from the backend.
        :param usage_metrics: Aggregate token usage counts.
        :return: Input usage metrics.
        """
        input_details = TextCompletionsRequestHandler._get_usage_details(
            usage, "prompt_tokens_details"
        )
        input_multimodal_with_value = input_details.get("multimodal_tokens")
        if not input_multimodal_with_value:
            input_multimodal: dict[str, Any] = {}
        elif isinstance(input_multimodal_with_value, dict):
            input_multimodal = input_multimodal_with_value
        else:
            raise ValueError(
                "[UNUSABLE_BACKEND_RESPONSE] "
                "prompt_tokens_details.multimodal_tokens must be an object"
            )

        input_image_tokens: int | None = input_multimodal.get(
            "image", input_details.get("image_tokens")
        )
        input_video_tokens: int | None = input_multimodal.get(
            "video", input_details.get("video_tokens")
        )
        input_audio_tokens: int | None = input_multimodal.get(
            "audio", input_details.get("audio_tokens")
        )

        input_multimodal_tokens = 0
        for count in (input_image_tokens, input_video_tokens, input_audio_tokens):
            input_multimodal_tokens += count if count is not None else 0

        input_text_tokens = input_details.get("prompt_tokens")
        if input_text_tokens is None:
            input_text_tokens = usage_metrics.get("prompt_tokens")
            if input_text_tokens is None:
                input_text_tokens = 0
            else:
                input_text_tokens -= input_multimodal_tokens
                if input_text_tokens < 0:
                    raise ValueError(
                        "[UNUSABLE_BACKEND_RESPONSE] input modality token counts "
                        "exceed the reported total prompt_tokens"
                    )

        return UsageMetrics(
            text_tokens=input_text_tokens,
            cached_tokens=input_details.get("cached_tokens"),
            image_tokens=input_image_tokens,
            video_tokens=input_video_tokens,
            audio_tokens=input_audio_tokens,
            audio_seconds=input_details.get("seconds"),
        )

    def _extract_output_metrics(
        self,
        usage: dict[str, int | dict[str, int]],
        usage_metrics: dict[str, int | None],
        text_words: int | None,
        text_chars: int | None,
    ) -> UsageMetrics:
        """
        Extract output text and modality metrics (all that available)

        :param usage: Usage data to get detailed output token usage from the backend.
        :param usage_metrics: Aggregate usage token counts.
        :param text_words: Word count, or None when text is not applicable.
        :param text_chars: Character count, or None when text is not applicable.
        :return: Output usage metrics.
        """
        output_details = TextCompletionsRequestHandler._get_usage_details(
            usage, "completion_tokens_details"
        )
        output_multimodal_with_value = output_details.get("multimodal_tokens")
        if not output_multimodal_with_value:
            output_multimodal: dict[str, Any] = {}
        elif isinstance(output_multimodal_with_value, dict):
            output_multimodal = output_multimodal_with_value
        else:
            raise ValueError(
                "[UNUSABLE_BACKEND_RESPONSE] "
                "completion_tokens_details.multimodal_tokens must be an object"
            )

        output_image_tokens: int | None = output_multimodal.get(
            "image", output_details.get("image_tokens")
        )
        output_video_tokens: int | None = output_multimodal.get(
            "video", output_details.get("video_tokens")
        )
        output_audio_tokens: int | None = output_multimodal.get(
            "audio", output_details.get("audio_tokens")
        )

        output_multimodal_tokens = 0
        for count in (output_image_tokens, output_video_tokens, output_audio_tokens):
            output_multimodal_tokens += count if count is not None else 0

        output_text_tokens = output_details.get("completion_tokens")
        if output_text_tokens is None:
            output_text_tokens = usage_metrics.get("completion_tokens")
            if output_text_tokens is None:
                output_text_tokens = 0
            else:
                output_text_tokens -= output_multimodal_tokens
                if output_text_tokens < 0:
                    if not self._stream_aborted:
                        raise ValueError(
                            "[UNUSABLE_BACKEND_RESPONSE] output modality token counts "
                            "exceed the reported total completion_tokens"
                        )
                    output_text_tokens = None

        return UsageMetrics(
            text_tokens=output_text_tokens,
            reasoning_tokens=output_details.get("reasoning_tokens"),
            text_words=text_words,
            text_characters=text_chars,
            image_tokens=output_image_tokens,
            video_tokens=output_video_tokens,
            audio_tokens=output_audio_tokens,
            audio_seconds=output_details.get("seconds"),
        )

    def extract_metrics(
        self,
        usage: dict[str, int | dict[str, int]] | None,
        text: str | None,
    ) -> tuple[UsageMetrics, UsageMetrics]:
        """
        Extract text and modality input and output usage metrics
        from API response usage data.

        :param usage: Usage data dictionary from API response
        :param text: Generated text for calculating word and character counts.
            None means text is not applicable (metrics will be None);
            empty string means text was applicable but empty (metrics will be 0).
        :return: Tuple of input_metrics and output_metrics as UsageMetrics objects
        """
        if text is None:
            # text not applicable (e.g. tool-call-only) — exclude from aggregation
            text_words = None
            text_chars = None
        else:
            text_words = len(text.split())
            text_chars = len(text)

        if not usage:
            return UsageMetrics(), UsageMetrics(
                text_words=text_words,
                text_characters=text_chars,
            )

        metrics: dict[str, int | None] = {}
        for key in ("prompt_tokens", "completion_tokens"):
            if key not in usage:
                continue
            token_value = usage[key]
            if token_value is None:
                metrics[key] = None
            elif isinstance(token_value, int):
                metrics[key] = token_value
            else:
                raise ValueError(
                    f"[UNUSABLE_BACKEND_RESPONSE] {key} must be an integer or null"
                )

        return (
            self._extract_input_metrics(usage, metrics),
            self._extract_output_metrics(
                usage,
                metrics,
                text_words,
                text_chars,
            ),
        )
