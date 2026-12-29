"""
Unit tests for OpenAI request handlers.

### WRITTEN BY AI ###
"""

from __future__ import annotations

import base64
import json
from unittest.mock import MagicMock, patch

import pytest

from guidellm.backends.openai.request_handlers.audio import AudioRequestHandler
from guidellm.backends.openai.request_handlers.chat_completions import (
    ChatCompletionsRequestHandler,
)
from guidellm.backends.openai.request_handlers.common import StreamAbortedError
from guidellm.backends.openai.request_handlers.completions import (
    TextCompletionsRequestHandler,
)
from guidellm.data.finalizers.generative import GenerativeRequestFinalizer
from guidellm.mock_server.multimodal import mock_pcm16, mock_wav
from guidellm.schemas import (
    GenerationRequest,
    GenerationRequestArguments,
    GenerationResponse,
    GenerativeConversationGraph,
    RequestInfo,
    ToolCall,
    ToolCallFunction,
    UsageMetrics,
)
from guidellm.schemas.data import GenerativeRequestFinalizerArgs
from guidellm.settings import settings


class TestChatCompletionsRequestHandler:
    """Test cases for ChatCompletionsRequestHandler.

    ### WRITTEN BY AI ###
    """

    @pytest.mark.regression
    @pytest.mark.parametrize("finish_reason", ["abort", "stop", "length"])
    def test_stream_finish_reason_preserves_usage_and_id(self, finish_reason):
        """Keep metadata and reject abort. ## WRITTEN BY AI ##"""
        handler = ChatCompletionsRequestHandler()
        choice = {
            "index": 0,
            "finish_reason": finish_reason,
            "delta": {"content": "partial"},
        }
        for event in (
            {"id": "response-123", "choices": [choice]},
            {"choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 3}},
        ):
            handler.add_streaming_line(f"data: {json.dumps(event)}")
        handler.add_streaming_line("data: [DONE]")
        response = handler.compile_streaming(
            GenerationRequest(), GenerationRequestArguments()
        )
        assert response.response_id == "response-123"
        assert response.text == "partial"
        assert response.input_metrics.total_tokens == 12
        assert response.output_metrics.total_tokens == 3
        if finish_reason == "abort":
            with pytest.raises(StreamAbortedError, match="abort"):
                handler.post_validation(response)
        else:
            handler.post_validation(response)

    @pytest.mark.regression
    @pytest.mark.parametrize("indices", [[0, 1], [1], [0, 0]])
    def test_non_streaming_rejects_multiple_choices(self, generation_request, indices):
        """Reject unsupported alternative completions before compiling metrics.

        ## WRITTEN BY AI ##
        """
        handler = ChatCompletionsRequestHandler()
        with pytest.raises(NotImplementedError, match="Multiple completion choices"):
            handler.compile_non_streaming(
                generation_request,
                GenerationRequestArguments(body={"n": 2}),
                {
                    "choices": [
                        {
                            "index": index,
                            "message": {"content": "Answer."},
                        }
                        for index in indices
                    ]
                },
            )

    @pytest.mark.regression
    @pytest.mark.parametrize("indices", [[0, 1], [1], [0, 0]])
    def test_streaming_rejects_multiple_choices(self, indices):
        """Reject alternatives in one event or streamed as separate events.

        ## WRITTEN BY AI ##
        """
        handler = ChatCompletionsRequestHandler()
        handler.add_streaming_line(
            'data: {"choices": [{"index": 0, "delta": {"content": "Answer."}}]}'
        )
        with pytest.raises(NotImplementedError, match="Multiple completion choices"):
            handler.add_streaming_line(
                "data: "
                + json.dumps(
                    {
                        "choices": [
                            {
                                "index": index,
                                "delta": {"content": "Answer."},
                            }
                            for index in indices
                        ]
                    }
                )
            )

    @pytest.fixture
    def valid_instances(self):
        """Create instance of ChatCompletionsRequestHandler.

        ### WRITTEN BY AI ###
        """
        return ChatCompletionsRequestHandler()

    @pytest.mark.smoke
    def test_class_signatures(self):
        """Test ChatCompletionsRequestHandler class signatures.

        ### WRITTEN BY AI ###
        """
        handler = ChatCompletionsRequestHandler()
        assert issubclass(ChatCompletionsRequestHandler, TextCompletionsRequestHandler)
        assert hasattr(handler, "format")
        assert hasattr(handler, "compile_non_streaming")
        assert hasattr(handler, "add_streaming_line")
        assert hasattr(handler, "compile_streaming")
        assert hasattr(handler, "streaming_texts")
        assert hasattr(handler, "streaming_usage")

    @pytest.mark.smoke
    def test_initialization(self, valid_instances):
        """Test ChatCompletionsRequestHandler initialization.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        assert isinstance(instance, ChatCompletionsRequestHandler)
        assert instance.streaming_texts == []
        assert instance.streaming_usage is None

    # Request formatting tests
    @pytest.mark.smoke
    def test_format_minimal(self, valid_instances):
        """Test format method with minimal data.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        data = GenerationRequest(columns={"text_column": ["test"]})

        result = instance.format(data)

        assert result.body is not None
        assert isinstance(result.body, dict)
        assert "messages" in result.body
        assert isinstance(result.body["messages"], list)

    @pytest.mark.sanity
    def test_format_with_model(self, valid_instances):
        """Test format method with model parameter.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        data = GenerationRequest(columns={"text_column": ["test"]})

        result = instance.format(data, model="gpt-4")

        assert result.body["model"] == "gpt-4"

    @pytest.mark.sanity
    def test_format_streaming(self, valid_instances):
        """Test format method with streaming enabled.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        data = GenerationRequest(columns={"text_column": ["test"]})

        result = instance.format(data, stream=True)

        assert result.stream is True
        assert result.body["stream"] is True
        assert "stream_options" in result.body
        assert result.body["stream_options"]["include_usage"] is True
        assert result.body["stream_options"]["continuous_usage_stats"] is True

    @pytest.mark.sanity
    def test_format_output_tokens(self, valid_instances):
        """Test format method with max_completion_tokens.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        data = GenerationRequest(
            columns={"text_column": ["test"]},
            output_metrics=UsageMetrics(text_tokens=100),
        )

        result = instance.format(data)

        assert result.body["max_completion_tokens"] == 100
        assert result.body["stop"] is None
        assert result.body["ignore_eos"] is True

    @pytest.mark.sanity
    def test_format_max_tokens_kwarg(self, valid_instances):
        """Test format method with max_tokens keyword argument.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        data = GenerationRequest(columns={"text_column": ["test"]})

        result = instance.format(data, max_tokens=50)

        assert result.body["max_completion_tokens"] == 50

    @pytest.mark.sanity
    def test_format_extras(self, valid_instances):
        """Test format method with extra parameters.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        data = GenerationRequest(columns={"text_column": ["test"]})
        extras = GenerationRequestArguments(body={"temperature": 0.5, "top_k": 40})

        result = instance.format(data, extras=extras)

        assert result.body.get("temperature") == 0.5
        assert result.body.get("top_k") == 40

    @pytest.mark.sanity
    def test_format_messages_text(self, valid_instances):
        """Test format method with text messages.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        data = GenerationRequest(
            columns={"text_column": ["Hello", "How are you?"]},
        )

        result = instance.format(data)

        assert len(result.body["messages"]) == 1
        assert result.body["messages"][0]["role"] == "user"
        assert len(result.body["messages"][0]["content"]) == 2
        assert result.body["messages"][0]["content"][0]["type"] == "text"
        assert result.body["messages"][0]["content"][0]["text"] == "Hello"
        assert result.body["messages"][0]["content"][1]["type"] == "text"
        assert result.body["messages"][0]["content"][1]["text"] == "How are you?"

    @pytest.mark.sanity
    def test_format_raw_messages_column_history_and_current(self, valid_instances):
        """
        raw_messages_column supplies OpenAI dicts for history and the current turn.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        prev_request = GenerationRequest(
            columns={
                "raw_messages_column": [[{"role": "user", "content": "hello"}]],
                "text_column": ["should not be used"],
            }
        )
        prev_response = GenerationResponse(
            request_id="prev",
            request_args=None,
            text="hi",
        )
        data = GenerationRequest(
            columns={
                "raw_messages_column": [[{"role": "user", "content": "again"}]],
                "text_column": ["also ignored"],
            }
        )

        result = instance.format(
            data,
            history=[(prev_request, prev_response)],
        )

        assert result.body["messages"] == [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi"},
            {"role": "user", "content": "again"},
        ]

    @pytest.mark.regression
    def test_content_extras_enrich_plain_text_only(self, valid_instances):
        """Content extras enrich text without changing multimodal parts.

        ## WRITTEN BY AI ##
        """
        data = GenerationRequest(
            columns={
                "text_column": ["Describe this"],
                "image_column": [{"image": "https://example.com/image.jpg"}],
            }
        )

        result = valid_instances.format(
            data,
            extras=GenerationRequestArguments(
                content={
                    "metadata": {"category": "vision"},
                    "priority": 1,
                }
            ),
        )

        text_content, image_content = result.body["messages"][0]["content"]
        assert text_content["metadata"] == {"category": "vision"}
        assert text_content["priority"] == 1
        assert "metadata" not in image_content
        assert "priority" not in image_content

    @pytest.mark.sanity
    def test_format_messages_prefix(self, valid_instances):
        """Test format method with prefix as system message.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        data = GenerationRequest(
            columns={"prefix_column": ["You are a helpful assistant."]},
        )

        result = instance.format(data)

        assert len(result.body["messages"]) == 1
        assert result.body["messages"][0]["role"] == "system"
        assert result.body["messages"][0]["content"] == "You are a helpful assistant."

    @pytest.mark.sanity
    def test_format_messages_image(self, valid_instances):
        """Test format method with image_url content.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        data = GenerationRequest(
            columns={
                "image_column": [
                    {"image": "https://example.com/image.jpg"},
                ]
            },
        )

        result = instance.format(data)

        assert len(result.body["messages"]) == 1
        assert result.body["messages"][0]["role"] == "user"
        assert result.body["messages"][0]["content"][0]["type"] == "image_url"
        assert (
            result.body["messages"][0]["content"][0]["image_url"]["url"]
            == "https://example.com/image.jpg"
        )

    @pytest.mark.sanity
    def test_format_messages_video(self, valid_instances):
        """Test format method with video_url content.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        data = GenerationRequest(
            columns={
                "video_column": [
                    {"video": "https://example.com/video.mp4"},
                ]
            },
        )

        result = instance.format(data)

        assert len(result.body["messages"]) == 1
        assert result.body["messages"][0]["role"] == "user"
        assert result.body["messages"][0]["content"][0]["type"] == "video_url"
        assert (
            result.body["messages"][0]["content"][0]["video_url"]["url"]
            == "https://example.com/video.mp4"
        )

    @pytest.mark.sanity
    def test_format_messages_audio(self, valid_instances):
        """Test format method with input_audio content.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        data = GenerationRequest(
            columns={
                "audio_column": [
                    {"audio": b"base64data", "format": "wav"},
                ]
            },
        )

        result = instance.format(data)

        assert len(result.body["messages"]) == 1
        assert result.body["messages"][0]["role"] == "user"
        assert result.body["messages"][0]["content"][0]["type"] == "input_audio"
        assert (
            result.body["messages"][0]["content"][0]["input_audio"]["data"]
            == "YmFzZTY0ZGF0YQ=="
        )
        assert (
            result.body["messages"][0]["content"][0]["input_audio"]["format"] == "wav"
        )

    @pytest.mark.regression
    def test_format_multimodal(self, valid_instances):
        """Test format method combining multiple modalities.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        data = GenerationRequest(
            columns={
                "prefix_column": ["You are a helpful assistant."],
                "text_column": ["Describe this image"],
                "image_column": [{"image": "https://example.com/image.jpg"}],
            },
        )

        result = instance.format(data)

        assert len(result.body["messages"]) == 2
        # System message from prefix
        assert result.body["messages"][0]["role"] == "system"
        assert result.body["messages"][0]["content"] == "You are a helpful assistant."
        # User message with interleaved text and image content
        assert result.body["messages"][1]["role"] == "user"
        assert len(result.body["messages"][1]["content"]) == 2
        # roundrobin interleaves: text first, then image
        assert result.body["messages"][1]["content"][0]["type"] == "text"
        assert result.body["messages"][1]["content"][0]["text"] == "Describe this image"
        assert result.body["messages"][1]["content"][1]["type"] == "image_url"
        assert (
            result.body["messages"][1]["content"][1]["image_url"]["url"]
            == "https://example.com/image.jpg"
        )

    # Response handling tests
    @pytest.mark.smoke
    @pytest.mark.parametrize(
        (
            "response",
            "expected_text",
            "expected_input_tokens",
            "expected_output_tokens",
        ),
        [
            (
                {
                    "choices": [{"message": {"content": "Hello, world!"}}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 3},
                },
                "Hello, world!",
                5,
                3,
            ),
            (
                {
                    "choices": [{"message": {"content": "Test response"}}],
                    "usage": {
                        "prompt_tokens": 10,
                        "completion_tokens": 5,
                    },
                },
                "Test response",
                10,
                5,
            ),
        ],
    )
    def test_non_streaming(
        self,
        valid_instances,
        generation_request,
        response,
        expected_text,
        expected_input_tokens,
        expected_output_tokens,
    ):
        """Test compile_non_streaming method for chat completions.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        result = instance.compile_non_streaming(generation_request, arguments, response)

        assert result.text == expected_text
        assert result.input_metrics.text_tokens == expected_input_tokens
        assert result.output_metrics.text_tokens == expected_output_tokens

    @pytest.mark.smoke
    @pytest.mark.parametrize(
        ("lines", "expected_text", "expected_input_tokens", "expected_output_tokens"),
        [
            (
                [
                    'data: {"choices": [{"delta": {"content": "Hello"}}], "usage": {}}',
                    "",
                    'data: {"choices": [{"delta": {"content": ", "}}], "usage": {}}',
                    (
                        'data: {"choices": [{"delta": {"content": "world!"}}], '
                        '"usage": {"prompt_tokens": 5, "completion_tokens": 3}}'
                    ),
                    "data: [DONE]",
                ],
                "Hello, world!",
                5,
                3,
            ),
            (
                [
                    'data: {"choices": [{"delta": {"content": "Test"}}], "usage": {}}',
                    "",
                    "data: [DONE]",
                ],
                "Test",
                None,
                None,
            ),
        ],
    )
    def test_streaming(
        self,
        valid_instances,
        generation_request,
        lines,
        expected_text,
        expected_input_tokens,
        expected_output_tokens,
    ):
        """Test streaming pathway for chat completions.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        updated_count = 0
        for line in lines:
            result = instance.add_streaming_line(line)
            if result == 1:
                updated_count += 1
            elif result is None:
                break

        response = instance.compile_streaming(generation_request, arguments)
        assert response.text == expected_text
        assert response.input_metrics.text_tokens == expected_input_tokens
        assert response.output_metrics.text_tokens == expected_output_tokens

    @pytest.mark.regression
    @pytest.mark.parametrize(
        "response",
        [
            {"choices": [{"message": {"content": ""}}], "usage": {}},
            {"choices": [], "usage": {}},
        ],
    )
    def test_non_streaming_raises_for_unusable_terminal_payload(
        self, valid_instances, generation_request, response
    ):
        """Test unusable non-streaming chat response raises.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        arguments = instance.format(generation_request)
        compiled = instance.compile_non_streaming(
            generation_request, arguments, response
        )

        with pytest.raises(ValueError, match="UNUSABLE_BACKEND_RESPONSE"):
            instance.post_validation(compiled)

    @pytest.mark.regression
    def test_streaming_raises_for_unusable_terminal_payload(
        self, valid_instances, generation_request
    ):
        """Test unusable streaming chat response raises.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        for line in ["", "data: [DONE]"]:
            result = instance.add_streaming_line(line)
            if result is None:
                break

        compiled = instance.compile_streaming(generation_request, arguments)

        with pytest.raises(ValueError, match="UNUSABLE_BACKEND_RESPONSE"):
            instance.post_validation(compiled)

    @pytest.mark.regression
    def test_non_streaming_tool_call_only_passes_validation(
        self, valid_instances, generation_request
    ):
        """Tool-call-only response (no text) is valid and must not raise.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        arguments = instance.format(generation_request)
        response = {
            "choices": [
                {
                    "message": {
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "get_weather",
                                    "arguments": '{"city":"NYC"}',
                                },
                            }
                        ],
                    }
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }
        result = instance.compile_non_streaming(generation_request, arguments, response)
        instance.post_validation(result)
        assert result.tool_calls is not None
        assert len(result.tool_calls) == 1

    @pytest.mark.sanity
    def test_streaming_reasoning_tokens(self, valid_instances, generation_request):
        """Test that reasoning tokens are properly detected for TTFT measurement.

        Reasoning-capable models (e.g., DeepSeek-R1, o1) emit delta.reasoning
        before delta.content. This test verifies that the first reasoning token
        triggers the updated flag, ensuring accurate TTFT measurement.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        lines = [
            (
                'data: {"id": "chatcmpl-123", "choices": '
                '[{"index": 0, "delta": {"reasoning": "Okay"}}], "usage": {}}'
            ),
            'data: {"choices": [{"delta": {"reasoning": ", let me"}}], "usage": {}}',
            'data: {"choices": [{"delta": {"reasoning": " think..."}}], "usage": {}}',
            'data: {"choices": [{"delta": {"content": "Hello"}}], "usage": {}}',
            (
                'data: {"choices": [{"delta": {"content": " world!"}}], '
                '"usage": {"prompt_tokens": 5, "completion_tokens": 10}}'
            ),
            "data: [DONE]",
        ]

        updated_count = 0
        first_update_on_line = None
        for idx, line in enumerate(lines):
            result = instance.add_streaming_line(line)
            if result == 1:
                updated_count += 1
                if first_update_on_line is None:
                    first_update_on_line = idx
            elif result is None:
                break

        assert first_update_on_line == 0, (
            f"Expected first token detection on line 0 (reasoning token), "
            f"but got {first_update_on_line}"
        )
        assert updated_count == 5

        response = instance.compile_streaming(generation_request, arguments)
        assert "Okay" not in response.text
        assert "let me think..." not in response.text
        assert response.text == "Hello world!"
        assert response.input_metrics.text_tokens == 5
        assert response.output_metrics.text_tokens == 10

    @pytest.mark.sanity
    def test_streaming_both_reasoning_and_content_in_same_chunk(
        self, valid_instances, generation_request
    ):
        """Test handling chunks with both reasoning and content fields.

        Edge case: verify that if a chunk contains both delta.reasoning
        and delta.content, reasoning triggers the update flag but only
        content is captured in the response text.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        lines = [
            (
                'data: {"choices": [{"delta": '
                '{"reasoning": "Let me think...", "content": "Answer: "}}], '
                '"usage": {}}'
            ),
            'data: {"choices": [{"delta": {"content": "42"}}], "usage": {}}',
            "data: [DONE]",
        ]

        updated_count = 0
        for line in lines:
            result = instance.add_streaming_line(line)
            if result is None:
                break
            if result > 0:
                updated_count += 1

        assert updated_count == 2

        response = instance.compile_streaming(generation_request, arguments)
        assert "Let me think..." not in response.text
        assert response.text == "Answer: 42"

    @pytest.mark.sanity
    def test_streaming_captures_reasoning_text(
        self, valid_instances, generation_request
    ):
        """
        Verify reasoning text is accumulated on response.reasoning_text
        during streaming, separate from response.text.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        lines = [
            'data: {"choices": [{"delta": {"reasoning": "Step 1. "}}], "usage": {}}',
            'data: {"choices": [{"delta": {"reasoning": "Step 2."}}], "usage": {}}',
            'data: {"choices": [{"delta": {"content": "Final answer"}}], "usage": {}}',
            "data: [DONE]",
        ]
        for line in lines:
            result = instance.add_streaming_line(line)
            if result is None:
                break

        response = instance.compile_streaming(generation_request, arguments)
        assert response.text == "Final answer"
        assert response.reasoning_text == "Step 1. Step 2."

    @pytest.mark.sanity
    def test_non_streaming_captures_reasoning_text(
        self, valid_instances, generation_request
    ):
        """
        Verify compile_non_streaming extracts reasoning from the message.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        api_response = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "reasoning": "Let me think step by step.",
                        "content": "The answer is 42.",
                    }
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 15},
        }
        response = instance.compile_non_streaming(
            generation_request, arguments, api_response
        )
        assert response.text == "The answer is 42."
        assert response.reasoning_text == "Let me think step by step."

    @pytest.mark.sanity
    def test_format_excludes_reasoning_from_history_by_default(self, valid_instances):
        """
        By default (multiturn_reasoning=False), reasoning_text
        should not appear in the assistant message content.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances

        prev_request = GenerationRequest(
            columns={"text_column": ["What is 2+2?"]},
        )
        prev_response = GenerationResponse(
            request_id="prev",
            request_args=None,
            text="4",
            reasoning_text="Let me add 2 and 2.",
        )

        data = GenerationRequest(
            columns={"text_column": ["What is 3+3?"]},
        )
        result = instance.format(
            data,
            history=[(prev_request, prev_response)],
        )

        # Find the assistant message in the history
        assistant_msgs = [
            m for m in result.body["messages"] if m.get("role") == "assistant"
        ]
        assert len(assistant_msgs) == 1
        assert assistant_msgs[0]["content"] == "4"
        assert "Let me add" not in assistant_msgs[0]["content"]

    @pytest.mark.sanity
    def test_format_includes_reasoning_in_history_when_enabled(self, valid_instances):
        """
        When multiturn_reasoning=True, reasoning_text should
        be wrapped in <think> tags and prepended to the assistant message content.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances

        prev_request = GenerationRequest(
            columns={"text_column": ["What is 2+2?"]},
        )
        prev_response = GenerationResponse(
            request_id="prev",
            request_args=None,
            text="4",
            reasoning_text="Let me add 2 and 2.",
        )

        data = GenerationRequest(
            columns={"text_column": ["What is 3+3?"]},
        )
        result = instance.format(
            data,
            history=[(prev_request, prev_response)],
            multiturn_reasoning=True,
        )

        assistant_msgs = [
            m for m in result.body["messages"] if m.get("role") == "assistant"
        ]
        assert len(assistant_msgs) == 1
        assert assistant_msgs[0]["content"] == "<think>Let me add 2 and 2.</think>4"

    @pytest.mark.sanity
    def test_format_includes_reasoning_only_response_in_history(self, valid_instances):
        """
        When multiturn_reasoning=True and the prior response has
        reasoning_text but no regular text content, an assistant message
        should still be injected containing the reasoning.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances

        prev_request = GenerationRequest(
            columns={"text_column": ["What is 2+2?"]},
        )
        prev_response = GenerationResponse(
            request_id="prev",
            request_args=None,
            text="",
            reasoning_text="Let me think about this carefully.",
        )

        data = GenerationRequest(
            columns={"text_column": ["What is 3+3?"]},
        )
        result = instance.format(
            data,
            history=[(prev_request, prev_response)],
            multiturn_reasoning=True,
        )

        assistant_msgs = [
            m for m in result.body["messages"] if m.get("role") == "assistant"
        ]
        assert len(assistant_msgs) == 1
        assert (
            assistant_msgs[0]["content"]
            == "<think>Let me think about this carefully.</think>"
        )

    @pytest.mark.sanity
    def test_format_drops_reasoning_only_response_from_history_by_default(
        self, valid_instances
    ):
        """
        When multiturn_reasoning=False (default) and the prior
        response has reasoning_text but empty text content, an
        assistant message with empty content should still be included
        to preserve alternating user/assistant structure.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances

        prev_request = GenerationRequest(
            columns={"text_column": ["What is 2+2?"]},
        )
        prev_response = GenerationResponse(
            request_id="prev",
            request_args=None,
            text="",
            reasoning_text="Let me think about this carefully.",
        )

        data = GenerationRequest(
            columns={"text_column": ["What is 3+3?"]},
        )
        result = instance.format(
            data,
            history=[(prev_request, prev_response)],
        )

        assistant_msgs = [
            m for m in result.body["messages"] if m.get("role") == "assistant"
        ]
        assert len(assistant_msgs) == 1
        assert assistant_msgs[0]["content"] == ""

    @pytest.mark.sanity
    def test_format_preserves_empty_assistant_in_multi_turn_history(
        self, valid_instances
    ):
        """
        When a prior turn produced an empty text response (e.g. reasoning
        model exhausted token budget), the assistant message must still appear
        in the history to prevent consecutive user messages.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances

        turn1_request = GenerationRequest(
            columns={"text_column": ["Hello"]},
        )
        turn1_response = GenerationResponse(
            request_id="t1",
            request_args=None,
            text="Hi there!",
        )
        turn2_request = GenerationRequest(
            columns={"text_column": ["Tell me more"]},
        )
        turn2_response = GenerationResponse(
            request_id="t2",
            request_args=None,
            text="",
            reasoning_text="Let me think about this...",
        )

        current_request = GenerationRequest(
            columns={"text_column": ["Continue"]},
        )
        result = instance.format(
            current_request,
            history=[
                (turn1_request, turn1_response),
                (turn2_request, turn2_response),
            ],
        )

        messages = result.body["messages"]
        roles = [m["role"] for m in messages]

        # Verify no consecutive user messages
        for j in range(len(roles) - 1):
            assert not (roles[j] == "user" and roles[j + 1] == "user"), (
                f"Consecutive user messages at indices {j} and {j + 1}: {roles}"
            )

        # Verify the empty assistant response is present
        assistant_msgs = [m for m in messages if m["role"] == "assistant"]
        assert len(assistant_msgs) == 2
        assert assistant_msgs[0]["content"] == "Hi there!"
        assert assistant_msgs[1]["content"] == ""

    @pytest.mark.sanity
    def test_format_includes_reasoning_with_custom_template(self, valid_instances):
        """
        When multiturn_reasoning is a custom format string, reasoning_text
        should be wrapped using that template.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances

        prev_request = GenerationRequest(
            columns={"text_column": ["What is 2+2?"]},
        )
        prev_response = GenerationResponse(
            request_id="prev",
            request_args=None,
            text="4",
            reasoning_text="Let me add 2 and 2.",
        )

        data = GenerationRequest(
            columns={"text_column": ["What is 3+3?"]},
        )
        template = "Here is my thought process:{reasoning}Here is my response:"
        result = instance.format(
            data,
            history=[(prev_request, prev_response)],
            multiturn_reasoning=template,
        )

        assistant_msgs = [
            m for m in result.body["messages"] if m.get("role") == "assistant"
        ]
        assert len(assistant_msgs) == 1
        expected = "Here is my thought process:Let me add 2 and 2.Here is my response:4"
        assert assistant_msgs[0]["content"] == expected

    @pytest.mark.sanity
    def test_format_includes_reasoning_raw_template(self, valid_instances):
        """
        When multiturn_reasoning='{reasoning}', reasoning_text should be
        prepended with no extra delimiters (raw mode).

        ## WRITTEN BY AI ##
        """
        instance = valid_instances

        prev_request = GenerationRequest(
            columns={"text_column": ["What is 2+2?"]},
        )
        prev_response = GenerationResponse(
            request_id="prev",
            request_args=None,
            text="4",
            reasoning_text="Let me add 2 and 2.",
        )

        data = GenerationRequest(
            columns={"text_column": ["What is 3+3?"]},
        )
        result = instance.format(
            data,
            history=[(prev_request, prev_response)],
            multiturn_reasoning="{reasoning}",
        )

        assistant_msgs = [
            m for m in result.body["messages"] if m.get("role") == "assistant"
        ]
        assert len(assistant_msgs) == 1
        assert assistant_msgs[0]["content"] == "Let me add 2 and 2.4"

    @pytest.mark.sanity
    def test_last_iteration_had_content_reasoning_then_content(
        self, valid_instances, generation_request
    ):
        """
        Verify last_iteration_had_content tracks content vs reasoning deltas.

        Reasoning-only iterations set the flag to False; content sets it True.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        instance.format(generation_request)

        # Initial state before any streaming
        assert instance.last_iteration_had_content is False

        # Reasoning-only delta
        instance.add_streaming_line(
            'data: {"choices": [{"delta": {"reasoning": "thinking..."}}], "usage": {}}'
        )
        assert instance.last_iteration_had_content is False

        # Content delta
        instance.add_streaming_line(
            'data: {"choices": [{"delta": {"content": "Hello"}}], "usage": {}}'
        )
        assert instance.last_iteration_had_content is True

    @pytest.mark.sanity
    def test_last_iteration_had_content_tool_call(
        self, valid_instances, generation_request
    ):
        """
        Verify tool call deltas set last_iteration_had_content to True.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        instance.format(generation_request)

        tc_line = (
            'data: {"choices": [{"delta": {"tool_calls": '
            '[{"index": 0, "id": "call_1", "type": "function", '
            '"function": {"name": "foo", "arguments": ""}}]}}], "usage": {}}'
        )
        instance.add_streaming_line(tc_line)
        assert instance.last_iteration_had_content is True

    # Tool call response handling tests

    @pytest.mark.sanity
    def test_non_streaming_tool_calls(self, valid_instances, generation_request):
        """
        Test compile_non_streaming extracts tool_calls when content is null.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        tool_calls = [
            {
                "id": "call_abc123",
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "arguments": '{"location": "San Francisco, CA"}',
                },
            }
        ]
        response = {
            "id": "chatcmpl-xyz",
            "choices": [
                {
                    "message": {"content": None, "tool_calls": tool_calls},
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 15},
        }

        result = instance.compile_non_streaming(generation_request, arguments, response)

        assert result.text is None
        assert result.input_metrics.text_tokens == 10
        assert result.output_metrics.text_tokens == 15
        assert result.output_metrics.text_words is None
        assert result.output_metrics.text_characters is None
        assert result.output_metrics.tool_call_tokens == 15
        assert result.output_metrics.mixed_content_tool_tokens is None
        assert result.output_metrics.tool_call_count == 1

    @pytest.mark.sanity
    def test_non_streaming_tool_calls_content_preferred(
        self, valid_instances, generation_request
    ):
        """
        Test compile_non_streaming with both content and tool_calls. Text comes from
        content; tool_call_count is set, tool_call_tokens is None, and
        mixed_content_tool_tokens equals the completion total because the API does
        not split completion_tokens between natural language text and tool JSON.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        response = {
            "choices": [
                {
                    "message": {
                        "content": "I will call the function.",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "fn",
                                    "arguments": "{}",
                                },
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 8},
        }

        result = instance.compile_non_streaming(generation_request, arguments, response)

        assert result.text == "I will call the function."
        assert result.output_metrics.tool_call_tokens is None
        assert result.output_metrics.mixed_content_tool_tokens == 8
        assert result.output_metrics.tool_call_count == 1

    @pytest.mark.sanity
    def test_non_streaming_multiple_tool_calls(
        self, valid_instances, generation_request
    ):
        """
        Test compile_non_streaming with multiple parallel tool calls.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        tool_calls = [
            {
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "arguments": '{"location": "SF"}',
                },
            },
            {
                "id": "call_2",
                "type": "function",
                "function": {
                    "name": "get_time",
                    "arguments": '{"timezone": "PST"}',
                },
            },
        ]
        response = {
            "choices": [
                {
                    "message": {"content": None, "tool_calls": tool_calls},
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 12, "completion_tokens": 20},
        }

        result = instance.compile_non_streaming(generation_request, arguments, response)

        assert result.text is None
        assert result.output_metrics.text_tokens == 20
        assert result.output_metrics.text_words is None
        assert result.output_metrics.text_characters is None
        assert result.output_metrics.tool_call_tokens == 20
        assert result.output_metrics.mixed_content_tool_tokens is None
        assert result.output_metrics.tool_call_count == 2

    @pytest.mark.sanity
    def test_non_streaming_no_tool_calls_unchanged(
        self, valid_instances, generation_request
    ):
        """
        Test compile_non_streaming with normal text response is unchanged.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        response = {
            "choices": [{"message": {"content": "Hello!"}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1},
        }

        result = instance.compile_non_streaming(generation_request, arguments, response)

        assert result.text == "Hello!"
        assert result.output_metrics.tool_call_tokens is None
        assert result.output_metrics.mixed_content_tool_tokens is None
        assert result.output_metrics.tool_call_count is None

    @pytest.mark.sanity
    def test_streaming_tool_calls(self, valid_instances, generation_request):
        """
        Test streaming accumulates tool_calls deltas and sets tool call metrics.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        lines = [
            (
                'data: {"id": "chatcmpl-1", "choices": [{"delta": {"tool_calls": '
                '[{"index": 0, "id": "call_abc", "type": "function", '
                '"function": {"name": "get_weather", "arguments": ""}}]}}], '
                '"usage": {}}'
            ),
            (
                'data: {"choices": [{"delta": {"tool_calls": '
                '[{"index": 0, "function": {"arguments": "{\\"loc"}}]}}], '
                '"usage": {}}'
            ),
            (
                'data: {"choices": [{"delta": {"tool_calls": '
                '[{"index": 0, "function": {"arguments": "ation\\": \\"SF\\"}"}}]}}], '
                '"usage": {"prompt_tokens": 10, "completion_tokens": 12}}'
            ),
            "data: [DONE]",
        ]

        for line in lines:
            result = instance.add_streaming_line(line)
            if result is None:
                break

        response = instance.compile_streaming(generation_request, arguments)

        assert response.text is None
        assert response.input_metrics.text_tokens == 10
        assert response.output_metrics.text_tokens == 12
        assert response.output_metrics.text_words is None
        assert response.output_metrics.text_characters is None
        assert response.output_metrics.tool_call_tokens == 12
        assert response.output_metrics.mixed_content_tool_tokens is None
        assert response.output_metrics.tool_call_count == 1

    @pytest.mark.sanity
    def test_streaming_multiple_tool_calls(self, valid_instances, generation_request):
        """
        Test streaming with multiple parallel tool calls on different indices.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        lines = [
            (
                'data: {"id": "chatcmpl-2", "choices": [{"delta": {"tool_calls": '
                '[{"index": 0, "id": "call_1", "type": "function", '
                '"function": {"name": "fn_a", "arguments": ""}}]}}], "usage": {}}'
            ),
            (
                'data: {"choices": [{"delta": {"tool_calls": '
                '[{"index": 1, "id": "call_2", "type": "function", '
                '"function": {"name": "fn_b", "arguments": ""}}]}}], "usage": {}}'
            ),
            (
                'data: {"choices": [{"delta": {"tool_calls": '
                '[{"index": 0, "function": {"arguments": "{\\"x\\": 1}"}}]}}], '
                '"usage": {}}'
            ),
            (
                'data: {"choices": [{"delta": {"tool_calls": '
                '[{"index": 1, "function": {"arguments": "{\\"y\\": 2}"}}]}}], '
                '"usage": {"prompt_tokens": 8, "completion_tokens": 18}}'
            ),
            "data: [DONE]",
        ]

        for line in lines:
            result = instance.add_streaming_line(line)
            if result is None:
                break

        response = instance.compile_streaming(generation_request, arguments)

        assert response.text is None
        assert response.output_metrics.text_words is None
        assert response.output_metrics.text_characters is None
        assert response.output_metrics.tool_call_tokens == 18
        assert response.output_metrics.mixed_content_tool_tokens is None
        assert response.output_metrics.tool_call_count == 2

    @pytest.mark.sanity
    def test_streaming_text_preferred_over_tool_calls(
        self, valid_instances, generation_request
    ):
        """
        Test streaming when both content and tool_calls deltas appear: final text
        is concatenated content; tool_call_count is set, tool_call_tokens is None,
        and mixed_content_tool_tokens equals the completion total because the API
        does not split completion_tokens between natural language text and tool JSON.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        lines = [
            (
                'data: {"id": "chatcmpl-3", "choices": [{"delta": '
                '{"content": "Some text"}}], "usage": {}}'
            ),
            (
                'data: {"choices": [{"delta": {"tool_calls": '
                '[{"index": 0, "id": "call_x", "type": "function", '
                '"function": {"name": "fn", "arguments": "{}"}}]}}], '
                '"usage": {"prompt_tokens": 2, "completion_tokens": 8}}'
            ),
            "data: [DONE]",
        ]

        for line in lines:
            result = instance.add_streaming_line(line)
            if result is None:
                break

        response = instance.compile_streaming(generation_request, arguments)

        assert response.text == "Some text"
        assert response.output_metrics.tool_call_tokens is None
        assert response.output_metrics.mixed_content_tool_tokens == 8
        assert response.output_metrics.tool_call_count == 1

    @pytest.mark.sanity
    def test_streaming_no_tool_calls_unchanged(
        self, valid_instances, generation_request
    ):
        """
        Test that normal text streaming is unaffected by tool call support.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        lines = [
            (
                'data: {"id": "chatcmpl-4", '
                '"choices": [{"delta": {"content": "Hi"}}], '
                '"usage": {}}'
            ),
            (
                'data: {"choices": [{"delta": {"content": " there"}}], '
                '"usage": {"prompt_tokens": 3, "completion_tokens": 2}}'
            ),
            "data: [DONE]",
        ]

        for line in lines:
            result = instance.add_streaming_line(line)
            if result is None:
                break

        response = instance.compile_streaming(generation_request, arguments)

        assert response.text == "Hi there"
        assert response.input_metrics.text_tokens == 3
        assert response.output_metrics.text_tokens == 2
        assert response.output_metrics.tool_call_tokens is None
        assert response.output_metrics.mixed_content_tool_tokens is None
        assert response.output_metrics.tool_call_count is None

    @pytest.mark.sanity
    def test_format_strips_tool_choice_without_tools(self, valid_instances):
        """
        Test that tool_choice from extras is stripped when no tools are present
        in the request body.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        data = GenerationRequest(
            columns={"text_column": ["test prompt"]},
            turn_type="standard",
        )

        result = instance.format(
            data,
            extras=GenerationRequestArguments(body={"tool_choice": "required"}),
        )

        assert "tool_choice" not in result.body
        assert "tools" not in result.body


class TestChatCompletionsRequestHandlerMultiturn:
    """Test cases for ChatCompletionsRequestHandler multiturn support.

    ### WRITTEN BY AI ###
    """

    @pytest.fixture
    def valid_instances(self):
        """Create instance of ChatCompletionsRequestHandler.

        ### WRITTEN BY AI ###
        """
        return ChatCompletionsRequestHandler()

    @pytest.mark.smoke
    def test_chat_format_with_empty_history(self, valid_instances):
        """Test format with empty history creates single user message.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        data = GenerationRequest(
            columns={"text_column": ["Hello"]},
        )

        result = instance.format(data, history=[])

        messages = result.body["messages"]
        assert len(messages) == 1
        assert messages[0]["role"] == "user"

    @pytest.mark.sanity
    def test_chat_format_with_single_turn_history(self, valid_instances):
        """Test format with single turn creates user/assistant/user sequence.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances

        # Previous turn
        prev_request = GenerationRequest(
            columns={"text_column": ["What is 2+2?"]},
        )
        prev_response = GenerationResponse(
            request_id="prev", request_args=None, text="The answer is 4"
        )

        # Current turn
        data = GenerationRequest(
            columns={"text_column": ["What is 3+3?"]},
        )

        result = instance.format(data, history=[(prev_request, prev_response)])

        messages = result.body["messages"]
        # Should have: user (prev) + assistant (prev response) + user (current)
        assert len(messages) == 3
        assert messages[0]["role"] == "user"
        assert messages[1]["role"] == "assistant"
        assert messages[1]["content"] == "The answer is 4"
        assert messages[2]["role"] == "user"

    @pytest.mark.regression
    def test_content_extras_apply_to_history_and_current_turn(self, valid_instances):
        """Content extras are applied consistently across conversation turns.

        ## WRITTEN BY AI ##
        """
        prev_request = GenerationRequest(columns={"text_column": ["Previous"]})
        prev_response = GenerationResponse(
            request_id="prev",
            request_args=None,
            text="Previous response",
        )
        data = GenerationRequest(columns={"text_column": ["Current"]})

        result = valid_instances.format(
            data,
            history=[(prev_request, prev_response)],
            extras=GenerationRequestArguments(content={"priority": 3}),
        )

        messages = result.body["messages"]
        assert messages[0]["content"][0]["priority"] == 3
        assert messages[2]["content"][0]["priority"] == 3

    @pytest.mark.sanity
    def test_chat_format_with_multi_turn_history(self, valid_instances):
        """Test format with multiple turns alternates user/assistant.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances

        # Build history with 3 turns
        history = [
            (
                GenerationRequest(columns={"text_column": ["Question 1"]}),
                GenerationResponse(request_id="r1", request_args=None, text="Answer 1"),
            ),
            (
                GenerationRequest(columns={"text_column": ["Question 2"]}),
                GenerationResponse(request_id="r2", request_args=None, text="Answer 2"),
            ),
            (
                GenerationRequest(columns={"text_column": ["Question 3"]}),
                GenerationResponse(request_id="r3", request_args=None, text="Answer 3"),
            ),
        ]

        # Current turn
        data = GenerationRequest(
            columns={"text_column": ["Question 4"]},
        )

        result = instance.format(data, history=history)

        messages = result.body["messages"]
        # Should have: 3 * (user + assistant) + current user = 7 messages
        assert len(messages) == 7

        # Check alternating pattern
        for i in range(0, 6, 2):
            assert messages[i]["role"] == "user"
            assert messages[i + 1]["role"] == "assistant"
        assert messages[6]["role"] == "user"

        # Check content
        assert messages[1]["content"] == "Answer 1"
        assert messages[3]["content"] == "Answer 2"
        assert messages[5]["content"] == "Answer 3"

    @pytest.mark.sanity
    def test_chat_format_with_system_prefix_and_history(self, valid_instances):
        """Test format with prefix (system) and history maintains order.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances

        # Previous turn
        prev_request = GenerationRequest(
            columns={"text_column": ["Hello"]},
        )
        prev_response = GenerationResponse(
            request_id="prev", request_args=None, text="Hi there!"
        )

        # Current turn with system prefix
        data = GenerationRequest(
            columns={
                "prefix_column": ["You are a helpful assistant."],
                "text_column": ["How are you?"],
            },
        )

        result = instance.format(data, history=[(prev_request, prev_response)])

        messages = result.body["messages"]
        # Should have: user (prev) + assistant (prev) + system + user (current)
        # (History is added first, then system prefix, then current user)
        assert len(messages) == 4
        assert messages[0]["role"] == "user"
        assert messages[1]["role"] == "assistant"
        assert messages[1]["content"] == "Hi there!"
        assert messages[2]["role"] == "system"
        assert messages[2]["content"] == "You are a helpful assistant."
        assert messages[3]["role"] == "user"

    @pytest.mark.regression
    def test_chat_format_multimodal_with_history(self, valid_instances):
        """Test format with multimodal content (images) and history.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances

        # Previous turn with image
        prev_request = GenerationRequest(
            columns={
                "text_column": ["Describe this"],
                "image_column": [{"image": "https://example.com/img1.jpg"}],
            },
        )
        prev_response = GenerationResponse(
            request_id="prev", request_args=None, text="It's a cat"
        )

        # Current turn with different image
        data = GenerationRequest(
            columns={
                "text_column": ["And this one?"],
                "image_column": [{"image": "https://example.com/img2.jpg"}],
            },
        )

        result = instance.format(data, history=[(prev_request, prev_response)])

        messages = result.body["messages"]
        # Should have: user (prev with image) + assistant + user (current with image)
        assert len(messages) == 3

        # Check first user message has both text and image
        assert messages[0]["role"] == "user"
        assert isinstance(messages[0]["content"], list)
        assert any(item["type"] == "text" for item in messages[0]["content"])
        assert any(item["type"] == "image_url" for item in messages[0]["content"])

        # Check assistant message
        assert messages[1]["role"] == "assistant"
        assert messages[1]["content"] == "It's a cat"

        # Check second user message has both text and image
        assert messages[2]["role"] == "user"
        assert isinstance(messages[2]["content"], list)
        assert any(item["type"] == "text" for item in messages[2]["content"])
        assert any(item["type"] == "image_url" for item in messages[2]["content"])


class TestEnsureChatCompletionsTool:
    """Tests for ChatCompletionsRequestHandler._ensure_tool_format normalizer.

    ## WRITTEN BY AI ##
    """

    @pytest.mark.smoke
    def test_passthrough_native_format(self):
        """
        Chat Completions-format tools are returned unchanged.

        ## WRITTEN BY AI ##
        """
        tool = {
            "type": "function",
            "function": {"name": "fn", "description": "d", "parameters": {}},
        }
        assert ChatCompletionsRequestHandler._ensure_tool_format(tool) == tool

    @pytest.mark.smoke
    def test_converts_responses_format(self):
        """
        Responses API-format tools are wrapped into the nested ``function`` structure.

        ## WRITTEN BY AI ##
        """
        responses_tool = {
            "type": "function",
            "name": "fn",
            "description": "d",
            "parameters": {"type": "object"},
            "strict": True,
        }
        expected = {
            "type": "function",
            "function": {
                "name": "fn",
                "description": "d",
                "parameters": {"type": "object"},
                "strict": True,
            },
        }
        result = ChatCompletionsRequestHandler._ensure_tool_format(responses_tool)
        assert result == expected

    @pytest.mark.sanity
    def test_partial_fields(self):
        """
        Only fields present in the source tool are carried over.

        ## WRITTEN BY AI ##
        """
        responses_tool = {"type": "function", "name": "fn"}
        result = ChatCompletionsRequestHandler._ensure_tool_format(responses_tool)
        assert result == {"type": "function", "function": {"name": "fn"}}


class TestChatCompletionsToolChoiceOverride:
    """Verify tool_choice is overridden to 'none' on non-tool-call turns.

    ## WRITTEN BY AI ##
    """

    @pytest.fixture
    def handler(self):
        """
        ## WRITTEN BY AI ##
        """
        return ChatCompletionsRequestHandler()

    @pytest.mark.smoke
    def test_tool_choice_none_when_expects_false(self, handler):
        """When turn_type='standard' and tools come from dataset, tool_choice='none'.

        ## WRITTEN BY AI ##
        """
        tools = [{"type": "function", "function": {"name": "fn"}}]
        data = GenerationRequest(
            columns={
                "text_column": ["test"],
                "tools_column": [json.dumps(tools)],
            },
            turn_type="standard",
        )
        extras = GenerationRequestArguments(body={"tool_choice": "required"})
        result = handler.format(data, extras=extras)

        assert result.body["tool_choice"] == "none"

    @pytest.mark.smoke
    def test_tool_choice_preserved_when_expects_true(self, handler):
        """When turn_type='client_tool_call', the configured tool_choice is kept.

        ## WRITTEN BY AI ##
        """
        tools = [{"type": "function", "function": {"name": "fn"}}]
        data = GenerationRequest(
            columns={
                "text_column": ["test"],
                "tools_column": [json.dumps(tools)],
            },
            turn_type="client_tool_call",
        )
        extras = GenerationRequestArguments(body={"tool_choice": "required"})
        result = handler.format(data, extras=extras)

        assert result.body["tool_choice"] == "required"

    @pytest.mark.sanity
    def test_auto_tool_choice_preserved_when_expects_true(self, handler):
        """When turn_type='client_tool_call' with auto mode, tool_choice stays 'auto'.

        ## WRITTEN BY AI ##
        """
        tools = [{"type": "function", "function": {"name": "fn"}}]
        data = GenerationRequest(
            columns={
                "text_column": ["test"],
                "tools_column": [json.dumps(tools)],
            },
            turn_type="client_tool_call",
        )
        extras = GenerationRequestArguments(body={"tool_choice": "auto"})
        result = handler.format(data, extras=extras)

        assert result.body["tool_choice"] == "auto"

    @pytest.mark.sanity
    def test_tool_choice_column_auto(self, handler):
        """tool_choice_column sets tool_choice when extras do not.

        ## WRITTEN BY AI ##
        """
        tools = [{"type": "function", "function": {"name": "fn"}}]
        data = GenerationRequest(
            columns={
                "text_column": ["test"],
                "tools_column": [json.dumps(tools)],
                "tool_choice_column": ["auto"],
            },
            turn_type="client_tool_call",
        )
        result = handler.format(data)

        assert result.body["tool_choice"] == "auto"

    @pytest.mark.sanity
    def test_tool_choice_column_required(self, handler):
        """tool_choice_column required is the default dataset override.

        ## WRITTEN BY AI ##
        """
        tools = [{"type": "function", "function": {"name": "fn"}}]
        data = GenerationRequest(
            columns={
                "text_column": ["test"],
                "tools_column": [json.dumps(tools)],
                "tool_choice_column": ["required"],
            },
            turn_type="client_tool_call",
        )
        result = handler.format(data)

        assert result.body["tool_choice"] == "required"

    @pytest.mark.sanity
    def test_tool_choice_column_invalid_raises(self, handler):
        """Invalid tool_choice_column values raise instead of defaulting.

        ## WRITTEN BY AI ##
        """
        tools = [{"type": "function", "function": {"name": "fn"}}]
        data = GenerationRequest(
            columns={
                "text_column": ["test"],
                "tools_column": [json.dumps(tools)],
                "tool_choice_column": ["none"],
            },
            turn_type="client_tool_call",
        )

        with pytest.raises(
            ValueError,
            match="Unsupported tool_choice_column value 'none'",
        ):
            handler.format(data)

    @pytest.mark.sanity
    def test_no_override_without_tools(self, handler):
        """Without tools in body, no tool_choice override happens.

        ## WRITTEN BY AI ##
        """
        data = GenerationRequest(
            columns={"text_column": ["test"]},
            turn_type="standard",
        )
        result = handler.format(data)

        assert "tool_choice" not in result.body

    @pytest.mark.sanity
    def test_per_request_tools_deserialized_from_json(self, handler):
        """JSON-serialized tools from synthetic data are deserialized.

        ## WRITTEN BY AI ##
        """
        tools = [{"type": "function", "function": {"name": "get_data"}}]
        data = GenerationRequest(
            columns={
                "text_column": ["test"],
                "tools_column": [json.dumps(tools)],
            },
            turn_type="client_tool_call",
        )
        result = handler.format(data)

        assert result.body["tools"] == tools

    @pytest.mark.smoke
    def test_no_token_limits_on_tool_call_turn(self, handler):
        """On tool-call turns, ignore_eos, stop, max_completion_tokens, and
        max_tokens are all absent.

        ## WRITTEN BY AI ##
        """
        tools = [{"type": "function", "function": {"name": "fn"}}]
        data = GenerationRequest(
            columns={
                "text_column": ["test"],
                "tools_column": [json.dumps(tools)],
            },
            turn_type="client_tool_call",
            output_metrics=UsageMetrics(text_tokens=50),
        )
        result = handler.format(data)

        assert "ignore_eos" not in result.body
        assert "stop" not in result.body
        assert "max_completion_tokens" not in result.body
        assert "max_tokens" not in result.body

    @pytest.mark.sanity
    def test_finalizer_to_format_no_token_limits_on_tool_call_turn(self, handler):
        """The finalizer moves output_metrics to the injection turn so the
        handler applies no token limits to the tool call turn and correct
        limits to the injection turn.

        ## WRITTEN BY AI ##
        """
        finalizer = GenerativeRequestFinalizer(GenerativeRequestFinalizerArgs())
        items = [
            {
                "text_column": ["call the tool"],
                "tools_column": [
                    json.dumps([{"type": "function", "function": {"name": "fn"}}])
                ],
                "output_tokens_count_column": [100],
            },
        ]
        rows = finalizer(items)
        assert isinstance(rows, GenerativeConversationGraph)

        def _sort_key(nid: str) -> tuple[int, int]:
            # turn_0 before turn_0_injection before turn_1
            if nid.endswith("_injection"):
                base = nid[: -len("_injection")]
                return (int(base.rsplit("_", 1)[-1]), 1)
            return (int(nid.rsplit("_", 1)[-1]), 0)

        requests = [
            rows.nodes[nid].request for nid in sorted(rows.nodes, key=_sort_key)
        ]

        assert len(requests) == 2
        tool_call_req, injection_req = requests

        # Tool call turn: no token limits
        tc_result = handler.format(tool_call_req)
        assert "max_completion_tokens" not in tc_result.body
        assert "max_tokens" not in tc_result.body
        assert "ignore_eos" not in tc_result.body
        assert "stop" not in tc_result.body

        prior_response = GenerationResponse(
            request_id="r1",
            request_args="{}",
            tool_calls=[
                ToolCall(
                    id="call_1",
                    function=ToolCallFunction(name="fn", arguments="{}"),
                )
            ],
        )
        # Injection turn: token limits applied from output_metrics
        inj_result = handler.format(
            injection_req, history=[(tool_call_req, prior_response)]
        )
        assert inj_result.body["max_completion_tokens"] == 100
        assert inj_result.body["ignore_eos"] is True
        assert inj_result.body["stop"] is None

    @pytest.mark.smoke
    def test_max_completion_tokens_kept_on_plain_text_turn(self, handler):
        """On the final plain-text turn, max_completion_tokens is preserved.

        ## WRITTEN BY AI ##
        """
        tools = [{"type": "function", "function": {"name": "fn"}}]
        data = GenerationRequest(
            columns={
                "text_column": ["test"],
                "tools_column": [json.dumps(tools)],
            },
            turn_type="standard",
            output_metrics=UsageMetrics(text_tokens=100),
        )
        result = handler.format(data)

        assert result.body["max_completion_tokens"] == 100

    @pytest.mark.smoke
    def test_injection_with_tools_keeps_tool_choice_required(self, handler):
        """Injection plus tools_column keeps tool_choice=required and drops ignore_eos.

        ## WRITTEN BY AI ##
        """
        tools = [{"type": "function", "function": {"name": "fn"}}]
        prior = GenerationRequest(
            columns={"text_column": ["ask"]},
            turn_type="client_tool_call",
        )
        prior_response = GenerationResponse(
            request_id="r1",
            request_args="{}",
            tool_calls=[
                ToolCall(
                    id="call_1",
                    function=ToolCallFunction(name="fn", arguments="{}"),
                )
            ],
        )
        data = GenerationRequest(
            columns={
                "tools_column": [json.dumps(tools)],
                "tool_response_column": ['{"status": "ok"}'],
            },
            turn_type="tool_response_injection",
            output_metrics=UsageMetrics(text_tokens=50),
        )
        result = handler.format(data, history=[(prior, prior_response)])

        assert result.body["tool_choice"] == "required"
        assert "ignore_eos" not in result.body
        assert "stop" not in result.body
        assert "max_completion_tokens" not in result.body

    @pytest.mark.smoke
    def test_injection_without_tools_forces_tool_choice_none(self, handler):
        """Injection without tools_column still forces tool_choice=none.

        ## WRITTEN BY AI ##
        """
        tools = [{"type": "function", "function": {"name": "fn"}}]
        prior = GenerationRequest(
            columns={"text_column": ["ask"]},
            turn_type="client_tool_call",
        )
        prior_response = GenerationResponse(
            request_id="r1",
            request_args="{}",
            tool_calls=[
                ToolCall(
                    id="call_1",
                    function=ToolCallFunction(name="fn", arguments="{}"),
                )
            ],
        )
        data = GenerationRequest(
            columns={"tool_response_column": ['{"status": "ok"}']},
            turn_type="tool_response_injection",
            output_metrics=UsageMetrics(text_tokens=50),
        )
        result = handler.format(
            data,
            history=[(prior, prior_response)],
            extras=GenerationRequestArguments(body={"tools": tools}),
        )

        assert result.body["tool_choice"] == "none"
        assert result.body["ignore_eos"] is True


class TestChatCompletionsToolResponseColumn:
    """Verify chat completions handler uses tool_response_column from the
    injection turn, with tool_call_ids sourced from the preceding response.

    ## WRITTEN BY AI ##
    """

    @pytest.fixture
    def handler(self):
        """
        ## WRITTEN BY AI ##
        """
        return ChatCompletionsRequestHandler()

    @pytest.mark.smoke
    def test_uses_tool_response_from_injection_column(self, handler):
        """Tool response content from injection turn's tool_response_column
        is used in history replay.

        ## WRITTEN BY AI ##
        """
        tools = [{"type": "function", "function": {"name": "fn"}}]
        tool_call_request = GenerationRequest(
            columns={
                "text_column": ["call the tool"],
                "tools_column": [json.dumps(tools)],
            },
            turn_type="client_tool_call",
        )
        tool_call_response = MagicMock(spec=GenerationResponse)
        tool_call_response.tool_calls = [
            ToolCall(id="call_1", function=ToolCallFunction(name="fn"))
        ]
        tool_call_response.text = None
        tool_call_response.reasoning_text = None
        tool_call_response.output_media = None

        injection_request = GenerationRequest(
            columns={"tool_response_column": ['{"result": "custom data"}']},
            turn_type="tool_response_injection",
        )
        injection_response = MagicMock(spec=GenerationResponse)
        injection_response.tool_calls = None
        injection_response.text = "The tool returned custom data."
        injection_response.reasoning_text = None
        injection_response.output_media = None

        current_request = GenerationRequest(
            columns={"text_column": ["now respond"]},
            turn_type="standard",
        )

        result = handler.format(
            current_request,
            history=[
                (tool_call_request, tool_call_response),
                (injection_request, injection_response),
            ],
        )

        tool_messages = [m for m in result.body["messages"] if m.get("role") == "tool"]
        assert len(tool_messages) == 1
        assert tool_messages[0]["content"] == '{"result": "custom data"}'
        assert tool_messages[0]["tool_call_id"] == "call_1"

    @pytest.mark.sanity
    def test_falls_back_to_default_without_column(self, handler):
        """Without tool_response_column, the default placeholder is used.

        ## WRITTEN BY AI ##
        """
        tools = [{"type": "function", "function": {"name": "fn"}}]
        tool_call_request = GenerationRequest(
            columns={
                "text_column": ["call the tool"],
                "tools_column": [json.dumps(tools)],
            },
            turn_type="client_tool_call",
        )
        tool_call_response = MagicMock(spec=GenerationResponse)
        tool_call_response.tool_calls = [
            ToolCall(id="call_1", function=ToolCallFunction(name="fn"))
        ]
        tool_call_response.text = None
        tool_call_response.reasoning_text = None
        tool_call_response.output_media = None

        injection_request = GenerationRequest(
            columns={},
            turn_type="tool_response_injection",
        )
        injection_response = MagicMock(spec=GenerationResponse)
        injection_response.tool_calls = None
        injection_response.text = "Ok."
        injection_response.reasoning_text = None
        injection_response.output_media = None

        current_request = GenerationRequest(
            columns={"text_column": ["now respond"]},
            turn_type="standard",
        )

        result = handler.format(
            current_request,
            history=[
                (tool_call_request, tool_call_response),
                (injection_request, injection_response),
            ],
        )

        tool_messages = [m for m in result.body["messages"] if m.get("role") == "tool"]
        assert len(tool_messages) == 1
        assert tool_messages[0]["content"] == settings.default_synthetic_tool_response

    @pytest.mark.sanity
    def test_bytes_tool_response_decoded(self, handler):
        """Tool response content stored as bytes (from orjson) is decoded to str.

        ## WRITTEN BY AI ##
        """
        tools = [{"type": "function", "function": {"name": "fn"}}]
        tool_call_request = GenerationRequest(
            columns={
                "text_column": ["call the tool"],
                "tools_column": [json.dumps(tools)],
            },
            turn_type="client_tool_call",
        )
        tool_call_response = MagicMock(spec=GenerationResponse)
        tool_call_response.tool_calls = [
            ToolCall(id="call_1", function=ToolCallFunction(name="fn"))
        ]
        tool_call_response.text = None
        tool_call_response.reasoning_text = None
        tool_call_response.output_media = None

        injection_request = GenerationRequest(
            columns={"tool_response_column": [b'{"result": "bytes data"}']},
            turn_type="tool_response_injection",
        )
        injection_response = MagicMock(spec=GenerationResponse)
        injection_response.tool_calls = None
        injection_response.text = "Done."
        injection_response.reasoning_text = None
        injection_response.output_media = None

        current_request = GenerationRequest(
            columns={"text_column": ["now respond"]},
            turn_type="standard",
        )

        result = handler.format(
            current_request,
            history=[
                (tool_call_request, tool_call_response),
                (injection_request, injection_response),
            ],
        )

        tool_messages = [m for m in result.body["messages"] if m.get("role") == "tool"]
        assert len(tool_messages) == 1
        assert tool_messages[0]["content"] == '{"result": "bytes data"}'
        assert isinstance(tool_messages[0]["content"], str)


class TestChatCompletionsInjectionTurnFormat:
    """Verify ChatCompletionsRequestHandler formats injection turns correctly
    as the current turn and in history replay.

    ## WRITTEN BY AI ##
    """

    @pytest.fixture
    def handler(self):
        """
        ## WRITTEN BY AI ##
        """
        return ChatCompletionsRequestHandler()

    @pytest.mark.smoke
    def test_injection_turn_as_current_turn(self, handler):
        """Injection turn as current turn: tool response messages, no user content.

        ## WRITTEN BY AI ##
        """
        tool_req = GenerationRequest(
            columns={"text_column": ["ask"]},
            turn_type="client_tool_call",
        )
        tool_resp = GenerationResponse(
            request_id="r1",
            request_args="{}",
            tool_calls=[
                ToolCall(
                    id="call_1",
                    function=ToolCallFunction(name="get_data", arguments="{}"),
                )
            ],
        )

        injection = GenerationRequest(
            columns={"tool_response_column": ['{"data": 42}']},
            turn_type="tool_response_injection",
        )

        result = handler.format(injection, history=[(tool_req, tool_resp)])

        messages = result.body["messages"]
        user_msgs = [m for m in messages if m.get("role") == "user"]
        tool_msgs = [m for m in messages if m.get("role") == "tool"]
        assert len(user_msgs) == 1  # from history
        assert len(tool_msgs) == 1
        assert tool_msgs[0]["tool_call_id"] == "call_1"
        assert tool_msgs[0]["content"] == '{"data": 42}'

    @pytest.mark.smoke
    def test_consecutive_tool_turns_in_history(self, handler):
        """Consecutive tool turns each produce their own injection turn pair.

        ## WRITTEN BY AI ##
        """
        tc1_req = GenerationRequest(
            columns={"text_column": ["q1"]}, turn_type="client_tool_call"
        )
        tc1_resp = GenerationResponse(
            request_id="r1",
            request_args="{}",
            tool_calls=[
                ToolCall(id="c1", function=ToolCallFunction(name="fn1", arguments="{}"))
            ],
        )
        inj1_req = GenerationRequest(
            columns={"tool_response_column": ['{"r": 1}']},
            turn_type="tool_response_injection",
        )
        inj1_resp = GenerationResponse(
            request_id="r2", request_args="{}", text="Result 1."
        )
        tc2_req = GenerationRequest(
            columns={"text_column": ["q2"]}, turn_type="client_tool_call"
        )
        tc2_resp = GenerationResponse(
            request_id="r3",
            request_args="{}",
            tool_calls=[
                ToolCall(id="c2", function=ToolCallFunction(name="fn2", arguments="{}"))
            ],
        )
        inj2_req = GenerationRequest(
            columns={"tool_response_column": ['{"r": 2}']},
            turn_type="tool_response_injection",
        )
        inj2_resp = GenerationResponse(
            request_id="r4", request_args="{}", text="Result 2."
        )

        current = GenerationRequest(
            columns={"text_column": ["final question"]},
        )
        result = handler.format(
            current,
            history=[
                (tc1_req, tc1_resp),
                (inj1_req, inj1_resp),
                (tc2_req, tc2_resp),
                (inj2_req, inj2_resp),
            ],
        )

        messages = result.body["messages"]
        tool_msgs = [m for m in messages if m.get("role") == "tool"]
        assert len(tool_msgs) == 2
        assert tool_msgs[0]["tool_call_id"] == "c1"
        assert tool_msgs[0]["content"] == '{"r": 1}'
        assert tool_msgs[1]["tool_call_id"] == "c2"
        assert tool_msgs[1]["content"] == '{"r": 2}'

        assistant_msgs = [m for m in messages if m.get("role") == "assistant"]
        assert len(assistant_msgs) == 4  # 2 tool_call + 2 injection text

    @pytest.mark.sanity
    def test_injection_with_no_prior_tool_calls(self, handler):
        """Injection turn with no prior tool_calls produces no tool messages.

        ## WRITTEN BY AI ##
        """
        prev_req = GenerationRequest(
            columns={"text_column": ["normal"]},
        )
        prev_resp = GenerationResponse(
            request_id="r1", request_args="{}", text="response"
        )

        injection = GenerationRequest(
            columns={},
            turn_type="tool_response_injection",
        )

        result = handler.format(injection, history=[(prev_req, prev_resp)])

        messages = result.body["messages"]
        tool_msgs = [m for m in messages if m.get("role") == "tool"]
        assert len(tool_msgs) == 0

    @pytest.mark.regression
    @pytest.mark.parametrize(
        ("text", "reasoning", "multiturn_reasoning", "expected_content"),
        [
            (None, None, False, None),
            ("Checking London.", None, False, "Checking London."),
            (
                "Checking London.",
                "Need London too.",
                True,
                "<think>Need London too.</think>Checking London.",
            ),
            (None, "Need London too.", True, "<think>Need London too.</think>"),
        ],
    )
    def test_multi_step_injection_preserves_tool_calls_in_history(
        self,
        handler,
        text,
        reasoning,
        multiturn_reasoning,
        expected_content,
    ):
        """An injection turn that returns follow-up tool calls preserves them in
        history so the subsequent tool message stays paired with an assistant
        tool_calls message.

        ## WRITTEN BY AI ##
        """
        tools = [{"type": "function", "function": {"name": "get_weather"}}]
        tc1_req = GenerationRequest(
            columns={"text_column": ["Weather in Paris and London?"]},
            turn_type="client_tool_call",
        )
        tc1_resp = GenerationResponse(
            request_id="r1",
            request_args="{}",
            tool_calls=[
                ToolCall(
                    id="call_1",
                    function=ToolCallFunction(
                        name="get_weather", arguments='{"city": "Paris"}'
                    ),
                )
            ],
        )
        inj1_req = GenerationRequest(
            columns={
                "tool_response_column": ["rainy, 57F"],
                "tools_column": [tools],
            },
            turn_type="tool_response_injection",
        )
        inj1_resp = GenerationResponse(
            request_id="r2",
            request_args="{}",
            text=text,
            reasoning_text=reasoning,
            tool_calls=[
                ToolCall(
                    id="call_2",
                    function=ToolCallFunction(
                        name="get_weather", arguments='{"city": "London"}'
                    ),
                )
            ],
        )
        inj2_req = GenerationRequest(
            columns={"tool_response_column": ["sunny, 70F"]},
            turn_type="tool_response_injection",
        )

        result = handler.format(
            inj2_req,
            history=[(tc1_req, tc1_resp), (inj1_req, inj1_resp)],
            multiturn_reasoning=multiturn_reasoning,
        )

        messages = result.body["messages"]
        assert [m["role"] for m in messages] == [
            "user",
            "assistant",
            "tool",
            "assistant",
            "tool",
        ]
        assert messages[1]["tool_calls"][0]["id"] == "call_1"
        assert messages[2]["tool_call_id"] == "call_1"
        assert messages[2]["content"] == "rainy, 57F"
        assert messages[3]["content"] == expected_content
        assert messages[3]["tool_calls"][0]["id"] == "call_2"
        assert messages[3]["tool_calls"][0]["function"]["name"] == "get_weather"
        assert messages[3]["tool_calls"][0]["function"]["arguments"] == (
            '{"city": "London"}'
        )
        assert messages[4]["tool_call_id"] == "call_2"
        assert messages[4]["content"] == "sunny, 70F"

    @pytest.mark.regression
    def test_injection_reasoning_only_response_in_history(self, handler):
        """An injection turn with reasoning_text and no text preserves wrapped
        reasoning when multiturn_reasoning is enabled.

        ## WRITTEN BY AI ##
        """
        tc_req = GenerationRequest(
            columns={"text_column": ["ask"]},
            turn_type="client_tool_call",
        )
        tc_resp = GenerationResponse(
            request_id="r1",
            request_args="{}",
            tool_calls=[
                ToolCall(
                    id="call_1",
                    function=ToolCallFunction(name="get_data", arguments="{}"),
                )
            ],
        )
        inj_req = GenerationRequest(
            columns={"tool_response_column": ['{"ok": true}']},
            turn_type="tool_response_injection",
        )
        inj_resp = GenerationResponse(
            request_id="r2",
            request_args="{}",
            text=None,
            reasoning_text="Done thinking.",
        )
        follow_up = GenerationRequest(columns={"text_column": ["next"]})

        result = handler.format(
            follow_up,
            history=[(tc_req, tc_resp), (inj_req, inj_resp)],
            multiturn_reasoning=True,
        )

        messages = result.body["messages"]
        assert [m["role"] for m in messages] == [
            "user",
            "assistant",
            "tool",
            "assistant",
            "user",
        ]
        assert messages[3] == {
            "role": "assistant",
            "content": "<think>Done thinking.</think>",
        }


@pytest.mark.regression
def test_chat_stream_preserves_interleaved_partial_tool_arguments():
    """Preserve exact per-call arguments when a stream is compiled and resumed.

    ## WRITTEN BY AI ##
    """
    handler = ChatCompletionsRequestHandler()
    request = GenerationRequest(columns={"text_column": ["route this"]})
    arguments = handler.format(request)
    deltas = [
        {
            "index": 3,
            "id": "late",
            "function": {"name": "save", "arguments": '{"city":"'},
        },
        {
            "index": 1,
            "id": "early",
            "function": {"name": "count", "arguments": '{"n":'},
        },
        {"index": 3, "function": {"arguments": "Łódź"}},
    ]
    for delta in deltas:
        handler.add_streaming_line(
            "data: " + json.dumps({"choices": [{"delta": {"tool_calls": [delta]}}]})
        )

    partial = handler.compile_streaming(request, arguments)
    assert partial.tool_calls is not None
    assert [call.function.arguments for call in partial.tool_calls] == [
        '{"n":',
        '{"city":"Łódź',
    ]

    for delta in [
        {"index": 1, "function": {"arguments": "2}"}},
        {"index": 3, "function": {"arguments": '"}'}},
    ]:
        handler.add_streaming_line(
            "data: " + json.dumps({"choices": [{"delta": {"tool_calls": [delta]}}]})
        )
    response = handler.compile_streaming(request, arguments)
    assert response.tool_calls is not None
    assert [
        (call.id, call.function.name, call.function.arguments)
        for call in response.tool_calls
    ] == [
        ("early", "count", '{"n":2}'),
        ("late", "save", '{"city":"Łódź"}'),
    ]


class TestChatAudioOutput:
    """Regression coverage for audio emitted by chat completions."""

    @pytest.mark.regression
    @pytest.mark.parametrize(
        ("usage", "expected_total", "expected_unclassified", "expected_text"),
        [
            (
                {
                    "completion_tokens": 3,
                    "completion_tokens_details": {"completion_tokens": 0},
                },
                3,
                3,
                None,
            ),
            (
                {
                    "completion_tokens": 3,
                    "completion_tokens_details": {"audio_tokens": 0},
                },
                3,
                None,
                3,
            ),
            (
                {
                    "completion_tokens": 3,
                    "completion_tokens_details": {
                        "audio_tokens": 0,
                        "reasoning_tokens": 3,
                    },
                },
                3,
                None,
                3,
            ),
            (
                {
                    "completion_tokens": 3,
                    "completion_tokens_details": {
                        "audio_tokens": 1,
                        "reasoning_tokens": 2,
                    },
                },
                3,
                None,
                2,
            ),
            (
                {
                    "completion_tokens": 3,
                    "completion_tokens_details": {"audio_tokens": 3},
                },
                3,
                None,
                0,
            ),
            (
                {
                    "completion_tokens": 3,
                    "completion_tokens_details": {
                        "completion_tokens": 0,
                        "audio_tokens": 1,
                        "reasoning_tokens": 2,
                    },
                },
                3,
                None,
                2,
            ),
            (
                {
                    "completion_tokens": 3,
                    "completion_tokens_details": {"audio_tokens": 4},
                },
                4,
                None,
                None,
            ),
            (
                {
                    "completion_tokens": 3,
                    "completion_tokens_details": {
                        "completion_tokens": 0,
                        "audio_tokens": 4,
                    },
                },
                4,
                None,
                None,
            ),
            ({"prompt_tokens": 12}, None, None, None),
        ],
    )
    def test_aborted_audio_uses_original_total_only_without_breakdown(
        self, usage, expected_total, expected_unclassified, expected_text
    ):
        """Use the reported total only without a breakdown. ## WRITTEN BY AI ##"""
        handler = ChatCompletionsRequestHandler()
        request = GenerationRequest(columns={"text_column": ["Speak."]})
        arguments = handler.format(
            request,
            stream=True,
            extras=GenerationRequestArguments(body={"modalities": ["audio"]}),
        )
        audio = mock_wav(mock_pcm16(sample_rate=16000, seconds=0.1))
        events = [
            {
                "id": "audio-response",
                "modality": "audio",
                "choices": [
                    {"index": 0, "delta": {"content": base64.b64encode(audio).decode()}}
                ],
            },
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "abort"}]},
            {"choices": [], "usage": {"prompt_tokens": 12, **usage}},
        ]
        for event in events:
            handler.add_streaming_line(f"data: {json.dumps(event)}")
        handler.mark_stream_complete()
        response = handler.compile_streaming(request, arguments)
        assert response.response_id == "audio-response"
        assert response.input_metrics.total_tokens == 12
        assert response.output_metrics.total_tokens == expected_total
        assert (
            response.output_metrics.unclassified_total_tokens == expected_unclassified
        )
        assert response.output_metrics.text_tokens == expected_text
        details = usage.get("completion_tokens_details", {})
        assert response.output_metrics.audio_tokens == details.get("audio_tokens")
        assert response.output_metrics.reasoning_tokens == details.get(
            "reasoning_tokens"
        )
        info = RequestInfo(request_id=request.request_id, status="errored")
        stats = response.compile_stats(request, info)
        assert stats.output_tokens == expected_total
        with pytest.raises(StreamAbortedError, match="abort"):
            handler.post_validation(response)

    def test_non_streaming_audio_is_collected_from_single_choice(
        self, generation_request
    ):
        """Collect text and audio fields from one chat completion choice.

        :param generation_request: Basic generation request fixture.
        :return: None.
        ## WRITTEN BY AI ##
        """
        audio = mock_wav(mock_pcm16(sample_rate=16000, seconds=0.1))
        response = {
            "id": "chat-audio",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "Hello.",
                        "audio": {
                            "id": "audio-1",
                            "data": base64.b64encode(audio).decode("ascii"),
                            "transcript": "",
                        },
                    },
                    "audio_metadata": {
                        "format": "wav",
                        "sample_rate_hz": 16000,
                        "frame_count": 1600,
                        "channels": 1,
                    },
                }
            ],
            "usage": {
                "prompt_tokens": 4,
                "completion_tokens": 2,
                "total_tokens": 6,
            },
        }

        result = ChatCompletionsRequestHandler().compile_non_streaming(
            generation_request, GenerationRequestArguments(), response
        )

        assert result.text == "Hello."
        assert result.output_media is not None
        assert len(result.output_media) == 1
        assert result.output_media[0]["data"] == audio
        assert result.output_media[0]["choice_index"] == 0
        assert result.output_metrics.audio_samples == 1600
        assert result.output_metrics.audio_seconds == pytest.approx(0.1)
        assert result.output_metrics.audio_bytes == len(audio)
        assert result.use_request_output_metrics is True

    @pytest.mark.regression
    def test_chat_wav_rejects_truncated_data_chunk_with_metadata(
        self,
        generation_request,
    ):
        """Reject truncated chat WAV even when audio metadata is present.

        :param generation_request: Basic generation request fixture.
        :return: None.
        ## WRITTEN BY AI ##
        """
        pcm = mock_pcm16(sample_rate=16000, seconds=0.0625)
        complete_audio = mock_wav(pcm, sample_rate=16000)
        truncated_audio = complete_audio[: 44 + len(pcm) // 2]
        response = {
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "audio": {
                            "id": "audio-1",
                            "data": base64.b64encode(truncated_audio).decode("ascii"),
                            "format": "wav",
                        },
                    },
                    "audio_metadata": {
                        "format": "wav",
                        "sample_rate_hz": 16000,
                        "frame_count": 1000,
                        "channels": 1,
                    },
                }
            ],
            "usage": {},
        }

        with pytest.raises(ValueError, match="truncated WAV data chunk"):
            ChatCompletionsRequestHandler().compile_non_streaming(
                generation_request,
                GenerationRequestArguments(),
                response,
            )

    @pytest.mark.regression
    def test_audio_only_response_does_not_report_text_tokens(self, generation_request):
        """Do not treat audio-only chat completion usage as output text.

        :param generation_request: Basic generation request fixture.
        :return: None.
        ## WRITTEN BY AI ##
        """
        audio = mock_wav(mock_pcm16(sample_rate=16000, seconds=0.1))
        result = ChatCompletionsRequestHandler().compile_non_streaming(
            generation_request,
            GenerationRequestArguments(),
            {
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "audio": {
                                "data": base64.b64encode(audio).decode("ascii"),
                                "transcript": "",
                            },
                        },
                        "audio_metadata": {
                            "format": "wav",
                            "sample_rate_hz": 16000,
                            "frame_count": 1600,
                            "channels": 1,
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 4,
                    "completion_tokens": 2,
                    "total_tokens": 6,
                },
            },
        )

        assert result.text is None
        assert result.use_request_output_metrics is False
        assert result.output_metrics.text_tokens is None
        assert result.output_media[0]["data"] == audio

    def test_chat_packets_are_measured_without_joining_containers(self):
        """Sum independent WAV packets while preserving their valid headers.

        :return: None.
        ## WRITTEN BY AI ##
        """
        handler = ChatCompletionsRequestHandler()
        pcm = mock_pcm16(sample_rate=16000, seconds=0.1)
        packets = [
            {
                "modality": "audio",
                "data": mock_wav(pcm, sample_rate=16000),
                "format": "wav",
            }
            for _ in range(2)
        ]
        metrics = UsageMetrics()

        handler._augment_media_output_metrics(metrics, packets)

        assert metrics.audio_samples == 3200
        assert metrics.audio_seconds == pytest.approx(0.2)
        assert metrics.audio_bytes == sum(len(packet["data"]) for packet in packets)
        assert all(packet["data"].startswith(b"RIFF") for packet in packets)

    def test_chat_compressed_packet_uses_its_own_bytes(self):
        """Decode compressed packet bytes when metadata is unavailable.

        :return: None.
        ## WRITTEN BY AI ##
        """
        decoded = MagicMock()
        decoded.shape = (1, 2400)
        decoded.ndim = 2
        metrics = UsageMetrics()

        with patch(
            "guidellm.backends.openai.request_handlers.chat_completions.decode_audio_with_metadata",
            return_value=(decoded, 24000, 0.1),
        ) as decode:
            ChatCompletionsRequestHandler()._augment_media_output_metrics(
                metrics,
                [{"modality": "audio", "data": b"encoded-packet", "format": "flac"}],
            )

        decode.assert_called_once_with(b"encoded-packet")
        assert metrics.audio_samples == 2400
        assert metrics.audio_seconds == pytest.approx(0.1)

    @pytest.mark.regression
    def test_audio_usage_details_are_not_double_counted(self):
        """Separate input audio tokens from the total prompt count once.

        :return: None.
        ## WRITTEN BY AI ##
        """
        handler = ChatCompletionsRequestHandler()
        for details in (
            {"multimodal_tokens": {"audio": 60}},
            {"audio_tokens": 60},
            {"prompt_tokens": 40, "audio_tokens": 60},
        ):
            input_metrics, output_metrics = handler.extract_metrics(
                {"prompt_tokens": 100, "prompt_tokens_details": details}, "answer"
            )
            assert input_metrics.text_tokens == 40
            assert input_metrics.audio_tokens == 60
            assert input_metrics.total_tokens == 100
            assert output_metrics.text_tokens == 0

        input_metrics, output_metrics = AudioRequestHandler().extract_metrics(
            {"seconds": 3}, "transcribed words"
        )
        assert input_metrics.audio_seconds == 3
        assert input_metrics.audio_tokens is None
        assert output_metrics.text_tokens is None

    @pytest.mark.parametrize("transcript", [None, "Spoken response."])
    def test_audio_only_history_can_be_replayed(self, transcript):
        """Replay generated audio from transcript text or its encoded bytes.

        :param transcript: Optional transcript for the generated audio.
        :return: None.
        ## WRITTEN BY AI ##
        """
        handler = ChatCompletionsRequestHandler()
        request = GenerationRequest(columns={"text_column": ["Speak."]})
        audio = mock_wav(mock_pcm16())
        response = GenerationResponse(
            request_id=request.request_id,
            request_args=None,
            output_media=[
                {
                    "modality": "audio",
                    "data": audio,
                    "format": "wav",
                    "transcript": transcript,
                }
            ],
        )

        messages = handler._build_turn_messages(request, response, None)
        assistant = messages[-1]

        assert assistant["role"] == "assistant"
        if transcript is not None:
            assert assistant["content"] == transcript
        else:
            audio_part = assistant["content"][0]
            assert audio_part["type"] == "input_audio"
            assert base64.b64decode(audio_part["input_audio"]["data"]) == audio

    def test_audio_delta_does_not_increment_text_token_iterations(self):
        """Keep audio deltas distinct from text token timing.

        :return: None.
        ## WRITTEN BY AI ##
        """
        handler = ChatCompletionsRequestHandler()
        encoded = base64.b64encode(mock_wav(mock_pcm16())).decode("ascii")

        assert (
            handler.add_streaming_line(
                "data: "
                + json.dumps(
                    {
                        "modality": "audio",
                        "choices": [{"index": 0, "delta": {"content": encoded}}],
                    }
                )
            )
            == 0
        )
        assert handler.last_iteration_had_audio
        assert (
            handler.add_streaming_line(
                'data: {"choices":[{"index":0,"delta":{"content":"Text"}}]}'
            )
            == 1
        )
        assert not handler.last_iteration_had_audio
        assert handler.last_iteration_had_content

    def test_dedicated_delta_audio_object_is_parsed(self):
        """Parse audio carried in the dedicated chat delta.audio field.

        :return: None.
        ## WRITTEN BY AI ##
        """
        handler = ChatCompletionsRequestHandler()
        audio = mock_wav(mock_pcm16(sample_rate=16000, seconds=0.1))
        event = {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "audio": {
                            "id": "delta-audio",
                            "data": base64.b64encode(audio).decode("ascii"),
                            "transcript": "Speak.",
                        }
                    },
                    "audio_metadata": {
                        "format": "wav",
                        "sample_rate_hz": 16000,
                        "frame_count": 1600,
                        "channels": 1,
                    },
                }
            ]
        }

        assert handler.add_streaming_line("data: " + json.dumps(event)) == 0
        assert handler.last_iteration_had_audio
        handler.mark_stream_complete()
        result = handler.compile_streaming(
            GenerationRequest(columns={"text_column": ["Speak."]}),
            GenerationRequestArguments(),
        )

        assert result.output_media[0]["id"] == "delta-audio"
        assert result.output_media[0]["data"] == audio
        assert result.output_media[0]["transcript"] == "Speak."
        assert result.output_metrics.audio_seconds == pytest.approx(0.1)

    def test_metadata_only_delta_audio_is_ignored_without_modality(self):
        """Ignore an ID/expiry-only audio update without raising.

        :return: None.
        ## WRITTEN BY AI ##
        """
        handler = ChatCompletionsRequestHandler()
        event = {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "audio": {
                            "id": "delta-audio",
                            "expires_at": 1_700_000_000,
                        }
                    },
                }
            ]
        }

        assert handler.add_streaming_line("data: " + json.dumps(event)) == 0
        assert handler.streaming_media_packets == []

    def test_transcript_only_delta_audio_is_preserved(self):
        """Preserve transcript-only audio deltas and attach them to audio output.

        :return: None.
        ## WRITTEN BY AI ##
        """
        handler = ChatCompletionsRequestHandler()
        request = GenerationRequest(columns={"text_column": ["Prompt."]})
        arguments = GenerationRequestArguments()
        packet_one = mock_wav(mock_pcm16(sample_rate=16000, seconds=0.1))
        packet_two = mock_wav(mock_pcm16(sample_rate=16000, seconds=0.1))
        encoded_one = base64.b64encode(packet_one).decode("ascii")
        encoded_two = base64.b64encode(packet_two).decode("ascii")
        audio_metadata = {
            "format": "wav",
            "sample_rate_hz": 16000,
            "frame_count": 1600,
            "channels": 1,
        }
        events = [
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "audio": {
                                "id": "delta-audio",
                                "transcript": "Speak ",
                            }
                        },
                    }
                ]
            },
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {"audio": {"transcript": "now."}},
                    }
                ]
            },
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {"audio": {"data": encoded_one}},
                        "audio_metadata": audio_metadata,
                    }
                ]
            },
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {"audio": {"data": encoded_two}},
                        "audio_metadata": audio_metadata,
                    }
                ]
            },
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "audio": {
                                "id": "delta-audio",
                                "expires_at": 1_700_000_000,
                            }
                        },
                    }
                ]
            },
        ]

        for event in events:
            assert handler.add_streaming_line("data: " + json.dumps(event)) == 0

        handler.mark_stream_complete()
        response = handler.compile_streaming(request, arguments)

        assert response.text is None
        assert len(response.output_media) == 2
        assert response.output_media[0]["data"] == packet_one
        assert response.output_media[1]["data"] == packet_two
        assert response.output_media[0]["id"] == "delta-audio"
        assert response.output_media[0]["expires_at"] == 1_700_000_000
        assert response.output_media[0]["transcript"] == "Speak now."
        assert response.output_media[1].get("transcript") is None

        messages = handler._build_turn_messages(request, response, None)
        assert messages[-1]["content"] == "Speak now."

    def test_transcript_only_stream_without_audio_uses_response_text(self):
        """Use transcript deltas as response text when no audio packet arrives.

        :return: None.
        ## WRITTEN BY AI ##
        """
        handler = ChatCompletionsRequestHandler()
        request = GenerationRequest(columns={"text_column": ["Prompt."]})
        arguments = GenerationRequestArguments()
        events = [
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {"audio": {"transcript": "Speak "}},
                    }
                ]
            },
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {"audio": {"transcript": "now."}},
                    }
                ]
            },
        ]

        for event in events:
            assert handler.add_streaming_line("data: " + json.dumps(event)) == 0

        handler.mark_stream_complete()
        response = handler.compile_streaming(request, arguments)

        assert response.text == "Speak now."
        assert response.output_media is None

    def test_transcript_only_delta_does_not_duplicate_existing_text(self):
        """Keep ordinary streamed text when the audio transcript repeats it.

        :return: None.
        ## WRITTEN BY AI ##
        """
        handler = ChatCompletionsRequestHandler()
        request = GenerationRequest(columns={"text_column": ["Prompt."]})
        arguments = GenerationRequestArguments()
        events = [
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": "Speak now."},
                    }
                ]
            },
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {"audio": {"transcript": "Speak now."}},
                    }
                ]
            },
        ]

        assert handler.add_streaming_line("data: " + json.dumps(events[0])) == 1
        assert handler.add_streaming_line("data: " + json.dumps(events[1])) == 0

        handler.mark_stream_complete()
        response = handler.compile_streaming(request, arguments)

        assert response.text == "Speak now."
        assert response.output_media is None

    @pytest.mark.sanity
    def test_streamed_multimodal_from_single_choice_preserves_audio_metrics(self):
        """Collect streamed text and audio from the same chat choice.

        :return: None.
        ## WRITTEN BY AI ##
        """
        handler = ChatCompletionsRequestHandler()
        request = GenerationRequest(columns={"text_column": ["Prompt."]})
        arguments = GenerationRequestArguments()
        audio = mock_wav(mock_pcm16(sample_rate=16000, seconds=0.1))
        encoded_audio = base64.b64encode(audio).decode("ascii")
        audio_metadata = {
            "format": "wav",
            "sample_rate_hz": 16000,
            "frame_count": 1600,
            "channels": 1,
        }
        sse_payloads = [
            {
                "modality": "text",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": "Hello."},
                    }
                ],
            },
            {
                "modality": "audio",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": encoded_audio},
                        "audio_metadata": audio_metadata,
                    }
                ],
            },
        ]

        assert handler.add_streaming_line("data: " + json.dumps(sse_payloads[0])) == 1
        assert handler.add_streaming_line("data: " + json.dumps(sse_payloads[1])) == 0

        handler.mark_stream_complete()
        response = handler.compile_streaming(request, arguments)

        assert response.text == "Hello."
        assert response.output_media is not None
        assert len(response.output_media) == 1
        assert response.output_media[0]["data"] == audio
        assert response.output_media[0]["choice_index"] == 0
        assert response.output_metrics.audio_samples == 1600
        assert response.output_metrics.audio_seconds == pytest.approx(0.1)
        assert response.output_metrics.audio_bytes == len(audio)

    def test_streamed_audio_continuity_uses_packet_arrivals(self):
        """Measure playback continuity from ordered streamed packet timestamps.

        :return: None.
        ## WRITTEN BY AI ##
        """
        handler = ChatCompletionsRequestHandler()
        request: GenerationRequest = GenerationRequest(
            columns={"text_column": ["Speak."]}
        )
        arguments: GenerationRequestArguments = handler.format(
            request,
            stream=True,
            extras=GenerationRequestArguments(body={"modalities": ["audio"]}),
        )

        for arrival, frame_count in ((0.0, 1600), (0.05, 1600)):
            packet = mock_wav(mock_pcm16(sample_rate=16000, seconds=0.1))
            event = {
                "modality": "audio",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": base64.b64encode(packet).decode("ascii")},
                        "audio_metadata": {
                            "format": "wav",
                            "sample_rate_hz": 16000,
                            "frame_count": frame_count,
                            "channels": 1,
                        },
                    }
                ],
            }
            handler.set_streaming_arrival_time(arrival)
            handler.add_streaming_line("data: " + json.dumps(event))

        finish_event = {
            "choices": [
                {"index": 0, "delta": {}, "finish_reason": "stop"},
            ]
        }
        assert handler.add_streaming_line("data: " + json.dumps(finish_event)) == 0
        assert handler.add_streaming_line("data: [DONE]") is None
        handler.mark_stream_complete()

        result = handler.compile_streaming(request, arguments)
        handler.post_validation(result)

        assert result.output_metrics.audio_samples == 3200
        assert result.output_metrics.audio_underrun_seconds == 0
        assert result.output_metrics.audio_continuity_ok == 1
        assert len(result.output_media) == 2
        assert all(item["data"].startswith(b"RIFF") for item in result.output_media)

    @pytest.mark.regression
    @pytest.mark.parametrize(
        "terminal_events",
        [(), ("finish_reason",), ("done",)],
        ids=["neither-marker", "missing-done", "missing-finish-reason"],
    )
    def test_streamed_audio_rejects_incomplete_protocol(
        self, terminal_events: tuple[str, ...]
    ):
        """Reject audio streams missing either chat completion marker.

        :param terminal_events: Protocol markers present before transport EOF.
        :return: None.
        """
        handler: ChatCompletionsRequestHandler = ChatCompletionsRequestHandler()
        request: GenerationRequest = GenerationRequest(
            columns={"text_column": ["Speak."]}
        )
        arguments: GenerationRequestArguments = handler.format(
            request,
            stream=True,
            extras=GenerationRequestArguments(body={"modalities": ["audio"]}),
        )
        packet = mock_wav(mock_pcm16(sample_rate=16000, seconds=0.1))
        audio_event = {
            "modality": "audio",
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": base64.b64encode(packet).decode("ascii")},
                    "audio_metadata": {
                        "format": "wav",
                        "sample_rate_hz": 16000,
                        "frame_count": 1600,
                        "channels": 1,
                    },
                }
            ],
        }
        assert handler.add_streaming_line("data: " + json.dumps(audio_event)) == 0

        if "finish_reason" in terminal_events:
            finish_event = {
                "choices": [
                    {"index": 0, "delta": {}, "finish_reason": "stop"},
                ]
            }
            assert handler.add_streaming_line("data: " + json.dumps(finish_event)) == 0
        if "done" in terminal_events:
            assert handler.add_streaming_line("data: [DONE]") is None

        handler.mark_stream_complete()
        response = handler.compile_streaming(request, arguments)

        with pytest.raises(
            ValueError,
            match=r"both a choice finish_reason and the \[DONE\] marker",
        ):
            handler.post_validation(response)

    def test_audio_only_pcm_history_is_wrapped_as_wav(self):
        """Convert raw PCM into replayable WAV input for chat history.

        :return: None.
        ## WRITTEN BY AI ##
        """
        request = GenerationRequest(columns={"text_column": ["Speak."]})
        response = GenerationResponse(
            request_id=request.request_id,
            request_args=None,
            output_media=[
                {
                    "modality": "audio",
                    "data": b"\x00\x00" * 100,
                    "format": "pcm",
                    "sample_rate": 1000,
                    "channels": 1,
                }
            ],
        )

        messages = ChatCompletionsRequestHandler()._build_turn_messages(
            request, response, None
        )
        encoded_wav = messages[-1]["content"][0]["input_audio"]["data"]
        wav_bytes = base64.b64decode(encoded_wav)

        assert wav_bytes.startswith(b"RIFF")
        assert wav_bytes[8:12] == b"WAVE"

    def test_audio_only_pcm_history_requires_layout(self):
        """Reject replay of raw PCM when its rate and channel count are unknown.

        :return: None.
        ## WRITTEN BY AI ##
        """
        request = GenerationRequest(columns={"text_column": ["Speak."]})
        response = GenerationResponse(
            request_id=request.request_id,
            request_args=None,
            output_media=[{"modality": "audio", "data": b"\x00\x00", "format": "pcm"}],
        )

        with pytest.raises(ValueError, match="without sample rate and channels"):
            ChatCompletionsRequestHandler()._build_turn_messages(
                request, response, None
            )
