"""
Unit tests for OpenAI request handlers.

### WRITTEN BY AI ###
"""

from __future__ import annotations

import json
import json as stdlib_json

import pytest

from guidellm.backends.openai.request_handlers.request_handler import (
    OpenAIRequestHandler,
    OpenAIRequestHandlerFactory,
)
from guidellm.backends.openai.request_handlers.responses import ResponsesRequestHandler
from guidellm.schemas import (
    GenerationRequest,
    GenerationRequestArguments,
    GenerationResponse,
    ToolCall,
    ToolCallFunction,
    UsageMetrics,
)


class TestResponsesRequestHandler:
    """Test cases for ResponsesRequestHandler.

    ## WRITTEN BY AI ##
    """

    @pytest.fixture
    def valid_instances(self):
        """
        Create instance of ResponsesRequestHandler.

        ## WRITTEN BY AI ##
        """
        return ResponsesRequestHandler()

    @pytest.mark.smoke
    def test_class_signatures(self):
        """
        Test ResponsesRequestHandler class signatures.

        ## WRITTEN BY AI ##
        """
        handler = ResponsesRequestHandler()
        assert OpenAIRequestHandler in ResponsesRequestHandler.__mro__
        assert hasattr(handler, "format")
        assert hasattr(handler, "compile_non_streaming")
        assert hasattr(handler, "add_streaming_line")
        assert hasattr(handler, "compile_streaming")
        assert hasattr(handler, "extract_metrics")
        assert hasattr(handler, "streaming_texts")
        assert hasattr(handler, "streaming_usage")

    @pytest.mark.smoke
    def test_initialization(self, valid_instances):
        """
        Test ResponsesRequestHandler initialization.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        assert isinstance(instance, ResponsesRequestHandler)
        assert instance.streaming_texts == []
        assert instance.streaming_usage is None

    @pytest.mark.smoke
    def test_factory_registration(self):
        """
        Test that the handler is registered in the factory for /v1/responses.

        ## WRITTEN BY AI ##
        """
        handler = OpenAIRequestHandlerFactory.create("/v1/responses")
        assert isinstance(handler, ResponsesRequestHandler)

    @pytest.mark.regression
    def test_content_extras_enrich_text(self, valid_instances):
        """Content extras are added to Responses API text content.

        ## WRITTEN BY AI ##
        """
        data = GenerationRequest(columns={"text_column": ["Handle this request"]})

        result = valid_instances.format(
            data,
            extras=GenerationRequestArguments(
                content={
                    "priority": 2,
                    "metadata": {"category": "support"},
                }
            ),
        )

        content = result.body["input"][0]["content"][0]
        assert content == {
            "type": "input_text",
            "text": "Handle this request",
            "priority": 2,
            "metadata": {"category": "support"},
        }

    @pytest.mark.regression
    def test_content_extras_apply_to_history_and_current_turn(self, valid_instances):
        """Content extras apply to all Responses API conversation turns.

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

        input_items = result.body["input"]
        assert input_items[0]["content"][0]["priority"] == 3
        assert input_items[2]["content"][0]["priority"] == 3

    @pytest.mark.smoke
    def test_format_minimal(self, valid_instances):
        """
        Test format method with minimal data.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        data = GenerationRequest(columns={"text_column": ["test"]})

        result = instance.format(data)

        assert result.body is not None
        assert isinstance(result.body, dict)
        assert "input" in result.body

    @pytest.mark.sanity
    def test_format_with_model(self, valid_instances):
        """
        Test format method with model parameter.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        data = GenerationRequest(columns={"text_column": ["test"]})

        result = instance.format(data, model="gpt-4o")

        assert result.body["model"] == "gpt-4o"

    @pytest.mark.sanity
    def test_format_streaming(self, valid_instances):
        """
        Test format method with streaming enabled (no stream_options).

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        data = GenerationRequest(columns={"text_column": ["test"]})

        result = instance.format(data, stream=True)

        assert result.stream is True
        assert result.body["stream"] is True
        assert "stream_options" not in result.body

    @pytest.mark.sanity
    def test_format_output_tokens(self, valid_instances):
        """
        Test format method uses max_output_tokens with stop/ignore_eos for parity.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        data = GenerationRequest(
            columns={"text_column": ["test"]},
            output_metrics=UsageMetrics(text_tokens=100),
        )

        result = instance.format(data)

        assert result.body["max_output_tokens"] == 100
        assert result.body["stop"] is None
        assert result.body["ignore_eos"] is True
        assert "max_completion_tokens" not in result.body
        assert "max_tokens" not in result.body

    @pytest.mark.sanity
    def test_format_max_tokens_kwarg(self, valid_instances):
        """
        Test format method with max_tokens keyword maps to max_output_tokens
        without stop/ignore_eos.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        data = GenerationRequest(columns={"text_column": ["test"]})

        result = instance.format(data, max_tokens=50)

        assert result.body["max_output_tokens"] == 50
        assert "stop" not in result.body
        assert "ignore_eos" not in result.body

    @pytest.mark.sanity
    def test_format_instructions_from_prefix(self, valid_instances):
        """
        Test format method maps prefix_column to instructions field.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        data = GenerationRequest(
            columns={
                "prefix_column": ["You are a helpful assistant."],
                "text_column": ["Hello"],
            },
        )

        result = instance.format(data)

        assert result.body["instructions"] == "You are a helpful assistant."

    @pytest.mark.sanity
    def test_format_input_items_text(self, valid_instances):
        """
        Test format method creates input items with input_text type.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        data = GenerationRequest(
            columns={"text_column": ["Hello", "How are you?"]},
        )

        result = instance.format(data)

        input_items = result.body["input"]
        assert len(input_items) == 1
        assert input_items[0]["role"] == "user"
        content = input_items[0]["content"]
        assert len(content) == 2
        assert content[0]["type"] == "input_text"
        assert content[0]["text"] == "Hello"
        assert content[1]["type"] == "input_text"
        assert content[1]["text"] == "How are you?"

    @pytest.mark.sanity
    def test_format_input_items_image(self, valid_instances):
        """
        Test format method creates input items with input_image type.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        data = GenerationRequest(
            columns={
                "image_column": [{"image": "https://example.com/img.jpg"}],
            },
        )

        result = instance.format(data)

        input_items = result.body["input"]
        assert len(input_items) == 1
        content = input_items[0]["content"]
        assert content[0]["type"] == "input_image"
        assert content[0]["image_url"] == "https://example.com/img.jpg"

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
                    "id": "resp_123",
                    "output": [
                        {
                            "type": "message",
                            "content": [
                                {"type": "output_text", "text": "Hello, world!"}
                            ],
                        }
                    ],
                    "usage": {"input_tokens": 5, "output_tokens": 3},
                },
                "Hello, world!",
                5,
                3,
            ),
            (
                {
                    "id": "resp_456",
                    "output": [
                        {
                            "type": "message",
                            "content": [
                                {"type": "output_text", "text": "Part 1"},
                                {"type": "output_text", "text": " Part 2"},
                            ],
                        }
                    ],
                    "usage": {"input_tokens": 10, "output_tokens": 8},
                },
                "Part 1 Part 2",
                10,
                8,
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
        """
        Test compile_non_streaming method for Responses API format.

        ## WRITTEN BY AI ##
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
                    "event: response.created",
                    (
                        "data: {"
                        '"type":"response.created",'
                        '"response":{"id":"resp_1"},'
                        '"sequence_number":0}'
                    ),
                    "",
                    "event: response.output_text.delta",
                    (
                        "data: {"
                        '"type":"response.output_text.delta",'
                        '"delta":"Hello",'
                        '"sequence_number":4}'
                    ),
                    "",
                    "event: response.output_text.delta",
                    (
                        "data: {"
                        '"type":"response.output_text.delta",'
                        '"delta":", world!",'
                        '"sequence_number":5}'
                    ),
                    "",
                    "event: response.completed",
                    (
                        "data: {"
                        '"type":"response.completed",'
                        '"response":{"id":"resp_1",'
                        '"usage":{"input_tokens":5,'
                        '"output_tokens":3}},'
                        '"sequence_number":8}'
                    ),
                    "data: [DONE]",
                ],
                "Hello, world!",
                5,
                3,
            ),
            (
                [
                    "event: response.output_text.delta",
                    (
                        "data: {"
                        '"type":"response.output_text.delta",'
                        '"delta":"Test",'
                        '"sequence_number":4}'
                    ),
                    "",
                    "event: response.completed",
                    (
                        "data: {"
                        '"type":"response.completed",'
                        '"response":{"id":"resp_2","usage":{}},'
                        '"sequence_number":6}'
                    ),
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
        """
        Test streaming with Responses API SSE event format.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        for line in lines:
            result = instance.add_streaming_line(line)
            if result is None:
                break

        response = instance.compile_streaming(generation_request, arguments)
        assert response.text == expected_text
        assert response.input_metrics.text_tokens == expected_input_tokens
        assert response.output_metrics.text_tokens == expected_output_tokens

    @pytest.mark.smoke
    @pytest.mark.parametrize(
        ("usage", "text", "expected_input_tokens", "expected_output_tokens"),
        [
            (
                {"input_tokens": 5, "output_tokens": 3},
                "Hello world",
                5,
                3,
            ),
            (
                {"input_tokens": 0, "output_tokens": 0},
                "",
                0,
                0,
            ),
            (
                None,
                "Hello world",
                None,
                None,
            ),
            (
                {},
                "",
                None,
                None,
            ),
        ],
    )
    def test_extract_metrics(
        self,
        valid_instances,
        usage,
        text,
        expected_input_tokens,
        expected_output_tokens,
    ):
        """
        Test extract_metrics maps input_tokens/output_tokens correctly.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        input_metrics, output_metrics = instance.extract_metrics(usage, text)

        assert input_metrics.text_tokens == expected_input_tokens
        assert output_metrics.text_tokens == expected_output_tokens
        assert output_metrics.text_words == (len(text.split()) if text else 0)
        assert output_metrics.text_characters == len(text)

    @pytest.mark.smoke
    @pytest.mark.parametrize(
        ("input_tokens_details", "expected_cached_tokens"),
        [
            ({"cached_tokens": 8}, 8),
            ({"cached_tokens": 0}, 0),
            ({}, None),
            (None, None),
        ],
    )
    def test_extract_metrics_cached_tokens(
        self, valid_instances, input_tokens_details, expected_cached_tokens
    ):
        """Test extract_metrics captures input_tokens_details.cached_tokens."""
        usage = {"input_tokens": 10, "output_tokens": 5}
        if input_tokens_details is not None:
            usage["input_tokens_details"] = input_tokens_details

        input_metrics, _ = valid_instances.extract_metrics(usage, "Test response")

        assert input_metrics.text_tokens == 10
        assert input_metrics.cached_tokens == expected_cached_tokens

    @pytest.mark.smoke
    @pytest.mark.parametrize(
        ("line", "expected_output"),
        [
            (
                'data: {"type":"response.output_text.delta","delta":"Hi"}',
                {"type": "response.output_text.delta", "delta": "Hi"},
            ),
            ("data: [DONE]", None),
            ("data:[DONE]", None),
            ("", {}),
            ("event: response.created", {}),
            ("event: response.output_text.delta", {}),
            ("  event: response.completed  ", {}),
            ("invalid line", {}),
            ('data: {"test": "value"}', {"test": "value"}),
        ],
    )
    def test_extract_line_data(self, valid_instances, line, expected_output):
        """
        Test extract_line_data handles Responses API SSE format.

        Explicitly skips event: lines and parses data: JSON lines.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        result = instance.extract_line_data(line)
        assert result == expected_output

    @pytest.mark.sanity
    @pytest.mark.parametrize(
        ("lines", "expected_text", "expected_input_tokens", "expected_output_tokens"),
        [
            (
                [
                    "event: response.output_text.delta",
                    (
                        "data: {"
                        '"type":"response.output_text.delta",'
                        '"delta":"Hello",'
                        '"sequence_number":4}'
                    ),
                    "",
                    "event: response.failed",
                    (
                        "data: {"
                        '"type":"response.failed",'
                        '"response":{"id":"resp_err",'
                        '"usage":{"input_tokens":5,"output_tokens":1}},'
                        '"sequence_number":6}'
                    ),
                ],
                "Hello",
                5,
                1,
            ),
            (
                [
                    "event: response.output_text.delta",
                    (
                        "data: {"
                        '"type":"response.output_text.delta",'
                        '"delta":"Partial",'
                        '"sequence_number":4}'
                    ),
                    "",
                    "event: response.incomplete",
                    (
                        "data: {"
                        '"type":"response.incomplete",'
                        '"response":{"id":"resp_inc",'
                        '"usage":{"input_tokens":10,"output_tokens":2}},'
                        '"sequence_number":6}'
                    ),
                ],
                "Partial",
                10,
                2,
            ),
        ],
    )
    def test_streaming_terminal_events(
        self,
        valid_instances,
        generation_request,
        lines,
        expected_text,
        expected_input_tokens,
        expected_output_tokens,
    ):
        """
        Test that response.failed and response.incomplete terminate the stream.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        for line in lines:
            result = instance.add_streaming_line(line)
            if result is None:
                break

        response = instance.compile_streaming(generation_request, arguments)
        assert response.text == expected_text
        assert response.input_metrics.text_tokens == expected_input_tokens
        assert response.output_metrics.text_tokens == expected_output_tokens

    @pytest.mark.regression
    @pytest.mark.parametrize(
        "response",
        [
            {"output": [], "usage": {}},
            {"output": [{"type": "message", "content": []}], "usage": {}},
        ],
    )
    def test_non_streaming_raises_for_unusable_terminal_payload(
        self, valid_instances, generation_request, response
    ):
        """Responses API empty output raises UNUSABLE_BACKEND_RESPONSE.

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
    def test_non_streaming_tool_call_only_passes_validation(
        self, valid_instances, generation_request
    ):
        """Tool-call-only Responses API output is valid and must not raise.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        arguments = instance.format(generation_request)
        response = {
            "output": [
                {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "get_weather",
                    "arguments": '{"city":"NYC"}',
                }
            ],
            "usage": {"input_tokens": 10, "output_tokens": 5},
        }
        result = instance.compile_non_streaming(generation_request, arguments, response)
        instance.post_validation(result)
        assert result.tool_calls is not None
        assert len(result.tool_calls) == 1

    @pytest.mark.sanity
    def test_streaming_reasoning_triggers_ttft_not_content(
        self, valid_instances, generation_request
    ):
        """
        Verify Responses API reasoning events trigger TTFT (return 1)
        but set last_iteration_had_content to False, matching Chat
        Completions parity for TTFOT measurement.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        instance.format(generation_request)

        assert instance.last_iteration_had_content is False

        # Reasoning summary delta -- should return 1 (TTFT) but not content
        result = instance.add_streaming_line(
            'data: {"type": "response.reasoning_summary_text.delta", '
            '"delta": "Let me think..."}'
        )
        assert result == 1
        assert instance.last_iteration_had_content is False

        # Output text delta -- now content flag flips to True
        result = instance.add_streaming_line(
            'data: {"type": "response.output_text.delta", "delta": "Hello"}'
        )
        assert result == 1
        assert instance.last_iteration_had_content is True

    @pytest.mark.sanity
    def test_streaming_reasoning_only_leaves_content_false(
        self, valid_instances, generation_request
    ):
        """
        If a Responses API stream emits only reasoning before completing,
        last_iteration_had_content stays False.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        instance.format(generation_request)

        instance.add_streaming_line(
            'data: {"type": "response.reasoning_summary_text.delta", '
            '"delta": "thinking..."}'
        )
        instance.add_streaming_line(
            'data: {"type": "response.reasoning_summary_text.delta", '
            '"delta": " more thinking"}'
        )
        assert instance.last_iteration_had_content is False

        # Stream completes
        instance.add_streaming_line(
            'data: {"type": "response.completed", "response": '
            '{"id": "resp_1", "usage": {"input_tokens": 5, "output_tokens": 0}}}'
        )
        assert instance.last_iteration_had_content is False

    @pytest.mark.sanity
    def test_streaming_captures_reasoning_text(
        self, valid_instances, generation_request
    ):
        """
        Verify Responses API streaming accumulates reasoning_text on the
        compiled response.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        lines = [
            (
                'data: {"type": "response.reasoning_summary_text.delta", '
                '"delta": "First, "}'
            ),
            (
                'data: {"type": "response.reasoning_summary_text.delta", '
                '"delta": "consider..."}'
            ),
            'data: {"type": "response.output_text.delta", "delta": "Answer"}',
            (
                'data: {"type": "response.completed", "response": '
                '{"id": "resp_1", "usage": {"input_tokens": 5, "output_tokens": 3}}}'
            ),
        ]
        for line in lines:
            result = instance.add_streaming_line(line)
            if result is None:
                break

        response = instance.compile_streaming(generation_request, arguments)
        assert response.text == "Answer"
        assert response.reasoning_text == "First, consider..."

    @pytest.mark.sanity
    def test_non_streaming_captures_reasoning_text(
        self, valid_instances, generation_request
    ):
        """
        Verify compile_non_streaming extracts reasoning from Responses API
        output items with type 'reasoning'.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        api_response = {
            "id": "resp_1",
            "output": [
                {
                    "type": "reasoning",
                    "summary": [{"text": "Step 1. "}, {"text": "Step 2."}],
                },
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Final answer"}],
                },
            ],
            "usage": {"input_tokens": 10, "output_tokens": 5},
        }
        response = instance.compile_non_streaming(
            generation_request, arguments, api_response
        )
        assert response.text == "Final answer"
        assert response.reasoning_text == "Step 1. Step 2."

    @pytest.mark.regression
    def test_streaming_reasoning_text_events_trigger_ttft_not_content(
        self, valid_instances, generation_request
    ):
        """
        Verify full reasoning deltas (response.reasoning_text.delta, as sent
        by vLLM) count as iterations for TTFT, are not content for TTFOT, and
        are accumulated as reasoning_text.
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        result = instance.add_streaming_line(
            'data: {"type": "response.reasoning_text.delta", "delta": "Let me think. "}'
        )
        assert result == 1
        assert instance.last_iteration_had_content is False

        result = instance.add_streaming_line(
            'data: {"type": "response.reasoning_text.delta", "delta": "Done."}'
        )
        assert result == 1
        assert instance.last_iteration_had_content is False

        result = instance.add_streaming_line(
            'data: {"type": "response.output_text.delta", "delta": "Answer"}'
        )
        assert result == 1
        assert instance.last_iteration_had_content is True

        instance.add_streaming_line(
            'data: {"type": "response.completed", "response": '
            '{"id": "resp_1", "usage": {"input_tokens": 5, "output_tokens": 4}}}'
        )
        response = instance.compile_streaming(generation_request, arguments)
        assert response.text == "Answer"
        assert response.reasoning_text == "Let me think. Done."

    @pytest.mark.regression
    def test_non_streaming_captures_reasoning_text_content(
        self, valid_instances, generation_request
    ):
        """
        Verify compile_non_streaming reads full reasoning from reasoning
        items' content parts (type 'reasoning_text') when the summary is
        empty, as vLLM returns it.
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        api_response = {
            "id": "resp_1",
            "output": [
                {
                    "type": "reasoning",
                    "summary": [],
                    "content": [
                        {"type": "reasoning_text", "text": "Let me think step by step."}
                    ],
                },
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Final answer"}],
                },
            ],
            "usage": {"input_tokens": 10, "output_tokens": 5},
        }
        response = instance.compile_non_streaming(
            generation_request, arguments, api_response
        )
        assert response.text == "Final answer"
        assert response.reasoning_text == "Let me think step by step."

    @pytest.mark.sanity
    def test_format_excludes_reasoning_from_history_by_default(self, valid_instances):
        """
        By default, reasoning_text should not appear in the assistant
        input item content.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances

        prev_request = GenerationRequest(
            columns={"text_column": ["Hello"]},
        )
        prev_response = GenerationResponse(
            request_id="prev",
            request_args=None,
            text="World",
            reasoning_text="Think about greeting.",
        )
        data = GenerationRequest(columns={"text_column": ["Follow up"]})
        result = instance.format(data, history=[(prev_request, prev_response)])

        assistant_items = [
            item for item in result.body["input"] if item.get("role") == "assistant"
        ]
        assert len(assistant_items) == 1
        assert assistant_items[0]["content"] == "World"

    @pytest.mark.sanity
    def test_format_includes_reasoning_in_history_when_enabled(self, valid_instances):
        """
        When multiturn_reasoning=True, reasoning_text should be
        wrapped in <think> tags and prepended to the assistant input item content.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances

        prev_request = GenerationRequest(
            columns={"text_column": ["Hello"]},
        )
        prev_response = GenerationResponse(
            request_id="prev",
            request_args=None,
            text="World",
            reasoning_text="Think about greeting.",
        )
        data = GenerationRequest(columns={"text_column": ["Follow up"]})
        result = instance.format(
            data,
            history=[(prev_request, prev_response)],
            multiturn_reasoning=True,
        )

        assistant_items = [
            item for item in result.body["input"] if item.get("role") == "assistant"
        ]
        assert len(assistant_items) == 1
        assert (
            assistant_items[0]["content"] == "<think>Think about greeting.</think>World"
        )

    @pytest.mark.sanity
    def test_format_includes_reasoning_only_response_in_history(self, valid_instances):
        """
        When multiturn_reasoning=True and the prior response has
        reasoning_text but no regular text content, an assistant input item
        should still be injected containing the reasoning.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances

        prev_request = GenerationRequest(
            columns={"text_column": ["Hello"]},
        )
        prev_response = GenerationResponse(
            request_id="prev",
            request_args=None,
            text="",
            reasoning_text="Think about greeting.",
        )
        data = GenerationRequest(columns={"text_column": ["Follow up"]})
        result = instance.format(
            data,
            history=[(prev_request, prev_response)],
            multiturn_reasoning=True,
        )

        assistant_items = [
            item for item in result.body["input"] if item.get("role") == "assistant"
        ]
        assert len(assistant_items) == 1
        assert assistant_items[0]["content"] == "<think>Think about greeting.</think>"

    @pytest.mark.sanity
    def test_format_drops_reasoning_only_response_from_history_by_default(
        self, valid_instances
    ):
        """
        When multiturn_reasoning=False (default) and the prior
        response has reasoning_text but empty text content, an
        assistant input item with empty content should still be
        included to preserve alternating user/assistant structure.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances

        prev_request = GenerationRequest(
            columns={"text_column": ["Hello"]},
        )
        prev_response = GenerationResponse(
            request_id="prev",
            request_args=None,
            text="",
            reasoning_text="Think about greeting.",
        )
        data = GenerationRequest(columns={"text_column": ["Follow up"]})
        result = instance.format(
            data,
            history=[(prev_request, prev_response)],
        )

        assistant_items = [
            item for item in result.body["input"] if item.get("role") == "assistant"
        ]
        assert len(assistant_items) == 1
        assert assistant_items[0]["content"] == ""

    @pytest.mark.sanity
    def test_format_preserves_empty_assistant_in_multi_turn_history(
        self, valid_instances
    ):
        """
        When a prior turn produced an empty text response (e.g. reasoning
        model exhausted token budget), the assistant input item must still
        appear in the history to prevent consecutive user items.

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

        items = result.body["input"]
        roles = [item["role"] for item in items if "role" in item]

        # Verify no consecutive user items
        for j in range(len(roles) - 1):
            assert not (roles[j] == "user" and roles[j + 1] == "user"), (
                f"Consecutive user items at indices {j} and {j + 1}: {roles}"
            )

        # Verify the empty assistant response is present
        assistant_items = [item for item in items if item.get("role") == "assistant"]
        assert len(assistant_items) == 2
        assert assistant_items[0]["content"] == "Hi there!"
        assert assistant_items[1]["content"] == ""

    @pytest.mark.sanity
    def test_format_includes_reasoning_with_custom_template(self, valid_instances):
        """
        When multiturn_reasoning is a custom format string, reasoning_text
        should be wrapped using that template in the Responses API input.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances

        prev_request = GenerationRequest(
            columns={"text_column": ["Hello"]},
        )
        prev_response = GenerationResponse(
            request_id="prev",
            request_args=None,
            text="World",
            reasoning_text="Think about greeting.",
        )
        data = GenerationRequest(columns={"text_column": ["Follow up"]})
        template = "Here is my thought process:{reasoning}Here is my response:"
        result = instance.format(
            data,
            history=[(prev_request, prev_response)],
            multiturn_reasoning=template,
        )

        assistant_items = [
            item for item in result.body["input"] if item.get("role") == "assistant"
        ]
        assert len(assistant_items) == 1
        expected = (
            "Here is my thought process:Think about greeting.Here is my response:World"
        )
        assert assistant_items[0]["content"] == expected

    @pytest.mark.sanity
    def test_format_includes_reasoning_raw_template(self, valid_instances):
        """
        When multiturn_reasoning='{reasoning}', reasoning_text should be
        prepended with no extra delimiters (raw mode) in the Responses API input.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances

        prev_request = GenerationRequest(
            columns={"text_column": ["Hello"]},
        )
        prev_response = GenerationResponse(
            request_id="prev",
            request_args=None,
            text="World",
            reasoning_text="Think about greeting.",
        )
        data = GenerationRequest(columns={"text_column": ["Follow up"]})
        result = instance.format(
            data,
            history=[(prev_request, prev_response)],
            multiturn_reasoning="{reasoning}",
        )

        assistant_items = [
            item for item in result.body["input"] if item.get("role") == "assistant"
        ]
        assert len(assistant_items) == 1
        assert assistant_items[0]["content"] == "Think about greeting.World"

    @pytest.mark.sanity
    def test_format_with_history(self, valid_instances):
        """
        Test format builds input with conversation history.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances

        prev_request = GenerationRequest(
            columns={"text_column": ["What is 2+2?"]},
        )
        prev_response = GenerationResponse(
            request_id="prev", request_args=None, text="4"
        )

        data = GenerationRequest(
            columns={"text_column": ["What is 3+3?"]},
        )

        result = instance.format(data, history=[(prev_request, prev_response)])

        input_items = result.body["input"]
        assert len(input_items) == 3
        assert input_items[0]["role"] == "user"
        assert input_items[1]["role"] == "assistant"
        assert input_items[1]["content"] == "4"
        assert input_items[2]["role"] == "user"

    @pytest.mark.sanity
    def test_format_with_server_history(self, valid_instances):
        """
        Test format uses previous_response_id instead of replaying history
        when server_history is enabled.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances

        prev_request = GenerationRequest(
            columns={"text_column": ["What is 2+2?"]},
        )
        prev_response = GenerationResponse(
            request_id="prev", request_args=None, text="4", response_id="resp_abc123"
        )

        data = GenerationRequest(
            columns={"text_column": ["What is 3+3?"]},
        )

        result = instance.format(
            data, history=[(prev_request, prev_response)], server_history=True
        )

        assert result.body["previous_response_id"] == "resp_abc123"
        input_items = result.body["input"]
        assert len(input_items) == 1
        assert input_items[0]["role"] == "user"

    @pytest.mark.sanity
    def test_format_with_server_history_first_turn(self, valid_instances):
        """
        Test format does not set previous_response_id on the first turn
        (no history) even when server_history is enabled.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances

        data = GenerationRequest(
            columns={"text_column": ["Hello!"]},
        )

        result = instance.format(data, server_history=True)

        assert "previous_response_id" not in result.body
        input_items = result.body["input"]
        assert len(input_items) == 1
        assert input_items[0]["role"] == "user"

    @pytest.mark.sanity
    def test_format_with_server_history_tool_calls(self, valid_instances):
        """
        Test format includes function_call_output items when server_history
        is enabled and the current request is a tool_response_injection turn.
        The injection turn's tool_response_column supplies the output content
        and the preceding response's tool_calls supply the call_ids.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances

        prev_request = GenerationRequest(
            columns={"text_column": ["Call get_weather for SF"]},
            turn_type="client_tool_call",
        )
        prev_response = GenerationResponse(
            request_id="prev",
            request_args=None,
            text=None,
            response_id="resp_tool_001",
            tool_calls=[
                ToolCall(
                    id="call_xyz",
                    type="function",
                    function=ToolCallFunction(
                        name="get_weather",
                        arguments='{"location": "SF"}',
                    ),
                )
            ],
        )

        data = GenerationRequest(
            turn_type="tool_response_injection",
        )

        result = instance.format(
            data, history=[(prev_request, prev_response)], server_history=True
        )

        assert result.body["previous_response_id"] == "resp_tool_001"
        input_items = result.body["input"]

        # function_call_output should be present
        fco_items = [i for i in input_items if i.get("type") == "function_call_output"]
        assert len(fco_items) == 1
        assert fco_items[0]["call_id"] == "call_xyz"
        assert fco_items[0]["output"] == '{"status": "ok"}'

        # function_call items must NOT be present (server already has them)
        fc_items = [i for i in input_items if i.get("type") == "function_call"]
        assert len(fc_items) == 0

        # No user message on injection turns
        user_items = [i for i in input_items if i.get("role") == "user"]
        assert len(user_items) == 0

    @pytest.mark.sanity
    def test_format_with_server_history_tool_calls_custom_response(
        self, valid_instances
    ):
        """
        Test format sources tool response content from tool_response_column
        on the injection turn when using server_history with tool calls.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances

        prev_request = GenerationRequest(
            columns={"text_column": ["Call get_weather"]},
            turn_type="client_tool_call",
        )
        prev_response = GenerationResponse(
            request_id="prev",
            request_args=None,
            text=None,
            response_id="resp_tool_002",
            tool_calls=[
                ToolCall(
                    id="call_custom",
                    type="function",
                    function=ToolCallFunction(
                        name="get_weather",
                        arguments='{"location": "NYC"}',
                    ),
                )
            ],
        )

        data = GenerationRequest(
            columns={"tool_response_column": ['{"temp": 72, "unit": "F"}']},
            turn_type="tool_response_injection",
        )

        result = instance.format(
            data, history=[(prev_request, prev_response)], server_history=True
        )

        input_items = result.body["input"]
        fco_items = [i for i in input_items if i.get("type") == "function_call_output"]
        assert len(fco_items) == 1
        assert fco_items[0]["call_id"] == "call_custom"
        assert fco_items[0]["output"] == '{"temp": 72, "unit": "F"}'

    @pytest.mark.sanity
    def test_format_with_server_history_no_tool_calls(self, valid_instances):
        """
        Test format with server_history does NOT include function_call_output
        items when the previous response was plain text (regression check).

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
            response_id="resp_plain",
        )

        data = GenerationRequest(
            columns={"text_column": ["And 3+3?"]},
        )

        result = instance.format(
            data, history=[(prev_request, prev_response)], server_history=True
        )

        assert result.body["previous_response_id"] == "resp_plain"
        input_items = result.body["input"]

        # No function_call_output items should be present
        fco_items = [i for i in input_items if i.get("type") == "function_call_output"]
        assert len(fco_items) == 0

        # Only the user message
        assert len(input_items) == 1
        assert input_items[0]["role"] == "user"

    # Tool call response handling tests

    @pytest.mark.sanity
    def test_non_streaming_tool_calls(self, valid_instances, generation_request):
        """
        Test compile_non_streaming extracts function_call items when no text present.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        response = {
            "id": "resp_tc1",
            "output": [
                {
                    "type": "function_call",
                    "name": "get_weather",
                    "arguments": '{"location": "SF"}',
                    "call_id": "call_abc123",
                }
            ],
            "usage": {"input_tokens": 10, "output_tokens": 15},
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
        assert result.tool_calls is not None
        assert len(result.tool_calls) == 1
        tc = result.tool_calls[0]
        assert tc.id == "call_abc123"
        assert tc.type == "function"
        assert tc.function.name == "get_weather"
        assert tc.function.arguments == '{"location": "SF"}'

    @pytest.mark.sanity
    def test_non_streaming_tool_calls_content_preferred(
        self, valid_instances, generation_request
    ):
        """
        Test compile_non_streaming with both message and function_call output items.
        Text comes from message content; tool_call_count is set, tool_call_tokens is
        None, and mixed_content_tool_tokens equals the completion total because the
        API does not split completion_tokens between natural language text and tool
        JSON.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        response = {
            "id": "resp_tc2",
            "output": [
                {
                    "type": "message",
                    "content": [
                        {"type": "output_text", "text": "I will call the function."}
                    ],
                },
                {
                    "type": "function_call",
                    "name": "get_weather",
                    "arguments": '{"location": "SF"}',
                    "call_id": "call_1",
                },
            ],
            "usage": {"input_tokens": 5, "output_tokens": 8},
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
        Test compile_non_streaming counts multiple function_call items.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        response = {
            "id": "resp_tc3",
            "output": [
                {
                    "type": "function_call",
                    "name": "get_weather",
                    "arguments": '{"location": "SF"}',
                    "call_id": "call_1",
                },
                {
                    "type": "function_call",
                    "name": "get_time",
                    "arguments": '{"timezone": "PST"}',
                    "call_id": "call_2",
                },
            ],
            "usage": {"input_tokens": 12, "output_tokens": 20},
        }

        result = instance.compile_non_streaming(generation_request, arguments, response)

        assert result.text is None
        assert result.output_metrics.text_tokens == 20
        assert result.output_metrics.text_words is None
        assert result.output_metrics.text_characters is None
        assert result.output_metrics.tool_call_tokens == 20
        assert result.output_metrics.mixed_content_tool_tokens is None
        assert result.output_metrics.tool_call_count == 2
        assert result.tool_calls is not None
        assert len(result.tool_calls) == 2
        assert result.tool_calls[0].id == "call_1"
        assert result.tool_calls[0].function.name == "get_weather"
        assert result.tool_calls[1].id == "call_2"
        assert result.tool_calls[1].function.name == "get_time"
        assert result.tool_calls[1].function.arguments == '{"timezone": "PST"}'

    @pytest.mark.sanity
    def test_non_streaming_no_tool_calls_unchanged(
        self, valid_instances, generation_request
    ):
        """
        Test compile_non_streaming leaves tool_call fields None for normal text.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        response = {
            "id": "resp_tc4",
            "output": [
                {
                    "type": "message",
                    "content": [{"type": "output_text", "text": "Hello!"}],
                }
            ],
            "usage": {"input_tokens": 3, "output_tokens": 2},
        }

        result = instance.compile_non_streaming(generation_request, arguments, response)

        assert result.text == "Hello!"
        assert result.output_metrics.tool_call_tokens is None
        assert result.output_metrics.mixed_content_tool_tokens is None
        assert result.output_metrics.tool_call_count is None

    @pytest.mark.sanity
    def test_streaming_tool_calls(self, valid_instances, generation_request):
        """
        Test streaming accumulates function_call output items and sets metrics.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        lines = [
            "event: response.output_item.added",
            (
                'data: {"type":"response.output_item.added",'
                '"output_index":0,'
                '"item":{"type":"function_call","name":"get_weather",'
                '"call_id":"call_abc","arguments":""}}'
            ),
            "",
            "event: response.function_call_arguments.delta",
            (
                'data: {"type":"response.function_call_arguments.delta",'
                '"output_index":0,"delta":"{\\"loc\\""}'
            ),
            "",
            "event: response.function_call_arguments.done",
            (
                'data: {"type":"response.function_call_arguments.done",'
                '"output_index":0,"arguments":"{\\"loc\\":\\"SF\\"}"}'
            ),
            "",
            "event: response.completed",
            (
                'data: {"type":"response.completed",'
                '"response":{"id":"resp_s1",'
                '"usage":{"input_tokens":10,"output_tokens":12}}}'
            ),
        ]

        for line in lines:
            result = instance.add_streaming_line(line)
            if result is None:
                break

        response = instance.compile_streaming(generation_request, arguments)

        assert response.text is None
        assert response.output_metrics.text_tokens == 12
        assert response.output_metrics.text_words is None
        assert response.output_metrics.text_characters is None
        assert response.output_metrics.tool_call_tokens == 12
        assert response.output_metrics.mixed_content_tool_tokens is None
        assert response.output_metrics.tool_call_count == 1
        assert response.tool_calls is not None
        assert len(response.tool_calls) == 1
        tc = response.tool_calls[0]
        assert tc.id == "call_abc"
        assert tc.type == "function"
        assert tc.function.name == "get_weather"
        assert tc.function.arguments == '{"loc":"SF"}'

    @pytest.mark.regression
    def test_streaming_tool_call_arguments_done_is_not_an_iteration(
        self, valid_instances
    ):
        """
        Test that function_call_arguments.done adds no token iteration after the
        arguments were streamed as deltas, since it repeats them.
        """
        instance = valid_instances

        lines = [
            (
                'data: {"type":"response.output_item.added",'
                '"output_index":0,'
                '"item":{"type":"function_call","name":"get_weather",'
                '"call_id":"call_abc","arguments":""}}'
            ),
            (
                'data: {"type":"response.function_call_arguments.delta",'
                '"output_index":0,"delta":"{\\"loc\\""}'
            ),
            (
                'data: {"type":"response.function_call_arguments.delta",'
                '"output_index":0,"delta":":\\"SF\\"}"}'
            ),
            (
                'data: {"type":"response.function_call_arguments.done",'
                '"output_index":0,"arguments":"{\\"loc\\":\\"SF\\"}"}'
            ),
        ]

        iterations = [instance.add_streaming_line(line) for line in lines]

        assert iterations == [1, 1, 1, 0]
        assert "".join(instance.streaming_tool_call_arguments[0]) == '{"loc":"SF"}'

    @pytest.mark.sanity
    def test_streaming_tool_call_arguments_done_with_new_text(self, valid_instances):
        """
        Test that function_call_arguments.done counts as a token iteration when
        its arguments differ from what the deltas streamed.
        """
        instance = valid_instances

        lines = [
            (
                'data: {"type":"response.output_item.added",'
                '"output_index":0,'
                '"item":{"type":"function_call","name":"get_weather",'
                '"call_id":"call_abc","arguments":""}}'
            ),
            (
                'data: {"type":"response.function_call_arguments.delta",'
                '"output_index":0,"delta":"{\\"loc\\""}'
            ),
            (
                'data: {"type":"response.function_call_arguments.done",'
                '"output_index":0,"arguments":"{\\"loc\\":\\"SF\\"}"}'
            ),
        ]

        iterations = [instance.add_streaming_line(line) for line in lines]

        assert iterations == [1, 1, 1]
        assert "".join(instance.streaming_tool_call_arguments[0]) == '{"loc":"SF"}'

    @pytest.mark.sanity
    def test_streaming_tool_call_arguments_done_without_deltas(self, valid_instances):
        """
        Test that function_call_arguments.done counts as a token iteration when
        no argument deltas were streamed before it.
        """
        instance = valid_instances

        lines = [
            (
                'data: {"type":"response.output_item.added",'
                '"output_index":0,'
                '"item":{"type":"function_call","name":"get_weather",'
                '"call_id":"call_abc","arguments":""}}'
            ),
            (
                'data: {"type":"response.function_call_arguments.done",'
                '"output_index":0,"arguments":"{\\"loc\\":\\"SF\\"}"}'
            ),
        ]

        iterations = [instance.add_streaming_line(line) for line in lines]

        assert iterations == [1, 1]
        assert "".join(instance.streaming_tool_call_arguments[0]) == '{"loc":"SF"}'

    @pytest.mark.sanity
    def test_streaming_tool_call_arguments_done_unknown_index(self, valid_instances):
        """
        Test that function_call_arguments.done for an unknown output_index counts
        as a token iteration and creates no tool call.
        """
        instance = valid_instances

        lines = [
            (
                'data: {"type":"response.function_call_arguments.done",'
                '"output_index":3,"arguments":"{\\"loc\\":\\"SF\\"}"}'
            ),
        ]

        iterations = [instance.add_streaming_line(line) for line in lines]

        assert iterations == [1]
        assert instance.streaming_tool_calls == {}

    @pytest.mark.sanity
    def test_streaming_multiple_tool_calls(self, valid_instances, generation_request):
        """
        Test streaming with multiple parallel function calls on different indices.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        lines = [
            "event: response.output_item.added",
            (
                'data: {"type":"response.output_item.added",'
                '"output_index":0,'
                '"item":{"type":"function_call","name":"fn_a",'
                '"call_id":"call_1","arguments":""}}'
            ),
            "",
            "event: response.output_item.added",
            (
                'data: {"type":"response.output_item.added",'
                '"output_index":1,'
                '"item":{"type":"function_call","name":"fn_b",'
                '"call_id":"call_2","arguments":""}}'
            ),
            "",
            "event: response.completed",
            (
                'data: {"type":"response.completed",'
                '"response":{"id":"resp_s2",'
                '"usage":{"input_tokens":8,"output_tokens":18}}}'
            ),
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
        Test streaming when both text deltas and function_call items appear: final
        text is concatenated content; tool_call_count is set, tool_call_tokens is
        None, and mixed_content_tool_tokens equals the completion total because the
        API does not split completion_tokens between natural language text and tool
        JSON.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        lines = [
            "event: response.output_text.delta",
            ('data: {"type":"response.output_text.delta","delta":"Some text"}'),
            "",
            "event: response.output_item.added",
            (
                'data: {"type":"response.output_item.added",'
                '"output_index":1,'
                '"item":{"type":"function_call","name":"fn",'
                '"call_id":"call_x","arguments":"{}"}}'
            ),
            "",
            "event: response.completed",
            (
                'data: {"type":"response.completed",'
                '"response":{"id":"resp_s3",'
                '"usage":{"input_tokens":5,"output_tokens":4}}}'
            ),
        ]

        for line in lines:
            result = instance.add_streaming_line(line)
            if result is None:
                break

        response = instance.compile_streaming(generation_request, arguments)

        assert response.text == "Some text"
        assert response.output_metrics.tool_call_tokens is None
        assert response.output_metrics.mixed_content_tool_tokens == 4
        assert response.output_metrics.tool_call_count == 1

    @pytest.mark.sanity
    def test_streaming_no_tool_calls_unchanged(
        self, valid_instances, generation_request
    ):
        """
        Test normal streaming text response has no tool_call metrics.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        lines = [
            "event: response.output_text.delta",
            ('data: {"type":"response.output_text.delta","delta":"Hi there"}'),
            "",
            "event: response.completed",
            (
                'data: {"type":"response.completed",'
                '"response":{"id":"resp_s4",'
                '"usage":{"input_tokens":3,"output_tokens":2}}}'
            ),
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
    def test_format_tool_call_overrides(self, valid_instances):
        """
        Test _apply_tool_call_overrides injects tools, sets tool_choice, and
        removes incompatible keys on tool-call turns.  Tools provided in Chat
        Completions format are normalised to flat Responses API format.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        chat_tools = [
            {"type": "function", "function": {"name": "fn", "parameters": {}}}
        ]
        expected_tools = [{"type": "function", "name": "fn", "parameters": {}}]
        data = GenerationRequest(
            columns={
                "text_column": ["test"],
                "tools_column": [stdlib_json.dumps(chat_tools)],
            },
            turn_type="client_tool_call",
        )

        result = instance.format(data)

        assert result.body["tools"] == expected_tools
        assert result.body["tool_choice"] == "required"
        assert "ignore_eos" not in result.body
        assert "stop" not in result.body
        assert "max_output_tokens" not in result.body

    @pytest.mark.sanity
    def test_format_tool_choice_none_on_non_tool_turn(self, valid_instances):
        """
        Test that non-tool turns set tool_choice to 'none' when tools are
        present from extras.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        tools = [{"type": "function", "function": {"name": "fn", "parameters": {}}}]
        data = GenerationRequest(
            columns={"text_column": ["test"]},
            turn_type="standard",
        )

        result = instance.format(
            data,
            extras=GenerationRequestArguments(body={"tools": tools}),
        )

        assert result.body["tools"] == tools
        assert result.body["tool_choice"] == "none"

    @pytest.mark.smoke
    def test_format_injection_with_tools_keeps_tool_choice_required(
        self, valid_instances
    ):
        """Injection plus tools_column keeps tool_choice=required and drops ignore_eos.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        tools = [{"type": "function", "function": {"name": "fn", "parameters": {}}}]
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
                "tools_column": [stdlib_json.dumps(tools)],
                "tool_response_column": ['{"status": "ok"}'],
            },
            turn_type="tool_response_injection",
            output_metrics=UsageMetrics(text_tokens=50),
        )

        result = instance.format(data, history=[(prior, prior_response)])

        assert result.body["tool_choice"] == "required"
        assert "ignore_eos" not in result.body
        assert "stop" not in result.body
        assert "max_output_tokens" not in result.body

    @pytest.mark.smoke
    def test_format_injection_without_tools_forces_tool_choice_none(
        self, valid_instances
    ):
        """Injection without tools_column still forces tool_choice=none.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        tools = [{"type": "function", "function": {"name": "fn", "parameters": {}}}]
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

        result = instance.format(
            data,
            history=[(prior, prior_response)],
            extras=GenerationRequestArguments(body={"tools": tools}),
        )

        assert result.body["tool_choice"] == "none"
        assert result.body["ignore_eos"] is True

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

    @pytest.mark.sanity
    def test_history_replays_tool_calls_and_injection(self, valid_instances):
        """
        Test history replay produces function_call items from a tool_call
        turn and function_call_output items from the injection turn.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        tool_call_req = GenerationRequest(
            columns={"text_column": ["call the tool"]},
            turn_type="client_tool_call",
        )
        tool_call_resp = GenerationResponse(
            request_id="req-1",
            request_args="{}",
            tool_calls=[
                ToolCall(
                    id="call_abc",
                    type="function",
                    function=ToolCallFunction(
                        name="get_weather",
                        arguments='{"loc": "SF"}',
                    ),
                )
            ],
        )
        injection_req = GenerationRequest(
            columns={},
            turn_type="tool_response_injection",
        )
        injection_resp = GenerationResponse(
            request_id="req-2",
            request_args="{}",
            text="The weather is sunny.",
        )

        current = GenerationRequest(
            columns={"text_column": ["follow-up question"]},
        )
        result = instance.format(
            current,
            history=[
                (tool_call_req, tool_call_resp),
                (injection_req, injection_resp),
            ],
        )

        input_items = result.body["input"]
        fc_items = [i for i in input_items if i.get("type") == "function_call"]
        assert len(fc_items) == 1
        assert fc_items[0]["call_id"] == "call_abc"
        assert fc_items[0]["name"] == "get_weather"

        fco_items = [i for i in input_items if i.get("type") == "function_call_output"]
        assert len(fco_items) == 1
        assert fco_items[0]["call_id"] == "call_abc"
        assert fco_items[0]["output"] == '{"status": "ok"}'


class TestEnsureResponsesTool:
    """Tests for ResponsesRequestHandler._ensure_tool_format normalizer.

    ## WRITTEN BY AI ##
    """

    @pytest.mark.smoke
    def test_passthrough_native_format(self):
        """
        Responses API-format tools are returned unchanged.

        ## WRITTEN BY AI ##
        """
        tool = {
            "type": "function",
            "name": "fn",
            "description": "d",
            "parameters": {},
        }
        assert ResponsesRequestHandler._ensure_tool_format(tool) == tool

    @pytest.mark.smoke
    def test_converts_chat_completions_format(self):
        """
        Chat Completions-format tools are flattened to top-level keys.

        ## WRITTEN BY AI ##
        """
        chat_tool = {
            "type": "function",
            "function": {
                "name": "fn",
                "description": "d",
                "parameters": {"type": "object"},
                "strict": True,
            },
        }
        expected = {
            "type": "function",
            "name": "fn",
            "description": "d",
            "parameters": {"type": "object"},
            "strict": True,
        }
        assert ResponsesRequestHandler._ensure_tool_format(chat_tool) == expected

    @pytest.mark.sanity
    def test_partial_fields(self):
        """
        Only fields present in the source function dict are carried over.

        ## WRITTEN BY AI ##
        """
        chat_tool = {"type": "function", "function": {"name": "fn"}}
        result = ResponsesRequestHandler._ensure_tool_format(chat_tool)
        assert result == {"type": "function", "name": "fn"}


class TestResponsesInjectionTurnFormat:
    """Verify ResponsesRequestHandler formats injection turns correctly.

    ## WRITTEN BY AI ##
    """

    @pytest.fixture
    def handler(self):
        """
        ## WRITTEN BY AI ##
        """
        return ResponsesRequestHandler()

    @pytest.mark.smoke
    def test_injection_turn_as_current_turn(self, handler):
        """Injection turn sends function_call_output items, no user content.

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

        input_items = result.body["input"]
        fco = [i for i in input_items if i.get("type") == "function_call_output"]
        user = [i for i in input_items if i.get("role") == "user"]
        assert len(fco) == 1
        assert fco[0]["call_id"] == "call_1"
        assert fco[0]["output"] == '{"data": 42}'
        assert len(user) == 1  # from history

    @pytest.mark.sanity
    def test_server_history_injection_turn(self, handler):
        """Server-side history: injection turn sets previous_response_id
        and includes function_call_output items.

        ## WRITTEN BY AI ##
        """
        tool_req = GenerationRequest(
            columns={"text_column": ["ask"]},
            turn_type="client_tool_call",
        )
        tool_resp = GenerationResponse(
            request_id="r1",
            request_args="{}",
            response_id="resp_001",
            tool_calls=[
                ToolCall(
                    id="call_1",
                    function=ToolCallFunction(name="fn", arguments="{}"),
                )
            ],
        )

        injection = GenerationRequest(
            columns={"tool_response_column": ['{"ok": true}']},
            turn_type="tool_response_injection",
        )

        result = handler.format(
            injection, history=[(tool_req, tool_resp)], server_history=True
        )

        assert result.body["previous_response_id"] == "resp_001"
        input_items = result.body["input"]
        fco = [i for i in input_items if i.get("type") == "function_call_output"]
        assert len(fco) == 1
        assert fco[0]["call_id"] == "call_1"
        assert fco[0]["output"] == '{"ok": true}'

    @pytest.mark.regression
    @pytest.mark.parametrize(
        ("text", "reasoning", "multiturn_reasoning", "expected_content"),
        [
            (None, None, False, None),
            ("", None, False, None),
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
        """An injection turn that returns follow-up tool calls preserves both
        any assistant text/reasoning and its function_call items in client-side
        history so the next function_call_output remains paired by call_id.

        ## WRITTEN BY AI ##
        """
        tools = [{"type": "function", "name": "get_weather"}]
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

        expected = [
            {
                "type": "function_call",
                "call_id": "call_1",
                "name": "get_weather",
                "arguments": '{"city": "Paris"}',
            },
            {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": "rainy, 57F",
            },
            {
                "type": "function_call",
                "call_id": "call_2",
                "name": "get_weather",
                "arguments": '{"city": "London"}',
            },
            {
                "type": "function_call_output",
                "call_id": "call_2",
                "output": "sunny, 70F",
            },
        ]
        if expected_content is not None:
            expected.insert(2, {"role": "assistant", "content": expected_content})

        assert result.body["input"][1:] == expected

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

        assert result.body["input"][1:4] == [
            {
                "type": "function_call",
                "call_id": "call_1",
                "name": "get_data",
                "arguments": "{}",
            },
            {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": '{"ok": true}',
            },
            {
                "role": "assistant",
                "content": "<think>Done thinking.</think>",
            },
        ]


@pytest.mark.regression
@pytest.mark.parametrize(
    ("final_arguments", "expected"),
    [
        (None, '{"city":"Łódź"}'),
        ({}, '{"city":"Łódź"}'),
        ({"arguments": '{"city":"Warsaw"}'}, '{"city":"Warsaw"}'),
        ({"arguments": ""}, ""),
    ],
)
def test_responses_stream_final_arguments_override_fragments(final_arguments, expected):
    """Preserve partial arguments and honor final arguments after resuming a stream.

    ## WRITTEN BY AI ##
    """
    handler = ResponsesRequestHandler()
    request = GenerationRequest(columns={"text_column": ["route this"]})
    arguments = handler.format(request)
    events = [
        {
            "type": "response.output_item.added",
            "output_index": 2,
            "item": {
                "type": "function_call",
                "call_id": "call_2",
                "name": "save",
                "arguments": '{"city":"',
            },
        },
        {
            "type": "response.function_call_arguments.delta",
            "output_index": 2,
            "delta": 'Łódź"}',
        },
    ]
    if final_arguments is not None:
        events.append(
            {
                "type": "response.function_call_arguments.done",
                "output_index": 2,
                **final_arguments,
            }
        )
    handler.add_streaming_line("data: " + json.dumps(events[0]))
    partial = handler.compile_streaming(request, arguments)
    assert partial.tool_calls is not None
    assert partial.tool_calls[0].function.arguments == '{"city":"'

    for event in events[1:]:
        handler.add_streaming_line("data: " + json.dumps(event))

    response = handler.compile_streaming(request, arguments)
    assert response.tool_calls is not None
    assert [
        (call.id, call.function.name, call.function.arguments)
        for call in response.tool_calls
    ] == [("call_2", "save", expected)]
