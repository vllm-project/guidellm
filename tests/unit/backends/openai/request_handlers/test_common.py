"""
Unit tests for OpenAI request handlers.

### WRITTEN BY AI ###
"""

from __future__ import annotations

import pytest

from guidellm.backends.openai.request_handlers.chat_completions import (
    ChatCompletionsRequestHandler,
)
from guidellm.backends.openai.request_handlers.completions import (
    TextCompletionsRequestHandler,
)
from guidellm.backends.openai.request_handlers.responses import ResponsesRequestHandler
from guidellm.schemas import (
    GenerationRequest,
    GenerationRequestArguments,
    GenerationResponse,
    ToolCall,
    ToolCallFunction,
)

_OTEL_COLUMNS = {
    "raw_messages_column": [[{"role": "user", "content": "hello"}]],
    "prompt_tokens_count_column": [8],
    "output_tokens_count_column": [4],
    "relative_timestamp_column": [0.0],
}


class TestRequestPayloadRequired:
    """
    Abort format() when the endpoint payload cannot be built from columns.

    ## WRITTEN BY AI ##
    """

    @pytest.mark.smoke
    def test_raw_messages_formats_chat(self):
        """
        OTEL-shaped raw_messages_column is enough for chat completions.

        ## WRITTEN BY AI ##
        """
        result = ChatCompletionsRequestHandler().format(
            GenerationRequest(columns=dict(_OTEL_COLUMNS))
        )

        assert result.body["messages"] == [{"role": "user", "content": "hello"}]

    @pytest.mark.sanity
    def test_raw_messages_raises_completions(self):
        """
        Completions cannot build a prompt from raw_messages_column.

        ## WRITTEN BY AI ##
        """
        with pytest.raises(
            ValueError,
            match="Cannot build /v1/completions prompt: missing text_column "
            "or prefix_column",
        ) as exc_info:
            TextCompletionsRequestHandler().format(
                GenerationRequest(columns=dict(_OTEL_COLUMNS))
            )

        assert "raw_messages_column" in str(exc_info.value)

    @pytest.mark.sanity
    def test_raw_messages_raises_responses(self):
        """
        Responses cannot build input from raw_messages_column.

        ## WRITTEN BY AI ##
        """
        with pytest.raises(
            ValueError,
            match="Cannot build /v1/responses input: missing text_column "
            "or media columns",
        ) as exc_info:
            ResponsesRequestHandler().format(
                GenerationRequest(columns=dict(_OTEL_COLUMNS))
            )

        assert "raw_messages_column" in str(exc_info.value)

    @pytest.mark.sanity
    def test_empty_columns_raises_chat(self):
        """
        Chat completions raise when messages cannot be built.

        ## WRITTEN BY AI ##
        """
        with pytest.raises(
            ValueError,
            match="Cannot build /v1/chat/completions messages",
        ):
            ChatCompletionsRequestHandler().format(GenerationRequest())

    @pytest.mark.sanity
    def test_empty_columns_raises_completions(self):
        """
        Text completions raise when prompt cannot be built.

        ## WRITTEN BY AI ##
        """
        with pytest.raises(
            ValueError,
            match="Cannot build /v1/completions prompt",
        ):
            TextCompletionsRequestHandler().format(GenerationRequest())

    @pytest.mark.smoke
    def test_injection_formats_without_raw_messages(self):
        """
        Tool injection builds messages from history, not raw_messages_column.

        ## WRITTEN BY AI ##
        """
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
                    function=ToolCallFunction(name="get_data", arguments="{}"),
                )
            ],
        )
        injection = GenerationRequest(
            columns={"tool_response_column": ['{"data": 42}']},
            turn_type="tool_response_injection",
        )

        result = ChatCompletionsRequestHandler().format(
            injection, history=[(prior, prior_response)]
        )

        tool_msgs = [m for m in result.body["messages"] if m.get("role") == "tool"]
        assert len(tool_msgs) == 1
        assert tool_msgs[0]["tool_call_id"] == "call_1"

    @pytest.mark.sanity
    def test_completions_extras_prompt_without_text_column(self):
        """
        Extras can supply prompt when dataset columns do not.

        ## WRITTEN BY AI ##
        """
        extras = GenerationRequestArguments(body={"prompt": "from extras"})
        result = TextCompletionsRequestHandler().format(
            GenerationRequest(), extras=extras
        )

        assert result.body["prompt"] == "from extras"
