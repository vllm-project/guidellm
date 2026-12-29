import json

import pytest

from guidellm.backends.openai.request_handlers.chat_completions import (
    ChatCompletionsRequestHandler,
)
from guidellm.backends.openai.request_handlers.completions import (
    TextCompletionsRequestHandler,
)
from guidellm.schemas import GenerationRequest, GenerationRequestArguments


@pytest.mark.regression
@pytest.mark.parametrize(
    ("handler_type", "is_chat"),
    [(TextCompletionsRequestHandler, False), (ChatCompletionsRequestHandler, True)],
)
@pytest.mark.parametrize("finish_reason", ["abort", "stop", "length"])
def test_stream_finish_reason_preserves_usage_and_id(
    handler_type, is_chat, finish_reason
):
    """Keep metadata and reject abort. ## WRITTEN BY AI ##"""
    handler = handler_type()
    choice = {"index": 0, "finish_reason": finish_reason}
    if is_chat:
        choice["delta"] = {"content": "partial"}
    else:
        choice["text"] = "partial"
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
        with pytest.raises(ValueError, match="abort"):
            handler.post_validation(response)
    else:
        handler.post_validation(response)
