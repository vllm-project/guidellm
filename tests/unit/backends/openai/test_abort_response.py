import json

import pytest

from guidellm.backends.openai.http import OpenAIHTTPBackend
from guidellm.schemas import GenerationRequest, RequestInfo
from guidellm.schemas.backends import OpenAIHTTPBackendArgs


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ["/v1/completions", "/v1/chat/completions"])
async def test_abort_yields_partial_response_before_error(respx_mock, endpoint):
    """Deliver accounting before signaling an abort. ## WRITTEN BY AI ##"""
    choice = {"index": 0, "finish_reason": "abort"}
    if endpoint.endswith("chat/completions"):
        choice["delta"] = {"content": "partial"}
    else:
        choice["text"] = "partial"
    events = [
        {"id": "response-123", "choices": [choice]},
        {"choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 3}},
    ]
    payload = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
    payload += "data: [DONE]\n\n"
    respx_mock.post(f"http://test{endpoint}").respond(content=payload)
    backend = OpenAIHTTPBackend(
        OpenAIHTTPBackendArgs(
            target="http://test", model="test", stream=True, request_format=endpoint
        )
    )
    request = GenerationRequest(columns={"text_column": ["hello"]})
    info = RequestInfo(request_id=request.request_id)
    responses = []

    async def collect():
        async for response, _ in backend.resolve(request, info):
            if response is not None:
                responses.append(response)

    await backend.process_startup()
    try:
        with pytest.raises(ValueError, match="abort"):
            await collect()
    finally:
        await backend.process_shutdown()
    assert len(responses) == 1
    assert responses[0].response_id == "response-123"
    assert responses[0].input_metrics.total_tokens == 12
    assert responses[0].output_metrics.total_tokens == 3
