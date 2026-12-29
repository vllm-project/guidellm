import base64
import json
from contextlib import nullcontext

import pytest

from guidellm.backends.openai.http import OpenAIHTTPBackend
from guidellm.backends.openai.request_handlers.chat_completions import (
    ChatCompletionsRequestHandler,
)
from guidellm.backends.openai.request_handlers.common import StreamAbortedError
from guidellm.mock_server.multimodal import mock_pcm16, mock_wav
from guidellm.schemas import (
    GenerationRequest,
    GenerationRequestArguments,
    RequestInfo,
)
from guidellm.schemas.backends import OpenAIHTTPBackendArgs


@pytest.mark.regression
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


@pytest.mark.regression
@pytest.mark.asyncio
@pytest.mark.parametrize("finish_reason", ["abort", "stop", "length"])
@pytest.mark.parametrize("done", [False, True])
@pytest.mark.parametrize("audio_only", [False, True])
async def test_audio_abort_preserves_accounting_at_eof(
    respx_mock, finish_reason, done, audio_only
):
    """Validate audio termination and retain abort usage. ## WRITTEN BY AI ##"""
    audio = mock_wav(mock_pcm16(sample_rate=16000, seconds=0.1))
    events = [
        {
            "id": "audio-response",
            "modality": "audio",
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": base64.b64encode(audio).decode("ascii")},
                    "audio_metadata": {
                        "format": "wav",
                        "sample_rate_hz": 16000,
                        "frame_count": 1600,
                        "channels": 1,
                    },
                }
            ],
        },
        {"choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}]},
        {"choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 3}},
    ]
    if not audio_only:
        events.insert(0, {"choices": [{"index": 0, "delta": {"content": "partial"}}]})
    payload = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
    if done:
        payload += "data: [DONE]\n\n"
    respx_mock.post("http://test/v1/chat/completions").respond(content=payload)
    backend = OpenAIHTTPBackend(
        OpenAIHTTPBackendArgs(
            target="http://test",
            model="test",
            stream=True,
            request_format="/v1/chat/completions",
            extras=GenerationRequestArguments(body={"modalities": ["audio"]}),
        )
    )
    request = GenerationRequest(columns={"text_column": ["Speak."]})
    info = RequestInfo(request_id=request.request_id)
    responses = []

    async def collect():
        async for response, _ in backend.resolve(request, info):
            if response is not None:
                responses.append(response)

    await backend.process_startup()
    try:
        expected = (
            pytest.raises(StreamAbortedError, match="abort")
            if finish_reason == "abort"
            else pytest.raises(ValueError, match="finish_reason and the")
            if not done
            else nullcontext()
        )
        with expected:
            await collect()
    finally:
        await backend.process_shutdown()
    if finish_reason == "abort" or done:
        assert len(responses) == 1
        assert responses[0].response_id == "audio-response"
        assert responses[0].input_metrics.total_tokens == 12
        expected_tokens = None if audio_only and finish_reason != "abort" else 3
        assert responses[0].output_metrics.total_tokens == expected_tokens
        if audio_only and finish_reason == "abort":
            assert responses[0].output_metrics.unclassified_total_tokens == 3
            assert responses[0].output_metrics.text_tokens is None
        assert responses[0].output_media[0]["data"] == audio
    else:
        assert responses == []


@pytest.mark.regression
@pytest.mark.asyncio
async def test_resolve_requires_exhaustion_to_observe_abort(respx_mock):
    """Expose the error after the accounting response. ## WRITTEN BY AI ##"""
    events = [
        {
            "id": "response-123",
            "choices": [{"index": 0, "text": "partial", "finish_reason": "abort"}],
        },
        {"choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 3}},
    ]
    payload = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
    respx_mock.post("http://test/v1/completions").respond(
        content=payload + "data: [DONE]\n\n"
    )
    backend = OpenAIHTTPBackend(
        OpenAIHTTPBackendArgs(
            target="http://test",
            model="test",
            stream=True,
            request_format="/v1/completions",
        )
    )
    request = GenerationRequest(columns={"text_column": ["hello"]})
    await backend.process_startup()
    iterator = backend.resolve(request, RequestInfo(request_id=request.request_id))
    try:
        response = None
        while response is None:
            response, _ = await anext(iterator)
        assert response.response_id == "response-123"
        with pytest.raises(StreamAbortedError, match="abort"):
            await anext(iterator)
    finally:
        await iterator.aclose()
        await backend.process_shutdown()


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
            {"completion_tokens": 3, "completion_tokens_details": {"audio_tokens": 0}},
            3,
            None,
            3,
        ),
        (
            {
                "completion_tokens": 3,
                "completion_tokens_details": {"audio_tokens": 0, "reasoning_tokens": 3},
            },
            3,
            None,
            3,
        ),
        (
            {
                "completion_tokens": 3,
                "completion_tokens_details": {"audio_tokens": 1, "reasoning_tokens": 2},
            },
            3,
            None,
            2,
        ),
        (
            {"completion_tokens": 3, "completion_tokens_details": {"audio_tokens": 3}},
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
        ({"prompt_tokens": 12}, None, None, None),
    ],
)
def test_aborted_audio_uses_original_total_only_without_breakdown(
    usage, expected_total, expected_unclassified, expected_text
):
    """Keep the original total without overriding a breakdown. ## WRITTEN BY AI ##"""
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
            "modality": "audio",
            "choices": [
                {"index": 0, "delta": {"content": base64.b64encode(audio).decode()}}
            ],
        },
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "abort"}]},
        {"choices": [], "usage": usage},
    ]
    for event in events:
        handler.add_streaming_line(f"data: {json.dumps(event)}")
    handler.mark_stream_complete()
    response = handler.compile_streaming(request, arguments)
    assert response.output_metrics.total_tokens == expected_total
    assert response.output_metrics.unclassified_total_tokens == expected_unclassified
    assert response.output_metrics.text_tokens == expected_text
    details = usage.get("completion_tokens_details", {})
    assert response.output_metrics.audio_tokens == details.get("audio_tokens")
    assert response.output_metrics.reasoning_tokens == details.get("reasoning_tokens")
    info = RequestInfo(request_id=request.request_id, status="errored")
    stats = response.compile_stats(request, info)
    assert stats.output_tokens == expected_total
    with pytest.raises(StreamAbortedError, match="abort"):
        handler.post_validation(response)
