from __future__ import annotations

import json

import pytest

from guidellm.mock_server.handlers.completions import CompletionsHandler
from guidellm.mock_server.models import CompletionsRequest
from guidellm.schemas.mock_server import MockServerConfig


class _RecordingStream:
    """Stands in for the Sanic stream the handler writes server-sent events to."""

    def __init__(self) -> None:
        self.lines: list[str] = []

    async def write(self, data: str) -> None:
        self.lines.extend(line for line in data.split("\n") if line)


async def _stream_completion(max_tokens: int) -> list[str]:
    handler = CompletionsHandler(MockServerConfig(ttft_ms=0.0, itl_ms=0.0))
    request = CompletionsRequest(
        model="test-model",
        prompt="Hello",
        max_tokens=max_tokens,
        stream=True,
        stream_options={"include_usage": True},
    )
    stream_response = await handler._handle_stream(request)
    recorder = _RecordingStream()
    await stream_response.streaming_fn(recorder)
    return recorder.lines


@pytest.mark.regression
@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("max_tokens", "stop", "expected"),
    [(None, None, 4), (None, [], 4), (6, None, 6), (2, ["."], 2)],
)
async def test_completion_token_count(stream, max_tokens, stop, expected):
    """
    With no stop sequences, use the requested length when given and the
    configured output length when the request has no token limit.

    ## WRITTEN BY AI ##
    """
    handler = CompletionsHandler(
        MockServerConfig(ttft_ms=0, itl_ms=0, output_tokens=4, output_tokens_std=0)
    )
    request = CompletionsRequest(
        model="test-model",
        prompt="Hello",
        max_tokens=max_tokens,
        stop=stop,
        stream=stream,
        stream_options={"include_usage": True} if stream else None,
    )
    if stream:
        response = await handler._handle_stream(request)
        recorder = _RecordingStream()
        await response.streaming_fn(recorder)
        assert recorder.lines[-1] == "data: [DONE]"
        chunks = [
            json.loads(line.removeprefix("data: ")) for line in recorder.lines[:-1]
        ]
        assert len(chunks) == expected + 2  # Token chunks, finish, and usage
        usage = chunks[-1]["usage"]
    else:
        response = await handler._handle_non_stream(request)
        usage = json.loads(response.body)["usage"]

    assert usage["completion_tokens"] == expected


class TestCompletionsHandlerStreaming:
    @pytest.mark.smoke
    @pytest.mark.regression
    @pytest.mark.asyncio
    async def test_stream_chunks_use_choice_index_zero(self):
        """
        Every streamed chunk reports ``choices[0].index == 0``. The index names the
        choice, not the token position, and the mock server only ever returns one
        choice.

        ## WRITTEN BY AI ##
        """
        lines = await _stream_completion(max_tokens=4)

        chunks = [
            json.loads(line[len("data: ") :])
            for line in lines
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        indexes = [choice["index"] for chunk in chunks for choice in chunk["choices"]]

        assert len(indexes) == 5  # four token chunks and the finish chunk
        assert indexes == [0] * len(indexes)
