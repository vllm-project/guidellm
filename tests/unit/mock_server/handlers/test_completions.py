from __future__ import annotations

import json
from unittest.mock import AsyncMock, patch

import pytest

from guidellm.mock_server.handlers.completions import CompletionsHandler
from guidellm.mock_server.models import CompletionsRequest, StreamOptions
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


async def _record_chunks(stream_response) -> list[dict]:
    recorder = _RecordingStream()
    await stream_response.streaming_fn(recorder)
    assert recorder.lines[-1] == "data: [DONE]"
    return [json.loads(line.removeprefix("data: ")) for line in recorder.lines[:-1]]


@pytest.mark.regression
@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("include_usage", [False, True])
async def test_completion_metrics(enabled, include_usage):
    """
    Only complete JSON and the usage chunk can carry metrics.

    ## WRITTEN BY AI ##
    """
    options = (
        {
            "enable_per_request_metrics": True,
            "per_request_spec_decode_metrics": "detailed",
        }
        if enabled
        else {}
    )
    handler = CompletionsHandler(MockServerConfig(ttft_ms=2, itl_ms=1, **options))
    request = CompletionsRequest(model="test", prompt="Hello", max_tokens=10)
    payload = json.loads((await handler._handle_non_stream(request)).body)
    request.stream = True
    request.stream_options = StreamOptions(include_usage=include_usage)
    chunks = await _record_chunks(await handler._handle_stream(request))

    assert len(chunks) == 11 + include_usage
    assert all("metrics" not in chunk for chunk in chunks[:-1])
    assert ("usage" in chunks[-1]) == include_usage
    assert ("metrics" in chunks[-1]) == (enabled and include_usage)
    assert ("metrics" in payload) == enabled
    if enabled:
        metrics = payload["metrics"]
        assert metrics["time_to_first_token_ms"] == 2
        assert metrics["time_to_first_content_token_ms"] is None
        assert metrics["generation_time_ms"] == 9
        assert metrics["speculative_decoding"]["per_step_accepted"] == [0, 1, 3, 1]
        if include_usage:
            assert chunks[-1]["metrics"] == {
                **metrics,
                "time_to_first_content_token_ms": 2,
            }


@pytest.mark.regression
@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_completion_metrics_match_sampled_delays(stream):
    """
    With random delays, the timing fields add up to what the handler slept.

    ## WRITTEN BY AI ##
    """
    handler = CompletionsHandler(
        MockServerConfig(
            ttft_ms=50,
            ttft_ms_std=10,
            itl_ms=20,
            itl_ms_std=5,
            enable_per_request_metrics=True,
        )
    )
    request = CompletionsRequest(
        model="test",
        prompt="Hello",
        max_tokens=10,
        stream=stream,
        stream_options=StreamOptions(include_usage=True),
    )
    with patch("asyncio.sleep", new_callable=AsyncMock) as sleep:
        if stream:
            response = await handler._handle_stream(request)
            metrics = (await _record_chunks(response))[-1]["metrics"]
        else:
            response = await handler._handle_non_stream(request)
            metrics = json.loads(response.body)["metrics"]

    ttft, *delays = [call.args[0] * 1000 for call in sleep.await_args_list]
    assert metrics["time_to_first_token_ms"] == pytest.approx(ttft)
    assert metrics["generation_time_ms"] == pytest.approx(sum(delays))
    assert metrics["mean_itl_ms"] == pytest.approx(sum(delays) / 9)
    assert "speculative_decoding" not in metrics
