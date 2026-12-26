"""Chat completion response and usage chunk metrics."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, patch

import pytest

from guidellm.mock_server.handlers.chat_completions import ChatCompletionsHandler
from guidellm.mock_server.models import ChatCompletionsRequest, StreamOptions
from guidellm.mock_server.multimodal import MultimodalPromptStats
from guidellm.schemas.mock_server import MockServerConfig
from tests.unit.mock_server.handlers.test_completions import _record_chunks


@pytest.mark.regression
@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("include_usage", [False, True])
@pytest.mark.parametrize("kind", ["text", "tool", "audio"])
async def test_chat_metrics(kind, enabled, include_usage):
    """
    Check metrics placement and delays for each output kind.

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
    handler = ChatCompletionsHandler(MockServerConfig(ttft_ms=2, itl_ms=1, **options))
    request = ChatCompletionsRequest(
        model="test",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=10,
    )
    if kind == "tool":
        request.tools = [{"type": "function", "function": {"name": "test"}}]
        request.tool_choice = "required"
    elif kind == "audio":
        request.modalities = ["audio"]

    stats = MultimodalPromptStats()
    payload = json.loads((await handler._handle_non_stream(request, stats)).body)
    request.stream = True
    request.stream_options = StreamOptions(include_usage=include_usage)
    chunks = await _record_chunks(await handler._handle_stream(request, stats))

    assert len(chunks) == {"text": 11, "tool": 4, "audio": 3}[kind] + include_usage
    assert all("metrics" not in chunk for chunk in chunks[:-1])
    assert ("usage" in chunks[-1]) == include_usage
    assert ("metrics" in chunks[-1]) == (enabled and include_usage)
    assert ("metrics" in payload) == enabled
    if not enabled:
        return

    metrics = payload["metrics"]
    assert metrics["time_to_first_content_token_ms"] is None
    spec = metrics["speculative_decoding"]
    if kind == "audio":
        assert spec["num_spec_steps"] == 0
        assert metrics["queue_time_ms"] == 0
        assert all(
            value is None
            for key, value in metrics.items()
            if key not in {"speculative_decoding", "queue_time_ms"}
        )
    else:
        assert spec["per_step_accepted"] == [0, 1, 3, 1]
        assert metrics["time_to_first_token_ms"] == 2
        assert metrics["generation_time_ms"] == 9

    if include_usage:
        streamed = chunks[-1]["metrics"]
        assert streamed["speculative_decoding"] == spec
        assert streamed["time_to_first_content_token_ms"] == (
            2 if kind == "text" else None
        )
        # Tool calls sleep once for each character in "{}".
        assert (
            streamed["generation_time_ms"]
            == {"text": 9, "tool": 2, "audio": None}[kind]
        )


@pytest.mark.regression
@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_chat_metrics_match_sampled_delays(stream):
    """
    With random delays, the timing fields add up to what the handler slept.

    ## WRITTEN BY AI ##
    """
    handler = ChatCompletionsHandler(
        MockServerConfig(
            ttft_ms=50,
            ttft_ms_std=10,
            itl_ms=20,
            itl_ms_std=5,
            enable_per_request_metrics=True,
        )
    )
    request = ChatCompletionsRequest(
        model="test",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=10,
        stream=stream,
        stream_options=StreamOptions(include_usage=True),
    )
    with patch("asyncio.sleep", new_callable=AsyncMock) as sleep:
        if stream:
            response = await handler._handle_stream(request, MultimodalPromptStats())
            metrics = (await _record_chunks(response))[-1]["metrics"]
        else:
            response = await handler._handle_non_stream(
                request, MultimodalPromptStats()
            )
            metrics = json.loads(response.body)["metrics"]

    ttft, *delays = [call.args[0] * 1000 for call in sleep.await_args_list]
    assert metrics["time_to_first_token_ms"] == pytest.approx(ttft)
    assert metrics["generation_time_ms"] == pytest.approx(sum(delays))
    assert metrics["mean_itl_ms"] == pytest.approx(sum(delays) / 9)
    assert "speculative_decoding" not in metrics
