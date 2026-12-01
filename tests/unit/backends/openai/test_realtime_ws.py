"""Tests for OpenAIWebSocketBackend.

## WRITTEN BY AI ##
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
from typing import Any

import pytest
import respx
from pydantic import ValidationError
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

from guidellm.backends.backend import Backend
from guidellm.backends.openai.websocket import OpenAIWebSocketBackend
from guidellm.schemas import GenerationRequest, RequestInfo, RequestTimings
from guidellm.schemas.backends import OpenAIWebSocketBackendArgs
from tests.unit.testing_utils import wait_until


@pytest.fixture(autouse=True)
def _patch_pcm16_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Avoid torchcodec decode in unit tests; handler chunks audio in format()."""
    monkeypatch.setattr(
        "guidellm.backends.openai.request_handlers.pcm16_append_b64_chunks",
        lambda *a, **k: ["YWFhYQ=="],
    )


def _make_ws_backend(**kwargs: Any) -> OpenAIWebSocketBackend:
    return OpenAIWebSocketBackend(OpenAIWebSocketBackendArgs(**kwargs))


async def _bounded_ws_recv(ws: object, *, timeout: float = 5.0) -> None:
    """Recv once with a cap so stub handlers never block ``serve()`` teardown."""
    with contextlib.suppress(asyncio.TimeoutError, ConnectionClosed):
        await asyncio.wait_for(ws.recv(), timeout=timeout)


@pytest.mark.asyncio
async def test_resolve_streams_deltas_and_done() -> None:
    """Fake server speaks vLLM-style realtime events; PCM path is patched."""

    async def handler(ws: object) -> None:
        await ws.send(
            json.dumps({"type": "session.created", "id": "sess-x", "created": 0})
        )
        commits: list[bool | None] = []
        while True:
            msg = await ws.recv()
            data = json.loads(msg if isinstance(msg, str) else msg.decode())
            if data.get("type") == "input_audio_buffer.commit":
                commits.append(data.get("final"))
                if data.get("final"):
                    break
        assert commits == [False, True]
        await ws.send(json.dumps({"type": "transcription.delta", "delta": "hi"}))
        await ws.send(
            json.dumps(
                {
                    "type": "transcription.done",
                    "text": "hi",
                    "usage": {
                        "prompt_tokens": 5,
                        "completion_tokens": 1,
                        "total_tokens": 6,
                    },
                }
            )
        )

    async with serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        be = _make_ws_backend(
            target=f"http://127.0.0.1:{port}",
            model="test-model",
            validate_backend=False,
        )
        await be.process_startup()
        req = GenerationRequest(
            request_id="r1",
            columns={
                "audio_column": [
                    {"audio": b"fake", "format": "mp3", "file_name": "f.mp3"}
                ]
            },
        )
        info = RequestInfo(timings=RequestTimings())
        out: list = []
        async for item in be.resolve(req, info):
            out.append(item)
        await be.process_shutdown()

    assert len(out) == 2
    assert out[0][0] is None
    final_resp, _ = out[1]
    assert final_resp.text == "hi"
    assert final_resp.input_metrics.audio_tokens == 5
    assert final_resp.output_metrics.text_tokens == 1


@pytest.mark.asyncio
async def test_empty_delta_does_not_count_as_ignored_event() -> None:
    """Empty transcription.delta updates request iteration without token timing.

    ## WRITTEN BY AI ##
    """

    async def handler(ws: object) -> None:
        await ws.send(
            json.dumps({"type": "session.created", "id": "sess-x", "created": 0})
        )
        while True:
            msg = await ws.recv()
            data = json.loads(msg if isinstance(msg, str) else msg.decode())
            if data.get("type") == "input_audio_buffer.commit" and data.get("final"):
                break
        await ws.send(json.dumps({"type": "transcription.delta", "delta": ""}))
        await ws.send(
            json.dumps(
                {
                    "type": "transcription.done",
                    "text": "ok",
                    "usage": {
                        "prompt_tokens": 1,
                        "completion_tokens": 1,
                        "total_tokens": 2,
                    },
                }
            )
        )

    async with serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        be = _make_ws_backend(
            target=f"http://127.0.0.1:{port}",
            model="test-model",
            validate_backend=False,
        )
        await be.process_startup()
        req = GenerationRequest(
            request_id="r1",
            columns={"audio_column": [{"audio": b"fake"}]},
        )
        info = RequestInfo(timings=RequestTimings())
        out: list = []
        async for item in be.resolve(req, info):
            out.append(item)
        await be.process_shutdown()

    assert len(out) == 2
    _, final_info = out[1]
    assert final_info.timings.request_iterations >= 1
    assert final_info.timings.token_iterations == 1


@pytest.mark.asyncio
async def test_done_without_deltas_sets_first_token_and_prefetch_yield() -> None:
    """Only ``transcription.done`` (no deltas): TTFT and two yields match delta path."""

    async def handler(ws: object) -> None:
        await ws.send(
            json.dumps({"type": "session.created", "id": "sess-x", "created": 0})
        )
        commits: list[bool | None] = []
        while True:
            msg = await ws.recv()
            data = json.loads(msg if isinstance(msg, str) else msg.decode())
            if data.get("type") == "input_audio_buffer.commit":
                commits.append(data.get("final"))
                if data.get("final"):
                    break
        assert commits == [False, True]
        await ws.send(
            json.dumps(
                {
                    "type": "transcription.done",
                    "text": "only-done",
                    "usage": {
                        "prompt_tokens": 2,
                        "completion_tokens": 7,
                        "total_tokens": 9,
                    },
                }
            )
        )

    async with serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        be = _make_ws_backend(
            target=f"http://127.0.0.1:{port}",
            model="test-model",
            validate_backend=False,
        )
        await be.process_startup()
        req = GenerationRequest(
            request_id="r1",
            columns={
                "audio_column": [
                    {"audio": b"fake", "format": "mp3", "file_name": "f.mp3"}
                ]
            },
        )
        info = RequestInfo(timings=RequestTimings())
        out: list = []
        async for item in be.resolve(req, info):
            out.append(item)
        await be.process_shutdown()

    assert len(out) == 2
    prefetch, prefetch_info = out[0]
    assert prefetch is None
    assert prefetch_info.timings.first_token_iteration is not None
    assert prefetch_info.timings.last_token_iteration is not None
    assert prefetch_info.timings.token_iterations == 1
    final_resp, final_info = out[1]
    assert final_resp.text == "only-done"
    assert final_resp.input_metrics.audio_tokens == 2
    assert final_resp.output_metrics.text_tokens == 7
    assert final_info.timings.request_end is not None


@pytest.mark.asyncio
async def test_server_error_event_raises() -> None:
    async def handler(ws: object) -> None:
        await ws.send(
            json.dumps({"type": "session.created", "id": "sess-x", "created": 0})
        )
        while True:
            msg = await ws.recv()
            data = json.loads(msg if isinstance(msg, str) else msg.decode())
            if data.get("type") == "input_audio_buffer.commit" and not data.get(
                "final"
            ):
                await ws.send(
                    json.dumps({"type": "error", "error": "bad", "code": "e1"})
                )
                await _bounded_ws_recv(ws)
                return

    async with serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        be = _make_ws_backend(
            target=f"http://127.0.0.1:{port}",
            model="m",
            validate_backend=False,
        )
        await be.process_startup()
        req = GenerationRequest(
            request_id="r1",
            columns={"audio_column": [{"audio": b"x"}]},
        )
        info = RequestInfo(timings=RequestTimings())
        with pytest.raises(RuntimeError, match="bad"):
            async for _ in be.resolve(req, info):
                pass
        await be.process_shutdown()


@pytest.mark.asyncio
async def test_first_message_error_event_raises() -> None:
    async def handler(ws: object) -> None:
        await ws.send(json.dumps({"type": "error", "error": "auth failed"}))

    async with serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        be = _make_ws_backend(
            target=f"http://127.0.0.1:{port}",
            model="m",
            validate_backend=False,
        )
        await be.process_startup()
        req = GenerationRequest(
            request_id="r1",
            columns={"audio_column": [{"audio": b"x"}]},
        )
        info = RequestInfo(timings=RequestTimings())
        with pytest.raises(RuntimeError, match="auth failed"):
            async for _ in be.resolve(req, info):
                pass
        await be.process_shutdown()


@pytest.mark.asyncio
async def test_first_message_not_session_created_raises() -> None:
    async def handler(ws: object) -> None:
        await ws.send(json.dumps({"type": "unexpected.ping"}))

    async with serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        be = _make_ws_backend(
            target=f"http://127.0.0.1:{port}",
            model="m",
            validate_backend=False,
        )
        await be.process_startup()
        req = GenerationRequest(
            request_id="r1",
            columns={"audio_column": [{"audio": b"x"}]},
        )
        info = RequestInfo(timings=RequestTimings())
        with pytest.raises(RuntimeError, match="session.created"):
            async for _ in be.resolve(req, info):
                pass
        await be.process_shutdown()


@pytest.mark.asyncio
async def test_invalid_json_from_server_raises() -> None:
    async def handler(ws: object) -> None:
        await ws.send(
            json.dumps({"type": "session.created", "id": "sess-x", "created": 0})
        )
        while True:
            msg = await ws.recv()
            data = json.loads(msg if isinstance(msg, str) else msg.decode())
            if data.get("type") == "input_audio_buffer.commit" and data.get("final"):
                break
        await ws.send("{not-json")

    async with serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        be = _make_ws_backend(
            target=f"http://127.0.0.1:{port}",
            model="m",
            validate_backend=False,
        )
        await be.process_startup()
        req = GenerationRequest(
            request_id="r1",
            columns={"audio_column": [{"audio": b"x"}]},
        )
        info = RequestInfo(timings=RequestTimings())
        with pytest.raises(RuntimeError, match="Invalid JSON"):
            async for _ in be.resolve(req, info):
                pass
        await be.process_shutdown()


@pytest.mark.asyncio
async def test_resolve_requires_process_startup() -> None:
    be = _make_ws_backend(
        target="http://127.0.0.1:9",
        model="m",
        validate_backend=False,
    )
    req = GenerationRequest(
        request_id="r1",
        columns={"audio_column": [{"audio": b"x"}]},
    )
    info = RequestInfo(timings=RequestTimings())
    with pytest.raises(RuntimeError, match="started"):
        async for _ in be.resolve(req, info):
            pass


@pytest.mark.asyncio
async def test_resolve_rejects_history() -> None:
    be = _make_ws_backend(
        target="http://127.0.0.1:9",
        model="m",
        validate_backend=False,
    )
    await be.process_startup()
    prev = GenerationRequest(request_id="prev", columns={})
    req = GenerationRequest(
        request_id="r1",
        columns={"audio_column": [{"audio": b"x"}]},
    )
    info = RequestInfo(timings=RequestTimings())
    with pytest.raises(NotImplementedError, match="history"):
        async for _ in be.resolve(req, info, history=[(prev, None)]):
            pass
    await be.process_shutdown()


@pytest.mark.asyncio
async def test_resolve_rejects_wrong_audio_column_count() -> None:
    be = _make_ws_backend(
        target="http://127.0.0.1:9",
        model="m",
        validate_backend=False,
    )
    await be.process_startup()
    info = RequestInfo(timings=RequestTimings())

    async def drain(req: GenerationRequest) -> None:
        async for _ in be.resolve(req, info):
            pass

    req_empty = GenerationRequest(request_id="r1", columns={"audio_column": []})
    with pytest.raises(ValueError, match="exactly one"):
        await drain(req_empty)
    req_two = GenerationRequest(
        request_id="r2",
        columns={"audio_column": [{"audio": b"a"}, {"audio": b"b"}]},
    )
    with pytest.raises(ValueError, match="exactly one"):
        await drain(req_two)
    await be.process_shutdown()


@pytest.mark.asyncio
@pytest.mark.timeout(45)
async def test_resolve_cancelled_after_delta_yields_partial_then_reraises() -> None:
    delta_seen = asyncio.Event()

    async def handler(ws: object) -> None:
        await ws.send(json.dumps({"type": "session.created", "id": "s", "created": 0}))
        while True:
            msg = await ws.recv()
            data = json.loads(msg if isinstance(msg, str) else msg.decode())
            if data.get("type") == "input_audio_buffer.commit" and data.get("final"):
                break
        await ws.send(json.dumps({"type": "transcription.delta", "delta": "partial"}))
        delta_seen.set()
        await _bounded_ws_recv(ws)

    results: list = []
    async with serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        be = _make_ws_backend(
            target=f"http://127.0.0.1:{port}",
            model="m",
            validate_backend=False,
        )
        await be.process_startup()
        req = GenerationRequest(
            request_id="r1",
            columns={"audio_column": [{"audio": b"x"}]},
        )
        info = RequestInfo(timings=RequestTimings())

        async def collect() -> None:
            async for item in be.resolve(req, info):
                results.append(item)

        task = asyncio.create_task(collect())
        await asyncio.wait_for(delta_seen.wait(), timeout=5.0)
        await wait_until(lambda: len(results) >= 1, timeout=5.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await be.process_shutdown()

    assert len(results) == 2
    assert results[0][0] is None
    assert results[1][0] is not None
    assert results[1][0].text == "partial"


@pytest.mark.asyncio
async def test_non_object_json_after_handshake_raises() -> None:
    async def handler(ws: object) -> None:
        await ws.send(json.dumps({"type": "session.created", "id": "s", "created": 0}))
        while True:
            msg = await ws.recv()
            data = json.loads(msg if isinstance(msg, str) else msg.decode())
            if data.get("type") == "input_audio_buffer.commit" and data.get("final"):
                break
        await ws.send("[]")

    async with serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        be = _make_ws_backend(
            target=f"http://127.0.0.1:{port}",
            model="m",
            validate_backend=False,
        )
        await be.process_startup()
        req = GenerationRequest(
            request_id="r1",
            columns={"audio_column": [{"audio": b"x"}]},
        )
        info = RequestInfo(timings=RequestTimings())
        with pytest.raises(RuntimeError, match="JSON object"):
            async for _ in be.resolve(req, info):
                pass
        await be.process_shutdown()


@pytest.mark.asyncio
async def test_excessive_ignored_events_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "guidellm.backends.openai.websocket._MAX_IGNORED_WS_EVENT_TYPES",
        2,
    )

    async def handler(ws: object) -> None:
        await ws.send(json.dumps({"type": "session.created", "id": "s", "created": 0}))
        while True:
            msg = await ws.recv()
            data = json.loads(msg if isinstance(msg, str) else msg.decode())
            if data.get("type") == "input_audio_buffer.commit" and data.get("final"):
                break
        for _ in range(10):
            await ws.send(json.dumps({"type": "noise.event"}))

    async with serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        be = _make_ws_backend(
            target=f"http://127.0.0.1:{port}",
            model="m",
            validate_backend=False,
        )
        await be.process_startup()
        req = GenerationRequest(
            request_id="r1",
            columns={"audio_column": [{"audio": b"x"}]},
        )
        info = RequestInfo(timings=RequestTimings())
        with pytest.raises(RuntimeError, match="Exceeded maximum"):
            async for _ in be.resolve(req, info):
                pass
        await be.process_shutdown()


@pytest.mark.asyncio
async def test_available_models_parses_response(httpx2_mock: respx.Router) -> None:
    httpx2_mock.route(url="http://127.0.0.1:9/v1/models").respond(
        json={"data": [{"id": "a"}, {"id": "b"}]}
    )
    be = _make_ws_backend(
        target="http://127.0.0.1:9",
        validate_backend=False,
    )
    await be.process_startup()
    assert await be.available_models() == ["a", "b"]
    await be.process_shutdown()


@pytest.mark.asyncio
async def test_resolve_raises_when_no_model_and_empty_catalog(
    httpx2_mock: respx.Router,
) -> None:
    httpx2_mock.route(url="http://127.0.0.1:9/v1/models").respond(json={"data": []})
    be = _make_ws_backend(
        target="http://127.0.0.1:9",
        model="",
        validate_backend=False,
    )
    await be.process_startup()
    req = GenerationRequest(
        request_id="r1",
        columns={"audio_column": [{"audio": b"x"}]},
    )
    info = RequestInfo(timings=RequestTimings())
    with pytest.raises(RuntimeError, match="No model configured"):
        async for _ in be.resolve(req, info):
            pass
    await be.process_shutdown()


@pytest.mark.asyncio
async def test_resolve_invalid_ws_target_url_raises() -> None:
    be = _make_ws_backend(
        target="",
        model="m",
        validate_backend=False,
    )
    await be.process_startup()
    req = GenerationRequest(
        request_id="r1",
        columns={"audio_column": [{"audio": b"x"}]},
    )
    info = RequestInfo(timings=RequestTimings())
    with pytest.raises(ValueError, match="Invalid target"):
        async for _ in be.resolve(req, info):
            pass
    await be.process_shutdown()


@pytest.mark.asyncio
async def test_error_event_dict_formatted_message() -> None:
    async def handler(ws: object) -> None:
        await ws.send(
            json.dumps(
                {
                    "type": "error",
                    "error": {"message": "auth failed", "code": "401"},
                }
            )
        )

    async with serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        be = _make_ws_backend(
            target=f"http://127.0.0.1:{port}",
            model="m",
            validate_backend=False,
        )
        await be.process_startup()
        req = GenerationRequest(
            request_id="r1",
            columns={"audio_column": [{"audio": b"x"}]},
        )
        info = RequestInfo(timings=RequestTimings())
        with pytest.raises(RuntimeError, match="401"):
            async for _ in be.resolve(req, info):
                pass
        await be.process_shutdown()


def test_openai_websocket_backend_args_model() -> None:
    """## WRITTEN BY AI ##"""
    a = OpenAIWebSocketBackendArgs(target="http://localhost:8000", model="x")
    assert a.request_format == "/v1/realtime"
    assert a.chunk_samples == 3200
    assert a.timeout is None
    assert a.websocket_backend_rtf == 0


_PCM16_BYTES_PER_SECOND = 16_000 * 2


def _pcm16_b64(seconds: float) -> str:
    return base64.b64encode(b"\x00" * int(seconds * _PCM16_BYTES_PER_SECOND)).decode(
        "ascii"
    )


class _ScriptedRealtimeSocket:
    def __init__(
        self,
        trace: list[tuple[object, ...]],
        *,
        on_append: Any = None,
    ) -> None:
        self._trace = trace
        self._announced = False
        self._on_append = on_append

    async def __aenter__(self) -> _ScriptedRealtimeSocket:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None

    async def send(self, message: str | bytes) -> None:
        text = message.decode() if isinstance(message, bytes) else message
        payload = json.loads(text)
        kind = payload.get("type")
        if kind == "input_audio_buffer.append":
            self._trace.append(("send", "append"))
            if self._on_append is not None:
                self._on_append()
        elif kind == "input_audio_buffer.commit":
            self._trace.append(("send", "commit", payload.get("final")))
        else:
            self._trace.append(("send", kind))

    async def recv(self) -> str:
        if not self._announced:
            self._announced = True
            return json.dumps({"type": "session.created", "id": "s", "created": 0})
        return json.dumps(
            {
                "type": "transcription.done",
                "text": "ok",
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "total_tokens": 2,
                },
            }
        )


@pytest.mark.sanity
def test_websocket_backend_rtf_accepts_field_name() -> None:
    """## WRITTEN BY AI ##"""
    args = OpenAIWebSocketBackendArgs.model_validate(
        {"target": "http://localhost:8000", "websocket_backend_rtf": 1}
    )
    assert args.websocket_backend_rtf == 1


@pytest.mark.sanity
@pytest.mark.parametrize("key", ["websocket-backend-rtf", "websocket_backend_RTF"])
def test_websocket_backend_rtf_rejects_aliases(key: str) -> None:
    """## WRITTEN BY AI ##"""
    with pytest.raises(ValidationError):
        OpenAIWebSocketBackendArgs.model_validate(
            {"target": "http://localhost:8000", key: 1}
        )


@pytest.mark.sanity
@pytest.mark.parametrize("value", [-0.1, float("inf"), float("nan")])
def test_websocket_backend_rtf_rejects_negative_and_non_finite(value: float) -> None:
    """## WRITTEN BY AI ##"""
    with pytest.raises(ValidationError):
        OpenAIWebSocketBackendArgs(
            target="http://localhost:8000",
            websocket_backend_rtf=value,
        )


@pytest.mark.sanity
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("rtf", "send_cost", "expected_sleeps"),
    [
        (0, 0.2, []),
        (1, 0.1, [0.15, 0.4]),
        (2, 0.05, [0.45, 0.95]),
        (0.5, 0.05, [0.075, 0.2]),
        (1, 1.0, [0.0, 0.0]),
    ],
)
async def test_resolve_paces_audio_appends_by_rtf(
    monkeypatch: pytest.MonkeyPatch,
    rtf: float,
    send_cost: float,
    expected_sleeps: list[float],
) -> None:
    """## WRITTEN BY AI ##"""
    durations = (0.25, 0.5)
    trace: list[tuple[object, ...]] = []
    clock = {"t": 0.0}

    def _monotonic() -> float:
        if rtf == 0:
            raise AssertionError("rtf 0 must not read the pace clock")
        return clock["t"]

    def _on_append() -> None:
        clock["t"] += send_cost

    async def _sleep(delay: float) -> None:
        trace.append(("sleep", delay))
        clock["t"] += delay

    monkeypatch.setattr(
        "guidellm.backends.openai.request_handlers.pcm16_append_b64_chunks",
        lambda *_args, **_kwargs: [_pcm16_b64(seconds) for seconds in durations],
    )
    monkeypatch.setattr(
        "guidellm.backends.openai.websocket.ws_connect",
        lambda *_args, **_kwargs: _ScriptedRealtimeSocket(trace, on_append=_on_append),
    )
    monkeypatch.setattr("guidellm.backends.openai.websocket.asyncio.sleep", _sleep)
    monkeypatch.setattr(
        "guidellm.backends.openai.websocket.time.monotonic",
        _monotonic,
    )

    backend = _make_ws_backend(
        target="http://127.0.0.1:9",
        model="m",
        validate_backend=False,
        websocket_backend_rtf=rtf,
    )
    await backend.process_startup()
    request = GenerationRequest(
        request_id="rtf",
        columns={"audio_column": [{"audio": b"fake"}]},
    )
    info = RequestInfo(timings=RequestTimings())
    responses = [item async for item in backend.resolve(request, info)]
    await backend.process_shutdown()

    assert backend.info["websocket_backend_rtf"] == rtf
    assert responses[-1][0].text == "ok"
    expected: list[tuple[object, ...]] = [("send", "session.update")]
    for index, _duration in enumerate(durations):
        expected.append(("send", "append"))
        if rtf > 0:
            expected.append(("sleep", pytest.approx(expected_sleeps[index])))
    expected.extend([("send", "commit", False), ("send", "commit", True)])
    assert trace == expected


def test_openai_websocket_backend_args_rejects_non_path_request_format() -> None:
    """## WRITTEN BY AI ##"""
    with pytest.raises(ValidationError):
        OpenAIWebSocketBackendArgs(
            target="http://localhost:8000",
            request_format="realtime",
        )


def test_openai_websocket_backend_args_accepts_explicit_v1_realtime() -> None:
    """## WRITTEN BY AI ##"""
    args = OpenAIWebSocketBackendArgs(
        target="http://localhost:8000",
        request_format="/v1/realtime",
    )
    assert args.request_format == "/v1/realtime"


def test_openai_websocket_backend_resolves_websocket_path_from_request_format() -> None:
    """## WRITTEN BY AI ##"""
    backend = Backend.create(
        OpenAIWebSocketBackendArgs(
            target="http://127.0.0.1:9",
            request_format="/v1/realtime",
        )
    )
    assert backend.websocket_path == "/v1/realtime"


def test_openai_websocket_backend_args_invalid_request_format_rejected() -> None:
    """## WRITTEN BY AI ##"""
    with pytest.raises(ValidationError):
        OpenAIWebSocketBackendArgs(
            target="http://localhost:8000",
            request_format="nope",
        )


@pytest.mark.sanity
def test_openai_websocket_backend_args_reads_api_key_file(tmp_path) -> None:
    """## WRITTEN BY AI ##"""
    key_file = tmp_path / "api_key"
    key_file.write_text("  sk-ws-secret\n", encoding="utf-8")

    args = OpenAIWebSocketBackendArgs(
        target="http://localhost:8000", api_key_file=key_file
    )

    assert args.api_key is not None
    assert args.api_key.get_secret_value() == "sk-ws-secret"
    assert "sk-ws-secret" not in json.dumps(args.model_dump(mode="json"))
    assert OpenAIWebSocketBackend(args)._build_headers() == {
        "Authorization": "Bearer sk-ws-secret"
    }


@pytest.mark.sanity
def test_openai_websocket_backend_args_api_key_file_errors(tmp_path) -> None:
    """## WRITTEN BY AI ##"""
    key_file = tmp_path / "api_key"
    key_file.write_text("sk-ws-secret", encoding="utf-8")
    with pytest.raises(ValidationError, match="api_key_file") as exc_info:
        OpenAIWebSocketBackendArgs(
            target="http://localhost:8000", api_key="x", api_key_file=key_file
        )
    assert "sk-ws-secret" not in str(exc_info.value)

    missing = tmp_path / "missing"
    with pytest.raises(ValidationError, match=str(missing)):
        OpenAIWebSocketBackendArgs(target="http://localhost:8000", api_key_file=missing)

    key_file.write_text("\n", encoding="utf-8")
    with pytest.raises(ValidationError, match=str(key_file)):
        OpenAIWebSocketBackendArgs(
            target="http://localhost:8000", api_key_file=key_file
        )


@pytest.mark.asyncio
async def test_resolve_records_round_trip_timings() -> None:
    """Round-trip send/receive timestamps are recorded during resolve.

    ## WRITTEN BY AI ##
    """

    async def handler(ws: object) -> None:
        await ws.send(
            json.dumps({"type": "session.created", "id": "sess-rtt", "created": 0})
        )
        while True:
            msg = await ws.recv()
            data = json.loads(msg if isinstance(msg, str) else msg.decode())
            if data.get("type") == "input_audio_buffer.commit" and data.get("final"):
                break
        await ws.send(json.dumps({"type": "transcription.delta", "delta": "hi"}))
        await ws.send(
            json.dumps(
                {
                    "type": "transcription.done",
                    "text": "hi",
                    "usage": {
                        "prompt_tokens": 5,
                        "completion_tokens": 1,
                        "total_tokens": 6,
                    },
                }
            )
        )

    async with serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        be = _make_ws_backend(
            target=f"http://127.0.0.1:{port}",
            model="m",
            validate_backend=False,
        )
        await be.process_startup()
        req = GenerationRequest(
            request_id="rtt",
            columns={
                "audio_column": [
                    {"audio": b"fake", "format": "mp3", "file_name": "f.mp3"}
                ]
            },
        )
        info = RequestInfo(timings=RequestTimings())
        async for _ in be.resolve(req, info):
            pass
        await be.process_shutdown()

    t = info.timings
    # one patched chunk -> session.update + 1 append + 2 commits = 4 sends
    assert t.request_sent_count == 4
    assert t.last_request_sent is not None
    assert t.request_sent_sum > 0
    # one non-empty delta received
    assert t.token_received_count == 1
    assert t.token_received_sum > 0
    # tokens arrive after the last packet is sent -> last round trip >= 0
    assert t.last_token_iteration is not None
    assert t.last_token_iteration >= t.last_request_sent


@pytest.mark.asyncio
async def test_resolve_records_round_trip_timings_done_only() -> None:
    """Send/receive timings are recorded when text arrives only on done.

    ## WRITTEN BY AI ##
    """

    async def handler(ws: object) -> None:
        await ws.send(
            json.dumps({"type": "session.created", "id": "sess-done", "created": 0})
        )
        while True:
            msg = await ws.recv()
            data = json.loads(msg if isinstance(msg, str) else msg.decode())
            if data.get("type") == "input_audio_buffer.commit" and data.get("final"):
                break
        await ws.send(
            json.dumps(
                {
                    "type": "transcription.done",
                    "text": "hello",
                    "usage": {
                        "prompt_tokens": 5,
                        "completion_tokens": 1,
                        "total_tokens": 6,
                    },
                }
            )
        )

    async with serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        be = _make_ws_backend(
            target=f"http://127.0.0.1:{port}",
            model="m",
            validate_backend=False,
        )
        await be.process_startup()
        req = GenerationRequest(
            request_id="rtt-done",
            columns={
                "audio_column": [
                    {"audio": b"fake", "format": "mp3", "file_name": "f.mp3"}
                ]
            },
        )
        info = RequestInfo(timings=RequestTimings())
        async for _ in be.resolve(req, info):
            pass
        await be.process_shutdown()

    t = info.timings
    assert t.request_sent_count == 4
    assert t.last_request_sent is not None
    assert t.token_received_count == 1
    assert t.token_received_sum > 0
