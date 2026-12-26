from __future__ import annotations

import asyncio
import base64
import json
import logging
import math
import multiprocessing
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import httpx2
import pytest
import pytest_asyncio
from pydantic import ValidationError
from sanic import Sanic
from transformers import AutoTokenizer

from guidellm.mock_server.server import MockServer
from guidellm.schemas.mock_server.config import MockServerConfig
from tests.fixtures.tokenizers import MINIMAL_TOKENIZER_DIR


# Start server in a separate process
def _start_server_process(
    config: MockServerConfig,
    chat_template: str | None = None,
):
    server = MockServer(config)
    if chat_template is not None:
        server.chat_handler.tokenizer.chat_template = chat_template
    # Disable Sanic access logs / MOTD so ANSI formatters do not clobber pytest's TTY.
    server.run(access_log=False)


@asynccontextmanager
async def _run_mock_server(
    config: MockServerConfig,
    chat_template: str | None = None,
) -> AsyncGenerator[str, None]:
    base_url = f"http://{config.host}:{config.port}"
    server_process = multiprocessing.Process(
        target=_start_server_process,
        args=(config, chat_template),
    )
    server_process.start()

    async def wait_for_startup() -> None:
        poll_frequency = 1.0
        async with httpx2.AsyncClient() as client:
            while True:
                try:
                    response = await client.get(f"{base_url}/health", timeout=1.0)
                    if response.status_code == 200:
                        return
                except (httpx2.RequestError, httpx2.TimeoutException):
                    pass
                await asyncio.sleep(poll_frequency)
                poll_frequency = min(poll_frequency * 1.5, 2.0)

    try:
        try:
            await asyncio.wait_for(wait_for_startup(), timeout=30.0)
        except TimeoutError:
            pytest.fail(f"MockServer on port {config.port} failed to start")
        yield base_url
    finally:
        server_process.terminate()
        server_process.join(timeout=5)
        if server_process.is_alive():
            server_process.kill()
            server_process.join(timeout=5)


@pytest_asyncio.fixture(scope="class")
async def mock_server_instance():
    """Instance-level fixture that provides a running server for HTTP testing."""

    config = MockServerConfig(
        host="127.0.0.1",
        port=8012,
        model="test-model",
        ttft_ms=10.0,
        itl_ms=1.0,
        request_latency=0.1,
    )
    async with _run_mock_server(config) as base_url:
        yield base_url, config


class TestMockServerConfig:
    """Test suite for MockServerConfig class."""

    @pytest.mark.smoke
    def test_default_initialization(self):
        """Test MockServerConfig initialization with default values."""
        config = MockServerConfig()
        assert config.host == "127.0.0.1"
        assert config.port == 8000
        assert config.workers == 1
        assert config.model == "llama-3.1-8b-instruct"
        assert config.processor is None
        assert config.request_latency == 3.0
        assert config.request_latency_std == 0.0
        assert config.ttft_ms == 150.0
        assert config.ttft_ms_std == 0.0
        assert config.itl_ms == 10.0
        assert config.itl_ms_std == 0.0
        assert config.output_tokens == 128
        assert config.output_tokens_std == 0.0
        assert config.enable_per_request_metrics is False
        assert config.per_request_spec_decode_metrics == "none"
        assert config.num_speculative_tokens == 3
        assert config.spec_acceptance == [0, 1, 3, 2]
        assert config.fail_after_requests is None
        assert config.max_concurrent_requests is None
        assert config.log_request_received is False

    @pytest.mark.smoke
    @pytest.mark.parametrize(
        ("kwargs", "expected_values"),
        [
            (
                {"host": "127.0.0.1", "port": 9000, "model": "custom-model"},
                {"host": "127.0.0.1", "port": 9000, "model": "custom-model"},
            ),
            (
                {"request_latency": 1.5, "ttft_ms": 100.0, "output_tokens": 256},
                {"request_latency": 1.5, "ttft_ms": 100.0, "output_tokens": 256},
            ),
        ],
    )
    def test_custom_initialization(self, kwargs, expected_values):
        """Test MockServerConfig initialization with custom values."""
        config = MockServerConfig(**kwargs)
        for key, expected_value in expected_values.items():
            assert getattr(config, key) == expected_value

    @pytest.mark.sanity
    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("port", "not_int"),
            ("request_latency", "not_float"),
            ("output_tokens", "not_int"),
            ("enable_per_request_metrics", "not_bool"),
            ("per_request_spec_decode_metrics", "invalid"),
            ("num_speculative_tokens", 0),
            ("spec_acceptance", []),
            ("spec_acceptance", [1, -1]),
        ],
    )
    def test_invalid_initialization_values(self, field, value):
        """Test MockServerConfig with invalid field values."""
        kwargs = {field: value}
        with pytest.raises(ValidationError):
            MockServerConfig(**kwargs)


class TestMockServer:
    """Test suite for MockServer class."""

    @pytest.mark.smoke
    def test_class_signatures(self):
        """Test MockServer class signatures and attributes."""
        assert hasattr(MockServer, "__init__")
        assert hasattr(MockServer, "run")
        assert hasattr(MockServer, "_setup_middleware")
        assert hasattr(MockServer, "_setup_routes")
        assert hasattr(MockServer, "_setup_error_handlers")

    @pytest.mark.sanity
    def test_invalid_initialization_missing(self):
        """Test MockServer initialization without required config."""
        with pytest.raises(TypeError):
            MockServer()

    @pytest.mark.sanity
    @pytest.mark.asyncio
    @pytest.mark.parametrize("enabled", [True, False])
    async def test_log_request_received(
        self, enabled: bool, caplog: pytest.LogCaptureFixture
    ):
        """Log request arrival only when log_request_received is enabled.

        ## WRITTEN BY AI ##
        """
        config = MockServerConfig(log_request_received=enabled)
        server = MockServer(config)
        # httpx2 does not send an ASGI lifespan. Mark the app as ASGI and run
        # startup so Sanic finalizes routing before the in-process request.
        # Touchup rewrites Sanic methods in place, so leave it off here.
        server.app.asgi = True
        server.app.config.TOUCHUP = False
        try:
            await server.app._startup()
            transport = httpx2.ASGITransport(app=server.app)
            async with httpx2.AsyncClient(
                transport=transport, base_url="http://test"
            ) as client:
                with caplog.at_level(logging.INFO, logger="sanic.root"):
                    response = await client.get("/health")
            assert response.status_code == 200
            received = [
                record.message
                for record in caplog.records
                if record.message.startswith("Request received:")
            ]
            if enabled:
                assert any("GET /health" in message for message in received)
            else:
                assert received == []
        finally:
            Sanic.unregister_app(server.app)


class TestMockServerEndpoints:
    """Test suite for MockServer HTTP endpoints with real server instances."""

    @pytest.mark.smoke
    @pytest.mark.asyncio
    async def test_health_endpoint(self, mock_server_instance):
        """Test the health check endpoint."""
        server_url, _ = mock_server_instance

        async with httpx2.AsyncClient() as client:
            response = await client.get(f"{server_url}/health", timeout=5.0)
            assert response.status_code == 200

            data = response.json()
            assert "status" in data
            assert data["status"] == "healthy"
            assert "timestamp" in data
            assert isinstance(data["timestamp"], int | float)

    @pytest.mark.smoke
    @pytest.mark.asyncio
    async def test_models_endpoint(self, mock_server_instance):
        """Test the models listing endpoint."""
        server_url, _ = mock_server_instance

        async with httpx2.AsyncClient() as client:
            response = await client.get(f"{server_url}/v1/models", timeout=5.0)
            assert response.status_code == 200

            data = response.json()
            assert "object" in data
            assert data["object"] == "list"
            assert "data" in data
            assert isinstance(data["data"], list)
            assert len(data["data"]) > 0

            model = data["data"][0]
            assert "id" in model
            assert "object" in model
            assert "created" in model
            assert "owned_by" in model
            assert model["object"] == "model"
            assert model["owned_by"] == "guidellm-mock"
            assert model["id"] == "test-model"

    @pytest.mark.regression
    @pytest.mark.asyncio
    async def test_audio_translations_returns_filename_string(
        self, mock_server_instance
    ):
        """Test audio translations serialize the uploaded filename as a string.

        ## WRITTEN BY AI ##
        """
        server_url, config = mock_server_instance

        async with httpx2.AsyncClient() as client:
            response = await client.post(
                f"{server_url}/v1/audio/translations",
                files={"file": ("audio.wav", b"mock audio", "audio/wav")},
                data={"model": config.model},
                timeout=5.0,
            )

        assert response.status_code == 200
        data = response.json()
        assert data["filename"] == "audio.wav"
        assert isinstance(data["filename"], str)

    @pytest.mark.smoke
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("payload", "expected_fields"),
        [
            (
                {
                    "model": "test-model",
                    "messages": [{"role": "user", "content": "Hello!"}],
                    "max_tokens": 10,
                },
                ["choices", "usage", "model", "object"],
            ),
            (
                {
                    "model": "test-model",
                    "messages": [{"role": "user", "content": "Test"}],
                    "max_tokens": 5,
                    "temperature": 0.7,
                },
                ["choices", "usage", "model", "object"],
            ),
            (
                {
                    "model": "test-model",
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "Hello from list format!"}
                            ],
                        }
                    ],
                    "max_tokens": 10,
                },
                ["choices", "usage", "model", "object"],
            ),
        ],
    )
    async def test_chat_completions_endpoint(
        self, mock_server_instance, payload, expected_fields
    ):
        """Test the chat completions endpoint."""
        server_url, _ = mock_server_instance

        async with httpx2.AsyncClient() as client:
            response = await client.post(
                f"{server_url}/v1/chat/completions", json=payload, timeout=10.0
            )
            assert response.status_code == 200

            data = response.json()
            for field in expected_fields:
                assert field in data

            assert len(data["choices"]) > 0
            choice = data["choices"][0]
            assert "message" in choice
            assert "content" in choice["message"]
            assert "role" in choice["message"]
            assert choice["message"]["role"] == "assistant"
            assert isinstance(choice["message"]["content"], str)
            assert len(choice["message"]["content"]) > 0

            # Verify usage information
            assert "prompt_tokens" in data["usage"]
            assert "completion_tokens" in data["usage"]
            assert "total_tokens" in data["usage"]
            assert data["usage"]["total_tokens"] == (
                data["usage"]["prompt_tokens"] + data["usage"]["completion_tokens"]
            )

    @pytest.mark.smoke
    @pytest.mark.asyncio
    async def test_streaming_chat_completions(self, mock_server_instance):
        """Test streaming chat completions endpoint."""
        server_url, _ = mock_server_instance

        payload = {
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hi!"}],
            "max_tokens": 5,
            "stream": True,
        }

        async with (
            httpx2.AsyncClient() as client,
            client.stream(
                "POST",
                f"{server_url}/v1/chat/completions",
                json=payload,
                timeout=10.0,
            ) as response,
        ):
            assert response.status_code == 200
            assert "text/event-stream" in response.headers.get("content-type", "")

            chunks = []
            async for line in response.aiter_lines():
                if line and line.startswith("data: "):
                    data_str = line[6:]
                    if data_str.strip() == "[DONE]":
                        break
                    try:
                        chunk_data = json.loads(data_str)
                        chunks.append(chunk_data)
                    except json.JSONDecodeError:
                        continue

            assert len(chunks) > 0
            # Verify chunk structure
            for chunk in chunks:
                assert "choices" in chunk
                assert len(chunk["choices"]) > 0
                assert "delta" in chunk["choices"][0]

    @pytest.mark.smoke
    @pytest.mark.asyncio
    async def test_streaming_chat_completions_list_content(self, mock_server_instance):
        """
        Test streaming chat completions with list-of-content-parts message format.

        ## WRITTEN BY AI ##
        """
        server_url, _ = mock_server_instance

        payload = {
            "model": "test-model",
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "Hi!"}],
                }
            ],
            "max_tokens": 5,
            "stream": True,
        }

        async with (
            httpx2.AsyncClient() as client,
            client.stream(
                "POST",
                f"{server_url}/v1/chat/completions",
                json=payload,
                timeout=10.0,
            ) as response,
        ):
            assert response.status_code == 200
            assert "text/event-stream" in response.headers.get("content-type", "")

            chunks = []
            async for line in response.aiter_lines():
                if line and line.startswith("data: "):
                    data_str = line[6:]
                    if data_str.strip() == "[DONE]":
                        break
                    try:
                        chunk_data = json.loads(data_str)
                        chunks.append(chunk_data)
                    except json.JSONDecodeError:
                        continue

            assert len(chunks) > 0
            for chunk in chunks:
                assert "choices" in chunk
                assert len(chunk["choices"]) > 0
                assert "delta" in chunk["choices"][0]

    @pytest.mark.smoke
    @pytest.mark.parametrize(
        ("payload", "expected_fields"),
        [
            (
                {
                    "model": "test-model",
                    "prompt": "Hello",
                    "max_tokens": 10,
                },
                ["choices", "usage", "model", "object"],
            ),
            (
                {
                    "model": "test-model",
                    "prompt": "Test prompt",
                    "max_tokens": 5,
                    "temperature": 0.8,
                },
                ["choices", "usage", "model", "object"],
            ),
        ],
    )
    @pytest.mark.asyncio
    async def test_completions_endpoint(
        self, mock_server_instance, payload, expected_fields
    ):
        """Test the legacy completions endpoint."""
        server_url, _ = mock_server_instance

        async with httpx2.AsyncClient() as client:
            response = await client.post(
                f"{server_url}/v1/completions", json=payload, timeout=10.0
            )
            assert response.status_code == 200

            data = response.json()
            for field in expected_fields:
                assert field in data

            assert len(data["choices"]) > 0
            choice = data["choices"][0]
            assert "text" in choice
            assert isinstance(choice["text"], str)
            assert len(choice["text"]) > 0

            # Verify usage information
            assert "prompt_tokens" in data["usage"]
            assert "completion_tokens" in data["usage"]
            assert "total_tokens" in data["usage"]

    @pytest.mark.smoke
    @pytest.mark.asyncio
    async def test_streaming_completions(self, mock_server_instance):
        """Test streaming completions endpoint."""
        server_url, _ = mock_server_instance
        payload = {
            "model": "test-model",
            "prompt": "Hello",
            "max_tokens": 5,
            "stream": True,
        }

        async with (
            httpx2.AsyncClient() as client,
            client.stream(
                "POST",
                f"{server_url}/v1/completions",
                json=payload,
                timeout=10.0,
            ) as response,
        ):
            assert response.status_code == 200
            assert "text/event-stream" in response.headers.get("content-type", "")

            chunks = []
            async for line in response.aiter_lines():
                if line and line.startswith("data: "):
                    data_str = line[6:]
                    if data_str.strip() == "[DONE]":
                        break
                    try:
                        chunk_data = json.loads(data_str)
                        chunks.append(chunk_data)
                    except json.JSONDecodeError:
                        continue

            assert len(chunks) > 0
            # Verify chunk structure
            for chunk in chunks:
                assert "choices" in chunk
                assert len(chunk["choices"]) > 0

    @pytest.mark.smoke
    @pytest.mark.parametrize(
        ("payload", "expected_fields"),
        [
            (
                {"text": "Hello world!"},
                ["tokens", "count"],
            ),
            (
                {"text": "This is a test sentence."},
                ["tokens", "count"],
            ),
        ],
    )
    @pytest.mark.asyncio
    async def test_tokenize_endpoint(
        self, mock_server_instance, payload, expected_fields
    ):
        """Test the tokenize endpoint."""
        server_url, _ = mock_server_instance
        async with httpx2.AsyncClient() as client:
            response = await client.post(
                f"{server_url}/tokenize", json=payload, timeout=5.0
            )
            assert response.status_code == 200

            data = response.json()
            for field in expected_fields:
                assert field in data

            assert isinstance(data["tokens"], list)
            assert isinstance(data["count"], int)
            assert data["count"] == len(data["tokens"])
            assert len(data["tokens"]) > 0

    @pytest.mark.smoke
    @pytest.mark.parametrize(
        ("payload", "expected_fields"),
        [
            (
                {"tokens": [123, 456, 789]},
                ["text"],
            ),
            (
                {"tokens": [100, 200]},
                ["text"],
            ),
        ],
    )
    @pytest.mark.asyncio
    async def test_detokenize_endpoint(
        self, mock_server_instance, payload, expected_fields
    ):
        """Test the detokenize endpoint."""
        server_url, _ = mock_server_instance
        async with httpx2.AsyncClient() as client:
            response = await client.post(
                f"{server_url}/detokenize", json=payload, timeout=5.0
            )
            assert response.status_code == 200

            data = response.json()
            for field in expected_fields:
                assert field in data

            assert isinstance(data["text"], str)
            assert len(data["text"]) > 0

    @pytest.mark.sanity
    @pytest.mark.asyncio
    async def test_options_endpoint(self, mock_server_instance):
        """Test the OPTIONS endpoint for CORS support."""
        server_url, _ = mock_server_instance
        async with httpx2.AsyncClient() as client:
            response = await client.options(
                f"{server_url}/v1/chat/completions", timeout=5.0
            )
            assert response.status_code == 204
            assert response.text == ""

    @pytest.mark.sanity
    @pytest.mark.asyncio
    async def test_cors_headers(self, mock_server_instance):
        """Test CORS headers are properly set."""
        server_url, _ = mock_server_instance
        async with httpx2.AsyncClient() as client:
            response = await client.get(f"{server_url}/health", timeout=5.0)
            assert response.status_code == 200

            # Check for CORS headers
            assert response.headers.get("Access-Control-Allow-Origin") == "*"
            methods_header = response.headers.get("Access-Control-Allow-Methods", "")
            assert "GET, POST, OPTIONS" in methods_header
            headers_header = response.headers.get("Access-Control-Allow-Headers", "")
            assert "Content-Type, Authorization" in headers_header
            assert response.headers.get("Server") == "guidellm-mock-server"

    @pytest.mark.smoke
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("payload", "expected_fields"),
        [
            (
                {
                    "model": "test-model",
                    "input": "Hello!",
                    "max_output_tokens": 10,
                },
                ["output", "usage", "model", "object", "status"],
            ),
            (
                {
                    "model": "test-model",
                    "input": [{"role": "user", "content": "Hello from list format!"}],
                    "max_output_tokens": 10,
                },
                ["output", "usage", "model", "object", "status"],
            ),
            (
                {
                    "model": "test-model",
                    "input": "Test with instructions",
                    "instructions": "You are a helpful assistant.",
                    "max_output_tokens": 5,
                },
                ["output", "usage", "model", "object", "status"],
            ),
        ],
    )
    async def test_responses_endpoint(
        self, mock_server_instance, payload, expected_fields
    ):
        """
        Test the Responses API endpoint with various input formats.

        ## WRITTEN BY AI ##
        """
        server_url, _ = mock_server_instance

        async with httpx2.AsyncClient() as client:
            resp = await client.post(
                f"{server_url}/v1/responses", json=payload, timeout=10.0
            )
            assert resp.status_code == 200

            data = resp.json()
            for field in expected_fields:
                assert field in data

            assert data["object"] == "response"
            assert data["status"] == "completed"
            assert len(data["output"]) > 0

            msg = data["output"][0]
            assert msg["type"] == "message"
            assert msg["role"] == "assistant"
            assert msg["status"] == "completed"
            assert len(msg["content"]) > 0
            assert msg["content"][0]["type"] == "output_text"
            assert isinstance(msg["content"][0]["text"], str)
            assert len(msg["content"][0]["text"]) > 0

            assert "input_tokens" in data["usage"]
            assert "output_tokens" in data["usage"]
            assert "total_tokens" in data["usage"]
            assert data["usage"]["total_tokens"] == (
                data["usage"]["input_tokens"] + data["usage"]["output_tokens"]
            )

    @pytest.mark.smoke
    @pytest.mark.asyncio
    async def test_streaming_responses(self, mock_server_instance):
        """
        Test streaming Responses API endpoint with SSE event format.

        ## WRITTEN BY AI ##
        """
        server_url, _ = mock_server_instance

        payload = {
            "model": "test-model",
            "input": "Hi!",
            "max_output_tokens": 5,
            "stream": True,
        }

        async with (
            httpx2.AsyncClient() as client,
            client.stream(
                "POST",
                f"{server_url}/v1/responses",
                json=payload,
                timeout=10.0,
            ) as resp,
        ):
            assert resp.status_code == 200
            assert "text/event-stream" in resp.headers.get("content-type", "")

            events: list[dict] = []
            event_types: list[str] = []
            current_event_type: str | None = None
            async for line in resp.aiter_lines():
                if not line:
                    current_event_type = None
                    continue
                if line.startswith("event: "):
                    current_event_type = line[7:]
                elif line.startswith("data: "):
                    data = json.loads(line[6:])
                    events.append(data)
                    if current_event_type:
                        event_types.append(current_event_type)

            assert "response.created" in event_types
            assert "response.in_progress" in event_types
            assert "response.output_item.added" in event_types
            assert "response.content_part.added" in event_types
            assert "response.output_text.delta" in event_types
            assert "response.output_text.done" in event_types
            assert "response.output_item.done" in event_types
            assert "response.completed" in event_types

            deltas = [
                e for e in events if e.get("type") == "response.output_text.delta"
            ]
            assert len(deltas) > 0
            for d in deltas:
                assert "delta" in d

            completed = [e for e in events if e.get("type") == "response.completed"]
            assert len(completed) == 1
            assert "response" in completed[0]
            assert completed[0]["response"]["usage"] is not None
            assert "input_tokens" in completed[0]["response"]["usage"]
            assert "output_tokens" in completed[0]["response"]["usage"]

    @pytest.mark.smoke
    @pytest.mark.asyncio
    async def test_chat_completions_multimodal_usage(self, mock_server_instance):
        """Test multimodal chat content is accepted and accounted in usage.

        ## WRITTEN BY AI ##
        """
        server_url, config = mock_server_instance

        wav_seconds = 1.0
        audio_b64 = base64.b64encode(b"\x00" * 32000).decode("utf-8")
        payload = {
            "model": "test-model",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Describe these inputs."},
                        {
                            "type": "image_url",
                            "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="},
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": "http://example.com/image.png"},
                        },
                        {
                            "type": "video_url",
                            "video_url": {"url": "http://example.com/clip.mp4"},
                        },
                        {
                            "type": "input_audio",
                            "input_audio": {"data": audio_b64, "format": "wav"},
                        },
                    ],
                }
            ],
            "max_tokens": 5,
        }

        async with httpx2.AsyncClient() as client:
            response = await client.post(
                f"{server_url}/v1/chat/completions", json=payload, timeout=10.0
            )
            assert response.status_code == 200

            usage = response.json()["usage"]
            details = usage["prompt_tokens_details"]
            assert details["image_tokens"] == 2 * config.image_tokens
            assert details["video_tokens"] == config.video_tokens
            assert details["audio_tokens"] == math.ceil(
                wav_seconds * config.audio_tokens_per_second
            )
            assert details["seconds"] == wav_seconds
            assert usage["prompt_tokens"] == (
                details["prompt_tokens"]
                + details["image_tokens"]
                + details["video_tokens"]
                + details["audio_tokens"]
            )
            assert usage["total_tokens"] == (
                usage["prompt_tokens"] + usage["completion_tokens"]
            )

    @pytest.mark.smoke
    @pytest.mark.asyncio
    async def test_chat_completions_text_only_no_details(self, mock_server_instance):
        """Test text-only requests report no prompt_tokens_details breakdown.

        ## WRITTEN BY AI ##
        """
        server_url, _ = mock_server_instance
        payload = {
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello!"}],
            "max_tokens": 5,
        }
        async with httpx2.AsyncClient() as client:
            response = await client.post(
                f"{server_url}/v1/chat/completions", json=payload, timeout=10.0
            )
            assert response.status_code == 200
            assert response.json()["usage"]["prompt_tokens_details"] is None

    @pytest.mark.smoke
    @pytest.mark.asyncio
    async def test_streaming_chat_completions_multimodal_usage(
        self, mock_server_instance
    ):
        """Test streaming multimodal requests report usage with details.

        ## WRITTEN BY AI ##
        """
        server_url, config = mock_server_instance

        payload = {
            "model": "test-model",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What is in this image?"},
                        {
                            "type": "image_url",
                            "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="},
                        },
                    ],
                }
            ],
            "max_tokens": 5,
            "stream": True,
            "stream_options": {"include_usage": True},
        }

        async with (
            httpx2.AsyncClient() as client,
            client.stream(
                "POST",
                f"{server_url}/v1/chat/completions",
                json=payload,
                timeout=10.0,
            ) as response,
        ):
            assert response.status_code == 200

            usage_chunks = []
            async for line in response.aiter_lines():
                if not line or not line.startswith("data: "):
                    continue
                data_str = line[6:]
                if data_str.strip() == "[DONE]":
                    break
                chunk = json.loads(data_str)
                if chunk.get("usage"):
                    usage_chunks.append(chunk["usage"])

            assert len(usage_chunks) == 1
            usage = usage_chunks[0]
            details = usage["prompt_tokens_details"]
            assert details["image_tokens"] == config.image_tokens
            assert usage["prompt_tokens"] == (
                details["prompt_tokens"] + details["image_tokens"]
            )

    @pytest.mark.sanity
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "content_part",
        [
            {"type": "unknown_modality", "data": "x"},
            {"type": "image_url", "image_url": {"url": ""}},
            {"type": "image_url", "image_url": "http://example.com/image.png"},
            {"type": "input_audio", "input_audio": {"data": "@@not-base64@@"}},
            {"type": "video_url"},
        ],
    )
    async def test_chat_completions_invalid_multimodal_part(
        self, mock_server_instance, content_part
    ):
        """Test malformed multimodal content parts return HTTP 400.

        ## WRITTEN BY AI ##
        """
        server_url, _ = mock_server_instance
        payload = {
            "model": "test-model",
            "messages": [{"role": "user", "content": [content_part]}],
            "max_tokens": 5,
        }
        async with httpx2.AsyncClient() as client:
            response = await client.post(
                f"{server_url}/v1/chat/completions", json=payload, timeout=10.0
            )
            assert response.status_code == 400
            assert response.json()["error"]["type"] == "invalid_request_error"

    @pytest.mark.smoke
    @pytest.mark.asyncio
    async def test_audio_transcriptions_endpoint(self, mock_server_instance):
        """Test the audio transcriptions endpoint returns text and usage.

        ## WRITTEN BY AI ##
        """
        server_url, config = mock_server_instance

        wav_seconds = 2.0
        async with httpx2.AsyncClient() as client:
            response = await client.post(
                f"{server_url}/v1/audio/transcriptions",
                files={"file": ("speech.wav", b"\x00" * 64000, "audio/wav")},
                data={"model": "test-model"},
                timeout=10.0,
            )
            assert response.status_code == 200

            data = response.json()
            assert data["text"] == "Mock transcription for speech.wav"
            assert data["file_size"] == 64000
            assert data["model_used"] == "test-model"

            usage = data["usage"]
            assert usage["prompt_tokens"] == math.ceil(
                wav_seconds * config.audio_tokens_per_second
            )
            assert usage["seconds"] == wav_seconds
            assert usage["completion_tokens"] > 0
            assert usage["total_tokens"] == (
                usage["prompt_tokens"] + usage["completion_tokens"]
            )

    @pytest.mark.regression
    @pytest.mark.asyncio
    async def test_audio_translations_endpoint(self, mock_server_instance):
        """Test the audio translations endpoint serializes and reports usage.

        ## WRITTEN BY AI ##
        """
        server_url, config = mock_server_instance

        mp3_seconds = 1.0
        async with httpx2.AsyncClient() as client:
            response = await client.post(
                f"{server_url}/v1/audio/translations",
                files={"file": ("speech.mp3", b"\x00" * 8000, "audio/mpeg")},
                data={"model": "test-model"},
                timeout=10.0,
            )
            assert response.status_code == 200

            data = response.json()
            assert data["text"]
            assert data["filename"] == "speech.mp3"
            assert data["model_used"] == "test-model"

            usage = data["usage"]
            assert usage["prompt_tokens"] == math.ceil(
                mp3_seconds * config.audio_tokens_per_second
            )
            assert usage["seconds"] == mp3_seconds
            assert usage["total_tokens"] == (
                usage["prompt_tokens"] + usage["completion_tokens"]
            )

    @pytest.mark.sanity
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("endpoint", "method", "payload"),
        [
            ("/v1/chat/completions", "POST", {"invalid": "payload"}),
            ("/v1/completions", "POST", {"invalid": "payload"}),
            ("/v1/responses", "POST", {"invalid": "payload"}),
            ("/tokenize", "POST", {"invalid": "payload"}),
            ("/detokenize", "POST", {"invalid": "payload"}),
        ],
    )
    async def test_invalid_request_handling(
        self, mock_server_instance, endpoint, method, payload
    ):
        """Test handling of invalid requests."""
        server_url, _ = mock_server_instance
        async with httpx2.AsyncClient() as client:
            if method == "POST":
                response = await client.post(
                    f"{server_url}{endpoint}", json=payload, timeout=5.0
                )
            else:
                response = await client.get(f"{server_url}{endpoint}", timeout=5.0)

            # Should return an error response, not crash
            assert response.status_code in [400, 422, 500]

    @pytest.mark.sanity
    @pytest.mark.asyncio
    async def test_nonexistent_endpoint(self, mock_server_instance):
        """Test handling of requests to nonexistent endpoints."""
        server_url, _ = mock_server_instance
        async with httpx2.AsyncClient() as client:
            response = await client.get(f"{server_url}/nonexistent", timeout=5.0)
            assert response.status_code == 404


@pytest_asyncio.fixture
async def fail_after_mock_server():
    """MockServer that fails generation after two accepted requests.

    ## WRITTEN BY AI ##
    """
    config = MockServerConfig(
        host="127.0.0.1",
        port=8013,
        model="fail-after-model",
        ttft_ms=1.0,
        itl_ms=1.0,
        request_latency=0.01,
        output_tokens=4,
        fail_after_requests=2,
    )
    async with _run_mock_server(config) as base_url:
        yield base_url


@pytest_asyncio.fixture
async def concurrent_limit_mock_server():
    """MockServer limited to one in-flight generation request.

    ## WRITTEN BY AI ##
    """
    config = MockServerConfig(
        host="127.0.0.1",
        port=8014,
        model="concurrency-model",
        ttft_ms=200.0,
        itl_ms=1.0,
        request_latency=0.2,
        output_tokens=4,
        max_concurrent_requests=1,
    )
    async with _run_mock_server(config) as base_url:
        yield base_url


class TestMockServerFailAfterAndConcurrency:
    """Tests for fail_after_requests and max_concurrent_requests.

    ## WRITTEN BY AI ##
    """

    @pytest.mark.sanity
    @pytest.mark.asyncio
    async def test_fail_after_requests_returns_500(self, fail_after_mock_server):
        """Third generation request fails after two successes.

        ## WRITTEN BY AI ##
        """
        payload = {
            "model": "fail-after-model",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 4,
            "stream": False,
        }
        async with httpx2.AsyncClient() as client:
            first = await client.post(
                f"{fail_after_mock_server}/v1/chat/completions",
                json=payload,
                timeout=10.0,
            )
            second = await client.post(
                f"{fail_after_mock_server}/v1/chat/completions",
                json=payload,
                timeout=10.0,
            )
            third = await client.post(
                f"{fail_after_mock_server}/v1/chat/completions",
                json=payload,
                timeout=10.0,
            )

        assert first.status_code == 200
        assert second.status_code == 200
        assert third.status_code == 500
        assert third.json()["error"]["code"] == "fail_after_requests"

    @pytest.mark.sanity
    @pytest.mark.asyncio
    async def test_max_concurrent_requests_serializes(
        self, concurrent_limit_mock_server
    ):
        """With max_concurrent_requests=1, overlapping requests complete serially.

        ## WRITTEN BY AI ##
        """
        payload = {
            "model": "concurrency-model",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 4,
            "stream": False,
        }

        async def one_request(client: httpx2.AsyncClient) -> float:
            started = asyncio.get_running_loop().time()
            response = await client.post(
                f"{concurrent_limit_mock_server}/v1/chat/completions",
                json=payload,
                timeout=30.0,
            )
            assert response.status_code == 200
            return asyncio.get_running_loop().time() - started

        async with httpx2.AsyncClient() as client:
            durations = await asyncio.gather(
                one_request(client),
                one_request(client),
            )

        # Two non-stream requests each sleep ~ttft (0.2s); serialized => slower
        # request should take at least ~0.3s when they contend for one slot.
        assert max(durations) >= 0.3

    @pytest.mark.sanity
    @pytest.mark.asyncio
    async def test_max_concurrent_requests_serializes_streaming(
        self, concurrent_limit_mock_server
    ):
        """With max_concurrent_requests=1, overlapping streams complete serially.

        ## WRITTEN BY AI ##
        """
        payload = {
            "model": "concurrency-model",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 4,
            "stream": True,
        }

        async def one_stream(client: httpx2.AsyncClient) -> float:
            async with client.stream(
                "POST",
                f"{concurrent_limit_mock_server}/v1/chat/completions",
                json=payload,
                timeout=30.0,
            ) as response:
                assert response.status_code == 200
                async for _ in response.aiter_lines():
                    pass
            return asyncio.get_running_loop().time()

        async with httpx2.AsyncClient() as client:
            finished = await asyncio.gather(
                one_stream(client),
                one_stream(client),
            )

        assert max(finished) - min(finished) >= 0.15

    @pytest.mark.regression
    @pytest.mark.asyncio
    async def test_max_concurrent_requests_releases_slot_on_disconnect(
        self, concurrent_limit_mock_server
    ):
        """A stream the client abandons still frees its slot for the next request.

        ## WRITTEN BY AI ##
        """
        payload = {
            "model": "concurrency-model",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 4,
            "stream": True,
        }
        url = f"{concurrent_limit_mock_server}/v1/chat/completions"

        async with httpx2.AsyncClient() as client:
            async with client.stream(
                "POST", url, json=payload, timeout=30.0
            ) as response:
                assert response.status_code == 200
                # Leave before reading any tokens.

            # A leaked slot would block this request until the timeout.
            follow_up = await asyncio.wait_for(
                client.post(url, json={**payload, "stream": False}, timeout=30.0),
                timeout=5.0,
            )

        assert follow_up.status_code == 200


@pytest_asyncio.fixture(scope="module")
async def huggingface_mock_server():
    """MockServer configured with the vendored Hugging Face tokenizer.

    ## WRITTEN BY AI ##
    """
    # Concatenate like real templates, so list content raises instead of rendering.
    chat_template = (
        "{% for message in messages %}"
        "{{ message['role'] + ': ' + message['content'] + ' ' }}"
        "{% endfor %}"
    )
    config = MockServerConfig(
        host="127.0.0.1",
        port=8015,
        model="huggingface-model",
        processor=str(MINIMAL_TOKENIZER_DIR),
        output_tokens=1,
        ttft_ms=0,
        itl_ms=0,
    )
    async with _run_mock_server(config, chat_template) as base_url:
        tokenizer = AutoTokenizer.from_pretrained(MINIMAL_TOKENIZER_DIR)
        tokenizer.chat_template = chat_template
        yield base_url, config, tokenizer


@pytest.mark.regression
@pytest.mark.asyncio
async def test_initializes_with_huggingface_processor(huggingface_mock_server):
    """Test the server becomes healthy with a Hugging Face tokenizer.

    ## WRITTEN BY AI ##
    """
    server_url, _, _ = huggingface_mock_server

    async with httpx2.AsyncClient() as client:
        response = await client.get(f"{server_url}/health", timeout=5.0)

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


@pytest.mark.regression
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("endpoint", "input_field", "max_tokens_field", "usage_field"),
    [
        (
            "/v1/chat/completions",
            "messages",
            "max_tokens",
            "prompt_tokens",
        ),
        ("/v1/completions", "prompt", "max_tokens", "prompt_tokens"),
        ("/v1/responses", "input", "max_output_tokens", "input_tokens"),
    ],
    ids=("chat_completions", "completions", "responses"),
)
async def test_handles_requests_with_huggingface_processor(
    huggingface_mock_server,
    endpoint,
    input_field,
    max_tokens_field,
    usage_field,
):
    """Test Hugging Face tokenizers handle and count endpoint prompts.

    ## WRITTEN BY AI ##
    """
    server_url, config, tokenizer = huggingface_mock_server
    prompt = "Hello world " * 20
    messages = [{"role": "user", "content": prompt}]
    is_chat = input_field == "messages"
    input_value = messages if is_chat else prompt
    prompt_text = (
        tokenizer.apply_chat_template(messages, tokenize=False) if is_chat else prompt
    )
    payload = {
        "model": config.model,
        input_field: input_value,
        max_tokens_field: 1,
    }

    async with httpx2.AsyncClient() as client:
        response = await client.post(
            f"{server_url}{endpoint}",
            json=payload,
            timeout=10.0,
        )

    assert response.status_code == 200
    assert response.json()["usage"][usage_field] == len(tokenizer.encode(prompt_text))


@pytest.mark.regression
@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=("non_stream", "stream"))
async def test_handles_list_content_with_huggingface_processor(
    huggingface_mock_server, stream
):
    """Test list-content chat messages are counted by a Hugging Face tokenizer.

    ## WRITTEN BY AI ##
    """
    server_url, config, tokenizer = huggingface_mock_server
    texts = ["Hello world " * 10, "Second text part"]
    expected_text = tokenizer.apply_chat_template(
        [{"role": "user", "content": " ".join(texts)}], tokenize=False
    )
    expected_tokens = len(tokenizer.encode(expected_text))
    payload = {
        "model": config.model,
        "messages": [
            {
                "role": "user",
                "content": [{"type": "text", "text": text} for text in texts],
            }
        ],
        "max_tokens": 1,
        "stream": stream,
    }
    if stream:
        payload["stream_options"] = {"include_usage": True}

    async with httpx2.AsyncClient() as client:
        if not stream:
            response = await client.post(
                f"{server_url}/v1/chat/completions", json=payload, timeout=10.0
            )
            assert response.status_code == 200
            usage = response.json()["usage"]
        else:
            async with client.stream(
                "POST",
                f"{server_url}/v1/chat/completions",
                json=payload,
                timeout=10.0,
            ) as response:
                assert response.status_code == 200
                usage = None
                async for line in response.aiter_lines():
                    if not line or not line.startswith("data: "):
                        continue
                    data_str = line[6:]
                    if data_str.strip() == "[DONE]":
                        break
                    chunk = json.loads(data_str)
                    if chunk.get("usage"):
                        usage = chunk["usage"]

    assert usage is not None
    assert usage["prompt_tokens"] == expected_tokens


class TestOmniAudioMock:
    """Regression coverage for mock generated-audio responses."""

    @pytest.mark.asyncio
    async def test_non_streaming_chat_returns_audio_only_choice(
        self, mock_server_instance
    ):
        """Return dedicated audio data and metadata for audio-only chat.

        :param mock_server_instance: Existing running mock-server fixture.
        :return: None.
        ## WRITTEN BY AI ##
        """
        server_url, config = mock_server_instance
        async with httpx2.AsyncClient() as client:
            response = await client.post(
                f"{server_url}/v1/chat/completions",
                json={
                    "model": config.model,
                    "messages": [{"role": "user", "content": "Speak."}],
                    "modalities": ["audio"],
                    "stream": False,
                },
                timeout=10.0,
            )

        response.raise_for_status()
        choice = response.json()["choices"][0]
        audio = base64.b64decode(choice["message"]["audio"]["data"])

        assert choice["message"]["content"] is None
        assert audio.startswith(b"RIFF")
        assert choice["audio_metadata"]["frame_count"] > 0
        assert response.json()["usage"]["completion_tokens"] == 0

    @pytest.mark.asyncio
    async def test_streaming_chat_returns_audio(self, mock_server_instance):
        """Emit separately encoded audio packets and terminal usage in chat SSE.

        :param mock_server_instance: Existing running mock-server fixture.
        :return: None.
        ## WRITTEN BY AI ##
        """
        server_url, config = mock_server_instance
        async with httpx2.AsyncClient() as client:
            response = await client.post(
                f"{server_url}/v1/chat/completions",
                json={
                    "model": config.model,
                    "messages": [{"role": "user", "content": "Speak."}],
                    "modalities": ["audio"],
                    "stream": True,
                    "stream_options": {"include_usage": True},
                },
                timeout=10.0,
            )

        response.raise_for_status()
        events = [
            json.loads(line[6:])
            for line in response.text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        audio_events = [event for event in events if event.get("modality") == "audio"]

        assert len(audio_events) == 2
        for event in audio_events:
            choice = event["choices"][0]
            packet = base64.b64decode(choice["delta"]["content"])
            assert packet.startswith(b"RIFF")
            assert choice["audio_metadata"]["frame_count"] > 0
        assert events[-1]["usage"]["completion_tokens"] == 0

    @pytest.mark.asyncio
    async def test_streaming_chat_can_mix_text_and_audio(self, mock_server_instance):
        """Emit text deltas and independently encoded audio packets together.

        :param mock_server_instance: Existing running mock-server fixture.
        :return: None.
        ## WRITTEN BY AI ##
        """
        server_url, config = mock_server_instance
        async with httpx2.AsyncClient() as client:
            response = await client.post(
                f"{server_url}/v1/chat/completions",
                json={
                    "model": config.model,
                    "messages": [{"role": "user", "content": "Speak."}],
                    "modalities": ["text", "audio"],
                    "max_tokens": 2,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                },
                timeout=10.0,
            )

        response.raise_for_status()
        events = [
            json.loads(line[6:])
            for line in response.text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        audio_events = [event for event in events if event.get("modality") == "audio"]
        text_events = [
            choice["delta"]["content"]
            for event in events
            if event.get("modality") != "audio"
            for choice in event.get("choices", [])
            if choice.get("delta", {}).get("content")
        ]

        assert len(audio_events) == 2
        assert text_events
        assert events[-1]["usage"]["completion_tokens"] == 2

    @pytest.mark.asyncio
    async def test_non_streaming_pcm_speech_reports_layout(self, mock_server_instance):
        """Return non-streaming PCM and advertise its sample layout.

        :param mock_server_instance: Existing running mock-server fixture.
        :return: None.
        ## WRITTEN BY AI ##
        """
        server_url, config = mock_server_instance
        async with httpx2.AsyncClient() as client:
            response = await client.post(
                f"{server_url}/v1/audio/speech",
                json={
                    "model": config.model,
                    "input": "Speak.",
                    "response_format": "pcm",
                    "sample_rate": 24000,
                },
                timeout=10.0,
            )

        response.raise_for_status()
        assert response.headers["X-Audio-Sample-Rate"] == "24000"
        assert response.headers["X-Audio-Channels"] == "1"
        assert len(response.content) == 24000 * 2 * 0.4

    @pytest.mark.asyncio
    async def test_raw_streaming_wav_speech_preserves_container(
        self, mock_server_instance
    ):
        """Stream WAV header and PCM packets without converting the payload.

        :param mock_server_instance: Existing running mock-server fixture.
        :return: None.
        ## WRITTEN BY AI ##
        """
        server_url, config = mock_server_instance
        async with httpx2.AsyncClient() as client:
            response = await client.post(
                f"{server_url}/v1/audio/speech",
                json={
                    "model": config.model,
                    "input": "Speak.",
                    "response_format": "wav",
                    "stream_format": "audio",
                },
                timeout=10.0,
            )

        response.raise_for_status()
        assert response.headers["Content-Type"].startswith("audio/wav")
        assert response.content.startswith(b"RIFF")
        assert response.content[8:12] == b"WAVE"

    @pytest.mark.asyncio
    async def test_sse_speech_finishes_with_audio_done(self, mock_server_instance):
        """Emit base64 speech deltas followed by the terminal usage event.

        :param mock_server_instance: Existing running mock-server fixture.
        :return: None.
        ## WRITTEN BY AI ##
        """
        server_url, config = mock_server_instance
        async with httpx2.AsyncClient() as client:
            response = await client.post(
                f"{server_url}/v1/audio/speech",
                json={
                    "model": config.model,
                    "input": "Speak.",
                    "response_format": "pcm",
                    "stream_format": "sse",
                },
                timeout=10.0,
            )

        response.raise_for_status()
        assert response.headers["Content-Type"].startswith("text/event-stream")

        events = [
            json.loads(line[6:])
            for line in response.text.splitlines()
            if line.startswith("data: ")
        ]

        assert [event["type"] for event in events] == [
            "speech.audio.delta",
            "speech.audio.delta",
            "speech.audio.done",
        ]
        assert all(event["sample_rate"] == 16000 for event in events[:2])
        assert events[-1]["usage"]["output_tokens"] == 0
