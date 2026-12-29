"""
Unit tests for OpenAIHTTPBackend implementation.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import pickle
from collections.abc import AsyncIterator, Iterable
from contextlib import nullcontext
from typing import Literal
from unittest.mock import MagicMock, Mock, patch

import httpcore2
import httpx2
import httpx2_respx
import pytest
from pydantic import ValidationError

from guidellm.backends.backend import Backend
from guidellm.backends.openai.http import OpenAIHTTPBackend
from guidellm.backends.openai.request_handlers import (
    OpenAIRequestHandler,
    OpenAIRequestHandlerFactory,
    SpeechRequestHandler,
)
from guidellm.backends.openai.request_handlers.common import StreamAbortedError
from guidellm.mock_server.multimodal import mock_pcm16, mock_wav
from guidellm.schemas import (
    GenerationRequest,
    GenerationRequestArguments,
    GenerationResponse,
    RequestInfo,
    RequestTimings,
    ToolCall,
    ToolCallFunction,
    UsageMetrics,
)
from guidellm.schemas.backends import OpenAIHTTPBackendArgs
from tests.unit.testing_utils import async_timeout

pytestmark = pytest.mark.respx(assert_all_called=True)


async def _async_stream_chunks(chunks: Iterable[bytes]) -> AsyncIterator[bytes]:
    """Yield the chunks of a mocked streaming response one at a time."""
    for chunk in chunks:
        yield chunk


def _make_backend(**kwargs) -> OpenAIHTTPBackend:
    """Create an OpenAIHTTPBackend from keyword arguments via BackendArgs."""
    args = OpenAIHTTPBackendArgs(**kwargs)
    return OpenAIHTTPBackend(args)


class TestOpenAIHTTPBackend:
    """Test cases for OpenAIHTTPBackend."""

    @pytest.fixture(
        params=[
            {"target": "http://localhost:8000"},
            {
                "target": "https://api.openai.com",
                "model": "gpt-4",
                "timeout": 30.0,
            },
            {
                "target": "http://test-server:8080",
                "model": "test-model",
                "timeout": 120.0,
                "http2": False,
                "follow_redirects": False,
                "verify": True,
            },
        ]
    )
    def valid_instances(self, request):
        """Fixture providing valid OpenAIHTTPBackend instances."""
        constructor_args = request.param
        instance = _make_backend(**constructor_args)
        return instance, constructor_args

    @pytest.fixture
    def mock_request_handler(self):
        """
        Fixture providing a mocked GenerationResponseHandlerFactory.

        Returns a tuple of (mock_handler, patch_context) where:
        - mock_handler: The mocked GenerationResponseHandler instance
        - patch_context: The patch object for GenerationResponseHandlerFactory.create

        This fixture patches GenerationResponseHandlerFactory.create to return
        the mock_handler, allowing tests to configure the mock as needed.
        """
        mock_handler = Mock(spec=OpenAIRequestHandler)
        mock_handler.raw_response = False
        mock_handler.raw_streaming = False
        mock_handler.last_iteration_had_audio = False
        # Set default return value for format() method
        mock_handler.format.return_value = GenerationRequestArguments(
            body={"model": "test-model"}
        )
        patch_context = patch.object(
            OpenAIRequestHandlerFactory, "create", return_value=mock_handler
        )
        return mock_handler, patch_context

    @pytest.mark.smoke
    def test_class_signatures(self):
        """Test OpenAIHTTPBackend inheritance and type relationships."""
        assert issubclass(OpenAIHTTPBackend, Backend)
        # Check that required methods exist
        assert hasattr(OpenAIHTTPBackend, "process_startup")
        assert hasattr(OpenAIHTTPBackend, "process_shutdown")
        assert hasattr(OpenAIHTTPBackend, "validate")
        assert hasattr(OpenAIHTTPBackend, "resolve")
        assert hasattr(OpenAIHTTPBackend, "default_model")
        assert hasattr(OpenAIHTTPBackend, "available_models")
        # Check that inherited properties exist
        assert hasattr(OpenAIHTTPBackend, "processes_limit")
        assert hasattr(OpenAIHTTPBackend, "requests_limit")

    @pytest.mark.smoke
    def test_initialization(self, valid_instances):
        """Test OpenAIHTTPBackend initialization."""
        instance, constructor_args = valid_instances
        assert isinstance(instance, OpenAIHTTPBackend)
        expected_target = constructor_args["target"].rstrip("/").removesuffix("/v1")
        assert instance._args.target == expected_target
        if "model" in constructor_args:
            assert instance._args.model == constructor_args["model"]
        if "timeout" in constructor_args:
            assert instance._args.timeout == constructor_args["timeout"]
        else:
            assert instance._args.timeout is None

    @pytest.mark.sanity
    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("http2", "not-a-bool"),
            ("verify", "not-a-bool"),
        ],
    )
    def test_invalid_initialization_values(self, field, value):
        """Test OpenAIHTTPBackend rejects invalid field types via BackendArgs."""
        base_args = {"target": "http://localhost:8000"}
        base_args[field] = value
        with pytest.raises(ValidationError):
            _make_backend(**base_args)

    @pytest.mark.sanity
    def test_invalid_validate_backend_parameter(self):
        """Test OpenAIHTTPBackend with invalid validate_backend parameter types."""
        # Dict is not a valid bool — raises ValidationError
        with pytest.raises(ValidationError):
            _make_backend(
                target="http://localhost:8000",
                validate_backend={"method": "GET"},  # type: ignore[arg-type]
            )

        # Integer is not a valid bool coercion for non-0/1 values — depends on Pydantic
        # The field is typed as bool, so Pydantic may accept 0/1 as False/True
        # Test with a non-bool object that can't coerce
        with pytest.raises((ValidationError, TypeError)):
            _make_backend(
                target="http://localhost:8000",
                validate_backend="not-a-bool",  # type: ignore[arg-type]
            )

    @pytest.mark.sanity
    def test_server_history_requires_responses_api(self):
        """
        Test server_history=True raises ValidationError for non-responses formats.

        ## WRITTEN BY AI ##
        """
        with pytest.raises(ValidationError):
            _make_backend(
                target="http://localhost:8000",
                request_format="/v1/chat/completions",
                server_history=True,
            )

    @pytest.mark.sanity
    def test_server_history_with_responses_api(self):
        """
        Test server_history=True is accepted with /v1/responses.

        ## WRITTEN BY AI ##
        """
        backend = _make_backend(
            target="http://localhost:8000",
            request_format="/v1/responses",
            server_history=True,
        )
        assert backend._args.server_history is True

    @pytest.mark.asyncio
    @pytest.mark.regression
    async def test_content_extras_are_forwarded_to_request_handler(
        self,
        mock_request_handler,
    ):
        """The HTTP backend forwards content extras through its handler boundary.

        ## WRITTEN BY AI ##
        """
        extras = GenerationRequestArguments(
            content={
                "metadata": {"category": "support"},
                "priority": 1,
            }
        )
        backend = _make_backend(
            target="http://localhost:8000",
            model="test-model",
            extras=extras,
        )
        mock_handler, handler_patch = mock_request_handler

        with handler_patch:
            await backend._prepare_resolve_request(GenerationRequest())

        assert mock_handler.format.call_args.kwargs["extras"] == extras

    @pytest.mark.asyncio
    @pytest.mark.regression
    async def test_pickled_backend_sends_real_secret_headers(self):
        """Test a backend copied to a worker by pickle sends real header values."""
        backend = _make_backend(
            target="http://localhost:8000",
            model="test-model",
            extras=GenerationRequestArguments(
                headers={"X-Api-Key": "key-secret", "X-Trace-Id": "trace-1"}
            ),
        )
        worker_backend = pickle.loads(pickle.dumps(backend))  # noqa: S301

        _, _, request_kwargs = await worker_backend._prepare_resolve_request(
            GenerationRequest(columns={"text_column": ["hello"]})
        )

        assert request_kwargs["headers"]["X-Api-Key"] == "key-secret"
        assert request_kwargs["headers"]["X-Trace-Id"] == "trace-1"

    @pytest.mark.smoke
    def test_factory_registration(self):
        """Test that OpenAIHTTPBackend is registered with Backend factory."""
        assert Backend.is_registered("openai_http")
        args = OpenAIHTTPBackendArgs(target="http://test")
        backend = Backend.create(args)
        assert isinstance(backend, OpenAIHTTPBackend)
        assert backend.kind == "openai_http"

    @pytest.mark.smoke
    def test_initialization_minimal(self):
        """Test minimal OpenAIHTTPBackend initialization."""
        backend = _make_backend(target="http://localhost:8000")

        assert backend._args.target == "http://localhost:8000"
        assert backend._args.model == ""
        assert backend._args.timeout is None
        assert backend._args.timeout_connect == 5.0
        assert backend._args.http2 is True
        assert backend._args.follow_redirects is True
        assert backend._args.verify is False
        assert backend._in_process is False
        assert backend._async_client is None
        assert backend.processes_limit is None
        assert backend.requests_limit is None

    @pytest.mark.smoke
    def test_initialization_full(self):
        """Test full OpenAIHTTPBackend initialization."""
        api_routes = {"health": "custom/health", "models": "custom/models"}

        backend = _make_backend(
            target="https://localhost:8000/v1",
            model="test-model",
            api_routes=api_routes,
            timeout=120.0,
            http2=False,
            follow_redirects=False,
            verify=True,
            validate_backend=False,
        )

        assert backend._args.target == "https://localhost:8000"
        assert backend._args.model == "test-model"
        assert backend._args.timeout == 120.0
        assert backend._args.http2 is False
        assert backend._args.follow_redirects is False
        assert backend._args.verify is True
        assert backend._args.api_routes["health"] == "custom/health"
        assert backend._args.api_routes["models"] == "custom/models"
        assert backend.processes_limit is None
        assert backend.requests_limit is None

    @pytest.mark.smoke
    @pytest.mark.parametrize(
        ("validate_backend", "expected_validate_backend"),
        [
            (True, True),
            (False, False),
        ],
        ids=[
            "bool_true",
            "bool_false",
        ],
    )
    def test_validate_backend_parameter(
        self, validate_backend, expected_validate_backend
    ):
        """Test validate_backend parameter stores boolean value."""
        backend = _make_backend(
            target="http://test",
            validate_backend=validate_backend,
        )
        assert backend._args.validate_backend == expected_validate_backend

    @pytest.mark.sanity
    def test_target_normalization(self):
        """Test target URL normalization."""
        # Remove trailing slashes and /v1
        backend1 = _make_backend(target="http://localhost:8000/")
        assert backend1._args.target == "http://localhost:8000"

        backend2 = _make_backend(target="http://localhost:8000/v1")
        assert backend2._args.target == "http://localhost:8000"

        backend3 = _make_backend(target="http://localhost:8000/v1/")
        assert backend3._args.target == "http://localhost:8000"

    @pytest.mark.regression
    def test_api_routes_leading_slash_normalization(self):
        """Test api_routes values with a leading slash are joined without ``//``.

        ### WRITTEN BY AI ###
        """
        backend = _make_backend(
            target="http://localhost:8000",
            api_routes={
                "/v1/chat/completions": "/v1/chat/completions",
                "/health": "/custom/health",
            },
        )

        routes = backend._args.api_routes
        assert routes["/v1/chat/completions"] == "v1/chat/completions"
        assert routes["/health"] == "custom/health"
        assert routes["/v1/models"] == "v1/models"
        assert (
            f"{backend._args.target}/{routes['/v1/chat/completions']}"
            == "http://localhost:8000/v1/chat/completions"
        )

    @pytest.mark.smoke
    @pytest.mark.asyncio
    @async_timeout(10.0)
    async def test_info(self):
        """Test info method."""
        backend = _make_backend(target="http://test", model="test-model", timeout=30.0)

        info = backend.info

        assert info["target"] == "http://test"
        assert info["model"] == "test-model"
        assert info["timeout"] == 30.0
        assert info["api_routes"]["/health"] == "health"
        assert info["api_routes"]["/v1/models"] == "v1/models"
        assert info["api_routes"]["/v1/completions"] == "v1/completions"
        assert info["api_routes"]["/v1/chat/completions"] == "v1/chat/completions"

    @pytest.mark.smoke
    @pytest.mark.asyncio
    @async_timeout(10.0)
    async def test_process_startup(self):
        """Test process startup."""
        backend = _make_backend(target="http://test")

        assert not backend._in_process
        assert backend._async_client is None

        await backend.process_startup()

        assert backend._in_process
        assert backend._async_client is not None
        assert isinstance(backend._async_client, httpx2.AsyncClient)

    @pytest.mark.smoke
    @pytest.mark.asyncio
    @async_timeout(10.0)
    async def test_process_startup_already_started(self):
        """Test process startup when already started."""
        backend = _make_backend(target="http://test")
        await backend.process_startup()

        with pytest.raises(RuntimeError, match="Backend already started up"):
            await backend.process_startup()

    @pytest.mark.smoke
    @pytest.mark.asyncio
    @async_timeout(10.0)
    async def test_process_shutdown(self):
        """Test process shutdown."""
        backend = _make_backend(target="http://test")
        await backend.process_startup()

        assert backend._in_process
        assert backend._async_client is not None

        await backend.process_shutdown()

        assert not backend._in_process
        assert backend._async_client is None

    @pytest.mark.smoke
    @pytest.mark.asyncio
    @async_timeout(10.0)
    async def test_process_shutdown_not_started(self):
        """Test process shutdown when not started."""
        backend = _make_backend(target="http://test")

        with pytest.raises(RuntimeError, match="Backend not started up"):
            await backend.process_shutdown()

    @pytest.mark.sanity
    @pytest.mark.asyncio
    @async_timeout(10.0)
    async def test_available_models(self, respx_mock: httpx2_respx.Router):
        """Test available_models method."""
        respx_mock.route(url="http://test/v1/models").respond(
            json={"data": [{"id": "test-model1"}, {"id": "test-model2"}]}
        )

        backend = _make_backend(target="http://test")
        await backend.process_startup()

        models = await backend.available_models()
        assert models == ["test-model1", "test-model2"]

    @pytest.mark.sanity
    @pytest.mark.asyncio
    @async_timeout(10.0)
    async def test_default_model(self):
        """Test default_model method."""
        # Test when model is already set
        backend1 = _make_backend(target="http://test", model="test-model")
        result1 = await backend1.default_model()
        assert result1 == "test-model"

        # Test when not in process
        backend2 = _make_backend(target="http://test")
        result2 = await backend2.default_model()
        assert result2 == ""

        # Test when in process but no model set
        backend3 = _make_backend(target="http://test")
        await backend3.process_startup()

        with patch.object(backend3, "available_models", return_value=["test-model2"]):
            result3 = await backend3.default_model()
            assert result3 == "test-model2"

    @pytest.mark.regression
    @pytest.mark.asyncio
    @async_timeout(10.0)
    async def test_validate_with_model(self, respx_mock: httpx2_respx.Router):
        """Test validate method when model is set."""
        respx_mock.route(url="http://test/health", method="GET").respond(headers={})

        backend = _make_backend(target="http://test", model="test-model")
        await backend.process_startup()

        await backend.validate()  # Should not raise

    @pytest.mark.regression
    @pytest.mark.asyncio
    @async_timeout(10.0)
    async def test_validate_without_model(self):
        """Test validate method when no model is set."""
        backend = _make_backend(target="http://test")
        await backend.process_startup()

        mock_response = Mock()
        mock_response.raise_for_status = Mock()

        with patch.object(backend._async_client, "request", return_value=mock_response):
            await backend.validate()  # Should not raise

    @pytest.mark.regression
    @pytest.mark.asyncio
    @async_timeout(10.0)
    async def test_validate_not_in_process(self):
        """Test validate method when backend is not started."""
        backend = _make_backend(target="http://test")

        with pytest.raises(RuntimeError, match="Backend not started up"):
            await backend.validate()

    @pytest.mark.regression
    @pytest.mark.asyncio
    @async_timeout(10.0)
    async def test_validate_disabled(self):
        """Test validate method when validation is disabled."""
        backend = _make_backend(target="http://test", validate_backend=False)
        await backend.process_startup()

        # Should not raise and should not make any requests
        await backend.validate()

    @pytest.mark.regression
    @pytest.mark.asyncio
    @async_timeout(10.0)
    async def test_validate_failure(self):
        """Test validate method when validation fails."""
        backend = _make_backend(target="http://test")
        await backend.process_startup()

        def mock_fail(*args, **kwargs):
            raise httpx2.HTTPStatusError("Error", request=Mock(), response=Mock())

        with (
            patch.object(backend._async_client, "request", side_effect=mock_fail),
            pytest.raises(RuntimeError, match="Backend validation request failed"),
        ):
            await backend.validate()

    @pytest.mark.regression
    @pytest.mark.asyncio
    @async_timeout(10.0)
    async def test_resolve_with_history(self, respx_mock: httpx2_respx.Router):
        """Test resolve method handles conversation history."""
        backend = _make_backend(
            target="http://test",
            request_format="/v1/completions",
            stream=False,
        )

        # Mock the models endpoint
        respx_mock.route(url="http://test/v1/models").respond(
            json={"data": [{"id": "test-model"}]}
        )

        await backend.process_startup()

        request = GenerationRequest(columns={"text_column": ["world"]})
        request_info = RequestInfo(
            request_id="test-id",
            status="pending",
            scheduler_node_id=1,
            scheduler_process_id=1,
            scheduler_start_time=123.0,
            timings=RequestTimings(),
        )
        history = [
            (
                GenerationRequest(columns={"text_column": ["hello"]}),
                GenerationResponse(
                    request_id="test", request_args="test args", text="hi"
                ),
            )
        ]

        # Mock the completions endpoint
        respx_mock.route(url="http://test/v1/completions").respond(
            json={
                "choices": [{"text": "response"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 3},
            }
        )

        results = []
        async for response, info in backend.resolve(request, request_info, history):
            results.append((response, info))

        assert len(results) > 0
        # Verify the prompt includes history
        last_request = respx_mock.calls.last.request
        body = json.loads(last_request.content)
        assert "hi world" in body["prompt"]

    @pytest.mark.regression
    @pytest.mark.asyncio
    @async_timeout(10.0)
    async def test_resolve_invalid_request_format(
        self, respx_mock: httpx2_respx.Router
    ):
        """Test resolve method raises error for invalid request type."""
        with pytest.raises(ValidationError):
            _make_backend(
                target="http://test",
                request_format="invalid_type",  # type: ignore[arg-type]
            )

    @pytest.mark.regression
    @pytest.mark.asyncio
    @async_timeout(10.0)
    async def test_resolve_not_in_process(self, respx_mock: httpx2_respx.Router):
        """Test resolve method raises error when backend is not started."""
        backend = _make_backend(target="http://test", request_format="/v1/completions")

        request = GenerationRequest()
        request_info = RequestInfo(
            request_id="test-id",
            status="pending",
            scheduler_node_id=1,
            scheduler_process_id=1,
            scheduler_start_time=123.0,
            timings=RequestTimings(),
        )

        with pytest.raises(RuntimeError, match="Backend not started up"):
            async for _ in backend.resolve(request, request_info):
                pass

    @pytest.mark.regression
    @pytest.mark.asyncio
    @async_timeout(10.0)
    async def test_resolve_text_completions(
        self,
        respx_mock: httpx2_respx.Router,
        mock_request_handler,
    ):
        """Test resolve method for text completions."""
        respx_mock.route(url="http://test/v1/completions").respond(
            json={"choices": [{"text": "Hello world"}]}
        )

        backend = _make_backend(
            target="http://test",
            model="test-model",
            request_format="/v1/completions",
        )
        await backend.process_startup()

        request = GenerationRequest()
        request_info = RequestInfo(
            request_id="test-id",
            status="pending",
            scheduler_node_id=1,
            scheduler_process_id=1,
            scheduler_start_time=123.0,
            timings=RequestTimings(),
        )

        # Configure mock handler
        mock_handler, handler_patch = mock_request_handler
        mock_handler.format.return_value = GenerationRequestArguments(
            body={"prompt": "test prompt", "temperature": 0.7, "max_tokens": 100}
        )
        mock_handler.compile_non_streaming.return_value = GenerationResponse(
            request_id="test-id", request_args="test args"
        )

        with handler_patch:
            responses = []
            async for response, info in backend.resolve(request, request_info):
                responses.append((response, info))

        assert len(responses) == 1
        final_response = responses[0][0]
        assert final_response.request_id == "test-id"

    @pytest.mark.regression
    @pytest.mark.asyncio
    @async_timeout(10.0)
    async def test_resolve_chat_completions(
        self,
        respx_mock: httpx2_respx.Router,
        mock_request_handler,
    ):
        """Test resolve method for chat completions."""
        respx_mock.route(url="http://test/v1/chat/completions").respond(
            json={"choices": [{"message": {"content": "Response"}}]}
        )

        backend = _make_backend(
            target="http://test",
            model="test-model",
            request_format="/v1/chat/completions",
        )
        await backend.process_startup()

        request = GenerationRequest()
        request_info = RequestInfo(
            request_id="test-id",
            status="pending",
            scheduler_node_id=1,
            scheduler_process_id=1,
            scheduler_start_time=123.0,
            timings=RequestTimings(),
        )

        # Configure mock handler
        mock_handler, handler_patch = mock_request_handler
        mock_handler.format.return_value = GenerationRequestArguments(
            body={
                "messages": [{"role": "user", "content": "test message"}],
                "temperature": 0.5,
            }
        )
        mock_handler.compile_non_streaming.return_value = GenerationResponse(
            request_id="test-id", request_args="test args"
        )

        with handler_patch:
            responses = []
            async for response, info in backend.resolve(request, request_info):
                responses.append((response, info))

        assert len(responses) == 1
        final_response = responses[0][0]
        assert final_response.request_id == "test-id"

    @pytest.mark.regression
    @pytest.mark.asyncio
    @async_timeout(10.0)
    async def test_resolve_with_files(
        self,
        respx_mock: httpx2_respx.Router,
        mock_request_handler,
    ):
        """Test resolve method with file uploads."""
        respx_mock.route(url="http://test/v1/audio/transcriptions").respond(
            json={"choices": [{"message": {"content": "Response"}}]}
        )

        backend = _make_backend(
            target="http://test",
            model="test-model",
            request_format="/v1/audio/transcriptions",
        )
        await backend.process_startup()

        request = GenerationRequest()
        request_info = RequestInfo(
            request_id="test-id",
            status="pending",
            scheduler_node_id=1,
            scheduler_process_id=1,
            scheduler_start_time=123.0,
            timings=RequestTimings(),
        )

        # Configure mock handler
        mock_handler, handler_patch = mock_request_handler
        mock_handler.format.return_value = GenerationRequestArguments(
            body={"model": "whisper-1"},
            files={"file": ["audio.mp3", b"audio_data", "audio/mpeg"]},
        )
        mock_handler.compile_non_streaming.return_value = GenerationResponse(
            request_id="test-id", request_args="test args"
        )

        with handler_patch:
            responses = []
            async for response, info in backend.resolve(request, request_info):
                responses.append((response, info))

        assert len(responses) == 1

    @pytest.mark.regression
    @pytest.mark.asyncio
    @async_timeout(10.0)
    async def test_resolve_stream(
        self,
        respx_mock: httpx2_respx.Router,
        mock_request_handler,
    ):
        """Test resolve method handles asyncio.CancelledError during streaming."""
        respx_mock.route(url="http://test/v1/chat/completions").respond(
            content=_async_stream_chunks(
                [
                    b'data: {"choices": [{"delta": {"content": "Hello"}}]}\n\n',
                    b'data: {"choices": [{"delta": {"content": " world"}}]}\n\n',
                ]
            )
        )

        backend = _make_backend(
            target="http://test",
            model="test-model",
            stream=True,
            validate_backend=False,
            request_format="/v1/chat/completions",
        )
        await backend.process_startup()

        request = GenerationRequest()
        request_info = RequestInfo(
            request_id="test-id",
            status="pending",
            scheduler_node_id=1,
            scheduler_process_id=1,
            scheduler_start_time=123.0,
        )

        # Configure mock handler
        mock_handler, handler_patch = mock_request_handler
        mock_handler.format.return_value = GenerationRequestArguments(
            body={
                "messages": [{"role": "user", "content": "test message"}],
                "temperature": 0.5,
                "stream": True,
            },
            stream=True,
        )
        mock_handler.add_streaming_line.return_value = 1
        mock_handler.compile_streaming.return_value = GenerationResponse(
            request_id="test-id", request_args="test args"
        )

        with handler_patch:
            async for _response, _info in backend.resolve(request, request_info):
                pass

    @pytest.mark.smoke
    @pytest.mark.asyncio
    @async_timeout(10.0)
    async def test_resolve_filters_none_from_request_body(
        self,
        respx_mock: httpx2_respx.Router,
        mock_request_handler,
    ):
        """
        Test that None values are filtered from request body.

        This is a simple integration test confirming the backend works with
        None filtering. Deep testing of None filtering is covered by test_dict.py.

        ### WRITTEN BY AI ###
        """
        route = respx_mock.route(url="http://test/v1/chat/completions").respond(
            json={"choices": [{"message": {"content": "Response"}}]}
        )

        backend = _make_backend(
            target="http://test",
            model="test-model",
            request_format="/v1/chat/completions",
        )
        await backend.process_startup()

        request = GenerationRequest()
        request_info = RequestInfo(
            request_id="test-id",
            status="pending",
            scheduler_node_id=1,
            scheduler_process_id=1,
            scheduler_start_time=123.0,
            timings=RequestTimings(),
        )

        # Configure mock handler to return body with None values
        mock_handler, handler_patch = mock_request_handler
        mock_handler.format.return_value = GenerationRequestArguments(
            body={
                "model": "gpt-4",
                "messages": [{"role": "user", "content": "test"}],
                "temperature": 0.7,
                "max_tokens": None,  # Should be filtered out
                "top_p": None,  # Should be filtered out
                "stream": None,  # Should be filtered out
            }
        )
        mock_handler.compile_non_streaming.return_value = GenerationResponse(
            request_id="test-id", request_args="test args"
        )

        with handler_patch:
            responses = []
            async for response, info in backend.resolve(request, request_info):
                responses.append((response, info))

        # Verify the backend processed the request successfully
        assert len(responses) == 1
        assert responses[0][0].request_id == "test-id"

        # Verify that None values were filtered out from the sent body
        sent_body = json.loads(route.calls.last.request.content)
        assert "model" in sent_body
        assert "messages" in sent_body
        assert "temperature" in sent_body
        assert "max_tokens" not in sent_body  # None value filtered
        assert "top_p" not in sent_body  # None value filtered
        assert "stream" not in sent_body  # None value filtered

    @pytest.mark.regression
    @pytest.mark.asyncio
    @async_timeout(10.0)
    @pytest.mark.parametrize(
        ("behavior", "expected_error", "expected_yields"),
        [
            ("error_stop", ValueError, 0),
            ("ignore_stop", asyncio.CancelledError, 1),
        ],
    )
    async def test_non_streaming_missing_tool_call_stop_behavior(
        self,
        respx_mock: httpx2_respx.Router,
        mock_request_handler,
        behavior: Literal["ignore_stop", "error_stop"],
        expected_error: type[BaseException],
        expected_yields: int,
    ):
        """Missing tool calls match streaming stop behavior before termination.

        ## WRITTEN BY AI ##
        """
        respx_mock.route(url="http://test/v1/chat/completions").respond(
            json={"choices": [{"message": {"content": "no tool call"}}]}
        )
        backend = _make_backend(
            target="http://test",
            model="test-model",
            stream=False,
            validate_backend=False,
            request_format="/v1/chat/completions",
            tool_call_missing_behavior=behavior,
        )
        await backend.process_startup()
        request = GenerationRequest(
            columns={"text_column": ["call the tool"]},
            turn_type="client_tool_call",
        )
        request_info = RequestInfo(
            request_id="test-id",
            status="pending",
            scheduler_node_id=1,
            scheduler_process_id=1,
            scheduler_start_time=123.0,
            timings=RequestTimings(),
        )
        mock_handler, handler_patch = mock_request_handler
        mock_handler.compile_non_streaming.return_value = GenerationResponse(
            request_id="test-id",
            request_args="test args",
            text="no tool call",
        )
        yielded = []

        async def consume_response():
            async for item in backend.resolve(request, request_info):
                yielded.append(item)

        with handler_patch, pytest.raises(expected_error, match="tool call"):
            await consume_response()

        assert len(yielded) == expected_yields


class TestSpeechAudioResponseTimings:
    """Tests for SpeechRequestHandler audio timing behavior."""

    @pytest.mark.regression
    def test_uses_last_audio_payload_boundary(self) -> None:
        """Verify SpeechRequestHandler measures RTF through the last audio payload.

        :param self: Test class instance.
        :return: None.
        :raises AssertionError: If TTFP or RTF differs from the Speech handler boundary.
        ## WRITTEN BY AI ##
        """
        response = GenerationResponse(
            request_id="speech-audio",
            request_args=None,
            output_metrics=UsageMetrics(audio_seconds=2),
        )
        timings = RequestTimings(
            request_start=10,
            first_audio_iteration=11,
            last_audio_iteration=12,
            request_end=14,
        )

        OpenAIHTTPBackend._update_audio_response_timings(
            response,
            timings,
            SpeechRequestHandler(),
        )

        assert response.output_metrics.audio_ttfp_ms == 1000
        assert response.output_metrics.audio_rtf == 1.0

    @pytest.mark.regression
    @pytest.mark.parametrize("duration", [None, 0, -1])
    def test_audio_response_timings_omit_rtf_for_missing_or_invalid_duration(
        self,
        duration: float | None,
    ) -> None:
        """Omit speech RTF when audio duration is unavailable or nonpositive.

        :param self: Test class instance.
        :param duration: Missing, zero, or negative generated-audio duration.
        :return: None.
        :raises AssertionError: If invalid duration produces an RTF or changes TTFP.
        ## WRITTEN BY AI ##
        """
        response = GenerationResponse(
            request_id="speech-audio",
            request_args=None,
            output_metrics=UsageMetrics(audio_seconds=duration),
        )
        timings = RequestTimings(
            request_start=10,
            first_audio_iteration=11,
            last_audio_iteration=12,
            request_end=14,
        )

        OpenAIHTTPBackend._update_audio_response_timings(
            response,
            timings,
            SpeechRequestHandler(),
        )

        assert response.output_metrics.audio_ttfp_ms == 1000
        assert response.output_metrics.audio_rtf is None


class TestOpenAIBackendToolCallMissingBehavior:
    """Validate tool_call_missing_behavior field on the backend.

    ## WRITTEN BY AI ##
    """

    @pytest.mark.smoke
    def test_default_is_error_stop(self):
        """Default tool_call_missing_behavior is error_stop.

        ## WRITTEN BY AI ##
        """
        args = OpenAIHTTPBackendArgs(target="http://localhost:8000")
        backend = OpenAIHTTPBackend(args)
        assert backend._args.tool_call_missing_behavior == "error_stop"

    @pytest.mark.sanity
    def test_valid_behaviors_accepted(self):
        """All valid tool_call_missing_behavior values are accepted.

        ## WRITTEN BY AI ##
        """
        for behavior in ("ignore_continue", "ignore_stop", "error_stop"):
            args = OpenAIHTTPBackendArgs(
                target="http://localhost:8000",
                tool_call_missing_behavior=behavior,
            )
            backend = OpenAIHTTPBackend(args)
            assert backend._args.tool_call_missing_behavior == behavior

    @pytest.mark.sanity
    def test_invalid_behavior_rejected(self):
        """Invalid tool_call_missing_behavior is rejected by the Literal type.

        ## WRITTEN BY AI ##
        """
        with pytest.raises(ValidationError):
            OpenAIHTTPBackendArgs(
                target="http://localhost:8000",
                tool_call_missing_behavior="invalid_mode",
            )


class TestCheckToolCallExpectations:
    """Verify _check_tool_call_expectations raises the right exceptions.

    ## WRITTEN BY AI ##
    """

    def _make_backend(self, behavior: str) -> OpenAIHTTPBackend:
        """
        ## WRITTEN BY AI ##
        """
        args = OpenAIHTTPBackendArgs(
            target="http://localhost:8000",
            tool_call_missing_behavior=behavior,
        )
        return OpenAIHTTPBackend(args)

    def _make_request(self, is_tool_call: bool) -> GenerationRequest:
        """
        ## WRITTEN BY AI ##
        """
        return GenerationRequest(
            columns={"text_column": ["test"]},
            turn_type="client_tool_call" if is_tool_call else "standard",
        )

    def _make_response(self, has_tool_calls: bool):
        """
        ## WRITTEN BY AI ##
        """
        resp = MagicMock()
        resp.tool_calls = (
            [
                ToolCall(
                    id="call_1",
                    function=ToolCallFunction(name="fn"),
                )
            ]
            if has_tool_calls
            else None
        )
        return resp

    @pytest.mark.smoke
    def test_no_op_when_tool_call_present(self):
        """No exception when the model produced a tool call.

        ## WRITTEN BY AI ##
        """
        backend = self._make_backend("error_stop")
        req = self._make_request(is_tool_call=True)
        resp = self._make_response(has_tool_calls=True)

        backend._check_tool_call_expectations(req, resp)

    @pytest.mark.smoke
    def test_no_op_when_not_expecting_tool_call(self):
        """No exception when the turn doesn't expect a tool call.

        ## WRITTEN BY AI ##
        """
        backend = self._make_backend("error_stop")
        req = self._make_request(is_tool_call=False)
        resp = self._make_response(has_tool_calls=False)

        backend._check_tool_call_expectations(req, resp)

    @pytest.mark.smoke
    def test_ignore_continue_raises_nothing(self):
        """ignore_continue: no exception even when tool call is missing.

        ## WRITTEN BY AI ##
        """
        backend = self._make_backend("ignore_continue")
        req = self._make_request(is_tool_call=True)
        resp = self._make_response(has_tool_calls=False)

        backend._check_tool_call_expectations(req, resp)

    @pytest.mark.smoke
    def test_ignore_stop_raises_cancelled_error(self):
        """ignore_stop: raises CancelledError when tool call is missing.

        ## WRITTEN BY AI ##
        """
        backend = self._make_backend("ignore_stop")
        req = self._make_request(is_tool_call=True)
        resp = self._make_response(has_tool_calls=False)

        with pytest.raises(asyncio.CancelledError, match="tool call"):
            backend._check_tool_call_expectations(req, resp)

    @pytest.mark.smoke
    def test_error_stop_raises_value_error(self):
        """error_stop: raises ValueError when tool call is missing.

        ## WRITTEN BY AI ##
        """
        backend = self._make_backend("error_stop")
        req = self._make_request(is_tool_call=True)
        resp = self._make_response(has_tool_calls=False)

        with pytest.raises(ValueError, match="tool call"):
            backend._check_tool_call_expectations(req, resp)

    @pytest.mark.sanity
    @pytest.mark.asyncio
    @async_timeout(10.0)
    async def test_resolve_stream_reasoning_tokens_ttft(
        self,
        respx_mock: httpx2_respx.Router,
    ):
        """
        Test that TTFT is measured correctly when reasoning tokens arrive first.

        Validates that the first_token_iteration timing is set on the first
        reasoning token, not waiting for the first content token.
        This is an integration test for issue #737.

        ### WRITTEN BY AI ###
        """
        # Create a realistic reasoning model response stream
        stream_chunks = [
            # First chunk: reasoning token (should trigger TTFT)
            (
                b'data: {"id": "chatcmpl-123", "choices": '
                b'[{"index": 0, "delta": {"reasoning": "Let me think"}}]}\n\n'
            ),
            # More reasoning tokens
            b'data: {"choices": [{"delta": {"reasoning": " about this..."}}]}\n\n',
            # Finally, content tokens
            b'data: {"choices": [{"delta": {"content": "Hello"}}]}\n\n',
            (
                b'data: {"choices": [{"delta": {"content": " world"}}], '
                b'"usage": {"prompt_tokens": 5, "completion_tokens": 10}}\n\n'
            ),
            b"data: [DONE]\n\n",
        ]

        respx_mock.route(url="http://test/v1/chat/completions").respond(
            content=_async_stream_chunks(stream_chunks)
        )

        backend = _make_backend(
            target="http://test",
            model="reasoning-model",
            stream=True,
            validate_backend=False,
            request_format="/v1/chat/completions",
        )
        await backend.process_startup()

        request = GenerationRequest(columns={"text_column": ["test"]})
        request_info = RequestInfo(
            request_id="test-id",
            status="pending",
            scheduler_node_id=1,
            scheduler_process_id=1,
            scheduler_start_time=123.0,
            timings=RequestTimings(),
        )

        responses = []
        async for response, info in backend.resolve(request, request_info):
            responses.append((response, info))

        # Verify we got a response
        assert len(responses) > 0
        final_response, final_info = responses[-1]

        # Verify TTFT was measured (first_token_iteration should be set)
        assert final_info.timings.first_token_iteration is not None, (
            "TTFT (first_token_iteration) should be set when reasoning tokens arrive"
        )

        # Reasoning tokens should NOT appear in text; only content is captured
        assert final_response.text is not None
        assert "Let me think" not in final_response.text
        assert "about this..." not in final_response.text
        assert "Hello world" in final_response.text

        # Verify token counts
        assert final_info.timings.token_iterations > 0
        assert final_response.output_metrics.text_tokens == 10


@pytest.mark.regression
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("event_type", "error", "include_delta", "expect_error"),
    [
        (
            "response.failed",
            {"code": "server_error", "message": "Generation failed"},
            True,
            True,
        ),
        (
            "response.failed",
            {"code": "server_error", "message": "Generation failed"},
            False,
            True,
        ),
        ("response.failed", None, True, False),
        ("response.failed", {}, True, False),
        ("response.completed", None, True, False),
        ("response.incomplete", None, True, False),
    ],
)
async def test_resolve_responses_terminal_error(
    respx_mock: httpx2_respx.Router, event_type, error, include_delta, expect_error
):
    """Propagate explicit Responses failures even after receiving partial text.

    ## WRITTEN BY AI ##
    """
    events = []
    if include_delta:
        events.append({"type": "response.output_text.delta", "delta": "Partial answer"})
    events.append(
        {
            "type": event_type,
            "response": {
                "id": "resp-1",
                "status": event_type.removeprefix("response."),
                "error": error,
            },
        }
    )
    respx_mock.route(url="http://test/v1/responses").respond(
        headers={"Content-Type": "text/event-stream"},
        content=_async_stream_chunks(
            [("data: " + json.dumps(event) + "\n\n").encode() for event in events]
        ),
    )
    backend = _make_backend(
        target="http://test",
        model="test-model",
        stream=True,
        request_format="/v1/responses",
    )
    request = GenerationRequest(columns={"text_column": ["Hello"]})
    request_info = RequestInfo(request_id=request.request_id)
    await backend.process_startup()
    try:
        expected = (
            pytest.raises(
                ValueError,
                match="Streaming response returned an error: Generation failed",
            )
            if expect_error
            else nullcontext()
        )
        with expected:
            responses = [
                response
                async for response, _ in backend.resolve(request, request_info)
                if response is not None
            ]
            if not expect_error:
                assert responses[-1].text == "Partial answer"
    finally:
        await backend.process_shutdown()


@pytest.mark.sanity
@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["http11", "http2"])
async def test_trace_request_start_records_first_request_headers(protocol: str):
    """Record only the first request's header write and skip proxy tunnels.

    ## WRITTEN BY AI ##
    """
    request_info = RequestInfo(timings=RequestTimings(request_start=1.0))
    trace = OpenAIHTTPBackend._trace_request_start(request_info)
    tunnel = httpcore2.Request(b"CONNECT", "http://proxy:3128")
    post = httpcore2.Request(b"POST", "http://test/v1/chat/completions")
    event = f"{protocol}.send_request_headers.started"

    with patch("guidellm.backends.openai.http.time") as mock_time:
        mock_time.time.side_effect = [2.0, 3.0]
        await trace("connection.connect_tcp.started", {})
        await trace(event, {"request": tunnel})
        assert request_info.timings.request_start == 1.0

        await trace(event, {"request": post})
        assert request_info.timings.request_start == 2.0
        await trace(event, {"request": post})
        assert request_info.timings.request_start == 2.0


class _CountingChunks:
    """Byte chunks that count how many were read."""

    def __init__(self, chunks: list[bytes]):
        self.chunks = chunks
        self.read = 0

    def __iter__(self):
        for chunk in self.chunks:
            self.read += 1
            yield chunk


@pytest.mark.regression
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("http_version", "expected_read"), [("HTTP/1.1", 3), ("HTTP/2", 2)]
)
async def test_stream_read_to_end_only_over_http11(
    respx_mock: httpx2_respx.Router, http_version: str, expected_read: int
):
    """Read past the final event over HTTP/1.1 and stop at it over HTTP/2.

    ## WRITTEN BY AI ##
    """
    chunks = _CountingChunks(
        [
            b'data: {"choices": [{"delta": {"content": "Hi"}}]}\n\n',
            b"data: [DONE]\n\n",
            b": end\n\n",
        ]
    )
    respx_mock.route(url="http://test/v1/chat/completions").respond(
        http_version=http_version, content=_async_stream_chunks(chunks)
    )
    backend = _make_backend(target="http://test", model="test-model", stream=True)
    request = GenerationRequest(columns={"text_column": ["Hello"]})
    await backend.process_startup()
    try:
        async for _ in backend.resolve(request, RequestInfo(request_id="test-id")):
            pass
    finally:
        await backend.process_shutdown()

    assert chunks.read == expected_read


@pytest.mark.regression
@pytest.mark.asyncio
@async_timeout(10.0)
@pytest.mark.parametrize("stream", [True, False])
async def test_resolve_error_status_keeps_response_body(
    respx_mock: httpx2_respx.Router, stream: bool
):
    """Keep the server's error body in the raised error, streaming or not."""
    message = "This model's maximum context length is 4096 tokens."
    respx_mock.route(url="http://test/v1/chat/completions").respond(
        status_code=400,
        json={"error": {"message": message, "type": "BadRequestError"}},
    )
    backend = _make_backend(target="http://test", model="test-model", stream=stream)
    request = GenerationRequest(columns={"text_column": ["Hello"]})
    await backend.process_startup()
    try:
        with pytest.raises(httpx2.HTTPStatusError) as exc_info:
            async for _ in backend.resolve(request, RequestInfo(request_id="test-id")):
                pass
    finally:
        await backend.process_shutdown()

    assert "400 Bad Request" in str(exc_info.value)
    assert message in str(exc_info.value)
    assert exc_info.value.response.status_code == 400


@pytest.mark.regression
@pytest.mark.asyncio
@async_timeout(10.0)
async def test_resolve_error_status_truncates_long_body(
    respx_mock: httpx2_respx.Router,
):
    """Cap the error body kept in the raised error."""
    respx_mock.route(url="http://test/v1/chat/completions").respond(
        status_code=502, text="x" * 5000
    )
    backend = _make_backend(target="http://test", model="test-model", stream=False)
    request = GenerationRequest(columns={"text_column": ["Hello"]})
    await backend.process_startup()
    try:
        with pytest.raises(httpx2.HTTPStatusError) as exc_info:
            async for _ in backend.resolve(request, RequestInfo(request_id="test-id")):
                pass
    finally:
        await backend.process_shutdown()

    assert "x" * 1000 in str(exc_info.value)
    assert "x" * 1001 not in str(exc_info.value)


@pytest.mark.regression
@pytest.mark.asyncio
@async_timeout(10.0)
async def test_validate_and_models_error_status_keep_response_body(
    respx_mock: httpx2_respx.Router,
):
    """Keep the server's error body for the health check and the models list."""
    message = "Invalid API key provided."
    respx_mock.route(url="http://test/health").respond(
        status_code=401, json={"error": {"message": message}}
    )
    respx_mock.route(url="http://test/v1/models").respond(
        status_code=401, json={"error": {"message": message}}
    )
    backend = _make_backend(target="http://test", model="test-model")
    await backend.process_startup()
    try:
        with pytest.raises(RuntimeError) as validate_info:
            await backend.validate()
        with pytest.raises(httpx2.HTTPStatusError) as models_info:
            await backend.available_models()
    finally:
        await backend.process_shutdown()

    assert message in str(validate_info.value.__cause__)
    assert message in str(models_info.value)


@pytest.mark.regression
@pytest.mark.asyncio
@async_timeout(10.0)
async def test_raise_for_status_reads_capped_error_body():
    """Stop reading a streamed error body once enough of it is kept."""
    chunks_read = 0

    async def body():
        nonlocal chunks_read
        for _ in range(1000):
            chunks_read += 1
            yield b"y" * 1000

    response = httpx2.Response(
        502,
        content=body(),
        request=httpx2.Request("POST", "http://test/v1/chat/completions"),
    )
    with pytest.raises(httpx2.HTTPStatusError) as exc_info:
        await OpenAIHTTPBackend._raise_for_status(response)

    assert "y" * 1000 in str(exc_info.value)
    assert chunks_read < 10


@pytest.mark.regression
@pytest.mark.asyncio
@async_timeout(10.0)
@pytest.mark.parametrize(
    ("content", "expected", "unexpected"),
    [
        # 400 three-byte characters; the limit cuts the 334th one
        ("€" * 400, "€" * 333, ("€" * 334, "\\x")),
        (b"bad \xff byte", "bad \\xff byte", ("\ufffd",)),
    ],
)
async def test_raise_for_status_decodes_error_body(
    content: str | bytes, expected: str, unexpected: tuple[str, ...]
):
    """Escape invalid bytes and drop a character cut off at the limit."""
    response = httpx2.Response(
        502,
        content=content.encode() if isinstance(content, str) else content,
        request=httpx2.Request("POST", "http://test/v1/chat/completions"),
    )
    with pytest.raises(httpx2.HTTPStatusError) as exc_info:
        await OpenAIHTTPBackend._raise_for_status(response)

    assert expected in str(exc_info.value)
    for text in unexpected:
        assert text not in str(exc_info.value)


@pytest.mark.regression
@pytest.mark.asyncio
@async_timeout(10.0)
async def test_validate_and_models_send_extras_headers_and_params(
    respx_mock: httpx2_respx.Router,
):
    """Send the configured extra headers and params on the health check and models."""
    health = respx_mock.route(url__startswith="http://test/health").respond(200)
    models = respx_mock.route(url__startswith="http://test/v1/models").respond(
        json={"data": [{"id": "test-model"}]}
    )
    backend = _make_backend(
        target="http://test",
        extras=GenerationRequestArguments(
            headers={"X-Api-Key": "secret"}, params={"api-version": "2024-10-21"}
        ),
    )
    await backend.process_startup()
    try:
        await backend.validate()
        assert await backend.available_models() == ["test-model"]
    finally:
        await backend.process_shutdown()

    for route in (health, models):
        sent = route.calls.last.request
        assert sent.headers["X-Api-Key"] == "secret"
        assert sent.url.params["api-version"] == "2024-10-21"


@pytest.mark.asyncio
async def test_raw_speech_http_records_audio_timing(respx_mock: httpx2_respx.Router):
    """Propagate response layout and audio timing over raw HTTP streaming.

    :param respx_mock: Router serving the raw audio response.
    :return: None.
    ## WRITTEN BY AI ##
    """
    payload = b"\x00\x00" * 1600
    respx_mock.route(url="http://test/v1/audio/speech").respond(
        headers={
            "Content-Type": "audio/pcm",
            "X-Audio-Sample-Rate": "16000",
            "X-Audio-Channels": "1",
        },
        content=_async_stream_chunks([payload[:1000], payload[1000:]]),
    )
    backend = _make_backend(
        target="http://test",
        model="test-model",
        validate_backend=False,
        request_format="/v1/audio/speech",
        extras=GenerationRequestArguments(
            body={"response_format": "pcm", "stream_format": "audio"}
        ),
    )
    request = GenerationRequest(columns={"text_column": ["Speak."]})
    info = RequestInfo(request_id=request.request_id, status="pending")
    await backend.process_startup()
    try:
        responses = [
            response
            async for response, _ in backend.resolve(request, info)
            if response is not None
        ]
    finally:
        await backend.process_shutdown()

    assert responses[-1].output_media[0]["data"] == payload
    assert responses[-1].output_metrics.audio_seconds == pytest.approx(0.1)
    assert info.timings.first_audio_iteration is not None
    assert info.timings.last_audio_iteration is not None
    assert info.timings.first_token_iteration is None
    assert info.timings.token_iterations == 0


@pytest.mark.regression
@pytest.mark.parametrize(
    ("use_last_audio_payload", "expected_rtf"),
    [
        (False, 2.0),
        (True, 1.0),
    ],
)
def test_audio_response_timings_use_endpoint_boundary(
    use_last_audio_payload: bool,
    expected_rtf: float,
):
    """Use the configured endpoint boundary when calculating audio RTF."""
    response = GenerationResponse(
        request_id="audio",
        request_args=None,
        output_metrics=UsageMetrics(audio_seconds=2),
    )
    timings = RequestTimings(
        request_start=10,
        first_audio_iteration=11,
        last_audio_iteration=12,
        request_end=14,
    )
    handler = Mock(spec=OpenAIRequestHandler)
    handler.audio_rtf_uses_last_audio_payload = use_last_audio_payload

    OpenAIHTTPBackend._update_audio_response_timings(
        response,
        timings,
        handler,
    )

    assert response.output_metrics.audio_ttfp_ms == 1000
    assert response.output_metrics.audio_rtf == expected_rtf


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
        with pytest.raises(StreamAbortedError, match="abort"):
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
        timings = info.timings
        metrics = responses[0].output_metrics
        assert metrics.audio_seconds == pytest.approx(0.1)
        assert metrics.audio_ttfp_ms == pytest.approx(
            1000 * (timings.first_audio_iteration - timings.request_start)
        )
        assert metrics.audio_rtf == pytest.approx(
            (timings.last_audio_iteration - timings.request_start)
            / metrics.audio_seconds
        )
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


@pytest.mark.asyncio
async def test_chat_audio_sse_records_audio_without_text_iterations(
    respx_mock: httpx2_respx.Router,
):
    """Record first and last audio events from chat SSE separately from tokens.

    :param respx_mock: Router serving the chat audio SSE responses.
    :return: None.
    ## WRITTEN BY AI ##
    """
    audio = mock_wav(mock_pcm16(sample_rate=16000, seconds=0.1))
    event = {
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
    }
    respx_mock.route(url="http://test/v1/chat/completions").respond(
        headers={"Content-Type": "text/event-stream"},
        content=_async_stream_chunks(
            [
                ("data: " + json.dumps(event) + "\n\n").encode(),
                (b'data: {"modality":"audio","choices":[{"index":0,"delta":{}}]}\n\n'),
                (
                    b'data: {"choices":[{"index":0,"delta":{},'
                    b'"finish_reason":"stop"}]}\n\n'
                ),
                b"data: [DONE]\n\n",
            ]
        ),
    )
    backend = _make_backend(
        target="http://test",
        model="test-model",
        stream=True,
        validate_backend=False,
        request_format="/v1/chat/completions",
        extras=GenerationRequestArguments(body={"modalities": ["audio"]}),
    )
    request = GenerationRequest(columns={"text_column": ["Speak."]})
    info = RequestInfo(request_id=request.request_id, status="pending")
    await backend.process_startup()
    try:
        responses = [
            response
            async for response, _ in backend.resolve(request, info)
            if response is not None
        ]
    finally:
        await backend.process_shutdown()

    result = responses[-1]
    assert info.timings.first_audio_iteration is not None
    assert info.timings.last_audio_iteration is not None
    assert info.timings.last_audio_iteration == info.timings.first_audio_iteration
    assert info.timings.first_token_iteration is None
    assert info.timings.token_iterations == 0
    assert info.timings.request_start is not None
    assert result.output_media[0]["data"] == audio
    assert result.output_metrics.audio_seconds == pytest.approx(0.1)
    assert result.output_metrics.audio_seconds is not None
    assert result.output_metrics.audio_rtf == pytest.approx(
        (info.timings.last_audio_iteration - info.timings.request_start)
        / result.output_metrics.audio_seconds
    )


@pytest.mark.asyncio
async def test_raw_speech_uses_configured_pcm_layout_without_headers(
    respx_mock: httpx2_respx.Router,
):
    """Apply backend PCM layout hints when a server omits audio headers.

    :param respx_mock: Router serving the raw PCM stream.
    :return: None.
    ## WRITTEN BY AI ##
    """
    payload = b"\x00" * 9600
    respx_mock.route(url="http://test/v1/audio/speech").respond(
        headers={"Content-Type": "audio/pcm"},
        content=_async_stream_chunks([payload]),
    )
    backend = _make_backend(
        target="http://test",
        model="test-model",
        validate_backend=False,
        request_format="/v1/audio/speech",
        audio_output_sample_rate=24000,
        audio_output_channels=2,
        extras=GenerationRequestArguments(
            body={"response_format": "pcm", "stream_format": "audio"}
        ),
    )
    request = GenerationRequest(columns={"text_column": ["Speak."]})
    info = RequestInfo(request_id=request.request_id, status="pending")
    await backend.process_startup()
    try:
        responses = [
            response
            async for response, _ in backend.resolve(request, info)
            if response is not None
        ]
    finally:
        await backend.process_shutdown()

    assert responses[-1].output_metrics.audio_samples == 2400
    assert responses[-1].output_metrics.audio_seconds == pytest.approx(0.1)


class TestOpenAIHTTPBackendArgsApiKeyFile:
    """Validate loading the API key from a file via ``api_key_file``.

    ## WRITTEN BY AI ##
    """

    SECRET = "sk-file-secret-123"

    @pytest.mark.smoke
    def test_api_key_read_from_file_and_stripped(self, tmp_path):
        """The file content, minus surrounding whitespace, becomes ``api_key``.

        ## WRITTEN BY AI ##
        """
        key_file = tmp_path / "api_key"
        key_file.write_text(f"  {self.SECRET}\n", encoding="utf-8")

        args = OpenAIHTTPBackendArgs(target="http://test", api_key_file=key_file)

        assert args.api_key is not None
        assert args.api_key.get_secret_value() == self.SECRET

    @pytest.mark.sanity
    def test_api_key_and_api_key_file_are_mutually_exclusive(self, tmp_path):
        """Setting both ``api_key`` and ``api_key_file`` is rejected.

        ## WRITTEN BY AI ##
        """
        key_file = tmp_path / "api_key"
        key_file.write_text(self.SECRET, encoding="utf-8")

        with pytest.raises(ValidationError, match="api_key_file") as exc_info:
            OpenAIHTTPBackendArgs(
                target="http://test", api_key="sk-inline", api_key_file=key_file
            )

        assert self.SECRET not in str(exc_info.value)
        assert "sk-inline" not in str(exc_info.value)

    @pytest.mark.sanity
    def test_missing_api_key_file_rejected(self, tmp_path):
        """A non-existent ``api_key_file`` raises an error naming the path.

        ## WRITTEN BY AI ##
        """
        key_file = tmp_path / "missing"

        with pytest.raises(ValidationError, match=str(key_file)):
            OpenAIHTTPBackendArgs(target="http://test", api_key_file=key_file)

    @pytest.mark.sanity
    def test_empty_api_key_file_rejected(self, tmp_path):
        """A whitespace-only ``api_key_file`` raises an error naming the path.

        ## WRITTEN BY AI ##
        """
        key_file = tmp_path / "api_key"
        key_file.write_text(" \n\n", encoding="utf-8")

        with pytest.raises(ValidationError, match=str(key_file)):
            OpenAIHTTPBackendArgs(target="http://test", api_key_file=key_file)

    @pytest.mark.sanity
    @pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="requires os.mkfifo")
    def test_non_regular_api_key_file_rejected(self, tmp_path):
        """A FIFO is rejected without blocking on open.

        ## WRITTEN BY AI ##
        """
        key_file = tmp_path / "api_key_fifo"
        os.mkfifo(key_file)

        with pytest.raises(ValidationError, match="not a regular file"):
            OpenAIHTTPBackendArgs(target="http://test", api_key_file=key_file)

    @pytest.mark.sanity
    def test_api_key_from_file_not_exposed_in_dump(self, tmp_path):
        """The file-provided key stays masked in serialized backend args.

        ## WRITTEN BY AI ##
        """
        key_file = tmp_path / "api_key"
        key_file.write_text(f"{self.SECRET}\n", encoding="utf-8")

        args = OpenAIHTTPBackendArgs(target="http://test", api_key_file=key_file)

        assert self.SECRET not in json.dumps(args.model_dump(mode="json"))
        assert self.SECRET not in repr(args)
        assert self.SECRET not in json.dumps(OpenAIHTTPBackend(args).info)

    @pytest.mark.sanity
    def test_api_key_from_file_survives_revalidation(self, tmp_path):
        """Dumped args re-validate without the both-set error, even if the file
        is gone (as when per-benchmark overrides rebuild args or reports reload).

        ## WRITTEN BY AI ##
        """
        key_file = tmp_path / "api_key"
        key_file.write_text(f"{self.SECRET}\n", encoding="utf-8")
        args = OpenAIHTTPBackendArgs(target="http://test", api_key_file=key_file)
        key_file.unlink()

        revalidated = OpenAIHTTPBackendArgs.model_validate(args.model_dump())
        OpenAIHTTPBackendArgs.model_validate(args.model_dump(mode="json"))

        assert revalidated.api_key is not None
        assert revalidated.api_key.get_secret_value() == self.SECRET

    @pytest.mark.regression
    @pytest.mark.asyncio
    @async_timeout(10.0)
    async def test_authorization_header_uses_file_key(
        self, tmp_path, respx_mock: httpx2_respx.Router
    ):
        """Requests carry ``Authorization: Bearer`` with the file-provided key.

        ## WRITTEN BY AI ##
        """
        key_file = tmp_path / "api_key"
        key_file.write_text(f"{self.SECRET}\n", encoding="utf-8")
        route = respx_mock.route(url="http://test/health", method="GET").respond(
            headers={}
        )

        backend = _make_backend(target="http://test", api_key_file=key_file)
        await backend.process_startup()
        try:
            await backend.validate()
            assert route.calls.last.request.headers["Authorization"] == (
                f"Bearer {self.SECRET}"
            )
        finally:
            await backend.process_shutdown()


class TestOpenAIHTTPBackendCredentialMasking:
    """Credentials in the target URL and query params stay out of reports."""

    TARGET = "http://user:url-secret@test"
    PARAMS = {"api_key": "param-secret", "api-version": "2024-10-21"}

    def _args(self) -> OpenAIHTTPBackendArgs:
        return OpenAIHTTPBackendArgs(
            target=self.TARGET,
            extras=GenerationRequestArguments(params=dict(self.PARAMS)),
        )

    @pytest.mark.regression
    def test_json_dump_masks_target_and_params(self):
        """JSON dumps and backend info mask the URL password and param values."""
        args = self._args()

        dumped = args.model_dump(mode="json")
        assert dumped["target"] == "http://user:**********@test"
        assert dumped["extras"]["params"] == {
            "api_key": "**********",
            "api-version": "2024-10-21",
        }
        for text in (json.dumps(dumped), json.dumps(OpenAIHTTPBackend(args).info)):
            assert "url-secret" not in text
            assert "param-secret" not in text
            assert "2024-10-21" in text

        assert args.target == self.TARGET
        assert args.model_dump()["target"] == self.TARGET
        assert args.extras is not None
        assert args.extras.params == self.PARAMS

    @pytest.mark.regression
    @pytest.mark.asyncio
    @async_timeout(10.0)
    async def test_requests_send_real_params(self, respx_mock: httpx2_respx.Router):
        """The sent request carries the real query values, not the mask."""
        route = respx_mock.route(host="test", path="/health", method="GET").respond(
            headers={}
        )

        backend = OpenAIHTTPBackend(self._args())
        await backend.process_startup()
        try:
            await backend.validate()
        finally:
            await backend.process_shutdown()

        request = route.calls.last.request
        assert request.url.params["api_key"] == "param-secret"
        assert request.url.params["api-version"] == "2024-10-21"
