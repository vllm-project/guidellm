"""
Unit tests for OpenAI request handlers.

### WRITTEN BY AI ###
"""

from __future__ import annotations

import pytest

from guidellm.backends.openai.request_handlers.audio import AudioRequestHandler
from guidellm.backends.openai.request_handlers.chat_completions import (
    ChatCompletionsRequestHandler,
)
from guidellm.backends.openai.request_handlers.completions import (
    TextCompletionsRequestHandler,
)
from guidellm.backends.openai.request_handlers.embeddings import (
    EmbeddingsRequestHandler,
)
from guidellm.backends.openai.request_handlers.pooling import PoolingRequestHandler
from guidellm.backends.openai.request_handlers.request_handler import (
    OpenAIRequestHandler,
    OpenAIRequestHandlerFactory,
)
from guidellm.backends.openai.request_handlers.responses import ResponsesRequestHandler
from guidellm.backends.openai.request_handlers.speech import SpeechRequestHandler
from guidellm.utils.registry import RegistryMixin


class TestOpenAIRequestHandler:
    """Test cases for OpenAIRequestHandler protocol.

    ### WRITTEN BY AI ###
    """

    @pytest.mark.smoke
    def test_class_signatures(self):
        """Test OpenAIRequestHandler is a Protocol with correct methods.

        ### WRITTEN BY AI ###
        """
        # Verify it's a Protocol by checking its methods
        assert hasattr(OpenAIRequestHandler, "format")
        assert hasattr(OpenAIRequestHandler, "compile_non_streaming")
        assert hasattr(OpenAIRequestHandler, "add_streaming_line")
        assert hasattr(OpenAIRequestHandler, "compile_streaming")
        assert OpenAIRequestHandler.raw_streaming is False


class TestOpenAIRequestHandlerFactory:
    """Test cases for OpenAIRequestHandlerFactory.

    ### WRITTEN BY AI ###
    """

    @pytest.mark.smoke
    def test_class_signatures(self):
        """Test that OpenAIRequestHandlerFactory has correct inheritance.

        ### WRITTEN BY AI ###
        """
        assert issubclass(OpenAIRequestHandlerFactory, RegistryMixin)
        assert hasattr(OpenAIRequestHandlerFactory, "register")
        assert hasattr(OpenAIRequestHandlerFactory, "create")

    @pytest.mark.smoke
    @pytest.mark.parametrize(
        ("request_type", "handler_overrides", "expected_class"),
        [
            ("/v1/completions", None, TextCompletionsRequestHandler),
            ("/v1/chat/completions", None, ChatCompletionsRequestHandler),
            ("/v1/responses", None, ResponsesRequestHandler),
            ("/v1/audio/transcriptions", None, AudioRequestHandler),
            ("/v1/audio/translations", None, AudioRequestHandler),
            ("/v1/audio/speech", None, SpeechRequestHandler),
            ("/pooling", None, PoolingRequestHandler),
            ("/v1/embeddings", None, EmbeddingsRequestHandler),
            (
                "/v1/completions",
                {"/v1/completions": ChatCompletionsRequestHandler},
                ChatCompletionsRequestHandler,
            ),
        ],
        ids=[
            "/v1/completions",
            "/v1/chat/completions",
            "/v1/responses",
            "/v1/audio/transcriptions",
            "/v1/audio/translations",
            "/v1/audio/speech",
            "/pooling",
            "/v1/embeddings",
            "override_text_completions",
        ],
    )
    def test_create(self, request_type, handler_overrides, expected_class):
        """Test create method with various request types and overrides.

        ### WRITTEN BY AI ###
        """
        handler = OpenAIRequestHandlerFactory.create(request_type, handler_overrides)
        assert isinstance(handler, expected_class)

    @pytest.mark.sanity
    def test_create_invalid_request_type(self):
        """Test create method with invalid request type.

        ### WRITTEN BY AI ###
        """
        with pytest.raises(ValueError, match="No response handler registered"):
            OpenAIRequestHandlerFactory.create("invalid_type")
