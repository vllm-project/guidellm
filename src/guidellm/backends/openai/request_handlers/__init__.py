"""
Request handlers for formatting requests and processing API responses from
different OpenAI endpoints.

Provides a pluggable system for handling format differences while supporting
both streaming and non-streaming responses. Each handler implements the
GenerationRequestHandler protocol to format json requests, parse API responses,
extract usage metrics, and convert results into standardized GenerationResponse.
"""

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
from guidellm.backends.openai.request_handlers.realtime import (
    RealtimeTranscriptionWSRequestHandler,
)
from guidellm.backends.openai.request_handlers.request_handler import (
    OpenAIRequestHandler,
    OpenAIRequestHandlerFactory,
)
from guidellm.backends.openai.request_handlers.responses import ResponsesRequestHandler
from guidellm.backends.openai.request_handlers.speech import SpeechRequestHandler
from guidellm.backends.openai.request_handlers.ws_request_handler import (
    WS_AUDIO_CHUNKS_BODY_KEY,
    OpenAIWSRequestHandler,
    OpenAIWSRequestHandlerFactory,
    WSEventResult,
    WSStreamingEventResult,
)
from guidellm.schemas import ToolCall, ToolCallFunction

__all__ = [
    "WS_AUDIO_CHUNKS_BODY_KEY",
    "AudioRequestHandler",
    "ChatCompletionsRequestHandler",
    "EmbeddingsRequestHandler",
    "OpenAIRequestHandler",
    "OpenAIRequestHandlerFactory",
    "OpenAIWSRequestHandler",
    "OpenAIWSRequestHandlerFactory",
    "PoolingRequestHandler",
    "RealtimeTranscriptionWSRequestHandler",
    "ResponsesRequestHandler",
    "SpeechRequestHandler",
    "TextCompletionsRequestHandler",
    "ToolCall",
    "ToolCallFunction",
    "WSEventResult",
    "WSStreamingEventResult",
]
