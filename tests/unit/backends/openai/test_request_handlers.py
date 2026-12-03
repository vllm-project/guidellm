"""
Unit tests for OpenAI request handlers.

### WRITTEN BY AI ###
"""

from __future__ import annotations

import base64
import json
import json as stdlib_json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from logot import Logot
from logot.logged import warning

from guidellm.backends.openai.request_handlers import (
    AudioRequestHandler,
    ChatCompletionsRequestHandler,
    EmbeddingsRequestHandler,
    OpenAIRequestHandler,
    OpenAIRequestHandlerFactory,
    OpenAIWSRequestHandlerFactory,
    PoolingRequestHandler,
    RealtimeTranscriptionWSRequestHandler,
    ResponsesRequestHandler,
    SpeechRequestHandler,
    TextCompletionsRequestHandler,
    WSEventResult,
)
from guidellm.data.finalizers.generative import GenerativeRequestFinalizer
from guidellm.mock_server.multimodal import mock_pcm16, mock_wav
from guidellm.scheduler.schemas.conversation_graph import GenerativeConversationGraph
from guidellm.schemas import (
    GenerationRequest,
    GenerationRequestArguments,
    GenerationResponse,
    GenerativeRequestStats,
    RequestInfo,
    RequestTimings,
    ToolCall,
    ToolCallFunction,
    UsageMetrics,
    VLLMRequestMetrics,
    VLLMSpeculativeDecodingMetrics,
)
from guidellm.schemas.data import GenerativeRequestFinalizerArgs
from guidellm.settings import settings
from guidellm.utils.registry import RegistryMixin


@pytest.fixture
def generation_request():
    """Create a basic GenerationRequest for testing."""
    return GenerationRequest(
        columns={"text_column": ["test prompt"]},
    )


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


class TestRealtimeTranscriptionWSRequestHandler:
    """Realtime WebSocket path handler (``/v1/realtime``)."""

    @pytest.fixture(autouse=True)
    def _patch_pcm16_chunks(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Avoid torchcodec decode when format() PCM-encodes audio.

        ## WRITTEN BY AI ##
        """
        monkeypatch.setattr(
            "guidellm.backends.openai.request_handlers.pcm16_append_b64_chunks",
            lambda *a, **k: ["YWFhYQ=="],
        )

    def test_extract_single_audio_requires_one_column(self) -> None:
        handler = RealtimeTranscriptionWSRequestHandler()
        req = GenerationRequest(
            request_id="r1",
            columns={"audio_column": []},
        )
        with pytest.raises(ValueError, match="exactly one audio_column"):
            handler.extract_single_audio(req)

    def test_format_builds_body(self) -> None:
        """format() validates audio and attaches PCM chunks to body.

        ## WRITTEN BY AI ##
        """
        handler = RealtimeTranscriptionWSRequestHandler()
        req = GenerationRequest(
            request_id="r1",
            columns={"audio_column": [{"audio": b"x"}]},
        )
        args = handler.format(
            req,
            model="m1",
            websocket_path="/v1/realtime",
            chunk_samples=1600,
        )
        assert args.body == {
            "model": "m1",
            "websocket_path": "/v1/realtime",
            "chunk_samples": 1600,
            "audio_chunks": ["YWFhYQ=="],
        }

    def test_ws_factory_create(self) -> None:
        """OpenAIWSRequestHandlerFactory returns RealtimeTranscriptionWSRequestHandler.

        ## WRITTEN BY AI ##
        """
        handler = OpenAIWSRequestHandlerFactory.create("/v1/realtime")
        assert isinstance(handler, RealtimeTranscriptionWSRequestHandler)

    def test_http_factory_rejects_realtime_path(self) -> None:
        """Realtime path is registered on the WS factory only.

        ## WRITTEN BY AI ##
        """
        with pytest.raises(ValueError, match="No response handler registered"):
            OpenAIRequestHandlerFactory.create("/v1/realtime")

    def test_ws_factory_rejects_unknown_path(self) -> None:
        """Unknown WS paths raise ValueError from the WS factory.

        ## WRITTEN BY AI ##
        """
        with pytest.raises(ValueError, match="No WebSocket handler registered"):
            OpenAIWSRequestHandlerFactory.create("/v1/unknown")

    def test_add_streaming_event_delta_returns_content(self) -> None:
        """transcription.delta with content returns CONTENT.

        ## WRITTEN BY AI ##
        """
        handler = RealtimeTranscriptionWSRequestHandler()
        result = handler.add_streaming_event(
            {"type": "transcription.delta", "delta": "hi"}
        )
        assert result.kind is WSEventResult.CONTENT
        assert result.content_tokens == 1
        assert handler.streaming_text == "hi"

    def test_add_streaming_event_empty_delta_returns_request_iteration(self) -> None:
        """Empty transcription.delta returns REQUEST_ITERATION.

        ## WRITTEN BY AI ##
        """
        handler = RealtimeTranscriptionWSRequestHandler()
        result = handler.add_streaming_event(
            {"type": "transcription.delta", "delta": ""}
        )
        assert result.kind is WSEventResult.REQUEST_ITERATION
        assert result.content_tokens == 0
        assert handler.streaming_text == ""

    def test_add_streaming_event_done_returns_stream_end(self) -> None:
        """transcription.done returns STREAM_END and stores usage.

        ## WRITTEN BY AI ##
        """
        handler = RealtimeTranscriptionWSRequestHandler()
        handler.add_streaming_event({"type": "transcription.delta", "delta": "a"})
        result = handler.add_streaming_event(
            {
                "type": "transcription.done",
                "text": "hello",
                "usage": {"prompt_tokens": 5, "completion_tokens": 1},
            }
        )
        assert result.kind is WSEventResult.STREAM_END
        assert handler._streaming_usage == {
            "prompt_tokens": 5,
            "completion_tokens": 1,
        }
        assert handler.streaming_text == "hello"

    def test_add_streaming_event_done_without_text_joins_deltas(self) -> None:
        """transcription.done without text keeps accumulated deltas.

        ## WRITTEN BY AI ##
        """
        handler = RealtimeTranscriptionWSRequestHandler()
        handler.add_streaming_event({"type": "transcription.delta", "delta": "hel"})
        handler.add_streaming_event({"type": "transcription.delta", "delta": "lo"})
        handler.add_streaming_event(
            {
                "type": "transcription.done",
                "usage": {"prompt_tokens": 3, "completion_tokens": 1},
            }
        )
        assert handler.streaming_text == "hello"

    def test_add_streaming_event_done_only_sets_text(self) -> None:
        """Single transcription.done event sets text without prior deltas.

        ## WRITTEN BY AI ##
        """
        handler = RealtimeTranscriptionWSRequestHandler()
        handler.add_streaming_event(
            {
                "type": "transcription.done",
                "text": "only",
                "usage": {"prompt_tokens": 2, "completion_tokens": 1},
            }
        )
        assert handler.streaming_text == "only"

    def test_add_streaming_event_error_raises(self) -> None:
        """error events raise RuntimeError.

        ## WRITTEN BY AI ##
        """
        handler = RealtimeTranscriptionWSRequestHandler()
        with pytest.raises(RuntimeError, match="401: auth failed"):
            handler.add_streaming_event(
                {"type": "error", "error": {"message": "auth failed", "code": "401"}}
            )

    @pytest.mark.parametrize(
        ("error_payload", "expected"),
        [
            (None, "WebSocket error"),
            ("", "WebSocket error"),
            ("plain failure", "plain failure"),
            ({"code": "500"}, "500"),
        ],
        ids=["none", "empty", "plain_string", "code_only"],
    )
    def test_add_streaming_event_error_formats_payload(
        self, error_payload: object, expected: str
    ) -> None:
        """format_ws_error branches are surfaced through error events.

        ## WRITTEN BY AI ##
        """
        handler = RealtimeTranscriptionWSRequestHandler()
        with pytest.raises(RuntimeError, match=expected):
            handler.add_streaming_event({"type": "error", "error": error_payload})

    def test_add_streaming_event_unknown_returns_ignored(self) -> None:
        """Unrecognized event types return IGNORED.

        ## WRITTEN BY AI ##
        """
        handler = RealtimeTranscriptionWSRequestHandler()
        result = handler.add_streaming_event({"type": "noise.event"})
        assert result.kind is WSEventResult.IGNORED
        assert result.content_tokens == 0
        assert handler.streaming_text == ""
        assert handler._streaming_usage is None

    def test_compile_streaming_partial_without_done(self) -> None:
        """compile_streaming works with deltas only (cancel/partial path).

        ## WRITTEN BY AI ##
        """
        handler = RealtimeTranscriptionWSRequestHandler()
        req = GenerationRequest(
            request_id="r1",
            columns={"audio_column": [{"audio": b"x"}]},
        )
        args = handler.format(
            req,
            model="m1",
            websocket_path="/v1/realtime",
            chunk_samples=1600,
        )
        handler.add_streaming_event({"type": "transcription.delta", "delta": "partial"})
        resp = handler.compile_streaming(req, args)
        assert resp.text == "partial"
        assert resp.request_id == "r1"
        assert handler._streaming_usage is None
        assert resp.input_metrics.audio_tokens is None
        assert resp.output_metrics.text_tokens is None

    def test_compile_streaming_builds_response(self) -> None:
        """compile_streaming assembles text and metrics.

        ## WRITTEN BY AI ##
        """
        handler = RealtimeTranscriptionWSRequestHandler()
        req = GenerationRequest(
            request_id="r1",
            columns={"audio_column": [{"audio": b"x"}]},
        )
        args = handler.format(
            req,
            model="m1",
            websocket_path="/v1/realtime",
            chunk_samples=1600,
        )
        handler.add_streaming_event({"type": "transcription.delta", "delta": "hi"})
        handler.add_streaming_event(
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
        resp = handler.compile_streaming(req, args)
        assert resp.text == "hi"
        assert resp.request_id == "r1"
        assert resp.input_metrics.audio_tokens == 5
        assert resp.output_metrics.text_tokens == 1
        assert '"model":"m1"' in resp.request_args
        assert "audio_chunks" not in resp.request_args

    def test_compile_streaming_reads_realtime_audio_token_details(self) -> None:
        """Extract audio tokens from an explicit Realtime usage breakdown.

        ## WRITTEN BY AI ##
        """
        handler = RealtimeTranscriptionWSRequestHandler()
        req = GenerationRequest(
            request_id="r1",
            columns={"audio_column": [{"audio": b"x"}]},
        )
        args = handler.format(
            req,
            model="m1",
            websocket_path="/v1/realtime",
            chunk_samples=1600,
        )
        handler.add_streaming_event(
            {
                "type": "transcription.done",
                "text": "hi",
                "usage": {
                    "input_tokens": 5,
                    "input_token_details": {"audio_tokens": 5},
                    "output_tokens": 1,
                },
            }
        )

        resp = handler.compile_streaming(req, args)
        assert resp.input_metrics.audio_tokens == 5
        assert resp.output_metrics.text_tokens == 1


class TestResponseMetricsPassthrough:
    """A backend's own per-request metrics survive into the compiled stats."""

    SPEC = {
        "speculative_decoding": {
            "mean_acceptance_length": 2.5,
            "draft_acceptance_rate": 0.5,
            "num_spec_steps": 4,
            "num_accepted_draft_tokens": 6,
            "num_draft_tokens": 12,
        }
    }

    @pytest.mark.regression
    @pytest.mark.parametrize("streaming", [True, False])
    @pytest.mark.parametrize("level", ["summary", "detailed", "detailed_reasoning"])
    def test_server_fixtures_metrics(self, streaming, level):
        """Real server payloads preserve usage and response metrics through replay.

        ## WRITTEN BY AI ##
        """
        payload = json.loads(
            (
                Path(__file__).parents[2]
                / "benchmark"
                / "schemas"
                / "fixtures"
                / f"vllm_spec_{level}.json"
            ).read_text()
        )
        handler = ChatCompletionsRequestHandler()
        request = GenerationRequest(request_id="spec")
        args = GenerationRequestArguments()
        if streaming:
            handler.add_streaming_line("data: " + json.dumps(payload))
            response = handler.compile_streaming(request, args)
        else:
            response = handler.compile_non_streaming(request, args, payload)
        usage = payload["usage"]
        assert (
            response.output_metrics.reasoning_tokens
            == (usage["completion_tokens_details"]["reasoning_tokens"])
        )
        assert response.output_metrics.total_tokens == usage["completion_tokens"]
        stats = response.compile_stats(
            request,
            RequestInfo(
                request_id="spec",
                status="completed",
                timings=RequestTimings(resolve_start=1, resolve_end=2),
            ),
        )
        restored = GenerativeRequestStats.model_validate_json(stats.model_dump_json())
        assert (
            stats.response_metrics.model_dump(exclude_unset=True) == payload["metrics"]
        )
        assert restored.response_metrics == stats.response_metrics

    @pytest.mark.regression
    @pytest.mark.parametrize("reasoning", [None, 0, 5])
    @pytest.mark.parametrize(
        "handler_type",
        [
            TextCompletionsRequestHandler,
            ChatCompletionsRequestHandler,
            ResponsesRequestHandler,
        ],
    )
    def test_reasoning_usage_subset(self, reasoning, handler_type):
        """Keep missing and zero reasoning distinct and avoid double-counting usage.

        ## WRITTEN BY AI ##
        """
        details = {} if reasoning is None else {"reasoning_tokens": reasoning}
        usage = (
            {"output_tokens": 10, "output_tokens_details": details}
            if handler_type is ResponsesRequestHandler
            else {"completion_tokens": 10, "completion_tokens_details": details}
        )
        _, output = handler_type().extract_metrics(usage, "text")
        assert output.reasoning_tokens == reasoning
        assert output.text_tokens == output.total_tokens == 10

    @pytest.mark.regression
    @pytest.mark.parametrize("streaming", [True, False])
    @pytest.mark.parametrize(
        "handler_type", [TextCompletionsRequestHandler, ChatCompletionsRequestHandler]
    )
    def test_server_metrics_survive_stats_compilation(self, streaming, handler_type):
        """Final streamed and non-streamed vLLM metrics survive stats compilation.

        ## WRITTEN BY AI ##
        """
        handler = handler_type()
        request = GenerationRequest(request_id="spec", columns={"text_column": ["hi"]})
        args = GenerationRequestArguments()
        metrics = {
            "queue_time_ms": 0.04,
            "server_extension": {"value": 123},
            "speculative_decoding": {
                **self.SPEC["speculative_decoding"],
                "acceptance_histogram": [1, 0, 3],
                "per_step_accepted": [0, 2, 2, 2],
                "server_extension": "preserved",
            },
        }
        if streaming:
            handler.add_streaming_line(
                "data: " + json.dumps({"choices": [], "usage": {}, "metrics": metrics})
            )
            response = handler.compile_streaming(request, args)
        else:
            response = handler.compile_non_streaming(
                request, args, {"choices": [], "usage": {}, "metrics": metrics}
            )
        stats = response.compile_stats(
            request,
            RequestInfo(
                request_id="spec",
                status="completed",
                timings=RequestTimings(resolve_start=1, resolve_end=2),
            ),
        )
        assert isinstance(handler.response_metrics, VLLMRequestMetrics)
        assert response.response_metrics is handler.response_metrics
        assert stats.response_metrics is response.response_metrics
        assert isinstance(
            stats.response_metrics.speculative_decoding, VLLMSpeculativeDecodingMetrics
        )
        assert stats.response_metrics.model_dump(exclude_unset=True) == metrics

    @pytest.mark.regression
    def test_metrics_validation_failure_warns(self, logot: Logot):
        """Warn and skip invalid known fields when parsing the backend payload.

        ## WRITTEN BY AI ##
        """
        handler = TextCompletionsRequestHandler()
        choices, usage = handler.extract_choices_and_usage(
            {
                "choices": [],
                "metrics": {"speculative_decoding": {"num_spec_steps": "invalid"}},
            }
        )
        assert choices == []
        assert usage == {}
        assert handler.response_metrics is None
        logot.assert_logged(warning("Failed to parse vLLM metrics: %s"))

    def test_non_streaming(self) -> None:
        """Parse metrics into the shared model for non-streamed completions.

        ## WRITTEN BY AI ##
        """
        handler = TextCompletionsRequestHandler()
        response = handler.compile_non_streaming(
            GenerationRequest(request_id="r1", columns={"text_column": ["hi"]}),
            GenerationRequestArguments(),
            {
                "id": "c1",
                "choices": [{"text": "hello"}],
                "usage": {},
                "metrics": self.SPEC,
            },
        )
        assert isinstance(response.response_metrics, VLLMRequestMetrics)
        assert response.response_metrics.model_dump(exclude_unset=True) == self.SPEC

    def test_streaming(self) -> None:
        """Parse metrics from the final usage chunk of a streamed completion.

        ## WRITTEN BY AI ##
        """
        handler = TextCompletionsRequestHandler()
        handler.add_streaming_line('data: {"id": "c1", "choices": [{"text": "hello"}]}')
        # vLLM attaches the metrics to the closing usage event, not to a text delta.
        closing = stdlib_json.dumps(
            {"choices": [], "usage": {"prompt_tokens": 1}, "metrics": self.SPEC}
        )
        handler.add_streaming_line(f"data: {closing}")
        response = handler.compile_streaming(
            GenerationRequest(request_id="r1", columns={"text_column": ["hi"]}),
            GenerationRequestArguments(),
        )
        assert isinstance(response.response_metrics, VLLMRequestMetrics)
        assert response.response_metrics.model_dump(exclude_unset=True) == self.SPEC

    def test_absent_when_the_backend_reports_none(self) -> None:
        handler = TextCompletionsRequestHandler()
        response = handler.compile_non_streaming(
            GenerationRequest(request_id="r1", columns={"text_column": ["hi"]}),
            GenerationRequestArguments(),
            {"id": "c1", "choices": [{"text": "hello"}], "usage": {}},
        )
        assert response.response_metrics is None


class TestTextCompletionsRequestHandler:
    """Test cases for TextCompletionsRequestHandler.

    ### WRITTEN BY AI ###
    """

    @pytest.mark.regression
    @pytest.mark.parametrize("indices", [[0, 1], [1], [0, 0]])
    def test_non_streaming_rejects_multiple_choices(self, generation_request, indices):
        """Reject unsupported alternative completions before compiling metrics.

        ## WRITTEN BY AI ##
        """
        handler = TextCompletionsRequestHandler()
        with pytest.raises(NotImplementedError, match="Multiple completion choices"):
            handler.compile_non_streaming(
                generation_request,
                GenerationRequestArguments(body={"n": 2}),
                {"choices": [{"index": index, "text": "Answer."} for index in indices]},
            )

    @pytest.mark.regression
    @pytest.mark.parametrize("indices", [[0, 1], [1], [0, 0]])
    def test_streaming_rejects_multiple_choices(self, indices):
        """Reject alternatives in one event or streamed as separate events.

        ## WRITTEN BY AI ##
        """
        handler = TextCompletionsRequestHandler()
        handler.add_streaming_line(
            'data: {"choices": [{"index": 0, "text": "Answer."}]}'
        )
        with pytest.raises(NotImplementedError, match="Multiple completion choices"):
            handler.add_streaming_line(
                "data: "
                + json.dumps(
                    {
                        "choices": [
                            {"index": index, "text": "Answer."} for index in indices
                        ]
                    }
                )
            )

    @pytest.fixture
    def valid_instances(self):
        """Create instance of TextCompletionsRequestHandler.

        ### WRITTEN BY AI ###
        """
        return TextCompletionsRequestHandler()

    @pytest.mark.smoke
    def test_class_signatures(self):
        """Test TextCompletionsRequestHandler class signatures.

        ### WRITTEN BY AI ###
        """
        handler = TextCompletionsRequestHandler()
        assert hasattr(handler, "format")
        assert hasattr(handler, "compile_non_streaming")
        assert hasattr(handler, "add_streaming_line")
        assert hasattr(handler, "compile_streaming")
        assert hasattr(handler, "extract_line_data")
        assert hasattr(handler, "extract_choices_and_usage")
        assert hasattr(handler, "extract_metrics")
        assert hasattr(handler, "streaming_texts")
        assert hasattr(handler, "streaming_usage")

    @pytest.mark.smoke
    def test_initialization(self, valid_instances):
        """Test TextCompletionsRequestHandler initialization.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        assert isinstance(instance, TextCompletionsRequestHandler)
        assert instance.streaming_texts == []
        assert instance.streaming_usage is None

    # Request formatting tests
    @pytest.mark.smoke
    def test_format_minimal(self, valid_instances):
        """Test format method with minimal data.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        data = GenerationRequest(columns={"text_column": ["test"]})

        result = instance.format(data)

        assert result.body is not None
        assert isinstance(result.body, dict)

    @pytest.mark.sanity
    def test_format_with_model(self, valid_instances):
        """Test format method with model parameter.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        data = GenerationRequest(columns={"text_column": ["test"]})

        result = instance.format(data, model="test-model")

        assert result.body["model"] == "test-model"

    @pytest.mark.sanity
    def test_format_streaming(self, valid_instances):
        """Test format method with streaming enabled.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        data = GenerationRequest(columns={"text_column": ["test"]})

        result = instance.format(data, stream=True)

        assert result.stream is True
        assert result.body["stream"] is True
        assert "stream_options" in result.body
        assert result.body["stream_options"]["include_usage"] is True
        assert result.body["stream_options"]["continuous_usage_stats"] is True

    @pytest.mark.sanity
    def test_format_output_tokens(self, valid_instances):
        """Test format method with output_tokens handling.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        data = GenerationRequest(
            columns={"text_column": ["test"]},
            output_metrics=UsageMetrics(text_tokens=100),
        )

        result = instance.format(data)

        assert result.body["max_tokens"] == 100
        assert result.body["stop"] is None
        assert result.body["ignore_eos"] is True

    @pytest.mark.sanity
    def test_format_max_tokens_kwarg(self, valid_instances):
        """Test format method with max_tokens keyword argument.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        data = GenerationRequest(columns={"text_column": ["test"]})

        result = instance.format(data, max_tokens=50)

        assert result.body["max_tokens"] == 50

    @pytest.mark.sanity
    def test_format_extras(self, valid_instances):
        """Test format method with extra parameters.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        data = GenerationRequest(columns={"text_column": ["test"]})
        extras = GenerationRequestArguments(body={"temperature": 0.7, "top_p": 0.9})

        result = instance.format(data, extras=extras)

        assert result.body.get("temperature") == 0.7
        assert result.body.get("top_p") == 0.9

    @pytest.mark.sanity
    def test_format_prefix_and_text(self, valid_instances):
        """Test format method with prefix and text columns.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        data = GenerationRequest(
            columns={
                "prefix_column": ["prefix1", "prefix2"],
                "text_column": ["Hello", "world"],
            },
        )

        result = instance.format(data)

        assert result.body["prompt"] == "prefix1 prefix2 Hello world"

    @pytest.mark.sanity
    def test_format_ignore_eos(self, valid_instances):
        """Test format method sets ignore_eos when output tokens specified.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        data = GenerationRequest(
            columns={"text_column": ["test"]},
            output_metrics=UsageMetrics(text_tokens=100),
        )

        result = instance.format(data)

        assert result.body["ignore_eos"] is True

    # Response handling tests
    @pytest.mark.smoke
    @pytest.mark.parametrize(
        (
            "response",
            "expected_text",
            "expected_input_tokens",
            "expected_output_tokens",
        ),
        [
            (
                {
                    "choices": [{"text": "Hello, world!"}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 3},
                },
                "Hello, world!",
                5,
                3,
            ),
            (
                {
                    "choices": [{"text": "Test response"}],
                    "usage": {
                        "prompt_tokens": 10,
                        "completion_tokens": 5,
                        "prompt_tokens_details": {"prompt_tokens": 10},
                        "completion_tokens_details": {"completion_tokens": 5},
                    },
                },
                "Test response",
                10,
                5,
            ),
        ],
    )
    def test_non_streaming(
        self,
        valid_instances,
        generation_request,
        response,
        expected_text,
        expected_input_tokens,
        expected_output_tokens,
    ):
        """Test compile_non_streaming method.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        result = instance.compile_non_streaming(generation_request, arguments, response)

        assert result.text == expected_text
        assert result.input_metrics.text_tokens == expected_input_tokens
        assert result.output_metrics.text_tokens == expected_output_tokens
        assert result.output_metrics.text_words == len(expected_text.split())
        assert result.output_metrics.text_characters == len(expected_text)

    @pytest.mark.smoke
    @pytest.mark.parametrize(
        (
            "lines",
            "expected_text",
            "expected_input_tokens",
            "expected_output_tokens",
        ),
        [
            (
                [
                    'data: {"choices": [{"text": "Hello"}], "usage": {}}',
                    "",
                    'data: {"choices": [{"text": ", "}], "usage": {}}',
                    (
                        'data: {"choices": [{"text": "world!"}], '
                        '"usage": {"prompt_tokens": 5, "completion_tokens": 3}}'
                    ),
                    "data: [DONE]",
                ],
                "Hello, world!",
                5,
                3,
            ),
            (
                [
                    'data: {"choices": [{"text": "Test"}], "usage": {}}',
                    "",
                    "data: [DONE]",
                ],
                "Test",
                None,
                None,
            ),
        ],
    )
    def test_streaming(
        self,
        valid_instances,
        generation_request,
        lines,
        expected_text,
        expected_input_tokens,
        expected_output_tokens,
    ):
        """Test streaming with add_streaming_line and compile_streaming.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        updated_count = 0
        for line in lines:
            result = instance.add_streaming_line(line)
            if result == 1:
                updated_count += 1
            elif result is None:
                break

        response = instance.compile_streaming(generation_request, arguments)
        assert response.text == expected_text
        assert response.input_metrics.text_tokens == expected_input_tokens
        assert response.output_metrics.text_tokens == expected_output_tokens
        assert response.output_metrics.text_words == len(expected_text.split())
        assert response.output_metrics.text_characters == len(expected_text)

    @pytest.mark.regression
    @pytest.mark.parametrize(
        "response",
        [
            {"choices": [{"text": ""}], "usage": {}},
            {"choices": [], "usage": {}},
            {},
        ],
    )
    def test_non_streaming_raises_for_unusable_terminal_payload(
        self, valid_instances, generation_request, response
    ):
        """Test unusable non-streaming text response raises.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        arguments = instance.format(generation_request)
        compiled = instance.compile_non_streaming(
            generation_request, arguments, response
        )

        with pytest.raises(ValueError, match="UNUSABLE_BACKEND_RESPONSE"):
            instance.post_validation(compiled)

    @pytest.mark.regression
    def test_streaming_raises_for_unusable_terminal_payload(
        self, valid_instances, generation_request
    ):
        """Test unusable streaming text response raises.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        for line in ["", "data: [DONE]"]:
            result = instance.add_streaming_line(line)
            if result is None:
                break

        compiled = instance.compile_streaming(generation_request, arguments)

        with pytest.raises(ValueError, match="UNUSABLE_BACKEND_RESPONSE"):
            instance.post_validation(compiled)

    @pytest.mark.smoke
    @pytest.mark.parametrize(
        ("line", "expected_output"),
        [
            ('data: {"choices": [{"text": "Test"}]}', {"choices": [{"text": "Test"}]}),
            ("data: [DONE]", None),
            ("data:[DONE]", None),
            ("", {}),
            ("invalid line", {}),
            ('data: {"test": "value"}', {"test": "value"}),
        ],
    )
    def test_extract_line_data(self, valid_instances, line, expected_output):
        """Test extract_line_data method.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        result = instance.extract_line_data(line)
        assert result == expected_output

    @pytest.mark.smoke
    @pytest.mark.parametrize(
        "line",
        [
            (
                'data: {"error": {"message": "TimeoutError", "type": '
                '"GatewayTimeout", "code": 504}}'
            ),
            'data: {"error": "boom"}',
        ],
    )
    def test_extract_line_data_streaming_error(self, valid_instances, line):
        """Streaming SSE error payloads must surface as request failures.

        Some OpenAI-compatible servers return HTTP 200 and report errors via
        the stream body (e.g. vLLM's ``create_streaming_error_response``)
        rather than an HTTP status, which would otherwise be recorded as a
        successful empty generation.
        """
        instance = valid_instances
        with pytest.raises(ValueError, match="Streaming response returned an error"):
            instance.extract_line_data(line)

    @pytest.mark.smoke
    @pytest.mark.parametrize(
        ("response", "expected_choices", "expected_usage"),
        [
            (
                {"choices": [{"text": "Hello"}], "usage": {"prompt_tokens": 5}},
                [{"text": "Hello"}],
                {"prompt_tokens": 5},
            ),
            (
                {"choices": [], "usage": {}},
                [],
                {},
            ),
            (
                {},
                [],
                {},
            ),
        ],
    )
    def test_extract_choices_and_usage(
        self, valid_instances, response, expected_choices, expected_usage
    ):
        """Test extract_choices_and_usage method.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        choices, usage = instance.extract_choices_and_usage(response)
        assert choices == expected_choices
        assert usage == expected_usage

    @pytest.mark.smoke
    @pytest.mark.parametrize(
        ("usage", "text", "expected_input_tokens", "expected_output_tokens"),
        [
            (
                {"prompt_tokens": 5, "completion_tokens": 3},
                "Hello world",
                5,
                3,
            ),
            (
                {
                    "prompt_tokens_details": {"prompt_tokens": 10, "image_tokens": 2},
                    "completion_tokens_details": {"completion_tokens": 5},
                },
                "Test response",
                10,
                5,
            ),
            (
                None,
                "Hello world",
                None,
                None,
            ),
            (
                {},
                "",
                None,
                None,
            ),
        ],
    )
    def test_extract_metrics(
        self,
        valid_instances,
        usage,
        text,
        expected_input_tokens,
        expected_output_tokens,
    ):
        """Test extract_metrics method.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        input_metrics, output_metrics = instance.extract_metrics(usage, text)

        assert input_metrics.text_tokens == expected_input_tokens
        assert output_metrics.text_tokens == expected_output_tokens
        assert output_metrics.text_words == (len(text.split()) if text else 0)
        assert output_metrics.text_characters == len(text)

    @pytest.mark.smoke
    def test_extract_metrics_cached_tokens(self, valid_instances):
        """Test extract_metrics captures prompt_tokens_details.cached_tokens."""
        usage = {
            "prompt_tokens": 10,
            "prompt_tokens_details": {"cached_tokens": 8},
            "completion_tokens": 5,
        }
        input_metrics, _ = valid_instances.extract_metrics(usage, "Test response")

        assert input_metrics.text_tokens == 10
        assert input_metrics.cached_tokens == 8


class TestChatCompletionsRequestHandler:
    """Test cases for ChatCompletionsRequestHandler.

    ### WRITTEN BY AI ###
    """

    @pytest.mark.regression
    @pytest.mark.parametrize("indices", [[0, 1], [1], [0, 0]])
    def test_non_streaming_rejects_multiple_choices(self, generation_request, indices):
        """Reject unsupported alternative completions before compiling metrics.

        ## WRITTEN BY AI ##
        """
        handler = ChatCompletionsRequestHandler()
        with pytest.raises(NotImplementedError, match="Multiple completion choices"):
            handler.compile_non_streaming(
                generation_request,
                GenerationRequestArguments(body={"n": 2}),
                {
                    "choices": [
                        {
                            "index": index,
                            "message": {"content": "Answer."},
                        }
                        for index in indices
                    ]
                },
            )

    @pytest.mark.regression
    @pytest.mark.parametrize("indices", [[0, 1], [1], [0, 0]])
    def test_streaming_rejects_multiple_choices(self, indices):
        """Reject alternatives in one event or streamed as separate events.

        ## WRITTEN BY AI ##
        """
        handler = ChatCompletionsRequestHandler()
        handler.add_streaming_line(
            'data: {"choices": [{"index": 0, "delta": {"content": "Answer."}}]}'
        )
        with pytest.raises(NotImplementedError, match="Multiple completion choices"):
            handler.add_streaming_line(
                "data: "
                + json.dumps(
                    {
                        "choices": [
                            {
                                "index": index,
                                "delta": {"content": "Answer."},
                            }
                            for index in indices
                        ]
                    }
                )
            )

    @pytest.fixture
    def valid_instances(self):
        """Create instance of ChatCompletionsRequestHandler.

        ### WRITTEN BY AI ###
        """
        return ChatCompletionsRequestHandler()

    @pytest.mark.smoke
    def test_class_signatures(self):
        """Test ChatCompletionsRequestHandler class signatures.

        ### WRITTEN BY AI ###
        """
        handler = ChatCompletionsRequestHandler()
        assert issubclass(ChatCompletionsRequestHandler, TextCompletionsRequestHandler)
        assert hasattr(handler, "format")
        assert hasattr(handler, "compile_non_streaming")
        assert hasattr(handler, "add_streaming_line")
        assert hasattr(handler, "compile_streaming")
        assert hasattr(handler, "streaming_texts")
        assert hasattr(handler, "streaming_usage")

    @pytest.mark.smoke
    def test_initialization(self, valid_instances):
        """Test ChatCompletionsRequestHandler initialization.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        assert isinstance(instance, ChatCompletionsRequestHandler)
        assert instance.streaming_texts == []
        assert instance.streaming_usage is None

    # Request formatting tests
    @pytest.mark.smoke
    def test_format_minimal(self, valid_instances):
        """Test format method with minimal data.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        data = GenerationRequest(columns={"text_column": ["test"]})

        result = instance.format(data)

        assert result.body is not None
        assert isinstance(result.body, dict)
        assert "messages" in result.body
        assert isinstance(result.body["messages"], list)

    @pytest.mark.sanity
    def test_format_with_model(self, valid_instances):
        """Test format method with model parameter.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        data = GenerationRequest(columns={"text_column": ["test"]})

        result = instance.format(data, model="gpt-4")

        assert result.body["model"] == "gpt-4"

    @pytest.mark.sanity
    def test_format_streaming(self, valid_instances):
        """Test format method with streaming enabled.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        data = GenerationRequest(columns={"text_column": ["test"]})

        result = instance.format(data, stream=True)

        assert result.stream is True
        assert result.body["stream"] is True
        assert "stream_options" in result.body
        assert result.body["stream_options"]["include_usage"] is True
        assert result.body["stream_options"]["continuous_usage_stats"] is True

    @pytest.mark.sanity
    def test_format_output_tokens(self, valid_instances):
        """Test format method with max_completion_tokens.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        data = GenerationRequest(
            columns={"text_column": ["test"]},
            output_metrics=UsageMetrics(text_tokens=100),
        )

        result = instance.format(data)

        assert result.body["max_completion_tokens"] == 100
        assert result.body["stop"] is None
        assert result.body["ignore_eos"] is True

    @pytest.mark.sanity
    def test_format_max_tokens_kwarg(self, valid_instances):
        """Test format method with max_tokens keyword argument.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        data = GenerationRequest(columns={"text_column": ["test"]})

        result = instance.format(data, max_tokens=50)

        assert result.body["max_completion_tokens"] == 50

    @pytest.mark.sanity
    def test_format_extras(self, valid_instances):
        """Test format method with extra parameters.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        data = GenerationRequest(columns={"text_column": ["test"]})
        extras = GenerationRequestArguments(body={"temperature": 0.5, "top_k": 40})

        result = instance.format(data, extras=extras)

        assert result.body.get("temperature") == 0.5
        assert result.body.get("top_k") == 40

    @pytest.mark.sanity
    def test_format_messages_text(self, valid_instances):
        """Test format method with text messages.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        data = GenerationRequest(
            columns={"text_column": ["Hello", "How are you?"]},
        )

        result = instance.format(data)

        assert len(result.body["messages"]) == 1
        assert result.body["messages"][0]["role"] == "user"
        assert len(result.body["messages"][0]["content"]) == 2
        assert result.body["messages"][0]["content"][0]["type"] == "text"
        assert result.body["messages"][0]["content"][0]["text"] == "Hello"
        assert result.body["messages"][0]["content"][1]["type"] == "text"
        assert result.body["messages"][0]["content"][1]["text"] == "How are you?"

    @pytest.mark.sanity
    def test_format_raw_messages_column_history_and_current(self, valid_instances):
        """
        raw_messages_column supplies OpenAI dicts for history and the current turn.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        prev_request = GenerationRequest(
            columns={
                "raw_messages_column": [[{"role": "user", "content": "hello"}]],
                "text_column": ["should not be used"],
            }
        )
        prev_response = GenerationResponse(
            request_id="prev",
            request_args=None,
            text="hi",
        )
        data = GenerationRequest(
            columns={
                "raw_messages_column": [[{"role": "user", "content": "again"}]],
                "text_column": ["also ignored"],
            }
        )

        result = instance.format(
            data,
            history=[(prev_request, prev_response)],
        )

        assert result.body["messages"] == [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi"},
            {"role": "user", "content": "again"},
        ]

    @pytest.mark.regression
    def test_content_extras_enrich_plain_text_only(self, valid_instances):
        """Content extras enrich text without changing multimodal parts.

        ## WRITTEN BY AI ##
        """
        data = GenerationRequest(
            columns={
                "text_column": ["Describe this"],
                "image_column": [{"image": "https://example.com/image.jpg"}],
            }
        )

        result = valid_instances.format(
            data,
            extras=GenerationRequestArguments(
                content={
                    "metadata": {"category": "vision"},
                    "priority": 1,
                }
            ),
        )

        text_content, image_content = result.body["messages"][0]["content"]
        assert text_content["metadata"] == {"category": "vision"}
        assert text_content["priority"] == 1
        assert "metadata" not in image_content
        assert "priority" not in image_content

    @pytest.mark.sanity
    def test_format_messages_prefix(self, valid_instances):
        """Test format method with prefix as system message.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        data = GenerationRequest(
            columns={"prefix_column": ["You are a helpful assistant."]},
        )

        result = instance.format(data)

        assert len(result.body["messages"]) == 1
        assert result.body["messages"][0]["role"] == "system"
        assert result.body["messages"][0]["content"] == "You are a helpful assistant."

    @pytest.mark.sanity
    def test_format_messages_image(self, valid_instances):
        """Test format method with image_url content.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        data = GenerationRequest(
            columns={
                "image_column": [
                    {"image": "https://example.com/image.jpg"},
                ]
            },
        )

        result = instance.format(data)

        assert len(result.body["messages"]) == 1
        assert result.body["messages"][0]["role"] == "user"
        assert result.body["messages"][0]["content"][0]["type"] == "image_url"
        assert (
            result.body["messages"][0]["content"][0]["image_url"]["url"]
            == "https://example.com/image.jpg"
        )

    @pytest.mark.sanity
    def test_format_messages_video(self, valid_instances):
        """Test format method with video_url content.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        data = GenerationRequest(
            columns={
                "video_column": [
                    {"video": "https://example.com/video.mp4"},
                ]
            },
        )

        result = instance.format(data)

        assert len(result.body["messages"]) == 1
        assert result.body["messages"][0]["role"] == "user"
        assert result.body["messages"][0]["content"][0]["type"] == "video_url"
        assert (
            result.body["messages"][0]["content"][0]["video_url"]["url"]
            == "https://example.com/video.mp4"
        )

    @pytest.mark.sanity
    def test_format_messages_audio(self, valid_instances):
        """Test format method with input_audio content.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        data = GenerationRequest(
            columns={
                "audio_column": [
                    {"audio": b"base64data", "format": "wav"},
                ]
            },
        )

        result = instance.format(data)

        assert len(result.body["messages"]) == 1
        assert result.body["messages"][0]["role"] == "user"
        assert result.body["messages"][0]["content"][0]["type"] == "input_audio"
        assert (
            result.body["messages"][0]["content"][0]["input_audio"]["data"]
            == "YmFzZTY0ZGF0YQ=="
        )
        assert (
            result.body["messages"][0]["content"][0]["input_audio"]["format"] == "wav"
        )

    @pytest.mark.regression
    def test_format_multimodal(self, valid_instances):
        """Test format method combining multiple modalities.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        data = GenerationRequest(
            columns={
                "prefix_column": ["You are a helpful assistant."],
                "text_column": ["Describe this image"],
                "image_column": [{"image": "https://example.com/image.jpg"}],
            },
        )

        result = instance.format(data)

        assert len(result.body["messages"]) == 2
        # System message from prefix
        assert result.body["messages"][0]["role"] == "system"
        assert result.body["messages"][0]["content"] == "You are a helpful assistant."
        # User message with interleaved text and image content
        assert result.body["messages"][1]["role"] == "user"
        assert len(result.body["messages"][1]["content"]) == 2
        # roundrobin interleaves: text first, then image
        assert result.body["messages"][1]["content"][0]["type"] == "text"
        assert result.body["messages"][1]["content"][0]["text"] == "Describe this image"
        assert result.body["messages"][1]["content"][1]["type"] == "image_url"
        assert (
            result.body["messages"][1]["content"][1]["image_url"]["url"]
            == "https://example.com/image.jpg"
        )

    # Response handling tests
    @pytest.mark.smoke
    @pytest.mark.parametrize(
        (
            "response",
            "expected_text",
            "expected_input_tokens",
            "expected_output_tokens",
        ),
        [
            (
                {
                    "choices": [{"message": {"content": "Hello, world!"}}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 3},
                },
                "Hello, world!",
                5,
                3,
            ),
            (
                {
                    "choices": [{"message": {"content": "Test response"}}],
                    "usage": {
                        "prompt_tokens": 10,
                        "completion_tokens": 5,
                    },
                },
                "Test response",
                10,
                5,
            ),
        ],
    )
    def test_non_streaming(
        self,
        valid_instances,
        generation_request,
        response,
        expected_text,
        expected_input_tokens,
        expected_output_tokens,
    ):
        """Test compile_non_streaming method for chat completions.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        result = instance.compile_non_streaming(generation_request, arguments, response)

        assert result.text == expected_text
        assert result.input_metrics.text_tokens == expected_input_tokens
        assert result.output_metrics.text_tokens == expected_output_tokens

    @pytest.mark.smoke
    @pytest.mark.parametrize(
        ("lines", "expected_text", "expected_input_tokens", "expected_output_tokens"),
        [
            (
                [
                    'data: {"choices": [{"delta": {"content": "Hello"}}], "usage": {}}',
                    "",
                    'data: {"choices": [{"delta": {"content": ", "}}], "usage": {}}',
                    (
                        'data: {"choices": [{"delta": {"content": "world!"}}], '
                        '"usage": {"prompt_tokens": 5, "completion_tokens": 3}}'
                    ),
                    "data: [DONE]",
                ],
                "Hello, world!",
                5,
                3,
            ),
            (
                [
                    'data: {"choices": [{"delta": {"content": "Test"}}], "usage": {}}',
                    "",
                    "data: [DONE]",
                ],
                "Test",
                None,
                None,
            ),
        ],
    )
    def test_streaming(
        self,
        valid_instances,
        generation_request,
        lines,
        expected_text,
        expected_input_tokens,
        expected_output_tokens,
    ):
        """Test streaming pathway for chat completions.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        updated_count = 0
        for line in lines:
            result = instance.add_streaming_line(line)
            if result == 1:
                updated_count += 1
            elif result is None:
                break

        response = instance.compile_streaming(generation_request, arguments)
        assert response.text == expected_text
        assert response.input_metrics.text_tokens == expected_input_tokens
        assert response.output_metrics.text_tokens == expected_output_tokens

    @pytest.mark.regression
    @pytest.mark.parametrize(
        "response",
        [
            {"choices": [{"message": {"content": ""}}], "usage": {}},
            {"choices": [], "usage": {}},
        ],
    )
    def test_non_streaming_raises_for_unusable_terminal_payload(
        self, valid_instances, generation_request, response
    ):
        """Test unusable non-streaming chat response raises.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        arguments = instance.format(generation_request)
        compiled = instance.compile_non_streaming(
            generation_request, arguments, response
        )

        with pytest.raises(ValueError, match="UNUSABLE_BACKEND_RESPONSE"):
            instance.post_validation(compiled)

    @pytest.mark.regression
    def test_streaming_raises_for_unusable_terminal_payload(
        self, valid_instances, generation_request
    ):
        """Test unusable streaming chat response raises.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        for line in ["", "data: [DONE]"]:
            result = instance.add_streaming_line(line)
            if result is None:
                break

        compiled = instance.compile_streaming(generation_request, arguments)

        with pytest.raises(ValueError, match="UNUSABLE_BACKEND_RESPONSE"):
            instance.post_validation(compiled)

    @pytest.mark.regression
    def test_non_streaming_tool_call_only_passes_validation(
        self, valid_instances, generation_request
    ):
        """Tool-call-only response (no text) is valid and must not raise.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        arguments = instance.format(generation_request)
        response = {
            "choices": [
                {
                    "message": {
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "get_weather",
                                    "arguments": '{"city":"NYC"}',
                                },
                            }
                        ],
                    }
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }
        result = instance.compile_non_streaming(generation_request, arguments, response)
        instance.post_validation(result)
        assert result.tool_calls is not None
        assert len(result.tool_calls) == 1

    @pytest.mark.sanity
    def test_streaming_reasoning_tokens(self, valid_instances, generation_request):
        """Test that reasoning tokens are properly detected for TTFT measurement.

        Reasoning-capable models (e.g., DeepSeek-R1, o1) emit delta.reasoning
        before delta.content. This test verifies that the first reasoning token
        triggers the updated flag, ensuring accurate TTFT measurement.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        lines = [
            (
                'data: {"id": "chatcmpl-123", "choices": '
                '[{"index": 0, "delta": {"reasoning": "Okay"}}], "usage": {}}'
            ),
            'data: {"choices": [{"delta": {"reasoning": ", let me"}}], "usage": {}}',
            'data: {"choices": [{"delta": {"reasoning": " think..."}}], "usage": {}}',
            'data: {"choices": [{"delta": {"content": "Hello"}}], "usage": {}}',
            (
                'data: {"choices": [{"delta": {"content": " world!"}}], '
                '"usage": {"prompt_tokens": 5, "completion_tokens": 10}}'
            ),
            "data: [DONE]",
        ]

        updated_count = 0
        first_update_on_line = None
        for idx, line in enumerate(lines):
            result = instance.add_streaming_line(line)
            if result == 1:
                updated_count += 1
                if first_update_on_line is None:
                    first_update_on_line = idx
            elif result is None:
                break

        assert first_update_on_line == 0, (
            f"Expected first token detection on line 0 (reasoning token), "
            f"but got {first_update_on_line}"
        )
        assert updated_count == 5

        response = instance.compile_streaming(generation_request, arguments)
        assert "Okay" not in response.text
        assert "let me think..." not in response.text
        assert response.text == "Hello world!"
        assert response.input_metrics.text_tokens == 5
        assert response.output_metrics.text_tokens == 10

    @pytest.mark.sanity
    def test_streaming_both_reasoning_and_content_in_same_chunk(
        self, valid_instances, generation_request
    ):
        """Test handling chunks with both reasoning and content fields.

        Edge case: verify that if a chunk contains both delta.reasoning
        and delta.content, reasoning triggers the update flag but only
        content is captured in the response text.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        lines = [
            (
                'data: {"choices": [{"delta": '
                '{"reasoning": "Let me think...", "content": "Answer: "}}], '
                '"usage": {}}'
            ),
            'data: {"choices": [{"delta": {"content": "42"}}], "usage": {}}',
            "data: [DONE]",
        ]

        updated_count = 0
        for line in lines:
            result = instance.add_streaming_line(line)
            if result is None:
                break
            if result > 0:
                updated_count += 1

        assert updated_count == 2

        response = instance.compile_streaming(generation_request, arguments)
        assert "Let me think..." not in response.text
        assert response.text == "Answer: 42"

    @pytest.mark.sanity
    def test_streaming_captures_reasoning_text(
        self, valid_instances, generation_request
    ):
        """
        Verify reasoning text is accumulated on response.reasoning_text
        during streaming, separate from response.text.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        lines = [
            'data: {"choices": [{"delta": {"reasoning": "Step 1. "}}], "usage": {}}',
            'data: {"choices": [{"delta": {"reasoning": "Step 2."}}], "usage": {}}',
            'data: {"choices": [{"delta": {"content": "Final answer"}}], "usage": {}}',
            "data: [DONE]",
        ]
        for line in lines:
            result = instance.add_streaming_line(line)
            if result is None:
                break

        response = instance.compile_streaming(generation_request, arguments)
        assert response.text == "Final answer"
        assert response.reasoning_text == "Step 1. Step 2."

    @pytest.mark.sanity
    def test_non_streaming_captures_reasoning_text(
        self, valid_instances, generation_request
    ):
        """
        Verify compile_non_streaming extracts reasoning from the message.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        api_response = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "reasoning": "Let me think step by step.",
                        "content": "The answer is 42.",
                    }
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 15},
        }
        response = instance.compile_non_streaming(
            generation_request, arguments, api_response
        )
        assert response.text == "The answer is 42."
        assert response.reasoning_text == "Let me think step by step."

    @pytest.mark.sanity
    def test_format_excludes_reasoning_from_history_by_default(self, valid_instances):
        """
        By default (multiturn_reasoning=False), reasoning_text
        should not appear in the assistant message content.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances

        prev_request = GenerationRequest(
            columns={"text_column": ["What is 2+2?"]},
        )
        prev_response = GenerationResponse(
            request_id="prev",
            request_args=None,
            text="4",
            reasoning_text="Let me add 2 and 2.",
        )

        data = GenerationRequest(
            columns={"text_column": ["What is 3+3?"]},
        )
        result = instance.format(
            data,
            history=[(prev_request, prev_response)],
        )

        # Find the assistant message in the history
        assistant_msgs = [
            m for m in result.body["messages"] if m.get("role") == "assistant"
        ]
        assert len(assistant_msgs) == 1
        assert assistant_msgs[0]["content"] == "4"
        assert "Let me add" not in assistant_msgs[0]["content"]

    @pytest.mark.sanity
    def test_format_includes_reasoning_in_history_when_enabled(self, valid_instances):
        """
        When multiturn_reasoning=True, reasoning_text should
        be wrapped in <think> tags and prepended to the assistant message content.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances

        prev_request = GenerationRequest(
            columns={"text_column": ["What is 2+2?"]},
        )
        prev_response = GenerationResponse(
            request_id="prev",
            request_args=None,
            text="4",
            reasoning_text="Let me add 2 and 2.",
        )

        data = GenerationRequest(
            columns={"text_column": ["What is 3+3?"]},
        )
        result = instance.format(
            data,
            history=[(prev_request, prev_response)],
            multiturn_reasoning=True,
        )

        assistant_msgs = [
            m for m in result.body["messages"] if m.get("role") == "assistant"
        ]
        assert len(assistant_msgs) == 1
        assert assistant_msgs[0]["content"] == "<think>Let me add 2 and 2.</think>4"

    @pytest.mark.sanity
    def test_format_includes_reasoning_only_response_in_history(self, valid_instances):
        """
        When multiturn_reasoning=True and the prior response has
        reasoning_text but no regular text content, an assistant message
        should still be injected containing the reasoning.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances

        prev_request = GenerationRequest(
            columns={"text_column": ["What is 2+2?"]},
        )
        prev_response = GenerationResponse(
            request_id="prev",
            request_args=None,
            text="",
            reasoning_text="Let me think about this carefully.",
        )

        data = GenerationRequest(
            columns={"text_column": ["What is 3+3?"]},
        )
        result = instance.format(
            data,
            history=[(prev_request, prev_response)],
            multiturn_reasoning=True,
        )

        assistant_msgs = [
            m for m in result.body["messages"] if m.get("role") == "assistant"
        ]
        assert len(assistant_msgs) == 1
        assert (
            assistant_msgs[0]["content"]
            == "<think>Let me think about this carefully.</think>"
        )

    @pytest.mark.sanity
    def test_format_drops_reasoning_only_response_from_history_by_default(
        self, valid_instances
    ):
        """
        When multiturn_reasoning=False (default) and the prior
        response has reasoning_text but empty text content, an
        assistant message with empty content should still be included
        to preserve alternating user/assistant structure.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances

        prev_request = GenerationRequest(
            columns={"text_column": ["What is 2+2?"]},
        )
        prev_response = GenerationResponse(
            request_id="prev",
            request_args=None,
            text="",
            reasoning_text="Let me think about this carefully.",
        )

        data = GenerationRequest(
            columns={"text_column": ["What is 3+3?"]},
        )
        result = instance.format(
            data,
            history=[(prev_request, prev_response)],
        )

        assistant_msgs = [
            m for m in result.body["messages"] if m.get("role") == "assistant"
        ]
        assert len(assistant_msgs) == 1
        assert assistant_msgs[0]["content"] == ""

    @pytest.mark.sanity
    def test_format_preserves_empty_assistant_in_multi_turn_history(
        self, valid_instances
    ):
        """
        When a prior turn produced an empty text response (e.g. reasoning
        model exhausted token budget), the assistant message must still appear
        in the history to prevent consecutive user messages.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances

        turn1_request = GenerationRequest(
            columns={"text_column": ["Hello"]},
        )
        turn1_response = GenerationResponse(
            request_id="t1",
            request_args=None,
            text="Hi there!",
        )
        turn2_request = GenerationRequest(
            columns={"text_column": ["Tell me more"]},
        )
        turn2_response = GenerationResponse(
            request_id="t2",
            request_args=None,
            text="",
            reasoning_text="Let me think about this...",
        )

        current_request = GenerationRequest(
            columns={"text_column": ["Continue"]},
        )
        result = instance.format(
            current_request,
            history=[
                (turn1_request, turn1_response),
                (turn2_request, turn2_response),
            ],
        )

        messages = result.body["messages"]
        roles = [m["role"] for m in messages]

        # Verify no consecutive user messages
        for j in range(len(roles) - 1):
            assert not (roles[j] == "user" and roles[j + 1] == "user"), (
                f"Consecutive user messages at indices {j} and {j + 1}: {roles}"
            )

        # Verify the empty assistant response is present
        assistant_msgs = [m for m in messages if m["role"] == "assistant"]
        assert len(assistant_msgs) == 2
        assert assistant_msgs[0]["content"] == "Hi there!"
        assert assistant_msgs[1]["content"] == ""

    @pytest.mark.sanity
    def test_format_includes_reasoning_with_custom_template(self, valid_instances):
        """
        When multiturn_reasoning is a custom format string, reasoning_text
        should be wrapped using that template.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances

        prev_request = GenerationRequest(
            columns={"text_column": ["What is 2+2?"]},
        )
        prev_response = GenerationResponse(
            request_id="prev",
            request_args=None,
            text="4",
            reasoning_text="Let me add 2 and 2.",
        )

        data = GenerationRequest(
            columns={"text_column": ["What is 3+3?"]},
        )
        template = "Here is my thought process:{reasoning}Here is my response:"
        result = instance.format(
            data,
            history=[(prev_request, prev_response)],
            multiturn_reasoning=template,
        )

        assistant_msgs = [
            m for m in result.body["messages"] if m.get("role") == "assistant"
        ]
        assert len(assistant_msgs) == 1
        expected = "Here is my thought process:Let me add 2 and 2.Here is my response:4"
        assert assistant_msgs[0]["content"] == expected

    @pytest.mark.sanity
    def test_format_includes_reasoning_raw_template(self, valid_instances):
        """
        When multiturn_reasoning='{reasoning}', reasoning_text should be
        prepended with no extra delimiters (raw mode).

        ## WRITTEN BY AI ##
        """
        instance = valid_instances

        prev_request = GenerationRequest(
            columns={"text_column": ["What is 2+2?"]},
        )
        prev_response = GenerationResponse(
            request_id="prev",
            request_args=None,
            text="4",
            reasoning_text="Let me add 2 and 2.",
        )

        data = GenerationRequest(
            columns={"text_column": ["What is 3+3?"]},
        )
        result = instance.format(
            data,
            history=[(prev_request, prev_response)],
            multiturn_reasoning="{reasoning}",
        )

        assistant_msgs = [
            m for m in result.body["messages"] if m.get("role") == "assistant"
        ]
        assert len(assistant_msgs) == 1
        assert assistant_msgs[0]["content"] == "Let me add 2 and 2.4"

    @pytest.mark.sanity
    def test_last_iteration_had_content_reasoning_then_content(
        self, valid_instances, generation_request
    ):
        """
        Verify last_iteration_had_content tracks content vs reasoning deltas.

        Reasoning-only iterations set the flag to False; content sets it True.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        instance.format(generation_request)

        # Initial state before any streaming
        assert instance.last_iteration_had_content is False

        # Reasoning-only delta
        instance.add_streaming_line(
            'data: {"choices": [{"delta": {"reasoning": "thinking..."}}], "usage": {}}'
        )
        assert instance.last_iteration_had_content is False

        # Content delta
        instance.add_streaming_line(
            'data: {"choices": [{"delta": {"content": "Hello"}}], "usage": {}}'
        )
        assert instance.last_iteration_had_content is True

    @pytest.mark.sanity
    def test_last_iteration_had_content_tool_call(
        self, valid_instances, generation_request
    ):
        """
        Verify tool call deltas set last_iteration_had_content to True.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        instance.format(generation_request)

        tc_line = (
            'data: {"choices": [{"delta": {"tool_calls": '
            '[{"index": 0, "id": "call_1", "type": "function", '
            '"function": {"name": "foo", "arguments": ""}}]}}], "usage": {}}'
        )
        instance.add_streaming_line(tc_line)
        assert instance.last_iteration_had_content is True

    # Tool call response handling tests

    @pytest.mark.sanity
    def test_non_streaming_tool_calls(self, valid_instances, generation_request):
        """
        Test compile_non_streaming extracts tool_calls when content is null.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        tool_calls = [
            {
                "id": "call_abc123",
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "arguments": '{"location": "San Francisco, CA"}',
                },
            }
        ]
        response = {
            "id": "chatcmpl-xyz",
            "choices": [
                {
                    "message": {"content": None, "tool_calls": tool_calls},
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 15},
        }

        result = instance.compile_non_streaming(generation_request, arguments, response)

        assert result.text is None
        assert result.input_metrics.text_tokens == 10
        assert result.output_metrics.text_tokens == 15
        assert result.output_metrics.text_words is None
        assert result.output_metrics.text_characters is None
        assert result.output_metrics.tool_call_tokens == 15
        assert result.output_metrics.mixed_content_tool_tokens is None
        assert result.output_metrics.tool_call_count == 1

    @pytest.mark.sanity
    def test_non_streaming_tool_calls_content_preferred(
        self, valid_instances, generation_request
    ):
        """
        Test compile_non_streaming with both content and tool_calls. Text comes from
        content; tool_call_count is set, tool_call_tokens is None, and
        mixed_content_tool_tokens equals the completion total because the API does
        not split completion_tokens between natural language text and tool JSON.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        response = {
            "choices": [
                {
                    "message": {
                        "content": "I will call the function.",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "fn",
                                    "arguments": "{}",
                                },
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 8},
        }

        result = instance.compile_non_streaming(generation_request, arguments, response)

        assert result.text == "I will call the function."
        assert result.output_metrics.tool_call_tokens is None
        assert result.output_metrics.mixed_content_tool_tokens == 8
        assert result.output_metrics.tool_call_count == 1

    @pytest.mark.sanity
    def test_non_streaming_multiple_tool_calls(
        self, valid_instances, generation_request
    ):
        """
        Test compile_non_streaming with multiple parallel tool calls.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        tool_calls = [
            {
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "arguments": '{"location": "SF"}',
                },
            },
            {
                "id": "call_2",
                "type": "function",
                "function": {
                    "name": "get_time",
                    "arguments": '{"timezone": "PST"}',
                },
            },
        ]
        response = {
            "choices": [
                {
                    "message": {"content": None, "tool_calls": tool_calls},
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 12, "completion_tokens": 20},
        }

        result = instance.compile_non_streaming(generation_request, arguments, response)

        assert result.text is None
        assert result.output_metrics.text_tokens == 20
        assert result.output_metrics.text_words is None
        assert result.output_metrics.text_characters is None
        assert result.output_metrics.tool_call_tokens == 20
        assert result.output_metrics.mixed_content_tool_tokens is None
        assert result.output_metrics.tool_call_count == 2

    @pytest.mark.sanity
    def test_non_streaming_no_tool_calls_unchanged(
        self, valid_instances, generation_request
    ):
        """
        Test compile_non_streaming with normal text response is unchanged.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        response = {
            "choices": [{"message": {"content": "Hello!"}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1},
        }

        result = instance.compile_non_streaming(generation_request, arguments, response)

        assert result.text == "Hello!"
        assert result.output_metrics.tool_call_tokens is None
        assert result.output_metrics.mixed_content_tool_tokens is None
        assert result.output_metrics.tool_call_count is None

    @pytest.mark.sanity
    def test_streaming_tool_calls(self, valid_instances, generation_request):
        """
        Test streaming accumulates tool_calls deltas and sets tool call metrics.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        lines = [
            (
                'data: {"id": "chatcmpl-1", "choices": [{"delta": {"tool_calls": '
                '[{"index": 0, "id": "call_abc", "type": "function", '
                '"function": {"name": "get_weather", "arguments": ""}}]}}], '
                '"usage": {}}'
            ),
            (
                'data: {"choices": [{"delta": {"tool_calls": '
                '[{"index": 0, "function": {"arguments": "{\\"loc"}}]}}], '
                '"usage": {}}'
            ),
            (
                'data: {"choices": [{"delta": {"tool_calls": '
                '[{"index": 0, "function": {"arguments": "ation\\": \\"SF\\"}"}}]}}], '
                '"usage": {"prompt_tokens": 10, "completion_tokens": 12}}'
            ),
            "data: [DONE]",
        ]

        for line in lines:
            result = instance.add_streaming_line(line)
            if result is None:
                break

        response = instance.compile_streaming(generation_request, arguments)

        assert response.text is None
        assert response.input_metrics.text_tokens == 10
        assert response.output_metrics.text_tokens == 12
        assert response.output_metrics.text_words is None
        assert response.output_metrics.text_characters is None
        assert response.output_metrics.tool_call_tokens == 12
        assert response.output_metrics.mixed_content_tool_tokens is None
        assert response.output_metrics.tool_call_count == 1

    @pytest.mark.sanity
    def test_streaming_multiple_tool_calls(self, valid_instances, generation_request):
        """
        Test streaming with multiple parallel tool calls on different indices.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        lines = [
            (
                'data: {"id": "chatcmpl-2", "choices": [{"delta": {"tool_calls": '
                '[{"index": 0, "id": "call_1", "type": "function", '
                '"function": {"name": "fn_a", "arguments": ""}}]}}], "usage": {}}'
            ),
            (
                'data: {"choices": [{"delta": {"tool_calls": '
                '[{"index": 1, "id": "call_2", "type": "function", '
                '"function": {"name": "fn_b", "arguments": ""}}]}}], "usage": {}}'
            ),
            (
                'data: {"choices": [{"delta": {"tool_calls": '
                '[{"index": 0, "function": {"arguments": "{\\"x\\": 1}"}}]}}], '
                '"usage": {}}'
            ),
            (
                'data: {"choices": [{"delta": {"tool_calls": '
                '[{"index": 1, "function": {"arguments": "{\\"y\\": 2}"}}]}}], '
                '"usage": {"prompt_tokens": 8, "completion_tokens": 18}}'
            ),
            "data: [DONE]",
        ]

        for line in lines:
            result = instance.add_streaming_line(line)
            if result is None:
                break

        response = instance.compile_streaming(generation_request, arguments)

        assert response.text is None
        assert response.output_metrics.text_words is None
        assert response.output_metrics.text_characters is None
        assert response.output_metrics.tool_call_tokens == 18
        assert response.output_metrics.mixed_content_tool_tokens is None
        assert response.output_metrics.tool_call_count == 2

    @pytest.mark.sanity
    def test_streaming_text_preferred_over_tool_calls(
        self, valid_instances, generation_request
    ):
        """
        Test streaming when both content and tool_calls deltas appear: final text
        is concatenated content; tool_call_count is set, tool_call_tokens is None,
        and mixed_content_tool_tokens equals the completion total because the API
        does not split completion_tokens between natural language text and tool JSON.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        lines = [
            (
                'data: {"id": "chatcmpl-3", "choices": [{"delta": '
                '{"content": "Some text"}}], "usage": {}}'
            ),
            (
                'data: {"choices": [{"delta": {"tool_calls": '
                '[{"index": 0, "id": "call_x", "type": "function", '
                '"function": {"name": "fn", "arguments": "{}"}}]}}], '
                '"usage": {"prompt_tokens": 2, "completion_tokens": 8}}'
            ),
            "data: [DONE]",
        ]

        for line in lines:
            result = instance.add_streaming_line(line)
            if result is None:
                break

        response = instance.compile_streaming(generation_request, arguments)

        assert response.text == "Some text"
        assert response.output_metrics.tool_call_tokens is None
        assert response.output_metrics.mixed_content_tool_tokens == 8
        assert response.output_metrics.tool_call_count == 1

    @pytest.mark.sanity
    def test_streaming_no_tool_calls_unchanged(
        self, valid_instances, generation_request
    ):
        """
        Test that normal text streaming is unaffected by tool call support.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        lines = [
            (
                'data: {"id": "chatcmpl-4", '
                '"choices": [{"delta": {"content": "Hi"}}], '
                '"usage": {}}'
            ),
            (
                'data: {"choices": [{"delta": {"content": " there"}}], '
                '"usage": {"prompt_tokens": 3, "completion_tokens": 2}}'
            ),
            "data: [DONE]",
        ]

        for line in lines:
            result = instance.add_streaming_line(line)
            if result is None:
                break

        response = instance.compile_streaming(generation_request, arguments)

        assert response.text == "Hi there"
        assert response.input_metrics.text_tokens == 3
        assert response.output_metrics.text_tokens == 2
        assert response.output_metrics.tool_call_tokens is None
        assert response.output_metrics.mixed_content_tool_tokens is None
        assert response.output_metrics.tool_call_count is None

    @pytest.mark.sanity
    def test_format_strips_tool_choice_without_tools(self, valid_instances):
        """
        Test that tool_choice from extras is stripped when no tools are present
        in the request body.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        data = GenerationRequest(
            columns={"text_column": ["test prompt"]},
            turn_type="standard",
        )

        result = instance.format(
            data,
            extras=GenerationRequestArguments(body={"tool_choice": "required"}),
        )

        assert "tool_choice" not in result.body
        assert "tools" not in result.body


class TestAudioRequestHandler:
    """Test cases for AudioRequestHandler.

    ### WRITTEN BY AI ###
    """

    @pytest.mark.regression
    def test_streaming_preserves_unsplit_vllm_prompt_token_total(self):
        """Retain vLLM's reported input total without requiring a modality split.

        Ensures that the input token count is preserved as reported by vLLM, even if the
        model does not provide a breakdown of tokens by modality.

        ## WRITTEN BY AI ##
        """
        handler = AudioRequestHandler()
        request = GenerationRequest(columns={})
        # vLLM sends aggregate usage in a final SSE event
        handler.add_streaming_line(
            'data: {"choices": [], "usage": {"prompt_tokens": 100, '
            '"completion_tokens": 5, "total_tokens": 105}}'
        )
        response = handler.compile_streaming(request, GenerationRequestArguments())
        stats = response.compile_stats(
            request,
            RequestInfo(request_id=request.request_id, status="completed"),
        )

        assert stats.input_metrics.text_tokens is None
        assert stats.input_metrics.audio_tokens is None
        assert stats.input_metrics.unclassified_total_tokens == 100
        assert stats.output_tokens == 5
        assert (stats.prompt_tokens, stats.total_tokens) == (100, 105)

    @pytest.mark.regression
    def test_extract_metrics_uses_known_modality_counts(self):
        """Use known text/audio counts when the backend also reports a total."""
        handler = AudioRequestHandler()
        usage = {
            "prompt_tokens": 100,
            "prompt_tokens_details": {"audio_tokens": 60},
        }

        input_metrics, _ = handler.extract_metrics(usage, "transcript")

        assert input_metrics.text_tokens == 40
        assert input_metrics.audio_tokens == 60
        assert input_metrics.unclassified_total_tokens is None
        assert input_metrics.total_tokens == 100

    @pytest.fixture
    def valid_instances(self):
        """Create instance of AudioRequestHandler.

        ### WRITTEN BY AI ###
        """
        return AudioRequestHandler()

    @pytest.mark.smoke
    def test_class_signatures(self):
        """Test AudioRequestHandler class signatures.

        ### WRITTEN BY AI ###
        """
        handler = AudioRequestHandler()
        assert hasattr(handler, "format")
        assert hasattr(handler, "compile_non_streaming")
        assert hasattr(handler, "add_streaming_line")
        assert hasattr(handler, "compile_streaming")
        assert hasattr(handler, "extract_metrics")
        assert hasattr(handler, "streaming_buffer")
        assert hasattr(handler, "streaming_texts")
        assert hasattr(handler, "streaming_usage")

    @pytest.mark.smoke
    def test_initialization(self, valid_instances):
        """Test AudioRequestHandler initialization.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        assert isinstance(instance, AudioRequestHandler)
        assert isinstance(instance.streaming_buffer, bytearray)
        assert len(instance.streaming_buffer) == 0
        assert instance.streaming_texts == []
        assert instance.streaming_usage is None

    # Request formatting tests
    @pytest.mark.smoke
    def test_format_minimal(self, valid_instances):
        """Test format method with minimal audio data.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        data = GenerationRequest(
            columns={
                "audio_column": [
                    {
                        "audio": b"audio_data",
                        "file_name": "test.mp3",
                        "mimetype": "audio/mpeg",
                    }
                ]
            },
        )

        result = instance.format(data)

        assert result.body is not None
        assert result.files is not None
        assert "file" in result.files

    @pytest.mark.sanity
    def test_format_with_model(self, valid_instances):
        """Test format method with model parameter.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        data = GenerationRequest(
            columns={
                "audio_column": [
                    {
                        "audio": b"audio_data",
                        "file_name": "test.mp3",
                        "mimetype": "audio/mpeg",
                    }
                ]
            },
        )

        result = instance.format(data, model="whisper-1")

        assert result.body["model"] == "whisper-1"

    @pytest.mark.sanity
    def test_format_streaming(self, valid_instances):
        """Test format method with flattened stream options.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        data = GenerationRequest(
            columns={
                "audio_column": [
                    {
                        "audio": b"audio_data",
                        "file_name": "test.mp3",
                        "mimetype": "audio/mpeg",
                    }
                ]
            },
        )

        result = instance.format(data, stream=True)

        assert result.stream is True
        assert result.body["stream"] is True
        # Audio endpoints use flattened stream options
        assert result.body["stream_include_usage"] is True
        assert result.body["stream_continuous_usage_stats"] is True

    @pytest.mark.sanity
    def test_format_file_upload(self, valid_instances):
        """Test format method creates correct file tuple.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        audio_data = b"fake_audio_bytes"
        data = GenerationRequest(
            columns={
                "audio_column": [
                    {
                        "audio": audio_data,
                        "file_name": "recording.wav",
                        "mimetype": "audio/wav",
                    }
                ]
            },
        )

        result = instance.format(data)

        assert "file" in result.files
        file_tuple = result.files["file"]
        assert file_tuple[0] == "recording.wav"
        assert file_tuple[1] == audio_data
        assert file_tuple[2] == "audio/wav"

    @pytest.mark.regression
    @pytest.mark.parametrize("file_name", [None, ""], ids=["missing", "empty"])
    def test_format_file_upload_defaults_nonempty_file_name(
        self,
        valid_instances: AudioRequestHandler,
        file_name: str | None,
    ) -> None:
        """Use a nonempty multipart filename when metadata has none.

        ## WRITTEN BY AI ##
        """
        audio_entry = {
            "audio": b"fake_audio_bytes",
            "mimetype": "audio/wav",
        }
        if file_name is not None:
            audio_entry["file_name"] = file_name
        data = GenerationRequest(columns={"audio_column": [audio_entry]})

        result = valid_instances.format(data)

        assert result.files["file"][0] == "audio_input"

    @pytest.mark.sanity
    def test_format_missing_audio(self, valid_instances):
        """Test format method raises error when no audio column provided.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        data = GenerationRequest(
            columns={},
        )

        with pytest.raises(ValueError, match="expects exactly one audio column"):
            instance.format(data)

    @pytest.mark.sanity
    def test_format_multiple_audio(self, valid_instances):
        """Test format method raises error with multiple audio columns.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        data = GenerationRequest(
            columns={
                "audio_column": [
                    {
                        "audio": b"audio1",
                        "file_name": "test1.mp3",
                        "mimetype": "audio/mpeg",
                    },
                    {
                        "audio": b"audio2",
                        "file_name": "test2.mp3",
                        "mimetype": "audio/mpeg",
                    },
                ]
            },
        )

        with pytest.raises(ValueError, match="expects exactly one audio column"):
            instance.format(data)

    @pytest.mark.sanity
    def test_format_extras(self, valid_instances):
        """Test format method with extra parameters.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        data = GenerationRequest(
            columns={
                "audio_column": [
                    {
                        "audio": b"audio_data",
                        "file_name": "test.mp3",
                        "mimetype": "audio/mpeg",
                    }
                ]
            },
        )
        extras = GenerationRequestArguments(body={"language": "en", "temperature": 0.0})

        result = instance.format(data, extras=extras)

        assert result.body.get("language") == "en"
        assert result.body.get("temperature") == 0.0

    # Response handling tests
    @pytest.mark.regression
    @pytest.mark.parametrize(
        "response",
        [
            {"text": "Hello world"},
            {
                "task": "transcribe",
                "language": "english",
                "duration": 1.0,
                "text": "Hello world",
                "segments": [],
            },
        ],
    )
    def test_compile_non_streaming_top_level_text(self, valid_instances, response):
        """Test basic and verbose audio responses use top-level text.

        ## WRITTEN BY AI ##
        """
        request = GenerationRequest(columns={})
        arguments = GenerationRequestArguments(body={"model": "whisper"})

        result = valid_instances.compile_non_streaming(request, arguments, response)

        assert result.text == "Hello world"
        assert result.output_metrics.text_words == 2
        assert result.output_metrics.text_characters == 11
        valid_instances.post_validation(result)

    @pytest.mark.regression
    def test_compile_non_streaming_preserves_usage(self, valid_instances):
        """Test audio token usage is compiled with top-level text.

        ## WRITTEN BY AI ##
        """
        request = GenerationRequest(columns={})
        arguments = GenerationRequestArguments()
        response = {
            "id": "transcription-1",
            "text": "Hello world",
            "usage": {"prompt_tokens": 10, "completion_tokens": 2},
        }

        result = valid_instances.compile_non_streaming(request, arguments, response)

        assert result.response_id == "transcription-1"
        # in the general case, handled by AudioRequestHandlers - there is no evidence
        #  that all prompt_tokens are audio (unlike the realtimeWS handler).
        # To keep the audio metrics precise, in this case the prompt_tokens add to the
        # total_tokens but not to the audio_tokens.
        assert result.input_metrics.audio_tokens is None
        assert result.input_metrics.unclassified_total_tokens == 10
        assert result.output_metrics.text_tokens == 2

    @pytest.mark.regression
    def test_post_validation_accepts_empty_transcription(self, valid_instances):
        """Test an explicitly empty transcription remains valid.

        ## WRITTEN BY AI ##
        """
        request = GenerationRequest(columns={})
        result = valid_instances.compile_non_streaming(
            request,
            GenerationRequestArguments(),
            {"text": ""},
        )

        assert result.text == ""
        assert result.output_metrics.text_words == 0
        assert result.output_metrics.text_characters == 0
        valid_instances.post_validation(result)

    @pytest.mark.regression
    def test_post_validation_rejects_missing_transcription(self, valid_instances):
        """Test a response without top-level text remains unusable.

        ## WRITTEN BY AI ##
        """
        request = GenerationRequest(columns={})
        result = valid_instances.compile_non_streaming(
            request,
            GenerationRequestArguments(),
            {},
        )

        assert result.text is None
        with pytest.raises(ValueError, match="UNUSABLE_BACKEND_RESPONSE"):
            valid_instances.post_validation(result)

    @pytest.mark.smoke
    @pytest.mark.parametrize(
        (
            "usage",
            "text",
            "expected_audio_tokens",
            "expected_output_tokens",
        ),
        [
            (
                {"prompt_tokens": 538, "total_tokens": 982, "completion_tokens": 444},
                "Hello world",
                None,
                444,
            ),
            (None, "Hello", None, None),
            ({}, "", None, None),
            (
                {
                    "input_tokens": 538,
                    "input_token_details": {"audio_tokens": 538},
                    "output_tokens": 444,
                    "total_tokens": 982,
                },
                "Hello world",
                538,
                444,
            ),
        ],
    )
    def test_extract_metrics(
        self,
        valid_instances,
        usage,
        text,
        expected_audio_tokens,
        expected_output_tokens,
    ):
        """Test extract_metrics method for audio.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        input_metrics, output_metrics = instance.extract_metrics(usage, text)

        assert input_metrics.audio_tokens == expected_audio_tokens
        assert output_metrics.text_tokens == expected_output_tokens
        assert output_metrics.text_words == (len(text.split()) if text else 0)
        assert output_metrics.text_characters == len(text)

    @pytest.mark.smoke
    def test_audio_blocks_multiturn_with_history(self, valid_instances):
        """Test audio handler blocks multiturn with non-empty history.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        data = GenerationRequest(
            columns={
                "audio_column": [
                    {
                        "audio": b"audio_data",
                        "file_name": "test.mp3",
                        "mimetype": "audio/mpeg",
                    }
                ]
            },
        )

        # Create a history with one turn
        history = [
            (
                GenerationRequest(columns={"audio_column": [{"audio": b"prev"}]}),
                None,
            )
        ]

        with pytest.raises(ValueError, match="does not support multiturn"):
            instance.format(data, history=history)

    @pytest.mark.smoke
    def test_audio_blocks_multiturn_with_history_and_response(self, valid_instances):
        """Test audio handler blocks multiturn with non-None history response.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        data = GenerationRequest(
            columns={
                "audio_column": [
                    {
                        "audio": b"audio_data",
                        "file_name": "test.mp3",
                        "mimetype": "audio/mpeg",
                    }
                ]
            },
        )

        prev_request = GenerationRequest(columns={"audio_column": [{"audio": b"x"}]})
        prev_response = GenerationResponse(
            request_id="test", request_args=None, text="test"
        )

        with pytest.raises(ValueError, match="does not support multiturn"):
            instance.format(data, history=[(prev_request, prev_response)])

    @pytest.mark.sanity
    def test_audio_allows_single_turn(self, valid_instances):
        """Test audio handler allows single turn requests.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        data = GenerationRequest(
            columns={
                "audio_column": [
                    {
                        "audio": b"audio_data",
                        "file_name": "test.mp3",
                        "mimetype": "audio/mpeg",
                    }
                ]
            },
        )

        # Should succeed without history or response
        result = instance.format(data, history=None, response=None)

        assert result is not None
        assert result.files is not None
        assert "file" in result.files


class TestTextCompletionsRequestHandlerMultiturn:
    """Test cases for TextCompletionsRequestHandler multiturn support.

    ### WRITTEN BY AI ###
    """

    @pytest.fixture
    def valid_instances(self):
        """Create instance of TextCompletionsRequestHandler.

        ### WRITTEN BY AI ###
        """
        return TextCompletionsRequestHandler()

    @pytest.mark.smoke
    def test_text_format_with_empty_history(self, valid_instances):
        """Test format with empty history.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        data = GenerationRequest(
            columns={"text_column": ["Hello"]},
        )

        result = instance.format(data, history=[])

        assert result.body["prompt"] == "Hello"

    @pytest.mark.sanity
    def test_text_format_with_single_turn_history(self, valid_instances):
        """Test format with single turn history builds cumulative prompt.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances

        # Previous turn
        prev_request = GenerationRequest(
            columns={"text_column": ["What is 2+2?"]},
        )
        prev_response = GenerationResponse(
            request_id="prev", request_args=None, text="4"
        )

        # Current turn
        data = GenerationRequest(
            columns={"text_column": ["What is 3+3?"]},
        )

        result = instance.format(data, history=[(prev_request, prev_response)])

        # Should include previous request and response
        assert "What is 2+2?" in result.body["prompt"]
        assert "4" in result.body["prompt"]
        assert "What is 3+3?" in result.body["prompt"]

    @pytest.mark.sanity
    def test_text_format_with_multi_turn_history(self, valid_instances):
        """Test format with multiple turns in history.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances

        # Build history with 3 turns
        history = [
            (
                GenerationRequest(columns={"text_column": ["Turn 1"]}),
                GenerationResponse(
                    request_id="r1", request_args=None, text="Response 1"
                ),
            ),
            (
                GenerationRequest(columns={"text_column": ["Turn 2"]}),
                GenerationResponse(
                    request_id="r2", request_args=None, text="Response 2"
                ),
            ),
            (
                GenerationRequest(columns={"text_column": ["Turn 3"]}),
                GenerationResponse(
                    request_id="r3", request_args=None, text="Response 3"
                ),
            ),
        ]

        # Current turn
        data = GenerationRequest(
            columns={"text_column": ["Turn 4"]},
        )

        result = instance.format(data, history=history)

        # Should include all turns in order
        prompt = result.body["prompt"]
        assert "Turn 1" in prompt
        assert "Response 1" in prompt
        assert "Turn 2" in prompt
        assert "Response 2" in prompt
        assert "Turn 3" in prompt
        assert "Response 3" in prompt
        assert "Turn 4" in prompt

    @pytest.mark.regression
    def test_text_format_prevents_infinite_recursion(self, valid_instances):
        """Test format doesn't pass history to recursive calls.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances

        # Create history
        prev_request = GenerationRequest(
            columns={"text_column": ["Previous"]},
        )
        prev_response = GenerationResponse(
            request_id="prev", request_args=None, text="Response"
        )
        history = [(prev_request, prev_response)]

        # Current turn
        data = GenerationRequest(
            columns={"text_column": ["Current"]},
        )

        # This should not cause infinite recursion
        result = instance.format(data, history=history)

        # Verify it succeeded
        assert result.body["prompt"] is not None

    @pytest.mark.sanity
    def test_text_format_with_response_in_history(self, valid_instances):
        """Test format uses response content in cumulative prompt.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances

        # Previous turn with response
        prev_request = GenerationRequest(
            columns={"text_column": ["Question"]},
        )
        prev_response = GenerationResponse(
            request_id="prev", request_args=None, text="The answer is 42"
        )

        # Current turn
        data = GenerationRequest(
            columns={"text_column": ["Follow up"]},
        )

        result = instance.format(data, history=[(prev_request, prev_response)])

        prompt = result.body["prompt"]
        # Should include the response text from history
        assert "The answer is 42" in prompt


class TestChatCompletionsRequestHandlerMultiturn:
    """Test cases for ChatCompletionsRequestHandler multiturn support.

    ### WRITTEN BY AI ###
    """

    @pytest.fixture
    def valid_instances(self):
        """Create instance of ChatCompletionsRequestHandler.

        ### WRITTEN BY AI ###
        """
        return ChatCompletionsRequestHandler()

    @pytest.mark.smoke
    def test_chat_format_with_empty_history(self, valid_instances):
        """Test format with empty history creates single user message.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        data = GenerationRequest(
            columns={"text_column": ["Hello"]},
        )

        result = instance.format(data, history=[])

        messages = result.body["messages"]
        assert len(messages) == 1
        assert messages[0]["role"] == "user"

    @pytest.mark.sanity
    def test_chat_format_with_single_turn_history(self, valid_instances):
        """Test format with single turn creates user/assistant/user sequence.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances

        # Previous turn
        prev_request = GenerationRequest(
            columns={"text_column": ["What is 2+2?"]},
        )
        prev_response = GenerationResponse(
            request_id="prev", request_args=None, text="The answer is 4"
        )

        # Current turn
        data = GenerationRequest(
            columns={"text_column": ["What is 3+3?"]},
        )

        result = instance.format(data, history=[(prev_request, prev_response)])

        messages = result.body["messages"]
        # Should have: user (prev) + assistant (prev response) + user (current)
        assert len(messages) == 3
        assert messages[0]["role"] == "user"
        assert messages[1]["role"] == "assistant"
        assert messages[1]["content"] == "The answer is 4"
        assert messages[2]["role"] == "user"

    @pytest.mark.regression
    def test_content_extras_apply_to_history_and_current_turn(self, valid_instances):
        """Content extras are applied consistently across conversation turns.

        ## WRITTEN BY AI ##
        """
        prev_request = GenerationRequest(columns={"text_column": ["Previous"]})
        prev_response = GenerationResponse(
            request_id="prev",
            request_args=None,
            text="Previous response",
        )
        data = GenerationRequest(columns={"text_column": ["Current"]})

        result = valid_instances.format(
            data,
            history=[(prev_request, prev_response)],
            extras=GenerationRequestArguments(content={"priority": 3}),
        )

        messages = result.body["messages"]
        assert messages[0]["content"][0]["priority"] == 3
        assert messages[2]["content"][0]["priority"] == 3

    @pytest.mark.sanity
    def test_chat_format_with_multi_turn_history(self, valid_instances):
        """Test format with multiple turns alternates user/assistant.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances

        # Build history with 3 turns
        history = [
            (
                GenerationRequest(columns={"text_column": ["Question 1"]}),
                GenerationResponse(request_id="r1", request_args=None, text="Answer 1"),
            ),
            (
                GenerationRequest(columns={"text_column": ["Question 2"]}),
                GenerationResponse(request_id="r2", request_args=None, text="Answer 2"),
            ),
            (
                GenerationRequest(columns={"text_column": ["Question 3"]}),
                GenerationResponse(request_id="r3", request_args=None, text="Answer 3"),
            ),
        ]

        # Current turn
        data = GenerationRequest(
            columns={"text_column": ["Question 4"]},
        )

        result = instance.format(data, history=history)

        messages = result.body["messages"]
        # Should have: 3 * (user + assistant) + current user = 7 messages
        assert len(messages) == 7

        # Check alternating pattern
        for i in range(0, 6, 2):
            assert messages[i]["role"] == "user"
            assert messages[i + 1]["role"] == "assistant"
        assert messages[6]["role"] == "user"

        # Check content
        assert messages[1]["content"] == "Answer 1"
        assert messages[3]["content"] == "Answer 2"
        assert messages[5]["content"] == "Answer 3"

    @pytest.mark.sanity
    def test_chat_format_with_system_prefix_and_history(self, valid_instances):
        """Test format with prefix (system) and history maintains order.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances

        # Previous turn
        prev_request = GenerationRequest(
            columns={"text_column": ["Hello"]},
        )
        prev_response = GenerationResponse(
            request_id="prev", request_args=None, text="Hi there!"
        )

        # Current turn with system prefix
        data = GenerationRequest(
            columns={
                "prefix_column": ["You are a helpful assistant."],
                "text_column": ["How are you?"],
            },
        )

        result = instance.format(data, history=[(prev_request, prev_response)])

        messages = result.body["messages"]
        # Should have: user (prev) + assistant (prev) + system + user (current)
        # (History is added first, then system prefix, then current user)
        assert len(messages) == 4
        assert messages[0]["role"] == "user"
        assert messages[1]["role"] == "assistant"
        assert messages[1]["content"] == "Hi there!"
        assert messages[2]["role"] == "system"
        assert messages[2]["content"] == "You are a helpful assistant."
        assert messages[3]["role"] == "user"

    @pytest.mark.regression
    def test_chat_format_multimodal_with_history(self, valid_instances):
        """Test format with multimodal content (images) and history.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances

        # Previous turn with image
        prev_request = GenerationRequest(
            columns={
                "text_column": ["Describe this"],
                "image_column": [{"image": "https://example.com/img1.jpg"}],
            },
        )
        prev_response = GenerationResponse(
            request_id="prev", request_args=None, text="It's a cat"
        )

        # Current turn with different image
        data = GenerationRequest(
            columns={
                "text_column": ["And this one?"],
                "image_column": [{"image": "https://example.com/img2.jpg"}],
            },
        )

        result = instance.format(data, history=[(prev_request, prev_response)])

        messages = result.body["messages"]
        # Should have: user (prev with image) + assistant + user (current with image)
        assert len(messages) == 3

        # Check first user message has both text and image
        assert messages[0]["role"] == "user"
        assert isinstance(messages[0]["content"], list)
        assert any(item["type"] == "text" for item in messages[0]["content"])
        assert any(item["type"] == "image_url" for item in messages[0]["content"])

        # Check assistant message
        assert messages[1]["role"] == "assistant"
        assert messages[1]["content"] == "It's a cat"

        # Check second user message has both text and image
        assert messages[2]["role"] == "user"
        assert isinstance(messages[2]["content"], list)
        assert any(item["type"] == "text" for item in messages[2]["content"])
        assert any(item["type"] == "image_url" for item in messages[2]["content"])


class TestResponsesRequestHandler:
    """Test cases for ResponsesRequestHandler.

    ## WRITTEN BY AI ##
    """

    @pytest.fixture
    def valid_instances(self):
        """
        Create instance of ResponsesRequestHandler.

        ## WRITTEN BY AI ##
        """
        return ResponsesRequestHandler()

    @pytest.mark.smoke
    def test_class_signatures(self):
        """
        Test ResponsesRequestHandler class signatures.

        ## WRITTEN BY AI ##
        """
        handler = ResponsesRequestHandler()
        assert OpenAIRequestHandler in ResponsesRequestHandler.__mro__
        assert hasattr(handler, "format")
        assert hasattr(handler, "compile_non_streaming")
        assert hasattr(handler, "add_streaming_line")
        assert hasattr(handler, "compile_streaming")
        assert hasattr(handler, "extract_metrics")
        assert hasattr(handler, "streaming_texts")
        assert hasattr(handler, "streaming_usage")

    @pytest.mark.smoke
    def test_initialization(self, valid_instances):
        """
        Test ResponsesRequestHandler initialization.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        assert isinstance(instance, ResponsesRequestHandler)
        assert instance.streaming_texts == []
        assert instance.streaming_usage is None

    @pytest.mark.smoke
    def test_factory_registration(self):
        """
        Test that the handler is registered in the factory for /v1/responses.

        ## WRITTEN BY AI ##
        """
        handler = OpenAIRequestHandlerFactory.create("/v1/responses")
        assert isinstance(handler, ResponsesRequestHandler)

    @pytest.mark.regression
    def test_content_extras_enrich_text(self, valid_instances):
        """Content extras are added to Responses API text content.

        ## WRITTEN BY AI ##
        """
        data = GenerationRequest(columns={"text_column": ["Handle this request"]})

        result = valid_instances.format(
            data,
            extras=GenerationRequestArguments(
                content={
                    "priority": 2,
                    "metadata": {"category": "support"},
                }
            ),
        )

        content = result.body["input"][0]["content"][0]
        assert content == {
            "type": "input_text",
            "text": "Handle this request",
            "priority": 2,
            "metadata": {"category": "support"},
        }

    @pytest.mark.regression
    def test_content_extras_apply_to_history_and_current_turn(self, valid_instances):
        """Content extras apply to all Responses API conversation turns.

        ## WRITTEN BY AI ##
        """
        prev_request = GenerationRequest(columns={"text_column": ["Previous"]})
        prev_response = GenerationResponse(
            request_id="prev",
            request_args=None,
            text="Previous response",
        )
        data = GenerationRequest(columns={"text_column": ["Current"]})

        result = valid_instances.format(
            data,
            history=[(prev_request, prev_response)],
            extras=GenerationRequestArguments(content={"priority": 3}),
        )

        input_items = result.body["input"]
        assert input_items[0]["content"][0]["priority"] == 3
        assert input_items[2]["content"][0]["priority"] == 3

    @pytest.mark.smoke
    def test_format_minimal(self, valid_instances):
        """
        Test format method with minimal data.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        data = GenerationRequest(columns={"text_column": ["test"]})

        result = instance.format(data)

        assert result.body is not None
        assert isinstance(result.body, dict)
        assert "input" in result.body

    @pytest.mark.sanity
    def test_format_with_model(self, valid_instances):
        """
        Test format method with model parameter.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        data = GenerationRequest(columns={"text_column": ["test"]})

        result = instance.format(data, model="gpt-4o")

        assert result.body["model"] == "gpt-4o"

    @pytest.mark.sanity
    def test_format_streaming(self, valid_instances):
        """
        Test format method with streaming enabled (no stream_options).

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        data = GenerationRequest(columns={"text_column": ["test"]})

        result = instance.format(data, stream=True)

        assert result.stream is True
        assert result.body["stream"] is True
        assert "stream_options" not in result.body

    @pytest.mark.sanity
    def test_format_output_tokens(self, valid_instances):
        """
        Test format method uses max_output_tokens with stop/ignore_eos for parity.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        data = GenerationRequest(
            columns={"text_column": ["test"]},
            output_metrics=UsageMetrics(text_tokens=100),
        )

        result = instance.format(data)

        assert result.body["max_output_tokens"] == 100
        assert result.body["stop"] is None
        assert result.body["ignore_eos"] is True
        assert "max_completion_tokens" not in result.body
        assert "max_tokens" not in result.body

    @pytest.mark.sanity
    def test_format_max_tokens_kwarg(self, valid_instances):
        """
        Test format method with max_tokens keyword maps to max_output_tokens
        without stop/ignore_eos.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        data = GenerationRequest(columns={"text_column": ["test"]})

        result = instance.format(data, max_tokens=50)

        assert result.body["max_output_tokens"] == 50
        assert "stop" not in result.body
        assert "ignore_eos" not in result.body

    @pytest.mark.sanity
    def test_format_instructions_from_prefix(self, valid_instances):
        """
        Test format method maps prefix_column to instructions field.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        data = GenerationRequest(
            columns={
                "prefix_column": ["You are a helpful assistant."],
                "text_column": ["Hello"],
            },
        )

        result = instance.format(data)

        assert result.body["instructions"] == "You are a helpful assistant."

    @pytest.mark.sanity
    def test_format_input_items_text(self, valid_instances):
        """
        Test format method creates input items with input_text type.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        data = GenerationRequest(
            columns={"text_column": ["Hello", "How are you?"]},
        )

        result = instance.format(data)

        input_items = result.body["input"]
        assert len(input_items) == 1
        assert input_items[0]["role"] == "user"
        content = input_items[0]["content"]
        assert len(content) == 2
        assert content[0]["type"] == "input_text"
        assert content[0]["text"] == "Hello"
        assert content[1]["type"] == "input_text"
        assert content[1]["text"] == "How are you?"

    @pytest.mark.sanity
    def test_format_input_items_image(self, valid_instances):
        """
        Test format method creates input items with input_image type.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        data = GenerationRequest(
            columns={
                "image_column": [{"image": "https://example.com/img.jpg"}],
            },
        )

        result = instance.format(data)

        input_items = result.body["input"]
        assert len(input_items) == 1
        content = input_items[0]["content"]
        assert content[0]["type"] == "input_image"
        assert content[0]["image_url"] == "https://example.com/img.jpg"

    @pytest.mark.smoke
    @pytest.mark.parametrize(
        (
            "response",
            "expected_text",
            "expected_input_tokens",
            "expected_output_tokens",
        ),
        [
            (
                {
                    "id": "resp_123",
                    "output": [
                        {
                            "type": "message",
                            "content": [
                                {"type": "output_text", "text": "Hello, world!"}
                            ],
                        }
                    ],
                    "usage": {"input_tokens": 5, "output_tokens": 3},
                },
                "Hello, world!",
                5,
                3,
            ),
            (
                {
                    "id": "resp_456",
                    "output": [
                        {
                            "type": "message",
                            "content": [
                                {"type": "output_text", "text": "Part 1"},
                                {"type": "output_text", "text": " Part 2"},
                            ],
                        }
                    ],
                    "usage": {"input_tokens": 10, "output_tokens": 8},
                },
                "Part 1 Part 2",
                10,
                8,
            ),
        ],
    )
    def test_non_streaming(
        self,
        valid_instances,
        generation_request,
        response,
        expected_text,
        expected_input_tokens,
        expected_output_tokens,
    ):
        """
        Test compile_non_streaming method for Responses API format.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        result = instance.compile_non_streaming(generation_request, arguments, response)

        assert result.text == expected_text
        assert result.input_metrics.text_tokens == expected_input_tokens
        assert result.output_metrics.text_tokens == expected_output_tokens

    @pytest.mark.smoke
    @pytest.mark.parametrize(
        ("lines", "expected_text", "expected_input_tokens", "expected_output_tokens"),
        [
            (
                [
                    "event: response.created",
                    (
                        "data: {"
                        '"type":"response.created",'
                        '"response":{"id":"resp_1"},'
                        '"sequence_number":0}'
                    ),
                    "",
                    "event: response.output_text.delta",
                    (
                        "data: {"
                        '"type":"response.output_text.delta",'
                        '"delta":"Hello",'
                        '"sequence_number":4}'
                    ),
                    "",
                    "event: response.output_text.delta",
                    (
                        "data: {"
                        '"type":"response.output_text.delta",'
                        '"delta":", world!",'
                        '"sequence_number":5}'
                    ),
                    "",
                    "event: response.completed",
                    (
                        "data: {"
                        '"type":"response.completed",'
                        '"response":{"id":"resp_1",'
                        '"usage":{"input_tokens":5,'
                        '"output_tokens":3}},'
                        '"sequence_number":8}'
                    ),
                    "data: [DONE]",
                ],
                "Hello, world!",
                5,
                3,
            ),
            (
                [
                    "event: response.output_text.delta",
                    (
                        "data: {"
                        '"type":"response.output_text.delta",'
                        '"delta":"Test",'
                        '"sequence_number":4}'
                    ),
                    "",
                    "event: response.completed",
                    (
                        "data: {"
                        '"type":"response.completed",'
                        '"response":{"id":"resp_2","usage":{}},'
                        '"sequence_number":6}'
                    ),
                    "data: [DONE]",
                ],
                "Test",
                None,
                None,
            ),
        ],
    )
    def test_streaming(
        self,
        valid_instances,
        generation_request,
        lines,
        expected_text,
        expected_input_tokens,
        expected_output_tokens,
    ):
        """
        Test streaming with Responses API SSE event format.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        for line in lines:
            result = instance.add_streaming_line(line)
            if result is None:
                break

        response = instance.compile_streaming(generation_request, arguments)
        assert response.text == expected_text
        assert response.input_metrics.text_tokens == expected_input_tokens
        assert response.output_metrics.text_tokens == expected_output_tokens

    @pytest.mark.smoke
    @pytest.mark.parametrize(
        ("usage", "text", "expected_input_tokens", "expected_output_tokens"),
        [
            (
                {"input_tokens": 5, "output_tokens": 3},
                "Hello world",
                5,
                3,
            ),
            (
                {"input_tokens": 0, "output_tokens": 0},
                "",
                0,
                0,
            ),
            (
                None,
                "Hello world",
                None,
                None,
            ),
            (
                {},
                "",
                None,
                None,
            ),
        ],
    )
    def test_extract_metrics(
        self,
        valid_instances,
        usage,
        text,
        expected_input_tokens,
        expected_output_tokens,
    ):
        """
        Test extract_metrics maps input_tokens/output_tokens correctly.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        input_metrics, output_metrics = instance.extract_metrics(usage, text)

        assert input_metrics.text_tokens == expected_input_tokens
        assert output_metrics.text_tokens == expected_output_tokens
        assert output_metrics.text_words == (len(text.split()) if text else 0)
        assert output_metrics.text_characters == len(text)

    @pytest.mark.smoke
    @pytest.mark.parametrize(
        ("input_tokens_details", "expected_cached_tokens"),
        [
            ({"cached_tokens": 8}, 8),
            ({"cached_tokens": 0}, 0),
            ({}, None),
            (None, None),
        ],
    )
    def test_extract_metrics_cached_tokens(
        self, valid_instances, input_tokens_details, expected_cached_tokens
    ):
        """Test extract_metrics captures input_tokens_details.cached_tokens."""
        usage = {"input_tokens": 10, "output_tokens": 5}
        if input_tokens_details is not None:
            usage["input_tokens_details"] = input_tokens_details

        input_metrics, _ = valid_instances.extract_metrics(usage, "Test response")

        assert input_metrics.text_tokens == 10
        assert input_metrics.cached_tokens == expected_cached_tokens

    @pytest.mark.smoke
    @pytest.mark.parametrize(
        ("line", "expected_output"),
        [
            (
                'data: {"type":"response.output_text.delta","delta":"Hi"}',
                {"type": "response.output_text.delta", "delta": "Hi"},
            ),
            ("data: [DONE]", None),
            ("data:[DONE]", None),
            ("", {}),
            ("event: response.created", {}),
            ("event: response.output_text.delta", {}),
            ("  event: response.completed  ", {}),
            ("invalid line", {}),
            ('data: {"test": "value"}', {"test": "value"}),
        ],
    )
    def test_extract_line_data(self, valid_instances, line, expected_output):
        """
        Test extract_line_data handles Responses API SSE format.

        Explicitly skips event: lines and parses data: JSON lines.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        result = instance.extract_line_data(line)
        assert result == expected_output

    @pytest.mark.sanity
    @pytest.mark.parametrize(
        ("lines", "expected_text", "expected_input_tokens", "expected_output_tokens"),
        [
            (
                [
                    "event: response.output_text.delta",
                    (
                        "data: {"
                        '"type":"response.output_text.delta",'
                        '"delta":"Hello",'
                        '"sequence_number":4}'
                    ),
                    "",
                    "event: response.failed",
                    (
                        "data: {"
                        '"type":"response.failed",'
                        '"response":{"id":"resp_err",'
                        '"usage":{"input_tokens":5,"output_tokens":1}},'
                        '"sequence_number":6}'
                    ),
                ],
                "Hello",
                5,
                1,
            ),
            (
                [
                    "event: response.output_text.delta",
                    (
                        "data: {"
                        '"type":"response.output_text.delta",'
                        '"delta":"Partial",'
                        '"sequence_number":4}'
                    ),
                    "",
                    "event: response.incomplete",
                    (
                        "data: {"
                        '"type":"response.incomplete",'
                        '"response":{"id":"resp_inc",'
                        '"usage":{"input_tokens":10,"output_tokens":2}},'
                        '"sequence_number":6}'
                    ),
                ],
                "Partial",
                10,
                2,
            ),
        ],
    )
    def test_streaming_terminal_events(
        self,
        valid_instances,
        generation_request,
        lines,
        expected_text,
        expected_input_tokens,
        expected_output_tokens,
    ):
        """
        Test that response.failed and response.incomplete terminate the stream.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        for line in lines:
            result = instance.add_streaming_line(line)
            if result is None:
                break

        response = instance.compile_streaming(generation_request, arguments)
        assert response.text == expected_text
        assert response.input_metrics.text_tokens == expected_input_tokens
        assert response.output_metrics.text_tokens == expected_output_tokens

    @pytest.mark.regression
    @pytest.mark.parametrize(
        "response",
        [
            {"output": [], "usage": {}},
            {"output": [{"type": "message", "content": []}], "usage": {}},
        ],
    )
    def test_non_streaming_raises_for_unusable_terminal_payload(
        self, valid_instances, generation_request, response
    ):
        """Responses API empty output raises UNUSABLE_BACKEND_RESPONSE.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        compiled = instance.compile_non_streaming(
            generation_request, arguments, response
        )

        with pytest.raises(ValueError, match="UNUSABLE_BACKEND_RESPONSE"):
            instance.post_validation(compiled)

    @pytest.mark.regression
    def test_non_streaming_tool_call_only_passes_validation(
        self, valid_instances, generation_request
    ):
        """Tool-call-only Responses API output is valid and must not raise.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        arguments = instance.format(generation_request)
        response = {
            "output": [
                {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "get_weather",
                    "arguments": '{"city":"NYC"}',
                }
            ],
            "usage": {"input_tokens": 10, "output_tokens": 5},
        }
        result = instance.compile_non_streaming(generation_request, arguments, response)
        instance.post_validation(result)
        assert result.tool_calls is not None
        assert len(result.tool_calls) == 1

    @pytest.mark.sanity
    def test_streaming_reasoning_triggers_ttft_not_content(
        self, valid_instances, generation_request
    ):
        """
        Verify Responses API reasoning events trigger TTFT (return 1)
        but set last_iteration_had_content to False, matching Chat
        Completions parity for TTFOT measurement.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        instance.format(generation_request)

        assert instance.last_iteration_had_content is False

        # Reasoning summary delta -- should return 1 (TTFT) but not content
        result = instance.add_streaming_line(
            'data: {"type": "response.reasoning_summary_text.delta", '
            '"delta": "Let me think..."}'
        )
        assert result == 1
        assert instance.last_iteration_had_content is False

        # Output text delta -- now content flag flips to True
        result = instance.add_streaming_line(
            'data: {"type": "response.output_text.delta", "delta": "Hello"}'
        )
        assert result == 1
        assert instance.last_iteration_had_content is True

    @pytest.mark.sanity
    def test_streaming_reasoning_only_leaves_content_false(
        self, valid_instances, generation_request
    ):
        """
        If a Responses API stream emits only reasoning before completing,
        last_iteration_had_content stays False.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        instance.format(generation_request)

        instance.add_streaming_line(
            'data: {"type": "response.reasoning_summary_text.delta", '
            '"delta": "thinking..."}'
        )
        instance.add_streaming_line(
            'data: {"type": "response.reasoning_summary_text.delta", '
            '"delta": " more thinking"}'
        )
        assert instance.last_iteration_had_content is False

        # Stream completes
        instance.add_streaming_line(
            'data: {"type": "response.completed", "response": '
            '{"id": "resp_1", "usage": {"input_tokens": 5, "output_tokens": 0}}}'
        )
        assert instance.last_iteration_had_content is False

    @pytest.mark.sanity
    def test_streaming_captures_reasoning_text(
        self, valid_instances, generation_request
    ):
        """
        Verify Responses API streaming accumulates reasoning_text on the
        compiled response.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        lines = [
            (
                'data: {"type": "response.reasoning_summary_text.delta", '
                '"delta": "First, "}'
            ),
            (
                'data: {"type": "response.reasoning_summary_text.delta", '
                '"delta": "consider..."}'
            ),
            'data: {"type": "response.output_text.delta", "delta": "Answer"}',
            (
                'data: {"type": "response.completed", "response": '
                '{"id": "resp_1", "usage": {"input_tokens": 5, "output_tokens": 3}}}'
            ),
        ]
        for line in lines:
            result = instance.add_streaming_line(line)
            if result is None:
                break

        response = instance.compile_streaming(generation_request, arguments)
        assert response.text == "Answer"
        assert response.reasoning_text == "First, consider..."

    @pytest.mark.sanity
    def test_non_streaming_captures_reasoning_text(
        self, valid_instances, generation_request
    ):
        """
        Verify compile_non_streaming extracts reasoning from Responses API
        output items with type 'reasoning'.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        api_response = {
            "id": "resp_1",
            "output": [
                {
                    "type": "reasoning",
                    "summary": [{"text": "Step 1. "}, {"text": "Step 2."}],
                },
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Final answer"}],
                },
            ],
            "usage": {"input_tokens": 10, "output_tokens": 5},
        }
        response = instance.compile_non_streaming(
            generation_request, arguments, api_response
        )
        assert response.text == "Final answer"
        assert response.reasoning_text == "Step 1. Step 2."

    @pytest.mark.regression
    def test_streaming_reasoning_text_events_trigger_ttft_not_content(
        self, valid_instances, generation_request
    ):
        """
        Verify full reasoning deltas (response.reasoning_text.delta, as sent
        by vLLM) count as iterations for TTFT, are not content for TTFOT, and
        are accumulated as reasoning_text.
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        result = instance.add_streaming_line(
            'data: {"type": "response.reasoning_text.delta", "delta": "Let me think. "}'
        )
        assert result == 1
        assert instance.last_iteration_had_content is False

        result = instance.add_streaming_line(
            'data: {"type": "response.reasoning_text.delta", "delta": "Done."}'
        )
        assert result == 1
        assert instance.last_iteration_had_content is False

        result = instance.add_streaming_line(
            'data: {"type": "response.output_text.delta", "delta": "Answer"}'
        )
        assert result == 1
        assert instance.last_iteration_had_content is True

        instance.add_streaming_line(
            'data: {"type": "response.completed", "response": '
            '{"id": "resp_1", "usage": {"input_tokens": 5, "output_tokens": 4}}}'
        )
        response = instance.compile_streaming(generation_request, arguments)
        assert response.text == "Answer"
        assert response.reasoning_text == "Let me think. Done."

    @pytest.mark.regression
    def test_non_streaming_captures_reasoning_text_content(
        self, valid_instances, generation_request
    ):
        """
        Verify compile_non_streaming reads full reasoning from reasoning
        items' content parts (type 'reasoning_text') when the summary is
        empty, as vLLM returns it.
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        api_response = {
            "id": "resp_1",
            "output": [
                {
                    "type": "reasoning",
                    "summary": [],
                    "content": [
                        {"type": "reasoning_text", "text": "Let me think step by step."}
                    ],
                },
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Final answer"}],
                },
            ],
            "usage": {"input_tokens": 10, "output_tokens": 5},
        }
        response = instance.compile_non_streaming(
            generation_request, arguments, api_response
        )
        assert response.text == "Final answer"
        assert response.reasoning_text == "Let me think step by step."

    @pytest.mark.sanity
    def test_format_excludes_reasoning_from_history_by_default(self, valid_instances):
        """
        By default, reasoning_text should not appear in the assistant
        input item content.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances

        prev_request = GenerationRequest(
            columns={"text_column": ["Hello"]},
        )
        prev_response = GenerationResponse(
            request_id="prev",
            request_args=None,
            text="World",
            reasoning_text="Think about greeting.",
        )
        data = GenerationRequest(columns={"text_column": ["Follow up"]})
        result = instance.format(data, history=[(prev_request, prev_response)])

        assistant_items = [
            item for item in result.body["input"] if item.get("role") == "assistant"
        ]
        assert len(assistant_items) == 1
        assert assistant_items[0]["content"] == "World"

    @pytest.mark.sanity
    def test_format_includes_reasoning_in_history_when_enabled(self, valid_instances):
        """
        When multiturn_reasoning=True, reasoning_text should be
        wrapped in <think> tags and prepended to the assistant input item content.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances

        prev_request = GenerationRequest(
            columns={"text_column": ["Hello"]},
        )
        prev_response = GenerationResponse(
            request_id="prev",
            request_args=None,
            text="World",
            reasoning_text="Think about greeting.",
        )
        data = GenerationRequest(columns={"text_column": ["Follow up"]})
        result = instance.format(
            data,
            history=[(prev_request, prev_response)],
            multiturn_reasoning=True,
        )

        assistant_items = [
            item for item in result.body["input"] if item.get("role") == "assistant"
        ]
        assert len(assistant_items) == 1
        assert (
            assistant_items[0]["content"] == "<think>Think about greeting.</think>World"
        )

    @pytest.mark.sanity
    def test_format_includes_reasoning_only_response_in_history(self, valid_instances):
        """
        When multiturn_reasoning=True and the prior response has
        reasoning_text but no regular text content, an assistant input item
        should still be injected containing the reasoning.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances

        prev_request = GenerationRequest(
            columns={"text_column": ["Hello"]},
        )
        prev_response = GenerationResponse(
            request_id="prev",
            request_args=None,
            text="",
            reasoning_text="Think about greeting.",
        )
        data = GenerationRequest(columns={"text_column": ["Follow up"]})
        result = instance.format(
            data,
            history=[(prev_request, prev_response)],
            multiturn_reasoning=True,
        )

        assistant_items = [
            item for item in result.body["input"] if item.get("role") == "assistant"
        ]
        assert len(assistant_items) == 1
        assert assistant_items[0]["content"] == "<think>Think about greeting.</think>"

    @pytest.mark.sanity
    def test_format_drops_reasoning_only_response_from_history_by_default(
        self, valid_instances
    ):
        """
        When multiturn_reasoning=False (default) and the prior
        response has reasoning_text but empty text content, an
        assistant input item with empty content should still be
        included to preserve alternating user/assistant structure.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances

        prev_request = GenerationRequest(
            columns={"text_column": ["Hello"]},
        )
        prev_response = GenerationResponse(
            request_id="prev",
            request_args=None,
            text="",
            reasoning_text="Think about greeting.",
        )
        data = GenerationRequest(columns={"text_column": ["Follow up"]})
        result = instance.format(
            data,
            history=[(prev_request, prev_response)],
        )

        assistant_items = [
            item for item in result.body["input"] if item.get("role") == "assistant"
        ]
        assert len(assistant_items) == 1
        assert assistant_items[0]["content"] == ""

    @pytest.mark.sanity
    def test_format_preserves_empty_assistant_in_multi_turn_history(
        self, valid_instances
    ):
        """
        When a prior turn produced an empty text response (e.g. reasoning
        model exhausted token budget), the assistant input item must still
        appear in the history to prevent consecutive user items.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances

        turn1_request = GenerationRequest(
            columns={"text_column": ["Hello"]},
        )
        turn1_response = GenerationResponse(
            request_id="t1",
            request_args=None,
            text="Hi there!",
        )
        turn2_request = GenerationRequest(
            columns={"text_column": ["Tell me more"]},
        )
        turn2_response = GenerationResponse(
            request_id="t2",
            request_args=None,
            text="",
            reasoning_text="Let me think about this...",
        )

        current_request = GenerationRequest(
            columns={"text_column": ["Continue"]},
        )
        result = instance.format(
            current_request,
            history=[
                (turn1_request, turn1_response),
                (turn2_request, turn2_response),
            ],
        )

        items = result.body["input"]
        roles = [item["role"] for item in items if "role" in item]

        # Verify no consecutive user items
        for j in range(len(roles) - 1):
            assert not (roles[j] == "user" and roles[j + 1] == "user"), (
                f"Consecutive user items at indices {j} and {j + 1}: {roles}"
            )

        # Verify the empty assistant response is present
        assistant_items = [item for item in items if item.get("role") == "assistant"]
        assert len(assistant_items) == 2
        assert assistant_items[0]["content"] == "Hi there!"
        assert assistant_items[1]["content"] == ""

    @pytest.mark.sanity
    def test_format_includes_reasoning_with_custom_template(self, valid_instances):
        """
        When multiturn_reasoning is a custom format string, reasoning_text
        should be wrapped using that template in the Responses API input.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances

        prev_request = GenerationRequest(
            columns={"text_column": ["Hello"]},
        )
        prev_response = GenerationResponse(
            request_id="prev",
            request_args=None,
            text="World",
            reasoning_text="Think about greeting.",
        )
        data = GenerationRequest(columns={"text_column": ["Follow up"]})
        template = "Here is my thought process:{reasoning}Here is my response:"
        result = instance.format(
            data,
            history=[(prev_request, prev_response)],
            multiturn_reasoning=template,
        )

        assistant_items = [
            item for item in result.body["input"] if item.get("role") == "assistant"
        ]
        assert len(assistant_items) == 1
        expected = (
            "Here is my thought process:Think about greeting.Here is my response:World"
        )
        assert assistant_items[0]["content"] == expected

    @pytest.mark.sanity
    def test_format_includes_reasoning_raw_template(self, valid_instances):
        """
        When multiturn_reasoning='{reasoning}', reasoning_text should be
        prepended with no extra delimiters (raw mode) in the Responses API input.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances

        prev_request = GenerationRequest(
            columns={"text_column": ["Hello"]},
        )
        prev_response = GenerationResponse(
            request_id="prev",
            request_args=None,
            text="World",
            reasoning_text="Think about greeting.",
        )
        data = GenerationRequest(columns={"text_column": ["Follow up"]})
        result = instance.format(
            data,
            history=[(prev_request, prev_response)],
            multiturn_reasoning="{reasoning}",
        )

        assistant_items = [
            item for item in result.body["input"] if item.get("role") == "assistant"
        ]
        assert len(assistant_items) == 1
        assert assistant_items[0]["content"] == "Think about greeting.World"

    @pytest.mark.sanity
    def test_format_with_history(self, valid_instances):
        """
        Test format builds input with conversation history.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances

        prev_request = GenerationRequest(
            columns={"text_column": ["What is 2+2?"]},
        )
        prev_response = GenerationResponse(
            request_id="prev", request_args=None, text="4"
        )

        data = GenerationRequest(
            columns={"text_column": ["What is 3+3?"]},
        )

        result = instance.format(data, history=[(prev_request, prev_response)])

        input_items = result.body["input"]
        assert len(input_items) == 3
        assert input_items[0]["role"] == "user"
        assert input_items[1]["role"] == "assistant"
        assert input_items[1]["content"] == "4"
        assert input_items[2]["role"] == "user"

    @pytest.mark.sanity
    def test_format_with_server_history(self, valid_instances):
        """
        Test format uses previous_response_id instead of replaying history
        when server_history is enabled.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances

        prev_request = GenerationRequest(
            columns={"text_column": ["What is 2+2?"]},
        )
        prev_response = GenerationResponse(
            request_id="prev", request_args=None, text="4", response_id="resp_abc123"
        )

        data = GenerationRequest(
            columns={"text_column": ["What is 3+3?"]},
        )

        result = instance.format(
            data, history=[(prev_request, prev_response)], server_history=True
        )

        assert result.body["previous_response_id"] == "resp_abc123"
        input_items = result.body["input"]
        assert len(input_items) == 1
        assert input_items[0]["role"] == "user"

    @pytest.mark.sanity
    def test_format_with_server_history_first_turn(self, valid_instances):
        """
        Test format does not set previous_response_id on the first turn
        (no history) even when server_history is enabled.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances

        data = GenerationRequest(
            columns={"text_column": ["Hello!"]},
        )

        result = instance.format(data, server_history=True)

        assert "previous_response_id" not in result.body
        input_items = result.body["input"]
        assert len(input_items) == 1
        assert input_items[0]["role"] == "user"

    @pytest.mark.sanity
    def test_format_with_server_history_tool_calls(self, valid_instances):
        """
        Test format includes function_call_output items when server_history
        is enabled and the current request is a tool_response_injection turn.
        The injection turn's tool_response_column supplies the output content
        and the preceding response's tool_calls supply the call_ids.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances

        prev_request = GenerationRequest(
            columns={"text_column": ["Call get_weather for SF"]},
            turn_type="client_tool_call",
        )
        prev_response = GenerationResponse(
            request_id="prev",
            request_args=None,
            text=None,
            response_id="resp_tool_001",
            tool_calls=[
                ToolCall(
                    id="call_xyz",
                    type="function",
                    function=ToolCallFunction(
                        name="get_weather",
                        arguments='{"location": "SF"}',
                    ),
                )
            ],
        )

        data = GenerationRequest(
            turn_type="tool_response_injection",
        )

        result = instance.format(
            data, history=[(prev_request, prev_response)], server_history=True
        )

        assert result.body["previous_response_id"] == "resp_tool_001"
        input_items = result.body["input"]

        # function_call_output should be present
        fco_items = [i for i in input_items if i.get("type") == "function_call_output"]
        assert len(fco_items) == 1
        assert fco_items[0]["call_id"] == "call_xyz"
        assert fco_items[0]["output"] == '{"status": "ok"}'

        # function_call items must NOT be present (server already has them)
        fc_items = [i for i in input_items if i.get("type") == "function_call"]
        assert len(fc_items) == 0

        # No user message on injection turns
        user_items = [i for i in input_items if i.get("role") == "user"]
        assert len(user_items) == 0

    @pytest.mark.sanity
    def test_format_with_server_history_tool_calls_custom_response(
        self, valid_instances
    ):
        """
        Test format sources tool response content from tool_response_column
        on the injection turn when using server_history with tool calls.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances

        prev_request = GenerationRequest(
            columns={"text_column": ["Call get_weather"]},
            turn_type="client_tool_call",
        )
        prev_response = GenerationResponse(
            request_id="prev",
            request_args=None,
            text=None,
            response_id="resp_tool_002",
            tool_calls=[
                ToolCall(
                    id="call_custom",
                    type="function",
                    function=ToolCallFunction(
                        name="get_weather",
                        arguments='{"location": "NYC"}',
                    ),
                )
            ],
        )

        data = GenerationRequest(
            columns={"tool_response_column": ['{"temp": 72, "unit": "F"}']},
            turn_type="tool_response_injection",
        )

        result = instance.format(
            data, history=[(prev_request, prev_response)], server_history=True
        )

        input_items = result.body["input"]
        fco_items = [i for i in input_items if i.get("type") == "function_call_output"]
        assert len(fco_items) == 1
        assert fco_items[0]["call_id"] == "call_custom"
        assert fco_items[0]["output"] == '{"temp": 72, "unit": "F"}'

    @pytest.mark.sanity
    def test_format_with_server_history_no_tool_calls(self, valid_instances):
        """
        Test format with server_history does NOT include function_call_output
        items when the previous response was plain text (regression check).

        ## WRITTEN BY AI ##
        """
        instance = valid_instances

        prev_request = GenerationRequest(
            columns={"text_column": ["What is 2+2?"]},
        )
        prev_response = GenerationResponse(
            request_id="prev",
            request_args=None,
            text="4",
            response_id="resp_plain",
        )

        data = GenerationRequest(
            columns={"text_column": ["And 3+3?"]},
        )

        result = instance.format(
            data, history=[(prev_request, prev_response)], server_history=True
        )

        assert result.body["previous_response_id"] == "resp_plain"
        input_items = result.body["input"]

        # No function_call_output items should be present
        fco_items = [i for i in input_items if i.get("type") == "function_call_output"]
        assert len(fco_items) == 0

        # Only the user message
        assert len(input_items) == 1
        assert input_items[0]["role"] == "user"

    # Tool call response handling tests

    @pytest.mark.sanity
    def test_non_streaming_tool_calls(self, valid_instances, generation_request):
        """
        Test compile_non_streaming extracts function_call items when no text present.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        response = {
            "id": "resp_tc1",
            "output": [
                {
                    "type": "function_call",
                    "name": "get_weather",
                    "arguments": '{"location": "SF"}',
                    "call_id": "call_abc123",
                }
            ],
            "usage": {"input_tokens": 10, "output_tokens": 15},
        }

        result = instance.compile_non_streaming(generation_request, arguments, response)

        assert result.text is None
        assert result.input_metrics.text_tokens == 10
        assert result.output_metrics.text_tokens == 15
        assert result.output_metrics.text_words is None
        assert result.output_metrics.text_characters is None
        assert result.output_metrics.tool_call_tokens == 15
        assert result.output_metrics.mixed_content_tool_tokens is None
        assert result.output_metrics.tool_call_count == 1
        assert result.tool_calls is not None
        assert len(result.tool_calls) == 1
        tc = result.tool_calls[0]
        assert tc.id == "call_abc123"
        assert tc.type == "function"
        assert tc.function.name == "get_weather"
        assert tc.function.arguments == '{"location": "SF"}'

    @pytest.mark.sanity
    def test_non_streaming_tool_calls_content_preferred(
        self, valid_instances, generation_request
    ):
        """
        Test compile_non_streaming with both message and function_call output items.
        Text comes from message content; tool_call_count is set, tool_call_tokens is
        None, and mixed_content_tool_tokens equals the completion total because the
        API does not split completion_tokens between natural language text and tool
        JSON.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        response = {
            "id": "resp_tc2",
            "output": [
                {
                    "type": "message",
                    "content": [
                        {"type": "output_text", "text": "I will call the function."}
                    ],
                },
                {
                    "type": "function_call",
                    "name": "get_weather",
                    "arguments": '{"location": "SF"}',
                    "call_id": "call_1",
                },
            ],
            "usage": {"input_tokens": 5, "output_tokens": 8},
        }

        result = instance.compile_non_streaming(generation_request, arguments, response)

        assert result.text == "I will call the function."
        assert result.output_metrics.tool_call_tokens is None
        assert result.output_metrics.mixed_content_tool_tokens == 8
        assert result.output_metrics.tool_call_count == 1

    @pytest.mark.sanity
    def test_non_streaming_multiple_tool_calls(
        self, valid_instances, generation_request
    ):
        """
        Test compile_non_streaming counts multiple function_call items.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        response = {
            "id": "resp_tc3",
            "output": [
                {
                    "type": "function_call",
                    "name": "get_weather",
                    "arguments": '{"location": "SF"}',
                    "call_id": "call_1",
                },
                {
                    "type": "function_call",
                    "name": "get_time",
                    "arguments": '{"timezone": "PST"}',
                    "call_id": "call_2",
                },
            ],
            "usage": {"input_tokens": 12, "output_tokens": 20},
        }

        result = instance.compile_non_streaming(generation_request, arguments, response)

        assert result.text is None
        assert result.output_metrics.text_tokens == 20
        assert result.output_metrics.text_words is None
        assert result.output_metrics.text_characters is None
        assert result.output_metrics.tool_call_tokens == 20
        assert result.output_metrics.mixed_content_tool_tokens is None
        assert result.output_metrics.tool_call_count == 2
        assert result.tool_calls is not None
        assert len(result.tool_calls) == 2
        assert result.tool_calls[0].id == "call_1"
        assert result.tool_calls[0].function.name == "get_weather"
        assert result.tool_calls[1].id == "call_2"
        assert result.tool_calls[1].function.name == "get_time"
        assert result.tool_calls[1].function.arguments == '{"timezone": "PST"}'

    @pytest.mark.sanity
    def test_non_streaming_no_tool_calls_unchanged(
        self, valid_instances, generation_request
    ):
        """
        Test compile_non_streaming leaves tool_call fields None for normal text.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        response = {
            "id": "resp_tc4",
            "output": [
                {
                    "type": "message",
                    "content": [{"type": "output_text", "text": "Hello!"}],
                }
            ],
            "usage": {"input_tokens": 3, "output_tokens": 2},
        }

        result = instance.compile_non_streaming(generation_request, arguments, response)

        assert result.text == "Hello!"
        assert result.output_metrics.tool_call_tokens is None
        assert result.output_metrics.mixed_content_tool_tokens is None
        assert result.output_metrics.tool_call_count is None

    @pytest.mark.sanity
    def test_streaming_tool_calls(self, valid_instances, generation_request):
        """
        Test streaming accumulates function_call output items and sets metrics.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        lines = [
            "event: response.output_item.added",
            (
                'data: {"type":"response.output_item.added",'
                '"output_index":0,'
                '"item":{"type":"function_call","name":"get_weather",'
                '"call_id":"call_abc","arguments":""}}'
            ),
            "",
            "event: response.function_call_arguments.delta",
            (
                'data: {"type":"response.function_call_arguments.delta",'
                '"output_index":0,"delta":"{\\"loc\\""}'
            ),
            "",
            "event: response.function_call_arguments.done",
            (
                'data: {"type":"response.function_call_arguments.done",'
                '"output_index":0,"arguments":"{\\"loc\\":\\"SF\\"}"}'
            ),
            "",
            "event: response.completed",
            (
                'data: {"type":"response.completed",'
                '"response":{"id":"resp_s1",'
                '"usage":{"input_tokens":10,"output_tokens":12}}}'
            ),
        ]

        for line in lines:
            result = instance.add_streaming_line(line)
            if result is None:
                break

        response = instance.compile_streaming(generation_request, arguments)

        assert response.text is None
        assert response.output_metrics.text_tokens == 12
        assert response.output_metrics.text_words is None
        assert response.output_metrics.text_characters is None
        assert response.output_metrics.tool_call_tokens == 12
        assert response.output_metrics.mixed_content_tool_tokens is None
        assert response.output_metrics.tool_call_count == 1
        assert response.tool_calls is not None
        assert len(response.tool_calls) == 1
        tc = response.tool_calls[0]
        assert tc.id == "call_abc"
        assert tc.type == "function"
        assert tc.function.name == "get_weather"
        assert tc.function.arguments == '{"loc":"SF"}'

    @pytest.mark.sanity
    def test_streaming_multiple_tool_calls(self, valid_instances, generation_request):
        """
        Test streaming with multiple parallel function calls on different indices.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        lines = [
            "event: response.output_item.added",
            (
                'data: {"type":"response.output_item.added",'
                '"output_index":0,'
                '"item":{"type":"function_call","name":"fn_a",'
                '"call_id":"call_1","arguments":""}}'
            ),
            "",
            "event: response.output_item.added",
            (
                'data: {"type":"response.output_item.added",'
                '"output_index":1,'
                '"item":{"type":"function_call","name":"fn_b",'
                '"call_id":"call_2","arguments":""}}'
            ),
            "",
            "event: response.completed",
            (
                'data: {"type":"response.completed",'
                '"response":{"id":"resp_s2",'
                '"usage":{"input_tokens":8,"output_tokens":18}}}'
            ),
        ]

        for line in lines:
            result = instance.add_streaming_line(line)
            if result is None:
                break

        response = instance.compile_streaming(generation_request, arguments)

        assert response.text is None
        assert response.output_metrics.text_words is None
        assert response.output_metrics.text_characters is None
        assert response.output_metrics.tool_call_tokens == 18
        assert response.output_metrics.mixed_content_tool_tokens is None
        assert response.output_metrics.tool_call_count == 2

    @pytest.mark.sanity
    def test_streaming_text_preferred_over_tool_calls(
        self, valid_instances, generation_request
    ):
        """
        Test streaming when both text deltas and function_call items appear: final
        text is concatenated content; tool_call_count is set, tool_call_tokens is
        None, and mixed_content_tool_tokens equals the completion total because the
        API does not split completion_tokens between natural language text and tool
        JSON.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        lines = [
            "event: response.output_text.delta",
            ('data: {"type":"response.output_text.delta","delta":"Some text"}'),
            "",
            "event: response.output_item.added",
            (
                'data: {"type":"response.output_item.added",'
                '"output_index":1,'
                '"item":{"type":"function_call","name":"fn",'
                '"call_id":"call_x","arguments":"{}"}}'
            ),
            "",
            "event: response.completed",
            (
                'data: {"type":"response.completed",'
                '"response":{"id":"resp_s3",'
                '"usage":{"input_tokens":5,"output_tokens":4}}}'
            ),
        ]

        for line in lines:
            result = instance.add_streaming_line(line)
            if result is None:
                break

        response = instance.compile_streaming(generation_request, arguments)

        assert response.text == "Some text"
        assert response.output_metrics.tool_call_tokens is None
        assert response.output_metrics.mixed_content_tool_tokens == 4
        assert response.output_metrics.tool_call_count == 1

    @pytest.mark.sanity
    def test_streaming_no_tool_calls_unchanged(
        self, valid_instances, generation_request
    ):
        """
        Test normal streaming text response has no tool_call metrics.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        arguments = instance.format(generation_request)

        lines = [
            "event: response.output_text.delta",
            ('data: {"type":"response.output_text.delta","delta":"Hi there"}'),
            "",
            "event: response.completed",
            (
                'data: {"type":"response.completed",'
                '"response":{"id":"resp_s4",'
                '"usage":{"input_tokens":3,"output_tokens":2}}}'
            ),
        ]

        for line in lines:
            result = instance.add_streaming_line(line)
            if result is None:
                break

        response = instance.compile_streaming(generation_request, arguments)

        assert response.text == "Hi there"
        assert response.input_metrics.text_tokens == 3
        assert response.output_metrics.text_tokens == 2
        assert response.output_metrics.tool_call_tokens is None
        assert response.output_metrics.mixed_content_tool_tokens is None
        assert response.output_metrics.tool_call_count is None

    @pytest.mark.sanity
    def test_format_tool_call_overrides(self, valid_instances):
        """
        Test _apply_tool_call_overrides injects tools, sets tool_choice, and
        removes incompatible keys on tool-call turns.  Tools provided in Chat
        Completions format are normalised to flat Responses API format.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        chat_tools = [
            {"type": "function", "function": {"name": "fn", "parameters": {}}}
        ]
        expected_tools = [{"type": "function", "name": "fn", "parameters": {}}]
        data = GenerationRequest(
            columns={
                "text_column": ["test"],
                "tools_column": [stdlib_json.dumps(chat_tools)],
            },
            turn_type="client_tool_call",
        )

        result = instance.format(data)

        assert result.body["tools"] == expected_tools
        assert result.body["tool_choice"] == "required"
        assert "ignore_eos" not in result.body
        assert "stop" not in result.body
        assert "max_output_tokens" not in result.body

    @pytest.mark.sanity
    def test_format_tool_choice_none_on_non_tool_turn(self, valid_instances):
        """
        Test that non-tool turns set tool_choice to 'none' when tools are
        present from extras.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        tools = [{"type": "function", "function": {"name": "fn", "parameters": {}}}]
        data = GenerationRequest(
            columns={"text_column": ["test"]},
            turn_type="standard",
        )

        result = instance.format(
            data,
            extras=GenerationRequestArguments(body={"tools": tools}),
        )

        assert result.body["tools"] == tools
        assert result.body["tool_choice"] == "none"

    @pytest.mark.smoke
    def test_format_injection_with_tools_keeps_tool_choice_required(
        self, valid_instances
    ):
        """Injection plus tools_column keeps tool_choice=required and drops ignore_eos.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        tools = [{"type": "function", "function": {"name": "fn", "parameters": {}}}]
        prior = GenerationRequest(
            columns={"text_column": ["ask"]},
            turn_type="client_tool_call",
        )
        prior_response = GenerationResponse(
            request_id="r1",
            request_args="{}",
            tool_calls=[
                ToolCall(
                    id="call_1",
                    function=ToolCallFunction(name="fn", arguments="{}"),
                )
            ],
        )
        data = GenerationRequest(
            columns={
                "tools_column": [stdlib_json.dumps(tools)],
                "tool_response_column": ['{"status": "ok"}'],
            },
            turn_type="tool_response_injection",
            output_metrics=UsageMetrics(text_tokens=50),
        )

        result = instance.format(data, history=[(prior, prior_response)])

        assert result.body["tool_choice"] == "required"
        assert "ignore_eos" not in result.body
        assert "stop" not in result.body
        assert "max_output_tokens" not in result.body

    @pytest.mark.smoke
    def test_format_injection_without_tools_forces_tool_choice_none(
        self, valid_instances
    ):
        """Injection without tools_column still forces tool_choice=none.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        tools = [{"type": "function", "function": {"name": "fn", "parameters": {}}}]
        prior = GenerationRequest(
            columns={"text_column": ["ask"]},
            turn_type="client_tool_call",
        )
        prior_response = GenerationResponse(
            request_id="r1",
            request_args="{}",
            tool_calls=[
                ToolCall(
                    id="call_1",
                    function=ToolCallFunction(name="fn", arguments="{}"),
                )
            ],
        )
        data = GenerationRequest(
            columns={"tool_response_column": ['{"status": "ok"}']},
            turn_type="tool_response_injection",
            output_metrics=UsageMetrics(text_tokens=50),
        )

        result = instance.format(
            data,
            history=[(prior, prior_response)],
            extras=GenerationRequestArguments(body={"tools": tools}),
        )

        assert result.body["tool_choice"] == "none"
        assert result.body["ignore_eos"] is True

    @pytest.mark.sanity
    def test_format_strips_tool_choice_without_tools(self, valid_instances):
        """
        Test that tool_choice from extras is stripped when no tools are present
        in the request body.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        data = GenerationRequest(
            columns={"text_column": ["test prompt"]},
            turn_type="standard",
        )

        result = instance.format(
            data,
            extras=GenerationRequestArguments(body={"tool_choice": "required"}),
        )

        assert "tool_choice" not in result.body
        assert "tools" not in result.body

    @pytest.mark.sanity
    def test_history_replays_tool_calls_and_injection(self, valid_instances):
        """
        Test history replay produces function_call items from a tool_call
        turn and function_call_output items from the injection turn.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        tool_call_req = GenerationRequest(
            columns={"text_column": ["call the tool"]},
            turn_type="client_tool_call",
        )
        tool_call_resp = GenerationResponse(
            request_id="req-1",
            request_args="{}",
            tool_calls=[
                ToolCall(
                    id="call_abc",
                    type="function",
                    function=ToolCallFunction(
                        name="get_weather",
                        arguments='{"loc": "SF"}',
                    ),
                )
            ],
        )
        injection_req = GenerationRequest(
            columns={},
            turn_type="tool_response_injection",
        )
        injection_resp = GenerationResponse(
            request_id="req-2",
            request_args="{}",
            text="The weather is sunny.",
        )

        current = GenerationRequest(
            columns={"text_column": ["follow-up question"]},
        )
        result = instance.format(
            current,
            history=[
                (tool_call_req, tool_call_resp),
                (injection_req, injection_resp),
            ],
        )

        input_items = result.body["input"]
        fc_items = [i for i in input_items if i.get("type") == "function_call"]
        assert len(fc_items) == 1
        assert fc_items[0]["call_id"] == "call_abc"
        assert fc_items[0]["name"] == "get_weather"

        fco_items = [i for i in input_items if i.get("type") == "function_call_output"]
        assert len(fco_items) == 1
        assert fco_items[0]["call_id"] == "call_abc"
        assert fco_items[0]["output"] == '{"status": "ok"}'

    @pytest.mark.regression
    @pytest.mark.parametrize(
        ("text", "reasoning", "mode", "expected_content"),
        [
            ("Checking the weather.", None, False, "Checking the weather."),
            (
                "Checking the weather.",
                "Use the weather tool.",
                True,
                "<think>Use the weather tool.</think>Checking the weather.",
            ),
            (
                None,
                "Use the weather tool.",
                "Reasoning: {reasoning}\n",
                "Reasoning: Use the weather tool.\n",
            ),
            (None, "Use the weather tool.", False, None),
            ("", None, False, None),
        ],
    )
    def test_history_preserves_text_with_tool_calls(
        self, valid_instances, text, reasoning, mode, expected_content
    ):
        """Replay mixed tool responses without losing text or enabled reasoning.

        ## WRITTEN BY AI ##
        """
        previous_request = GenerationRequest(
            columns={"text_column": ["What is the weather?"]},
            turn_type="client_tool_call",
        )
        previous_response = GenerationResponse(
            request_id=previous_request.request_id,
            request_args="{}",
            text=text,
            reasoning_text=reasoning,
            tool_calls=[
                ToolCall(
                    id="call_weather",
                    function=ToolCallFunction(name="get_weather", arguments="{}"),
                )
            ],
        )
        injection = GenerationRequest(
            columns={"tool_response_column": ['{"weather": "sunny"}']},
            turn_type="tool_response_injection",
        )

        result = valid_instances.format(
            injection,
            history=[(previous_request, previous_response)],
            multiturn_reasoning=mode,
        )

        expected_history = [
            {
                "type": "function_call",
                "call_id": "call_weather",
                "name": "get_weather",
                "arguments": "{}",
            },
            {
                "type": "function_call_output",
                "call_id": "call_weather",
                "output": '{"weather": "sunny"}',
            },
        ]
        if expected_content is not None:
            expected_history.insert(
                0, {"role": "assistant", "content": expected_content}
            )
        assert result.body["input"][1:] == expected_history

    @pytest.mark.regression
    @pytest.mark.parametrize("stream", [False, True])
    def test_history_replays_parsed_reasoning_with_tool_calls(
        self, valid_instances, stream
    ):
        """Replay vLLM reasoning formats through parsing and tool-result injection.

        ## WRITTEN BY AI ##
        """
        instance = valid_instances
        request = GenerationRequest(
            columns={"text_column": ["What is the weather?"]},
            turn_type="client_tool_call",
        )
        arguments = instance.format(request)
        call = {
            "type": "function_call",
            "call_id": "call_weather",
            "name": "get_weather",
            "arguments": "{}",
        }
        response_body = {
            "id": "resp_weather",
            "output": [
                {
                    "type": "reasoning",
                    "summary": [],
                    "content": [{"type": "reasoning_text", "text": "Use the tool."}],
                },
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Checking."}],
                },
                call,
            ],
            "usage": {"input_tokens": 5, "output_tokens": 8},
        }
        if stream:
            events = [
                {"type": "response.reasoning_text.delta", "delta": "Use the tool."},
                {"type": "response.output_text.delta", "delta": "Checking."},
                {
                    "type": "response.output_item.added",
                    "output_index": 2,
                    "item": {**call, "arguments": ""},
                },
                {
                    "type": "response.function_call_arguments.done",
                    "output_index": 2,
                    "arguments": "{}",
                },
                {"type": "response.completed", "response": response_body},
            ]
            for event in events:
                instance.add_streaming_line(f"data: {json.dumps(event)}")
            response = instance.compile_streaming(request, arguments)
        else:
            response = instance.compile_non_streaming(request, arguments, response_body)

        assert response.text == "Checking."
        assert response.reasoning_text == "Use the tool."
        injection = GenerationRequest(
            columns={"tool_response_column": ['{"weather":"sunny"}']},
            turn_type="tool_response_injection",
        )
        result = instance.format(
            injection, history=[(request, response)], multiturn_reasoning=True
        )
        assert result.body["input"][1:] == [
            {"role": "assistant", "content": "<think>Use the tool.</think>Checking."},
            call,
            {
                "type": "function_call_output",
                "call_id": "call_weather",
                "output": '{"weather":"sunny"}',
            },
        ]


class TestEnsureChatCompletionsTool:
    """Tests for ChatCompletionsRequestHandler._ensure_tool_format normalizer.

    ## WRITTEN BY AI ##
    """

    @pytest.mark.smoke
    def test_passthrough_native_format(self):
        """
        Chat Completions-format tools are returned unchanged.

        ## WRITTEN BY AI ##
        """
        tool = {
            "type": "function",
            "function": {"name": "fn", "description": "d", "parameters": {}},
        }
        assert ChatCompletionsRequestHandler._ensure_tool_format(tool) == tool

    @pytest.mark.smoke
    def test_converts_responses_format(self):
        """
        Responses API-format tools are wrapped into the nested ``function`` structure.

        ## WRITTEN BY AI ##
        """
        responses_tool = {
            "type": "function",
            "name": "fn",
            "description": "d",
            "parameters": {"type": "object"},
            "strict": True,
        }
        expected = {
            "type": "function",
            "function": {
                "name": "fn",
                "description": "d",
                "parameters": {"type": "object"},
                "strict": True,
            },
        }
        result = ChatCompletionsRequestHandler._ensure_tool_format(responses_tool)
        assert result == expected

    @pytest.mark.sanity
    def test_partial_fields(self):
        """
        Only fields present in the source tool are carried over.

        ## WRITTEN BY AI ##
        """
        responses_tool = {"type": "function", "name": "fn"}
        result = ChatCompletionsRequestHandler._ensure_tool_format(responses_tool)
        assert result == {"type": "function", "function": {"name": "fn"}}


class TestEnsureResponsesTool:
    """Tests for ResponsesRequestHandler._ensure_tool_format normalizer.

    ## WRITTEN BY AI ##
    """

    @pytest.mark.smoke
    def test_passthrough_native_format(self):
        """
        Responses API-format tools are returned unchanged.

        ## WRITTEN BY AI ##
        """
        tool = {
            "type": "function",
            "name": "fn",
            "description": "d",
            "parameters": {},
        }
        assert ResponsesRequestHandler._ensure_tool_format(tool) == tool

    @pytest.mark.smoke
    def test_converts_chat_completions_format(self):
        """
        Chat Completions-format tools are flattened to top-level keys.

        ## WRITTEN BY AI ##
        """
        chat_tool = {
            "type": "function",
            "function": {
                "name": "fn",
                "description": "d",
                "parameters": {"type": "object"},
                "strict": True,
            },
        }
        expected = {
            "type": "function",
            "name": "fn",
            "description": "d",
            "parameters": {"type": "object"},
            "strict": True,
        }
        assert ResponsesRequestHandler._ensure_tool_format(chat_tool) == expected

    @pytest.mark.sanity
    def test_partial_fields(self):
        """
        Only fields present in the source function dict are carried over.

        ## WRITTEN BY AI ##
        """
        chat_tool = {"type": "function", "function": {"name": "fn"}}
        result = ResponsesRequestHandler._ensure_tool_format(chat_tool)
        assert result == {"type": "function", "name": "fn"}


class TestPoolingRequestHandler:
    """Test cases for PoolingRequestHandler.

    ### WRITTEN BY AI ###
    """

    @pytest.fixture
    def valid_instances(self):
        """Create instance of PoolingRequestHandler.

        ### WRITTEN BY AI ###
        """
        return PoolingRequestHandler()

    @pytest.mark.smoke
    def test_class_signatures(self):
        """Test PoolingRequestHandler class signatures.

        ### WRITTEN BY AI ###
        """
        handler = PoolingRequestHandler()
        assert issubclass(PoolingRequestHandler, ChatCompletionsRequestHandler)
        assert hasattr(handler, "format")
        assert hasattr(handler, "compile_non_streaming")
        assert hasattr(handler, "add_streaming_line")
        assert hasattr(handler, "compile_streaming")
        assert hasattr(handler, "streaming_texts")
        assert hasattr(handler, "streaming_usage")

    @pytest.mark.smoke
    def test_initialization(self, valid_instances):
        """Test PoolingRequestHandler initialization.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        assert isinstance(instance, PoolingRequestHandler)
        assert instance.streaming_texts == []
        assert instance.streaming_usage is None

    # Request formatting tests
    @pytest.mark.smoke
    def test_format_minimal(self, valid_instances):
        """Test format method with minimal data.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        data = GenerationRequest()

        result = instance.format(data)

        assert result.body is not None
        assert isinstance(result.body, dict)

    @pytest.mark.sanity
    def test_format_with_model(self, valid_instances):
        """Test format method with model parameter.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        data = GenerationRequest()

        result = instance.format(
            data, model="ibm-nasa-geospatial/Prithvi-EO-2.0-300M-TL-Sen1Floods11"
        )

        assert (
            result.body["model"]
            == "ibm-nasa-geospatial/Prithvi-EO-2.0-300M-TL-Sen1Floods11"
        )

    @pytest.mark.sanity
    def test_format_streaming(self, valid_instances):
        """Test format method with streaming enabled.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        data = GenerationRequest()

        result = instance.format(data, stream=True)

        assert result.stream is True
        assert result.body["stream"] is True
        assert "stream_options" in result.body
        assert result.body["stream_options"]["include_usage"] is True
        assert result.body["stream_options"]["continuous_usage_stats"] is True

    @pytest.mark.sanity
    def test_format_extras(self, valid_instances):
        """Test format method with extra parameters.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        data = GenerationRequest()
        extras = GenerationRequestArguments(body={"temperature": 0.5, "top_k": 40})

        result = instance.format(data, extras=extras)

        assert result.body.get("temperature") == 0.5
        assert result.body.get("top_k") == 40

    @pytest.mark.sanity
    def test_format_pooling_data(self, valid_instances):
        """Test format method with pooling column data from real dataset.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        data = GenerationRequest(
            columns={
                "pooling_column": [
                    {
                        "data": {
                            "data": "https://huggingface.co/christian-pinto/Prithvi-EO-2.0-300M-TL-VLLM/resolve/main/India_900498_S2Hand.tif",
                            "data_format": "url",
                            "out_data_format": "b64_json",
                            "indices": [1, 2, 3, 8, 11, 12],
                        }
                    }
                ]
            },
        )

        result = instance.format(data)

        assert "data" in result.body
        assert (
            result.body["data"]["data"]
            == "https://huggingface.co/christian-pinto/Prithvi-EO-2.0-300M-TL-VLLM/resolve/main/India_900498_S2Hand.tif"
        )
        assert result.body["data"]["data_format"] == "url"
        assert result.body["data"]["out_data_format"] == "b64_json"
        assert result.body["data"]["indices"] == [1, 2, 3, 8, 11, 12]

    @pytest.mark.sanity
    def test_format_pooling_data_with_priority(self, valid_instances):
        """Test format method with pooling data and priority field.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        data = GenerationRequest(
            columns={
                "pooling_column": [
                    {
                        "data": {
                            "data": "https://huggingface.co/christian-pinto/Prithvi-EO-2.0-300M-TL-VLLM/resolve/main/India_900498_S2Hand.tif",
                            "data_format": "url",
                            "out_data_format": "b64_json",
                            "indices": [1, 2, 3, 8, 11, 12],
                        },
                        "priority": "high",
                    }
                ]
            },
        )

        result = instance.format(data)

        assert "data" in result.body
        assert (
            result.body["data"]["data"]
            == "https://huggingface.co/christian-pinto/Prithvi-EO-2.0-300M-TL-VLLM/resolve/main/India_900498_S2Hand.tif"
        )
        assert result.body["data"]["data_format"] == "url"
        assert result.body["data"]["out_data_format"] == "b64_json"
        assert result.body["data"]["indices"] == [1, 2, 3, 8, 11, 12]
        assert result.body["priority"] == "high"

    @pytest.mark.sanity
    def test_format_pooling_with_model_and_streaming(self, valid_instances):
        """Test format method with pooling data, model, and streaming.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        data = GenerationRequest(
            columns={
                "pooling_column": [
                    {
                        "data": {
                            "data": "https://huggingface.co/christian-pinto/Prithvi-EO-2.0-300M-TL-VLLM/resolve/main/India_900498_S2Hand.tif",
                            "data_format": "url",
                            "out_data_format": "b64_json",
                            "indices": [1, 2, 3, 8, 11, 12],
                        }
                    }
                ]
            },
        )

        result = instance.format(
            data,
            model="ibm-nasa-geospatial/Prithvi-EO-2.0-300M-TL-Sen1Floods11",
            stream=True,
        )

        assert (
            result.body["model"]
            == "ibm-nasa-geospatial/Prithvi-EO-2.0-300M-TL-Sen1Floods11"
        )
        assert result.stream is True
        assert result.body["stream"] is True
        assert "data" in result.body
        assert (
            result.body["data"]["data"]
            == "https://huggingface.co/christian-pinto/Prithvi-EO-2.0-300M-TL-VLLM/resolve/main/India_900498_S2Hand.tif"
        )
        assert result.body["data"]["data_format"] == "url"
        assert result.body["data"]["out_data_format"] == "b64_json"
        assert result.body["data"]["indices"] == [1, 2, 3, 8, 11, 12]


class TestEmbeddingsRequestHandler:
    """Test cases for EmbeddingsRequestHandler.

    ### WRITTEN BY AI ###
    """

    @pytest.fixture
    def valid_instances(self):
        """Create instance of EmbeddingsRequestHandler.

        ### WRITTEN BY AI ###
        """
        return EmbeddingsRequestHandler()

    @pytest.mark.smoke
    def test_class_signatures(self):
        """Test EmbeddingsRequestHandler class signatures.

        ### WRITTEN BY AI ###
        """
        handler = EmbeddingsRequestHandler()
        assert hasattr(handler, "format")
        assert hasattr(handler, "compile_non_streaming")
        assert hasattr(handler, "add_streaming_line")
        assert hasattr(handler, "compile_streaming")

    @pytest.mark.smoke
    def test_initialization(self, valid_instances):
        """Test EmbeddingsRequestHandler initialization.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        assert isinstance(instance, EmbeddingsRequestHandler)

    # Request formatting tests
    @pytest.mark.smoke
    def test_format_minimal(self, valid_instances):
        """Test format method with minimal data.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        data = GenerationRequest(columns={"text_column": ["test"]})

        result = instance.format(data)

        assert result.body is not None
        assert isinstance(result.body, dict)
        assert result.stream is False  # Embeddings never stream

    @pytest.mark.sanity
    def test_format_with_model(self, valid_instances):
        """Test format method with model parameter.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        data = GenerationRequest(columns={"text_column": ["test"]})

        result = instance.format(data, model="BAAI/bge-small-en-v1.5")

        assert result.body["model"] == "BAAI/bge-small-en-v1.5"
        assert result.stream is False

    @pytest.mark.sanity
    def test_format_single_text(self, valid_instances):
        """Test format method with single text input.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        data = GenerationRequest(
            columns={"text_column": ["Hello world"]},
        )

        result = instance.format(data)

        assert result.body["input"] == "Hello world"
        assert isinstance(result.body["input"], str)

    @pytest.mark.sanity
    def test_format_multiple_texts(self, valid_instances):
        """Test format method with multiple text inputs.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        data = GenerationRequest(
            columns={"text_column": ["Hello", "How are you?"]},
        )

        result = instance.format(data)

        assert result.body["input"] == ["Hello", "How are you?"]
        assert isinstance(result.body["input"], list)

    @pytest.mark.sanity
    def test_format_with_extras(self, valid_instances):
        """Test format method with extra parameters.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        data = GenerationRequest(columns={"text_column": ["test"]})
        extras = GenerationRequestArguments(body={"user": "test-user"})

        result = instance.format(data, extras=extras)

        assert result.body.get("user") == "test-user"

    @pytest.mark.sanity
    def test_compile_non_streaming(self, valid_instances):
        """Test compile_non_streaming method.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        request = GenerationRequest(columns={"text_column": ["test"]})
        arguments = instance.format(request, model="test-model")
        response_data = {
            "object": "list",
            "data": [{"embedding": [0.1, 0.2, 0.3], "index": 0}],
            "model": "test-model",
            "usage": {"prompt_tokens": 10, "total_tokens": 10},
        }

        result = instance.compile_non_streaming(request, arguments, response_data)

        assert isinstance(result, GenerationResponse)
        assert result.request_id == request.request_id
        assert result.text == ""  # No text output for embeddings
        assert result.input_metrics.text_tokens == 10
        assert result.output_metrics.text_tokens is None

    @pytest.mark.sanity
    def test_compile_non_streaming_no_usage(self, valid_instances):
        """Test compile_non_streaming with missing usage data.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        request = GenerationRequest(columns={"text_column": ["test"]})
        arguments = instance.format(request)
        response_data = {
            "object": "list",
            "data": [{"embedding": [0.1, 0.2, 0.3], "index": 0}],
        }

        result = instance.compile_non_streaming(request, arguments, response_data)

        assert result.input_metrics.text_tokens == 0
        assert result.output_metrics.text_tokens is None

    @pytest.mark.sanity
    def test_add_streaming_line_raises(self, valid_instances):
        """Test that add_streaming_line raises NotImplementedError.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances

        with pytest.raises(
            NotImplementedError, match="Embeddings do not support streaming"
        ):
            instance.add_streaming_line("data: test")

    @pytest.mark.sanity
    def test_compile_streaming_raises(self, valid_instances):
        """Test that compile_streaming raises NotImplementedError.

        ### WRITTEN BY AI ###
        """
        instance = valid_instances
        request = GenerationRequest(columns={"text_column": ["test"]})
        arguments = instance.format(request)

        with pytest.raises(
            NotImplementedError, match="Embeddings do not support streaming"
        ):
            instance.compile_streaming(request, arguments)


class TestChatCompletionsToolChoiceOverride:
    """Verify tool_choice is overridden to 'none' on non-tool-call turns.

    ## WRITTEN BY AI ##
    """

    @pytest.fixture
    def handler(self):
        """
        ## WRITTEN BY AI ##
        """
        return ChatCompletionsRequestHandler()

    @pytest.mark.smoke
    def test_tool_choice_none_when_expects_false(self, handler):
        """When turn_type='standard' and tools come from dataset, tool_choice='none'.

        ## WRITTEN BY AI ##
        """
        tools = [{"type": "function", "function": {"name": "fn"}}]
        data = GenerationRequest(
            columns={
                "text_column": ["test"],
                "tools_column": [json.dumps(tools)],
            },
            turn_type="standard",
        )
        extras = GenerationRequestArguments(body={"tool_choice": "required"})
        result = handler.format(data, extras=extras)

        assert result.body["tool_choice"] == "none"

    @pytest.mark.smoke
    def test_tool_choice_preserved_when_expects_true(self, handler):
        """When turn_type='client_tool_call', the configured tool_choice is kept.

        ## WRITTEN BY AI ##
        """
        tools = [{"type": "function", "function": {"name": "fn"}}]
        data = GenerationRequest(
            columns={
                "text_column": ["test"],
                "tools_column": [json.dumps(tools)],
            },
            turn_type="client_tool_call",
        )
        extras = GenerationRequestArguments(body={"tool_choice": "required"})
        result = handler.format(data, extras=extras)

        assert result.body["tool_choice"] == "required"

    @pytest.mark.sanity
    def test_auto_tool_choice_preserved_when_expects_true(self, handler):
        """When turn_type='client_tool_call' with auto mode, tool_choice stays 'auto'.

        ## WRITTEN BY AI ##
        """
        tools = [{"type": "function", "function": {"name": "fn"}}]
        data = GenerationRequest(
            columns={
                "text_column": ["test"],
                "tools_column": [json.dumps(tools)],
            },
            turn_type="client_tool_call",
        )
        extras = GenerationRequestArguments(body={"tool_choice": "auto"})
        result = handler.format(data, extras=extras)

        assert result.body["tool_choice"] == "auto"

    @pytest.mark.sanity
    def test_tool_choice_column_auto(self, handler):
        """tool_choice_column sets tool_choice when extras do not.

        ## WRITTEN BY AI ##
        """
        tools = [{"type": "function", "function": {"name": "fn"}}]
        data = GenerationRequest(
            columns={
                "text_column": ["test"],
                "tools_column": [json.dumps(tools)],
                "tool_choice_column": ["auto"],
            },
            turn_type="client_tool_call",
        )
        result = handler.format(data)

        assert result.body["tool_choice"] == "auto"

    @pytest.mark.sanity
    def test_tool_choice_column_required(self, handler):
        """tool_choice_column required is the default dataset override.

        ## WRITTEN BY AI ##
        """
        tools = [{"type": "function", "function": {"name": "fn"}}]
        data = GenerationRequest(
            columns={
                "text_column": ["test"],
                "tools_column": [json.dumps(tools)],
                "tool_choice_column": ["required"],
            },
            turn_type="client_tool_call",
        )
        result = handler.format(data)

        assert result.body["tool_choice"] == "required"

    @pytest.mark.sanity
    def test_tool_choice_column_invalid_raises(self, handler):
        """Invalid tool_choice_column values raise instead of defaulting.

        ## WRITTEN BY AI ##
        """
        tools = [{"type": "function", "function": {"name": "fn"}}]
        data = GenerationRequest(
            columns={
                "text_column": ["test"],
                "tools_column": [json.dumps(tools)],
                "tool_choice_column": ["none"],
            },
            turn_type="client_tool_call",
        )

        with pytest.raises(
            ValueError,
            match="Unsupported tool_choice_column value 'none'",
        ):
            handler.format(data)

    @pytest.mark.sanity
    def test_no_override_without_tools(self, handler):
        """Without tools in body, no tool_choice override happens.

        ## WRITTEN BY AI ##
        """
        data = GenerationRequest(
            columns={"text_column": ["test"]},
            turn_type="standard",
        )
        result = handler.format(data)

        assert "tool_choice" not in result.body

    @pytest.mark.sanity
    def test_per_request_tools_deserialized_from_json(self, handler):
        """JSON-serialized tools from synthetic data are deserialized.

        ## WRITTEN BY AI ##
        """
        tools = [{"type": "function", "function": {"name": "get_data"}}]
        data = GenerationRequest(
            columns={
                "text_column": ["test"],
                "tools_column": [json.dumps(tools)],
            },
            turn_type="client_tool_call",
        )
        result = handler.format(data)

        assert result.body["tools"] == tools

    @pytest.mark.smoke
    def test_no_token_limits_on_tool_call_turn(self, handler):
        """On tool-call turns, ignore_eos, stop, max_completion_tokens, and
        max_tokens are all absent.

        ## WRITTEN BY AI ##
        """
        tools = [{"type": "function", "function": {"name": "fn"}}]
        data = GenerationRequest(
            columns={
                "text_column": ["test"],
                "tools_column": [json.dumps(tools)],
            },
            turn_type="client_tool_call",
            output_metrics=UsageMetrics(text_tokens=50),
        )
        result = handler.format(data)

        assert "ignore_eos" not in result.body
        assert "stop" not in result.body
        assert "max_completion_tokens" not in result.body
        assert "max_tokens" not in result.body

    @pytest.mark.sanity
    def test_finalizer_to_format_no_token_limits_on_tool_call_turn(self, handler):
        """The finalizer moves output_metrics to the injection turn so the
        handler applies no token limits to the tool call turn and correct
        limits to the injection turn.

        ## WRITTEN BY AI ##
        """
        finalizer = GenerativeRequestFinalizer(GenerativeRequestFinalizerArgs())
        items = [
            {
                "text_column": ["call the tool"],
                "tools_column": [
                    json.dumps([{"type": "function", "function": {"name": "fn"}}])
                ],
                "output_tokens_count_column": [100],
            },
        ]
        rows = finalizer(items)
        assert isinstance(rows, GenerativeConversationGraph)

        def _sort_key(nid: str) -> tuple[int, int]:
            # turn_0 before turn_0_injection before turn_1
            if nid.endswith("_injection"):
                base = nid[: -len("_injection")]
                return (int(base.rsplit("_", 1)[-1]), 1)
            return (int(nid.rsplit("_", 1)[-1]), 0)

        requests = [
            rows.nodes[nid].request for nid in sorted(rows.nodes, key=_sort_key)
        ]

        assert len(requests) == 2
        tool_call_req, injection_req = requests

        # Tool call turn: no token limits
        tc_result = handler.format(tool_call_req)
        assert "max_completion_tokens" not in tc_result.body
        assert "max_tokens" not in tc_result.body
        assert "ignore_eos" not in tc_result.body
        assert "stop" not in tc_result.body

        prior_response = GenerationResponse(
            request_id="r1",
            request_args="{}",
            tool_calls=[
                ToolCall(
                    id="call_1",
                    function=ToolCallFunction(name="fn", arguments="{}"),
                )
            ],
        )
        # Injection turn: token limits applied from output_metrics
        inj_result = handler.format(
            injection_req, history=[(tool_call_req, prior_response)]
        )
        assert inj_result.body["max_completion_tokens"] == 100
        assert inj_result.body["ignore_eos"] is True
        assert inj_result.body["stop"] is None

    @pytest.mark.smoke
    def test_max_completion_tokens_kept_on_plain_text_turn(self, handler):
        """On the final plain-text turn, max_completion_tokens is preserved.

        ## WRITTEN BY AI ##
        """
        tools = [{"type": "function", "function": {"name": "fn"}}]
        data = GenerationRequest(
            columns={
                "text_column": ["test"],
                "tools_column": [json.dumps(tools)],
            },
            turn_type="standard",
            output_metrics=UsageMetrics(text_tokens=100),
        )
        result = handler.format(data)

        assert result.body["max_completion_tokens"] == 100

    @pytest.mark.smoke
    def test_injection_with_tools_keeps_tool_choice_required(self, handler):
        """Injection plus tools_column keeps tool_choice=required and drops ignore_eos.

        ## WRITTEN BY AI ##
        """
        tools = [{"type": "function", "function": {"name": "fn"}}]
        prior = GenerationRequest(
            columns={"text_column": ["ask"]},
            turn_type="client_tool_call",
        )
        prior_response = GenerationResponse(
            request_id="r1",
            request_args="{}",
            tool_calls=[
                ToolCall(
                    id="call_1",
                    function=ToolCallFunction(name="fn", arguments="{}"),
                )
            ],
        )
        data = GenerationRequest(
            columns={
                "tools_column": [json.dumps(tools)],
                "tool_response_column": ['{"status": "ok"}'],
            },
            turn_type="tool_response_injection",
            output_metrics=UsageMetrics(text_tokens=50),
        )
        result = handler.format(data, history=[(prior, prior_response)])

        assert result.body["tool_choice"] == "required"
        assert "ignore_eos" not in result.body
        assert "stop" not in result.body
        assert "max_completion_tokens" not in result.body

    @pytest.mark.smoke
    def test_injection_without_tools_forces_tool_choice_none(self, handler):
        """Injection without tools_column still forces tool_choice=none.

        ## WRITTEN BY AI ##
        """
        tools = [{"type": "function", "function": {"name": "fn"}}]
        prior = GenerationRequest(
            columns={"text_column": ["ask"]},
            turn_type="client_tool_call",
        )
        prior_response = GenerationResponse(
            request_id="r1",
            request_args="{}",
            tool_calls=[
                ToolCall(
                    id="call_1",
                    function=ToolCallFunction(name="fn", arguments="{}"),
                )
            ],
        )
        data = GenerationRequest(
            columns={"tool_response_column": ['{"status": "ok"}']},
            turn_type="tool_response_injection",
            output_metrics=UsageMetrics(text_tokens=50),
        )
        result = handler.format(
            data,
            history=[(prior, prior_response)],
            extras=GenerationRequestArguments(body={"tools": tools}),
        )

        assert result.body["tool_choice"] == "none"
        assert result.body["ignore_eos"] is True


class TestChatCompletionsToolResponseColumn:
    """Verify chat completions handler uses tool_response_column from the
    injection turn, with tool_call_ids sourced from the preceding response.

    ## WRITTEN BY AI ##
    """

    @pytest.fixture
    def handler(self):
        """
        ## WRITTEN BY AI ##
        """
        return ChatCompletionsRequestHandler()

    @pytest.mark.smoke
    def test_uses_tool_response_from_injection_column(self, handler):
        """Tool response content from injection turn's tool_response_column
        is used in history replay.

        ## WRITTEN BY AI ##
        """
        tools = [{"type": "function", "function": {"name": "fn"}}]
        tool_call_request = GenerationRequest(
            columns={
                "text_column": ["call the tool"],
                "tools_column": [json.dumps(tools)],
            },
            turn_type="client_tool_call",
        )
        tool_call_response = MagicMock(spec=GenerationResponse)
        tool_call_response.tool_calls = [
            ToolCall(id="call_1", function=ToolCallFunction(name="fn"))
        ]
        tool_call_response.text = None
        tool_call_response.reasoning_text = None
        tool_call_response.output_media = None

        injection_request = GenerationRequest(
            columns={"tool_response_column": ['{"result": "custom data"}']},
            turn_type="tool_response_injection",
        )
        injection_response = MagicMock(spec=GenerationResponse)
        injection_response.tool_calls = None
        injection_response.text = "The tool returned custom data."
        injection_response.reasoning_text = None
        injection_response.output_media = None

        current_request = GenerationRequest(
            columns={"text_column": ["now respond"]},
            turn_type="standard",
        )

        result = handler.format(
            current_request,
            history=[
                (tool_call_request, tool_call_response),
                (injection_request, injection_response),
            ],
        )

        tool_messages = [m for m in result.body["messages"] if m.get("role") == "tool"]
        assert len(tool_messages) == 1
        assert tool_messages[0]["content"] == '{"result": "custom data"}'
        assert tool_messages[0]["tool_call_id"] == "call_1"

    @pytest.mark.sanity
    def test_falls_back_to_default_without_column(self, handler):
        """Without tool_response_column, the default placeholder is used.

        ## WRITTEN BY AI ##
        """
        tools = [{"type": "function", "function": {"name": "fn"}}]
        tool_call_request = GenerationRequest(
            columns={
                "text_column": ["call the tool"],
                "tools_column": [json.dumps(tools)],
            },
            turn_type="client_tool_call",
        )
        tool_call_response = MagicMock(spec=GenerationResponse)
        tool_call_response.tool_calls = [
            ToolCall(id="call_1", function=ToolCallFunction(name="fn"))
        ]
        tool_call_response.text = None
        tool_call_response.reasoning_text = None
        tool_call_response.output_media = None

        injection_request = GenerationRequest(
            columns={},
            turn_type="tool_response_injection",
        )
        injection_response = MagicMock(spec=GenerationResponse)
        injection_response.tool_calls = None
        injection_response.text = "Ok."
        injection_response.reasoning_text = None
        injection_response.output_media = None

        current_request = GenerationRequest(
            columns={"text_column": ["now respond"]},
            turn_type="standard",
        )

        result = handler.format(
            current_request,
            history=[
                (tool_call_request, tool_call_response),
                (injection_request, injection_response),
            ],
        )

        tool_messages = [m for m in result.body["messages"] if m.get("role") == "tool"]
        assert len(tool_messages) == 1
        assert tool_messages[0]["content"] == settings.default_synthetic_tool_response

    @pytest.mark.sanity
    def test_bytes_tool_response_decoded(self, handler):
        """Tool response content stored as bytes (from orjson) is decoded to str.

        ## WRITTEN BY AI ##
        """
        tools = [{"type": "function", "function": {"name": "fn"}}]
        tool_call_request = GenerationRequest(
            columns={
                "text_column": ["call the tool"],
                "tools_column": [json.dumps(tools)],
            },
            turn_type="client_tool_call",
        )
        tool_call_response = MagicMock(spec=GenerationResponse)
        tool_call_response.tool_calls = [
            ToolCall(id="call_1", function=ToolCallFunction(name="fn"))
        ]
        tool_call_response.text = None
        tool_call_response.reasoning_text = None
        tool_call_response.output_media = None

        injection_request = GenerationRequest(
            columns={"tool_response_column": [b'{"result": "bytes data"}']},
            turn_type="tool_response_injection",
        )
        injection_response = MagicMock(spec=GenerationResponse)
        injection_response.tool_calls = None
        injection_response.text = "Done."
        injection_response.reasoning_text = None
        injection_response.output_media = None

        current_request = GenerationRequest(
            columns={"text_column": ["now respond"]},
            turn_type="standard",
        )

        result = handler.format(
            current_request,
            history=[
                (tool_call_request, tool_call_response),
                (injection_request, injection_response),
            ],
        )

        tool_messages = [m for m in result.body["messages"] if m.get("role") == "tool"]
        assert len(tool_messages) == 1
        assert tool_messages[0]["content"] == '{"result": "bytes data"}'
        assert isinstance(tool_messages[0]["content"], str)


class TestChatCompletionsInjectionTurnFormat:
    """Verify ChatCompletionsRequestHandler formats injection turns correctly
    as the current turn and in history replay.

    ## WRITTEN BY AI ##
    """

    @pytest.fixture
    def handler(self):
        """
        ## WRITTEN BY AI ##
        """
        return ChatCompletionsRequestHandler()

    @pytest.mark.smoke
    def test_injection_turn_as_current_turn(self, handler):
        """Injection turn as current turn: tool response messages, no user content.

        ## WRITTEN BY AI ##
        """
        tool_req = GenerationRequest(
            columns={"text_column": ["ask"]},
            turn_type="client_tool_call",
        )
        tool_resp = GenerationResponse(
            request_id="r1",
            request_args="{}",
            tool_calls=[
                ToolCall(
                    id="call_1",
                    function=ToolCallFunction(name="get_data", arguments="{}"),
                )
            ],
        )

        injection = GenerationRequest(
            columns={"tool_response_column": ['{"data": 42}']},
            turn_type="tool_response_injection",
        )

        result = handler.format(injection, history=[(tool_req, tool_resp)])

        messages = result.body["messages"]
        user_msgs = [m for m in messages if m.get("role") == "user"]
        tool_msgs = [m for m in messages if m.get("role") == "tool"]
        assert len(user_msgs) == 1  # from history
        assert len(tool_msgs) == 1
        assert tool_msgs[0]["tool_call_id"] == "call_1"
        assert tool_msgs[0]["content"] == '{"data": 42}'

    @pytest.mark.smoke
    def test_consecutive_tool_turns_in_history(self, handler):
        """Consecutive tool turns each produce their own injection turn pair.

        ## WRITTEN BY AI ##
        """
        tc1_req = GenerationRequest(
            columns={"text_column": ["q1"]}, turn_type="client_tool_call"
        )
        tc1_resp = GenerationResponse(
            request_id="r1",
            request_args="{}",
            tool_calls=[
                ToolCall(id="c1", function=ToolCallFunction(name="fn1", arguments="{}"))
            ],
        )
        inj1_req = GenerationRequest(
            columns={"tool_response_column": ['{"r": 1}']},
            turn_type="tool_response_injection",
        )
        inj1_resp = GenerationResponse(
            request_id="r2", request_args="{}", text="Result 1."
        )
        tc2_req = GenerationRequest(
            columns={"text_column": ["q2"]}, turn_type="client_tool_call"
        )
        tc2_resp = GenerationResponse(
            request_id="r3",
            request_args="{}",
            tool_calls=[
                ToolCall(id="c2", function=ToolCallFunction(name="fn2", arguments="{}"))
            ],
        )
        inj2_req = GenerationRequest(
            columns={"tool_response_column": ['{"r": 2}']},
            turn_type="tool_response_injection",
        )
        inj2_resp = GenerationResponse(
            request_id="r4", request_args="{}", text="Result 2."
        )

        current = GenerationRequest(
            columns={"text_column": ["final question"]},
        )
        result = handler.format(
            current,
            history=[
                (tc1_req, tc1_resp),
                (inj1_req, inj1_resp),
                (tc2_req, tc2_resp),
                (inj2_req, inj2_resp),
            ],
        )

        messages = result.body["messages"]
        tool_msgs = [m for m in messages if m.get("role") == "tool"]
        assert len(tool_msgs) == 2
        assert tool_msgs[0]["tool_call_id"] == "c1"
        assert tool_msgs[0]["content"] == '{"r": 1}'
        assert tool_msgs[1]["tool_call_id"] == "c2"
        assert tool_msgs[1]["content"] == '{"r": 2}'

        assistant_msgs = [m for m in messages if m.get("role") == "assistant"]
        assert len(assistant_msgs) == 4  # 2 tool_call + 2 injection text

    @pytest.mark.sanity
    def test_injection_with_no_prior_tool_calls(self, handler):
        """Injection turn with no prior tool_calls produces no tool messages.

        ## WRITTEN BY AI ##
        """
        prev_req = GenerationRequest(
            columns={"text_column": ["normal"]},
        )
        prev_resp = GenerationResponse(
            request_id="r1", request_args="{}", text="response"
        )

        injection = GenerationRequest(
            columns={},
            turn_type="tool_response_injection",
        )

        result = handler.format(injection, history=[(prev_req, prev_resp)])

        messages = result.body["messages"]
        tool_msgs = [m for m in messages if m.get("role") == "tool"]
        assert len(tool_msgs) == 0


class TestResponsesInjectionTurnFormat:
    """Verify ResponsesRequestHandler formats injection turns correctly.

    ## WRITTEN BY AI ##
    """

    @pytest.fixture
    def handler(self):
        """
        ## WRITTEN BY AI ##
        """
        return ResponsesRequestHandler()

    @pytest.mark.smoke
    def test_injection_turn_as_current_turn(self, handler):
        """Injection turn sends function_call_output items, no user content.

        ## WRITTEN BY AI ##
        """
        tool_req = GenerationRequest(
            columns={"text_column": ["ask"]},
            turn_type="client_tool_call",
        )
        tool_resp = GenerationResponse(
            request_id="r1",
            request_args="{}",
            tool_calls=[
                ToolCall(
                    id="call_1",
                    function=ToolCallFunction(name="get_data", arguments="{}"),
                )
            ],
        )

        injection = GenerationRequest(
            columns={"tool_response_column": ['{"data": 42}']},
            turn_type="tool_response_injection",
        )

        result = handler.format(injection, history=[(tool_req, tool_resp)])

        input_items = result.body["input"]
        fco = [i for i in input_items if i.get("type") == "function_call_output"]
        user = [i for i in input_items if i.get("role") == "user"]
        assert len(fco) == 1
        assert fco[0]["call_id"] == "call_1"
        assert fco[0]["output"] == '{"data": 42}'
        assert len(user) == 1  # from history

    @pytest.mark.sanity
    def test_server_history_injection_turn(self, handler):
        """Server-side history: injection turn sets previous_response_id
        and includes function_call_output items.

        ## WRITTEN BY AI ##
        """
        tool_req = GenerationRequest(
            columns={"text_column": ["ask"]},
            turn_type="client_tool_call",
        )
        tool_resp = GenerationResponse(
            request_id="r1",
            request_args="{}",
            response_id="resp_001",
            tool_calls=[
                ToolCall(
                    id="call_1",
                    function=ToolCallFunction(name="fn", arguments="{}"),
                )
            ],
        )

        injection = GenerationRequest(
            columns={"tool_response_column": ['{"ok": true}']},
            turn_type="tool_response_injection",
        )

        result = handler.format(
            injection, history=[(tool_req, tool_resp)], server_history=True
        )

        assert result.body["previous_response_id"] == "resp_001"
        input_items = result.body["input"]
        fco = [i for i in input_items if i.get("type") == "function_call_output"]
        assert len(fco) == 1
        assert fco[0]["call_id"] == "call_1"
        assert fco[0]["output"] == '{"ok": true}'


_OTEL_COLUMNS = {
    "raw_messages_column": [[{"role": "user", "content": "hello"}]],
    "prompt_tokens_count_column": [8],
    "output_tokens_count_column": [4],
    "relative_timestamp_column": [0.0],
}


class TestRequestPayloadRequired:
    """
    Abort format() when the endpoint payload cannot be built from columns.

    ## WRITTEN BY AI ##
    """

    @pytest.mark.smoke
    def test_raw_messages_formats_chat(self):
        """
        OTEL-shaped raw_messages_column is enough for chat completions.

        ## WRITTEN BY AI ##
        """
        result = ChatCompletionsRequestHandler().format(
            GenerationRequest(columns=dict(_OTEL_COLUMNS))
        )

        assert result.body["messages"] == [{"role": "user", "content": "hello"}]

    @pytest.mark.sanity
    def test_raw_messages_raises_completions(self):
        """
        Completions cannot build a prompt from raw_messages_column.

        ## WRITTEN BY AI ##
        """
        with pytest.raises(
            ValueError,
            match="Cannot build /v1/completions prompt: missing text_column "
            "or prefix_column",
        ) as exc_info:
            TextCompletionsRequestHandler().format(
                GenerationRequest(columns=dict(_OTEL_COLUMNS))
            )

        assert "raw_messages_column" in str(exc_info.value)

    @pytest.mark.sanity
    def test_raw_messages_raises_responses(self):
        """
        Responses cannot build input from raw_messages_column.

        ## WRITTEN BY AI ##
        """
        with pytest.raises(
            ValueError,
            match="Cannot build /v1/responses input: missing text_column "
            "or media columns",
        ) as exc_info:
            ResponsesRequestHandler().format(
                GenerationRequest(columns=dict(_OTEL_COLUMNS))
            )

        assert "raw_messages_column" in str(exc_info.value)

    @pytest.mark.sanity
    def test_empty_columns_raises_chat(self):
        """
        Chat completions raise when messages cannot be built.

        ## WRITTEN BY AI ##
        """
        with pytest.raises(
            ValueError,
            match="Cannot build /v1/chat/completions messages",
        ):
            ChatCompletionsRequestHandler().format(GenerationRequest())

    @pytest.mark.sanity
    def test_empty_columns_raises_completions(self):
        """
        Text completions raise when prompt cannot be built.

        ## WRITTEN BY AI ##
        """
        with pytest.raises(
            ValueError,
            match="Cannot build /v1/completions prompt",
        ):
            TextCompletionsRequestHandler().format(GenerationRequest())

    @pytest.mark.smoke
    def test_injection_formats_without_raw_messages(self):
        """
        Tool injection builds messages from history, not raw_messages_column.

        ## WRITTEN BY AI ##
        """
        prior = GenerationRequest(
            columns={"text_column": ["ask"]},
            turn_type="client_tool_call",
        )
        prior_response = GenerationResponse(
            request_id="r1",
            request_args="{}",
            tool_calls=[
                ToolCall(
                    id="call_1",
                    function=ToolCallFunction(name="get_data", arguments="{}"),
                )
            ],
        )
        injection = GenerationRequest(
            columns={"tool_response_column": ['{"data": 42}']},
            turn_type="tool_response_injection",
        )

        result = ChatCompletionsRequestHandler().format(
            injection, history=[(prior, prior_response)]
        )

        tool_msgs = [m for m in result.body["messages"] if m.get("role") == "tool"]
        assert len(tool_msgs) == 1
        assert tool_msgs[0]["tool_call_id"] == "call_1"

    @pytest.mark.sanity
    def test_completions_extras_prompt_without_text_column(self):
        """
        Extras can supply prompt when dataset columns do not.

        ## WRITTEN BY AI ##
        """
        extras = GenerationRequestArguments(body={"prompt": "from extras"})
        result = TextCompletionsRequestHandler().format(
            GenerationRequest(), extras=extras
        )

        assert result.body["prompt"] == "from extras"


@pytest.mark.regression
def test_chat_stream_preserves_interleaved_partial_tool_arguments():
    """Preserve exact per-call arguments when a stream is compiled and resumed.

    ## WRITTEN BY AI ##
    """
    handler = ChatCompletionsRequestHandler()
    request = GenerationRequest(columns={"text_column": ["route this"]})
    arguments = handler.format(request)
    deltas = [
        {
            "index": 3,
            "id": "late",
            "function": {"name": "save", "arguments": '{"city":"'},
        },
        {
            "index": 1,
            "id": "early",
            "function": {"name": "count", "arguments": '{"n":'},
        },
        {"index": 3, "function": {"arguments": "Łódź"}},
    ]
    for delta in deltas:
        handler.add_streaming_line(
            "data: " + json.dumps({"choices": [{"delta": {"tool_calls": [delta]}}]})
        )

    partial = handler.compile_streaming(request, arguments)
    assert partial.tool_calls is not None
    assert [call.function.arguments for call in partial.tool_calls] == [
        '{"n":',
        '{"city":"Łódź',
    ]

    for delta in [
        {"index": 1, "function": {"arguments": "2}"}},
        {"index": 3, "function": {"arguments": '"}'}},
    ]:
        handler.add_streaming_line(
            "data: " + json.dumps({"choices": [{"delta": {"tool_calls": [delta]}}]})
        )
    response = handler.compile_streaming(request, arguments)
    assert response.tool_calls is not None
    assert [
        (call.id, call.function.name, call.function.arguments)
        for call in response.tool_calls
    ] == [
        ("early", "count", '{"n":2}'),
        ("late", "save", '{"city":"Łódź"}'),
    ]


@pytest.mark.regression
@pytest.mark.parametrize(
    ("final_arguments", "expected"),
    [
        (None, '{"city":"Łódź"}'),
        ({}, '{"city":"Łódź"}'),
        ({"arguments": '{"city":"Warsaw"}'}, '{"city":"Warsaw"}'),
        ({"arguments": ""}, ""),
    ],
)
def test_responses_stream_final_arguments_override_fragments(final_arguments, expected):
    """Preserve partial arguments and honor final arguments after resuming a stream.

    ## WRITTEN BY AI ##
    """
    handler = ResponsesRequestHandler()
    request = GenerationRequest(columns={"text_column": ["route this"]})
    arguments = handler.format(request)
    events = [
        {
            "type": "response.output_item.added",
            "output_index": 2,
            "item": {
                "type": "function_call",
                "call_id": "call_2",
                "name": "save",
                "arguments": '{"city":"',
            },
        },
        {
            "type": "response.function_call_arguments.delta",
            "output_index": 2,
            "delta": 'Łódź"}',
        },
    ]
    if final_arguments is not None:
        events.append(
            {
                "type": "response.function_call_arguments.done",
                "output_index": 2,
                **final_arguments,
            }
        )
    handler.add_streaming_line("data: " + json.dumps(events[0]))
    partial = handler.compile_streaming(request, arguments)
    assert partial.tool_calls is not None
    assert partial.tool_calls[0].function.arguments == '{"city":"'

    for event in events[1:]:
        handler.add_streaming_line("data: " + json.dumps(event))

    response = handler.compile_streaming(request, arguments)
    assert response.tool_calls is not None
    assert [
        (call.id, call.function.name, call.function.arguments)
        for call in response.tool_calls
    ] == [("call_2", "save", expected)]


class TestSpeechRequestHandler:
    """Regression coverage for generated speech requests and responses."""

    def test_format_combines_text_reference_audio_and_token_limit(self):
        """Build a voice-cloning request from the mapped audio columns.

        :return: None.
        ## WRITTEN BY AI ##
        """
        request = GenerationRequest(
            columns={
                "prefix_column": ["Prefix."],
                "text_column": ["Speak this."],
                "ref_text_column": ["Reference transcript."],
                "audio_column": [
                    {"audio": b"first", "format": "wav"},
                    {"audio": b"second", "format": "flac"},
                ],
            },
            output_metrics=UsageMetrics(text_tokens=20),
        )
        handler = SpeechRequestHandler()

        arguments = handler.format(
            request,
            model="tts-model",
            max_tokens=30,
            extras=GenerationRequestArguments(body={"voice": "test-voice"}),
        )

        assert arguments.body["model"] == "tts-model"
        assert arguments.body["input"] == "Prefix. Speak this."
        assert arguments.body["ref_text"] == "Reference transcript."
        assert arguments.body["ref_audio"] == [
            "data:audio/wav;base64,Zmlyc3Q=",
            "data:audio/flac;base64,c2Vjb25k",
        ]
        assert arguments.body["max_new_tokens"] == 20
        assert arguments.body["voice"] == "test-voice"

        fallback = handler.format(
            GenerationRequest(columns={"text_column": ["Speak."]}),
            max_tokens=30,
        )
        assert fallback.body["max_new_tokens"] == 30

        overridden = handler.format(
            request,
            extras=GenerationRequestArguments(body={"max_new_tokens": 40}),
        )
        assert overridden.body["max_new_tokens"] == 40

    def test_format_sends_single_reference_audio_as_string(self):
        """Use the endpoint's string shape when there is one reference clip.

        :return: None.
        ## WRITTEN BY AI ##
        """
        arguments = SpeechRequestHandler().format(
            GenerationRequest(
                columns={"audio_column": [{"audio": b"reference", "format": "wav"}]}
            )
        )

        assert arguments.body["ref_audio"] == "data:audio/wav;base64,cmVmZXJlbmNl"

    @pytest.mark.parametrize("audio_item", [{"audio": b""}, {"audio": "not-bytes"}, {}])
    def test_format_rejects_invalid_reference_audio(self, audio_item):
        """Reject reference audio items without non-empty byte payloads.

        :param audio_item: Reference audio item to validate.
        :return: None.
        ## WRITTEN BY AI ##
        """
        request = GenerationRequest(columns={"audio_column": [audio_item]})

        with pytest.raises(ValueError, match="Reference audio must contain"):
            SpeechRequestHandler().format(request)

    @pytest.mark.parametrize("reference_text", [["first", "second"], [4], [None]])
    def test_format_requires_one_string_reference_transcript(self, reference_text):
        """Require exactly one textual transcript for voice-cloning audio.

        :param reference_text: Reference transcript column values to validate.
        :return: None.
        ## WRITTEN BY AI ##
        """
        request = GenerationRequest(columns={"ref_text_column": reference_text})

        with pytest.raises(ValueError, match="one reference transcript"):
            SpeechRequestHandler().format(request)

    def test_format_rejects_multiturn_history(self, generation_request):
        """Reject conversation history for the single-turn speech endpoint.

        :param generation_request: Basic generation request fixture.
        :return: None.
        ## WRITTEN BY AI ##
        """
        previous_response = GenerationResponse(
            request_id=generation_request.request_id,
            request_args=None,
            text="previous",
        )

        with pytest.raises(ValueError, match="does not support multiturn"):
            SpeechRequestHandler().format(
                generation_request,
                history=[(generation_request, previous_response)],
            )

    def test_response_header_layout_rejects_invalid_or_changing_values(self):
        """Reject invalid PCM layout headers and changes during a response.

        :return: None.
        ## WRITTEN BY AI ##
        """
        with pytest.raises(ValueError, match="invalid audio sample_rate"):
            SpeechRequestHandler().set_response_headers({"X-Audio-Sample-Rate": "0"})

        handler = SpeechRequestHandler()
        handler.set_response_headers({"X-Audio-Sample-Rate": "16000"})
        with pytest.raises(ValueError, match="audio sample_rate changed"):
            handler.set_response_headers({"X-Audio-Sample-Rate": "24000"})

    @pytest.mark.parametrize("audio_format", ["pcm", "wav"])
    def test_raw_chunks_are_not_duplicated(self, generation_request, audio_format):
        """Preserve streamed bytes once and exclude WAV headers from frames.

        :param generation_request: Basic generation request fixture.
        :param audio_format: Raw response format under test.
        :return: None.
        ## WRITTEN BY AI ##
        """
        pcm = mock_pcm16(sample_rate=16000, seconds=0.4)
        payload = mock_wav(pcm, sample_rate=16000) if audio_format == "wav" else pcm
        handler = SpeechRequestHandler()
        arguments = handler.format(
            generation_request,
            extras=GenerationRequestArguments(
                body={"response_format": audio_format, "stream_format": "audio"}
            ),
        )
        handler.set_response_headers(
            {"X-Audio-Sample-Rate": "16000", "X-Audio-Channels": "1"}
        )
        chunks = [payload[:44], payload[44:]] if audio_format == "wav" else [payload]

        for index, chunk in enumerate(chunks):
            handler.set_streaming_arrival_time(float(index))
            assert handler.add_streaming_chunk(chunk) == 0
            if audio_format == "wav" and index == 0:
                assert not handler.last_iteration_had_audio

        handler.mark_stream_complete()
        result = handler.compile_streaming(generation_request, arguments)
        handler.post_validation(result)

        assert arguments.stream is True
        assert handler.raw_streaming is True
        assert result.output_media[0]["data"] == payload
        assert result.output_metrics.audio_samples == 6400
        assert result.output_metrics.audio_seconds == pytest.approx(0.4)
        assert len(handler.streaming_audio_chunks) == len(
            handler.streaming_audio_arrivals
        )

    def test_streaming_wav_accepts_omni_unknown_length_header(
        self,
        generation_request,
    ):
        """Accept Omni's unknown-length WAV sizes on a stream.

        :param generation_request: Basic generation request fixture.
        :return: None.
        ## WRITTEN BY AI ##
        """
        pcm = mock_pcm16(sample_rate=16000, seconds=0.0625)
        wav_header = bytearray(mock_wav(b"", sample_rate=16000))
        wav_header[4:8] = (0xFFFFFFFF).to_bytes(4, "little")
        wav_header[40:44] = (0xFFFFFFFF).to_bytes(4, "little")

        handler = SpeechRequestHandler()
        arguments = handler.format(
            generation_request,
            extras=GenerationRequestArguments(
                body={"response_format": "wav", "stream_format": "audio"}
            ),
        )
        handler.set_response_headers(
            {"X-Audio-Sample-Rate": "16000", "X-Audio-Channels": "1"}
        )
        handler.add_streaming_chunk(bytes(wav_header))
        handler.add_streaming_chunk(pcm)
        handler.mark_stream_complete()

        result = handler.compile_streaming(generation_request, arguments)
        handler.post_validation(result)

        assert result.output_metrics.audio_samples == 1000
        assert result.output_metrics.audio_seconds == pytest.approx(1000 / 16000)

    @pytest.mark.parametrize("audio_format", ["mp3", "flac"])
    def test_encoded_stream_chunks_are_retained_without_pcm_ttfp(
        self, generation_request, audio_format
    ):
        """Retain encoded chunks without interpreting them as PCM frames.

        :param generation_request: Basic generation request fixture.
        :param audio_format: Encoded format outside the PCM/WAV streaming contract.
        :return: None.
        ## WRITTEN BY AI ##
        """
        handler = SpeechRequestHandler()
        handler.format(
            generation_request,
            audio_output_channels=1,
            extras=GenerationRequestArguments(
                body={
                    "response_format": audio_format,
                    "stream_format": "audio",
                }
            ),
        )
        payload = b"encoded audio packet"
        handler.set_streaming_arrival_time(1.0)

        assert handler.add_streaming_chunk(payload) == 0
        assert handler.streaming_audio_chunks == [payload]
        assert handler.streaming_audio_arrivals == [1.0]
        assert not handler.last_iteration_had_audio

    @pytest.mark.regression
    @pytest.mark.parametrize("terminal", [False, True])
    def test_speech_sse_requires_terminal_event(self, generation_request, terminal):
        """Require speech.audio.done before accepting an SSE response.

        :param generation_request: Basic generation request fixture.
        :param terminal: Whether a speech completion event is present.
        :return: None.
        ## WRITTEN BY AI ##
        """
        handler = SpeechRequestHandler()
        arguments = handler.format(
            generation_request,
            extras=GenerationRequestArguments(
                body={"response_format": "pcm", "stream_format": "sse"}
            ),
        )
        handler.set_streaming_arrival_time(1.0)
        handler.add_streaming_line(
            "data: "
            + json.dumps(
                {
                    "type": "speech.audio.delta",
                    "audio": base64.b64encode(b"\x00\x00" * 100).decode("ascii"),
                    "response_format": "pcm",
                    "sample_rate": 1000,
                    "channels": 1,
                }
            )
        )
        if terminal:
            handler.add_streaming_line(
                "data: "
                + json.dumps(
                    {
                        "type": "speech.audio.done",
                        "usage": {
                            "input_token_details": {
                                "text_tokens": 3,
                                "audio_tokens": 4,
                            },
                            "output_tokens": 2,
                        },
                    }
                )
            )

        handler.mark_stream_complete()
        result = handler.compile_streaming(generation_request, arguments)
        if terminal:
            handler.post_validation(result)
            assert result.output_metrics.audio_seconds == pytest.approx(0.1)
            assert result.input_metrics.text_tokens == 3
            assert result.input_metrics.audio_tokens == 4
            assert result.output_metrics.audio_tokens == 2
        else:
            with pytest.raises(ValueError, match="before speech.audio.done"):
                handler.post_validation(result)

    def test_speech_sse_rejects_invalid_base64(self, generation_request):
        """Reject malformed base64 in a speech audio delta.

        :param generation_request: Basic generation request fixture.
        :return: None.
        ## WRITTEN BY AI ##
        """
        handler = SpeechRequestHandler()
        handler.format(generation_request)

        with pytest.raises(ValueError, match="invalid speech audio delta"):
            handler.add_streaming_line(
                'data: {"type":"speech.audio.delta","audio":"%%%"}'
            )

    def test_speech_sse_error_event_raises(self):
        """Surface the endpoint's explicit speech.audio.error event.

        :return: None.
        ## WRITTEN BY AI ##
        """
        handler = SpeechRequestHandler()

        with pytest.raises(ValueError, match="Streaming speech response returned"):
            handler.add_streaming_line(
                'data: {"type":"speech.audio.error","error":{"message":"failed"}}'
            )

    def test_speech_generic_sse_error_still_raises(self):
        """Surface generic SSE error payloads for speech responses.

        :return: None.
        ## WRITTEN BY AI ##
        """
        handler = SpeechRequestHandler()

        with pytest.raises(
            ValueError, match="Streaming response returned an error: failed"
        ):
            handler.add_streaming_line('data: {"error":{"message":"failed"}}')

    @pytest.mark.parametrize(
        "output_media", [None, [], [{"modality": "audio", "data": b""}]]
    )
    def test_post_validation_rejects_empty_audio(self, output_media):
        """Reject responses that contain no usable generated audio bytes.

        :param output_media: Audio response media value being validated.
        :return: None.
        ## WRITTEN BY AI ##
        """
        response = GenerationResponse(
            request_id="empty-audio",
            request_args=None,
            output_media=output_media,
        )

        with pytest.raises(ValueError, match="empty audio payload"):
            SpeechRequestHandler().post_validation(response)

    @pytest.mark.sanity
    def test_speech_response_does_not_count_requested_text_limit_as_output(self):
        """Keep the TTS token limit out of measured audio output statistics.

        :param self: Current test class instance.
        :return: None.
        """
        request = GenerationRequest(
            columns={"text_column": ["Speak."]},
            output_metrics=UsageMetrics(text_tokens=100),
        )
        handler = SpeechRequestHandler()
        arguments = handler.format(
            request,
            extras=GenerationRequestArguments(body={"response_format": "pcm"}),
        )

        # SpeechRequestHandler uses this as a generation limit.
        assert arguments.body["max_new_tokens"] == 100

        handler.set_response_headers(
            {"X-Audio-Sample-Rate": "16000", "X-Audio-Channels": "1"}
        )
        pcm = b"\x00\x00" * 1600
        response = handler.compile_non_streaming(request, arguments, pcm)
        handler.post_validation(response)

        info = RequestInfo(
            request_id=request.request_id,
            status="completed",
            timings=RequestTimings(
                request_start=10.0,
                request_end=10.2,
                resolve_end=10.2,
            ),
        )
        stats = response.compile_stats(request, info)

        assert response.use_request_output_metrics is False
        assert stats.output_media == response.output_media
        assert stats.output_metrics.text_tokens is None
        assert stats.output_tokens is None
        assert stats.time_per_output_token_ms is None
        assert stats.inter_token_latency_ms is None
        assert stats.output_metrics.audio_samples == 1600
        assert stats.output_metrics.audio_seconds == pytest.approx(0.1)
        assert stats.audio_rtf == pytest.approx(2.0)

    @pytest.mark.smoke
    def test_non_streaming_pcm_uses_server_layout_and_usage_headers(
        self, generation_request
    ):
        """Prefer returned PCM layout and preserve server token usage.

        :param generation_request: Basic generation request fixture.
        :return: None.
        ## WRITTEN BY AI ##
        """
        handler = SpeechRequestHandler()
        arguments = handler.format(
            generation_request,
            audio_output_sample_rate=16000,
            audio_output_channels=1,
            extras=GenerationRequestArguments(body={"response_format": "pcm"}),
        )
        handler.set_response_headers(
            {
                "X-Audio-Sample-Rate": "24000",
                "X-Audio-Channels": "2",
                "X-Vllm-Omni-Input-Text-Tokens": "7",
                "X-Vllm-Omni-Input-Audio-Tokens": "11",
                "X-Vllm-Omni-Output-Tokens": "13",
            }
        )

        result = handler.compile_non_streaming(
            generation_request, arguments, b"\x00" * 9600
        )

        assert result.output_metrics.audio_samples == 2400
        assert result.output_metrics.audio_seconds == pytest.approx(0.1)
        assert result.output_metrics.audio_bytes == 9600
        assert result.output_metrics.audio_tokens == 13
        assert result.input_metrics.text_tokens == 7
        assert result.input_metrics.audio_tokens == 11
        assert result.use_request_output_metrics is False

    def test_non_streaming_pcm_uses_configured_layout_without_headers(
        self, generation_request
    ):
        """Measure headerless PCM from the configured sample-rate and channels.

        :param generation_request: Basic generation request fixture.
        :return: None.
        ## WRITTEN BY AI ##
        """
        handler = SpeechRequestHandler()
        arguments = handler.format(
            generation_request,
            audio_output_sample_rate=24000,
            audio_output_channels=1,
            extras=GenerationRequestArguments(body={"response_format": "pcm"}),
        )

        result = handler.compile_non_streaming(
            generation_request,
            arguments,
            b"\x00\x00" * 2400,
        )
        handler.post_validation(result)

        assert result.output_media[0]["data"] == b"\x00\x00" * 2400
        assert result.output_media[0]["format"] == "pcm"
        assert result.output_metrics.audio_bytes == 4800
        assert result.output_metrics.audio_samples == 2400
        assert result.output_metrics.audio_seconds == pytest.approx(0.1)

    def test_non_streaming_pcm_without_layout_preserves_audio(self, generation_request):
        """Keep non-streaming PCM when no layout metadata or hints are available.

        :param generation_request: Basic generation request fixture.
        :return: None.
        ## WRITTEN BY AI ##
        """
        handler = SpeechRequestHandler()
        arguments = handler.format(
            generation_request,
            extras=GenerationRequestArguments(body={"response_format": "pcm"}),
        )
        payload = b"\x00\x00" * 100

        with (
            patch(
                "guidellm.backends.openai.request_handlers.decode_audio_with_metadata"
            ) as decode_audio,
            patch(
                "guidellm.backends.openai.request_handlers.logger.warning"
            ) as warning,
        ):
            result = handler.compile_non_streaming(
                generation_request, arguments, payload
            )
        handler.post_validation(result)

        decode_audio.assert_not_called()
        warning.assert_called_once()
        assert "leaving sample count and duration unknown" in str(
            warning.call_args.args[0]
        )
        assert result.output_media[0]["data"] == payload
        assert result.output_metrics.audio_bytes == len(payload)
        assert result.output_metrics.audio_samples is None
        assert result.output_metrics.audio_seconds is None

    def test_non_streaming_wav_uses_embedded_layout(self, generation_request):
        """Read WAV sample rate and frames directly from its container header.

        :param generation_request: Basic generation request fixture.
        :return: None.
        ## WRITTEN BY AI ##
        """
        audio = mock_wav(mock_pcm16(sample_rate=24000, seconds=0.25), sample_rate=24000)
        handler = SpeechRequestHandler()
        arguments = handler.format(
            generation_request,
            extras=GenerationRequestArguments(body={"response_format": "wav"}),
        )

        result = handler.compile_non_streaming(generation_request, arguments, audio)

        assert result.output_media[0]["data"] == audio
        assert result.output_metrics.audio_samples == 6000
        assert result.output_metrics.audio_seconds == pytest.approx(0.25)

    @pytest.mark.regression
    def test_non_streaming_wav_ignores_trailing_junk_chunk(self, generation_request):
        """Exclude a trailing JUNK chunk from WAV audio frames.

        :param generation_request: Basic generation request fixture.
        :return: None.
        ## WRITTEN BY AI ##
        """
        pcm = mock_pcm16(sample_rate=16000, seconds=0.0625)
        audio = bytearray(mock_wav(pcm, sample_rate=16000))
        junk_payload = b"metadata"
        audio.extend(b"JUNK" + len(junk_payload).to_bytes(4, "little") + junk_payload)
        audio[4:8] = (len(audio) - 8).to_bytes(4, "little")

        handler = SpeechRequestHandler()
        arguments = handler.format(
            generation_request,
            extras=GenerationRequestArguments(body={"response_format": "wav"}),
        )

        result = handler.compile_non_streaming(
            generation_request,
            arguments,
            bytes(audio),
        )

        assert result.output_metrics.audio_samples == 1000
        assert result.output_metrics.audio_seconds == pytest.approx(1000 / 16000)

    @pytest.mark.regression
    def test_non_streaming_wav_rejects_truncated_data_chunk(self, generation_request):
        """Reject a WAV whose declared audio data is truncated.

        :param generation_request: Basic generation request fixture.
        :return: None.
        ## WRITTEN BY AI ##
        """
        pcm = mock_pcm16(sample_rate=16000, seconds=0.0625)
        complete_audio = mock_wav(pcm, sample_rate=16000)
        truncated_audio = complete_audio[: 44 + len(pcm) // 2]

        handler = SpeechRequestHandler()
        arguments = handler.format(
            generation_request,
            extras=GenerationRequestArguments(body={"response_format": "wav"}),
        )

        with pytest.raises(ValueError, match="truncated WAV data chunk"):
            handler.compile_non_streaming(
                generation_request,
                arguments,
                truncated_audio,
            )

    @pytest.mark.asyncio
    @pytest.mark.sanity
    @pytest.mark.parametrize("audio_format", ["wav", "mp3", "flac", "opus"])
    async def test_non_pcm_response_formats_use_container_decoder(
        self, generation_request, audio_format
    ):
        """Decode supported non-streaming containers and retain their original bytes.

        :param generation_request: Basic generation request fixture.
        :param audio_format: Documented encoded speech response format.
        :return: None.
        ## WRITTEN BY AI ##
        """
        handler = SpeechRequestHandler()
        arguments = handler.format(
            generation_request,
            extras=GenerationRequestArguments(body={"response_format": audio_format}),
        )
        payload = b"encoded response bytes"
        decoded_samples = MagicMock()
        decoded_samples.shape = (1, 2400)

        with patch(
            "guidellm.backends.openai.request_handlers.decode_audio_with_metadata",
            return_value=(decoded_samples, 24000, 0.1),
        ) as decode_audio:
            result = await handler.compile_non_streaming_async(
                generation_request,
                arguments,
                payload,
            )

        decode_audio.assert_called_once_with(payload)
        handler.post_validation(result)
        assert result.output_media[0]["data"] == payload
        assert result.output_media[0]["format"] == audio_format
        assert result.output_metrics.audio_samples == 2400
        assert result.output_metrics.audio_seconds == pytest.approx(0.1)

    @pytest.mark.parametrize("stream_format", ["audio", "sse"])
    def test_completed_pcm_stream_without_layout_preserves_audio(
        self, generation_request, stream_format
    ):
        """Keep completed streamed PCM when the server omits layout metadata.

        :param generation_request: Basic generation request fixture.
        :param stream_format: Raw-byte or SSE speech streaming mode.
        :return: None.
        ## WRITTEN BY AI ##
        """
        handler = SpeechRequestHandler()
        arguments = handler.format(
            generation_request,
            extras=GenerationRequestArguments(
                body={"response_format": "pcm", "stream_format": stream_format}
            ),
        )
        payload = b"\x00\x00" * 100

        if stream_format == "audio":
            handler.add_streaming_chunk(payload)
            handler.mark_stream_complete()
        else:
            delta = {
                "type": "speech.audio.delta",
                "audio": base64.b64encode(payload).decode("ascii"),
                "response_format": "pcm",
            }
            handler.add_streaming_line("data: " + json.dumps(delta))
            handler.add_streaming_line('data: {"type":"speech.audio.done","usage":{}}')

        with (
            patch(
                "guidellm.backends.openai.request_handlers.decode_audio_with_metadata"
            ) as decode_audio,
            patch(
                "guidellm.backends.openai.request_handlers.logger.warning"
            ) as warning,
        ):
            result = handler.compile_streaming(generation_request, arguments)
        handler.post_validation(result)

        decode_audio.assert_not_called()
        warning.assert_called_once()
        assert "leaving sample count and duration unknown" in str(
            warning.call_args.args[0]
        )
        assert result.output_media[0]["data"] == payload
        assert result.output_metrics.audio_bytes == len(payload)
        assert result.output_metrics.audio_samples is None
        assert result.output_metrics.audio_seconds is None

    @pytest.mark.asyncio
    async def test_decode_failure_is_not_swallowed(self, generation_request):
        """Surface a decoder error for a completed encoded response.

        :param generation_request: Basic generation request fixture.
        :return: None.
        ## WRITTEN BY AI ##
        """
        handler = SpeechRequestHandler()
        arguments = handler.format(
            generation_request,
            extras=GenerationRequestArguments(body={"response_format": "wav"}),
        )

        with (
            patch(
                "guidellm.backends.openai.request_handlers.decode_audio_with_metadata",
                side_effect=ValueError("invalid container"),
            ),
            pytest.raises(ValueError, match="audio decoding failed"),
        ):
            await handler.compile_non_streaming_async(
                generation_request, arguments, b"X" * 44
            )

    @pytest.mark.parametrize(
        ("payload", "channels", "message"),
        [
            (b"\x00", None, "incomplete PCM16 sample"),
            (b"\x00\x00", 2, "incomplete PCM16 frame"),
        ],
    )
    def test_incomplete_pcm16_sample_or_frame_is_rejected(
        self,
        generation_request,
        payload,
        channels,
        message,
    ):
        """Reject PCM16 data that ends inside a sample or known channel frame.

        :param generation_request: Basic generation request fixture.
        :param payload: PCM bytes ending before a complete sample or frame.
        :param channels: Known channel count, or None when it is unavailable.
        :param message: Expected validation error text.
        :return: None.
        ## WRITTEN BY AI ##
        """
        handler = SpeechRequestHandler()
        format_kwargs = {"audio_output_sample_rate": 24000}
        if channels is not None:
            format_kwargs["audio_output_channels"] = channels
        arguments = handler.format(
            generation_request,
            extras=GenerationRequestArguments(body={"response_format": "pcm"}),
            **format_kwargs,
        )

        with pytest.raises(ValueError, match=message):
            handler.compile_non_streaming(generation_request, arguments, payload)

    @pytest.mark.regression
    def test_split_pcm_sample_starts_continuity_when_frame_is_complete(
        self,
        generation_request,
    ):
        """Start playback timing when a split PCM sample becomes playable.

        :param generation_request: Basic generation request fixture.
        :return: None.
        """
        handler = SpeechRequestHandler()
        arguments = handler.format(
            generation_request,
            extras=GenerationRequestArguments(
                body={"response_format": "pcm", "stream_format": "audio"}
            ),
            audio_output_sample_rate=16000,
            audio_output_channels=1,
        )

        handler.set_streaming_arrival_time(0.0)
        handler.add_streaming_chunk(b"\x00")
        assert handler.last_iteration_had_audio is False

        handler.set_streaming_arrival_time(1.0)
        handler.add_streaming_chunk(b"\x00")
        assert handler.last_iteration_had_audio is True

        handler.mark_stream_complete()
        result = handler.compile_streaming(generation_request, arguments)
        handler.post_validation(result)

        assert result.output_metrics.audio_samples == 1
        assert result.output_metrics.audio_seconds == pytest.approx(1 / 16000)
        assert result.output_metrics.audio_underrun_seconds == 0
        assert result.output_metrics.audio_continuity_ok == 1

    def test_raw_pcm_without_layout_keeps_duration_unknown(self, generation_request):
        """Leave frame count and duration unset until PCM layout is available.

        :param generation_request: Basic generation request fixture.
        :return: None.
        ## WRITTEN BY AI ##
        """
        handler = SpeechRequestHandler()
        arguments = handler.format(
            generation_request,
            extras=GenerationRequestArguments(
                body={"response_format": "pcm", "stream_format": "audio"}
            ),
        )
        handler.add_streaming_chunk(b"\x00\x00" * 10)

        result = handler.compile_streaming(generation_request, arguments)

        assert result.output_metrics.audio_samples is None
        assert result.output_metrics.audio_seconds is None


class TestChatAudioOutput:
    """Regression coverage for audio emitted by chat completions."""

    def test_non_streaming_audio_is_collected_from_single_choice(
        self, generation_request
    ):
        """Collect text and audio fields from one chat completion choice.

        :param generation_request: Basic generation request fixture.
        :return: None.
        ## WRITTEN BY AI ##
        """
        audio = mock_wav(mock_pcm16(sample_rate=16000, seconds=0.1))
        response = {
            "id": "chat-audio",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "Hello.",
                        "audio": {
                            "id": "audio-1",
                            "data": base64.b64encode(audio).decode("ascii"),
                            "transcript": "",
                        },
                    },
                    "audio_metadata": {
                        "format": "wav",
                        "sample_rate_hz": 16000,
                        "frame_count": 1600,
                        "channels": 1,
                    },
                }
            ],
            "usage": {
                "prompt_tokens": 4,
                "completion_tokens": 2,
                "total_tokens": 6,
            },
        }

        result = ChatCompletionsRequestHandler().compile_non_streaming(
            generation_request, GenerationRequestArguments(), response
        )

        assert result.text == "Hello."
        assert result.output_media is not None
        assert len(result.output_media) == 1
        assert result.output_media[0]["data"] == audio
        assert result.output_media[0]["choice_index"] == 0
        assert result.output_metrics.audio_samples == 1600
        assert result.output_metrics.audio_seconds == pytest.approx(0.1)
        assert result.output_metrics.audio_bytes == len(audio)
        assert result.use_request_output_metrics is True

    @pytest.mark.regression
    def test_chat_wav_rejects_truncated_data_chunk_with_metadata(
        self,
        generation_request,
    ):
        """Reject truncated chat WAV even when audio metadata is present.

        :param generation_request: Basic generation request fixture.
        :return: None.
        ## WRITTEN BY AI ##
        """
        pcm = mock_pcm16(sample_rate=16000, seconds=0.0625)
        complete_audio = mock_wav(pcm, sample_rate=16000)
        truncated_audio = complete_audio[: 44 + len(pcm) // 2]
        response = {
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "audio": {
                            "id": "audio-1",
                            "data": base64.b64encode(truncated_audio).decode("ascii"),
                            "format": "wav",
                        },
                    },
                    "audio_metadata": {
                        "format": "wav",
                        "sample_rate_hz": 16000,
                        "frame_count": 1000,
                        "channels": 1,
                    },
                }
            ],
            "usage": {},
        }

        with pytest.raises(ValueError, match="truncated WAV data chunk"):
            ChatCompletionsRequestHandler().compile_non_streaming(
                generation_request,
                GenerationRequestArguments(),
                response,
            )

    @pytest.mark.regression
    def test_audio_only_response_does_not_report_text_tokens(self, generation_request):
        """Do not treat audio-only chat completion usage as output text.

        :param generation_request: Basic generation request fixture.
        :return: None.
        ## WRITTEN BY AI ##
        """
        audio = mock_wav(mock_pcm16(sample_rate=16000, seconds=0.1))
        result = ChatCompletionsRequestHandler().compile_non_streaming(
            generation_request,
            GenerationRequestArguments(),
            {
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "audio": {
                                "data": base64.b64encode(audio).decode("ascii"),
                                "transcript": "",
                            },
                        },
                        "audio_metadata": {
                            "format": "wav",
                            "sample_rate_hz": 16000,
                            "frame_count": 1600,
                            "channels": 1,
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 4,
                    "completion_tokens": 2,
                    "total_tokens": 6,
                },
            },
        )

        assert result.text is None
        assert result.use_request_output_metrics is False
        assert result.output_metrics.text_tokens is None
        assert result.output_media[0]["data"] == audio

    def test_chat_packets_are_measured_without_joining_containers(self):
        """Sum independent WAV packets while preserving their valid headers.

        :return: None.
        ## WRITTEN BY AI ##
        """
        handler = ChatCompletionsRequestHandler()
        pcm = mock_pcm16(sample_rate=16000, seconds=0.1)
        packets = [
            {
                "modality": "audio",
                "data": mock_wav(pcm, sample_rate=16000),
                "format": "wav",
            }
            for _ in range(2)
        ]
        metrics = UsageMetrics()

        handler._augment_media_output_metrics(metrics, packets)

        assert metrics.audio_samples == 3200
        assert metrics.audio_seconds == pytest.approx(0.2)
        assert metrics.audio_bytes == sum(len(packet["data"]) for packet in packets)
        assert all(packet["data"].startswith(b"RIFF") for packet in packets)

    def test_chat_compressed_packet_uses_its_own_bytes(self):
        """Decode compressed packet bytes when metadata is unavailable.

        :return: None.
        ## WRITTEN BY AI ##
        """
        decoded = MagicMock()
        decoded.shape = (1, 2400)
        decoded.ndim = 2
        metrics = UsageMetrics()

        with patch(
            "guidellm.backends.openai.request_handlers.decode_audio_with_metadata",
            return_value=(decoded, 24000, 0.1),
        ) as decode:
            ChatCompletionsRequestHandler()._augment_media_output_metrics(
                metrics,
                [{"modality": "audio", "data": b"encoded-packet", "format": "flac"}],
            )

        decode.assert_called_once_with(b"encoded-packet")
        assert metrics.audio_samples == 2400
        assert metrics.audio_seconds == pytest.approx(0.1)

    @pytest.mark.regression
    def test_audio_usage_details_are_not_double_counted(self):
        """Separate input audio tokens from the total prompt count once.

        :return: None.
        ## WRITTEN BY AI ##
        """
        handler = ChatCompletionsRequestHandler()
        for details in (
            {"multimodal_tokens": {"audio": 60}},
            {"audio_tokens": 60},
            {"prompt_tokens": 40, "audio_tokens": 60},
        ):
            input_metrics, output_metrics = handler.extract_metrics(
                {"prompt_tokens": 100, "prompt_tokens_details": details}, "answer"
            )
            assert input_metrics.text_tokens == 40
            assert input_metrics.audio_tokens == 60
            assert input_metrics.total_tokens == 100
            assert output_metrics.text_tokens == 0

        input_metrics, output_metrics = AudioRequestHandler().extract_metrics(
            {"seconds": 3}, "transcribed words"
        )
        assert input_metrics.audio_seconds == 3
        assert input_metrics.audio_tokens is None
        assert output_metrics.text_tokens is None

    @pytest.mark.parametrize("transcript", [None, "Spoken response."])
    def test_audio_only_history_can_be_replayed(self, transcript):
        """Replay generated audio from transcript text or its encoded bytes.

        :param transcript: Optional transcript for the generated audio.
        :return: None.
        ## WRITTEN BY AI ##
        """
        handler = ChatCompletionsRequestHandler()
        request = GenerationRequest(columns={"text_column": ["Speak."]})
        audio = mock_wav(mock_pcm16())
        response = GenerationResponse(
            request_id=request.request_id,
            request_args=None,
            output_media=[
                {
                    "modality": "audio",
                    "data": audio,
                    "format": "wav",
                    "transcript": transcript,
                }
            ],
        )

        messages = handler._build_turn_messages(request, response, None)
        assistant = messages[-1]

        assert assistant["role"] == "assistant"
        if transcript is not None:
            assert assistant["content"] == transcript
        else:
            audio_part = assistant["content"][0]
            assert audio_part["type"] == "input_audio"
            assert base64.b64decode(audio_part["input_audio"]["data"]) == audio

    def test_audio_delta_does_not_increment_text_token_iterations(self):
        """Keep audio deltas distinct from text token timing.

        :return: None.
        ## WRITTEN BY AI ##
        """
        handler = ChatCompletionsRequestHandler()
        encoded = base64.b64encode(mock_wav(mock_pcm16())).decode("ascii")

        assert (
            handler.add_streaming_line(
                "data: "
                + json.dumps(
                    {
                        "modality": "audio",
                        "choices": [{"index": 0, "delta": {"content": encoded}}],
                    }
                )
            )
            == 0
        )
        assert handler.last_iteration_had_audio
        assert (
            handler.add_streaming_line(
                'data: {"choices":[{"index":0,"delta":{"content":"Text"}}]}'
            )
            == 1
        )
        assert not handler.last_iteration_had_audio
        assert handler.last_iteration_had_content

    def test_dedicated_delta_audio_object_is_parsed(self):
        """Parse audio carried in the dedicated chat delta.audio field.

        :return: None.
        ## WRITTEN BY AI ##
        """
        handler = ChatCompletionsRequestHandler()
        audio = mock_wav(mock_pcm16(sample_rate=16000, seconds=0.1))
        event = {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "audio": {
                            "id": "delta-audio",
                            "data": base64.b64encode(audio).decode("ascii"),
                            "transcript": "Speak.",
                        }
                    },
                    "audio_metadata": {
                        "format": "wav",
                        "sample_rate_hz": 16000,
                        "frame_count": 1600,
                        "channels": 1,
                    },
                }
            ]
        }

        assert handler.add_streaming_line("data: " + json.dumps(event)) == 0
        assert handler.last_iteration_had_audio
        handler.mark_stream_complete()
        result = handler.compile_streaming(
            GenerationRequest(columns={"text_column": ["Speak."]}),
            GenerationRequestArguments(),
        )

        assert result.output_media[0]["id"] == "delta-audio"
        assert result.output_media[0]["data"] == audio
        assert result.output_media[0]["transcript"] == "Speak."
        assert result.output_metrics.audio_seconds == pytest.approx(0.1)

    def test_metadata_only_delta_audio_is_ignored_without_modality(self):
        """Ignore an ID/expiry-only audio update without raising.

        :return: None.
        ## WRITTEN BY AI ##
        """
        handler = ChatCompletionsRequestHandler()
        event = {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "audio": {
                            "id": "delta-audio",
                            "expires_at": 1_700_000_000,
                        }
                    },
                }
            ]
        }

        assert handler.add_streaming_line("data: " + json.dumps(event)) == 0
        assert handler.streaming_media_packets == []

    def test_transcript_only_delta_audio_is_preserved(self):
        """Preserve transcript-only audio deltas and attach them to audio output.

        :return: None.
        ## WRITTEN BY AI ##
        """
        handler = ChatCompletionsRequestHandler()
        request = GenerationRequest(columns={"text_column": ["Prompt."]})
        arguments = GenerationRequestArguments()
        packet_one = mock_wav(mock_pcm16(sample_rate=16000, seconds=0.1))
        packet_two = mock_wav(mock_pcm16(sample_rate=16000, seconds=0.1))
        encoded_one = base64.b64encode(packet_one).decode("ascii")
        encoded_two = base64.b64encode(packet_two).decode("ascii")
        audio_metadata = {
            "format": "wav",
            "sample_rate_hz": 16000,
            "frame_count": 1600,
            "channels": 1,
        }
        events = [
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "audio": {
                                "id": "delta-audio",
                                "transcript": "Speak ",
                            }
                        },
                    }
                ]
            },
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {"audio": {"transcript": "now."}},
                    }
                ]
            },
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {"audio": {"data": encoded_one}},
                        "audio_metadata": audio_metadata,
                    }
                ]
            },
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {"audio": {"data": encoded_two}},
                        "audio_metadata": audio_metadata,
                    }
                ]
            },
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "audio": {
                                "id": "delta-audio",
                                "expires_at": 1_700_000_000,
                            }
                        },
                    }
                ]
            },
        ]

        for event in events:
            assert handler.add_streaming_line("data: " + json.dumps(event)) == 0

        handler.mark_stream_complete()
        response = handler.compile_streaming(request, arguments)

        assert response.text is None
        assert len(response.output_media) == 2
        assert response.output_media[0]["data"] == packet_one
        assert response.output_media[1]["data"] == packet_two
        assert response.output_media[0]["id"] == "delta-audio"
        assert response.output_media[0]["expires_at"] == 1_700_000_000
        assert response.output_media[0]["transcript"] == "Speak now."
        assert response.output_media[1].get("transcript") is None

        messages = handler._build_turn_messages(request, response, None)
        assert messages[-1]["content"] == "Speak now."

    def test_transcript_only_stream_without_audio_uses_response_text(self):
        """Use transcript deltas as response text when no audio packet arrives.

        :return: None.
        ## WRITTEN BY AI ##
        """
        handler = ChatCompletionsRequestHandler()
        request = GenerationRequest(columns={"text_column": ["Prompt."]})
        arguments = GenerationRequestArguments()
        events = [
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {"audio": {"transcript": "Speak "}},
                    }
                ]
            },
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {"audio": {"transcript": "now."}},
                    }
                ]
            },
        ]

        for event in events:
            assert handler.add_streaming_line("data: " + json.dumps(event)) == 0

        handler.mark_stream_complete()
        response = handler.compile_streaming(request, arguments)

        assert response.text == "Speak now."
        assert response.output_media is None

    def test_transcript_only_delta_does_not_duplicate_existing_text(self):
        """Keep ordinary streamed text when the audio transcript repeats it.

        :return: None.
        ## WRITTEN BY AI ##
        """
        handler = ChatCompletionsRequestHandler()
        request = GenerationRequest(columns={"text_column": ["Prompt."]})
        arguments = GenerationRequestArguments()
        events = [
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": "Speak now."},
                    }
                ]
            },
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {"audio": {"transcript": "Speak now."}},
                    }
                ]
            },
        ]

        assert handler.add_streaming_line("data: " + json.dumps(events[0])) == 1
        assert handler.add_streaming_line("data: " + json.dumps(events[1])) == 0

        handler.mark_stream_complete()
        response = handler.compile_streaming(request, arguments)

        assert response.text == "Speak now."
        assert response.output_media is None

    @pytest.mark.sanity
    def test_streamed_multimodal_from_single_choice_preserves_audio_metrics(self):
        """Collect streamed text and audio from the same chat choice.

        :return: None.
        ## WRITTEN BY AI ##
        """
        handler = ChatCompletionsRequestHandler()
        request = GenerationRequest(columns={"text_column": ["Prompt."]})
        arguments = GenerationRequestArguments()
        audio = mock_wav(mock_pcm16(sample_rate=16000, seconds=0.1))
        encoded_audio = base64.b64encode(audio).decode("ascii")
        audio_metadata = {
            "format": "wav",
            "sample_rate_hz": 16000,
            "frame_count": 1600,
            "channels": 1,
        }
        sse_payloads = [
            {
                "modality": "text",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": "Hello."},
                    }
                ],
            },
            {
                "modality": "audio",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": encoded_audio},
                        "audio_metadata": audio_metadata,
                    }
                ],
            },
        ]

        assert handler.add_streaming_line("data: " + json.dumps(sse_payloads[0])) == 1
        assert handler.add_streaming_line("data: " + json.dumps(sse_payloads[1])) == 0

        handler.mark_stream_complete()
        response = handler.compile_streaming(request, arguments)

        assert response.text == "Hello."
        assert response.output_media is not None
        assert len(response.output_media) == 1
        assert response.output_media[0]["data"] == audio
        assert response.output_media[0]["choice_index"] == 0
        assert response.output_metrics.audio_samples == 1600
        assert response.output_metrics.audio_seconds == pytest.approx(0.1)
        assert response.output_metrics.audio_bytes == len(audio)

    def test_streamed_audio_continuity_uses_packet_arrivals(self):
        """Measure playback continuity from ordered streamed packet timestamps.

        :return: None.
        ## WRITTEN BY AI ##
        """
        handler = ChatCompletionsRequestHandler()
        request: GenerationRequest = GenerationRequest(
            columns={"text_column": ["Speak."]}
        )
        arguments: GenerationRequestArguments = handler.format(
            request,
            stream=True,
            extras=GenerationRequestArguments(body={"modalities": ["audio"]}),
        )

        for arrival, frame_count in ((0.0, 1600), (0.05, 1600)):
            packet = mock_wav(mock_pcm16(sample_rate=16000, seconds=0.1))
            event = {
                "modality": "audio",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": base64.b64encode(packet).decode("ascii")},
                        "audio_metadata": {
                            "format": "wav",
                            "sample_rate_hz": 16000,
                            "frame_count": frame_count,
                            "channels": 1,
                        },
                    }
                ],
            }
            handler.set_streaming_arrival_time(arrival)
            handler.add_streaming_line("data: " + json.dumps(event))

        finish_event = {
            "choices": [
                {"index": 0, "delta": {}, "finish_reason": "stop"},
            ]
        }
        assert handler.add_streaming_line("data: " + json.dumps(finish_event)) == 0
        assert handler.add_streaming_line("data: [DONE]") is None
        handler.mark_stream_complete()

        result = handler.compile_streaming(request, arguments)
        handler.post_validation(result)

        assert result.output_metrics.audio_samples == 3200
        assert result.output_metrics.audio_underrun_seconds == 0
        assert result.output_metrics.audio_continuity_ok == 1
        assert len(result.output_media) == 2
        assert all(item["data"].startswith(b"RIFF") for item in result.output_media)

    @pytest.mark.regression
    @pytest.mark.parametrize(
        "terminal_events",
        [(), ("finish_reason",), ("done",)],
        ids=["neither-marker", "missing-done", "missing-finish-reason"],
    )
    def test_streamed_audio_rejects_incomplete_protocol(
        self, terminal_events: tuple[str, ...]
    ):
        """Reject audio streams missing either chat completion marker.

        :param terminal_events: Protocol markers present before transport EOF.
        :return: None.
        """
        handler: ChatCompletionsRequestHandler = ChatCompletionsRequestHandler()
        request: GenerationRequest = GenerationRequest(
            columns={"text_column": ["Speak."]}
        )
        arguments: GenerationRequestArguments = handler.format(
            request,
            stream=True,
            extras=GenerationRequestArguments(body={"modalities": ["audio"]}),
        )
        packet = mock_wav(mock_pcm16(sample_rate=16000, seconds=0.1))
        audio_event = {
            "modality": "audio",
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": base64.b64encode(packet).decode("ascii")},
                    "audio_metadata": {
                        "format": "wav",
                        "sample_rate_hz": 16000,
                        "frame_count": 1600,
                        "channels": 1,
                    },
                }
            ],
        }
        assert handler.add_streaming_line("data: " + json.dumps(audio_event)) == 0

        if "finish_reason" in terminal_events:
            finish_event = {
                "choices": [
                    {"index": 0, "delta": {}, "finish_reason": "stop"},
                ]
            }
            assert handler.add_streaming_line("data: " + json.dumps(finish_event)) == 0
        if "done" in terminal_events:
            assert handler.add_streaming_line("data: [DONE]") is None

        handler.mark_stream_complete()
        response = handler.compile_streaming(request, arguments)

        with pytest.raises(
            ValueError,
            match=r"both a choice finish_reason and the \[DONE\] marker",
        ):
            handler.post_validation(response)

    def test_audio_only_pcm_history_is_wrapped_as_wav(self):
        """Convert raw PCM into replayable WAV input for chat history.

        :return: None.
        ## WRITTEN BY AI ##
        """
        request = GenerationRequest(columns={"text_column": ["Speak."]})
        response = GenerationResponse(
            request_id=request.request_id,
            request_args=None,
            output_media=[
                {
                    "modality": "audio",
                    "data": b"\x00\x00" * 100,
                    "format": "pcm",
                    "sample_rate": 1000,
                    "channels": 1,
                }
            ],
        )

        messages = ChatCompletionsRequestHandler()._build_turn_messages(
            request, response, None
        )
        encoded_wav = messages[-1]["content"][0]["input_audio"]["data"]
        wav_bytes = base64.b64decode(encoded_wav)

        assert wav_bytes.startswith(b"RIFF")
        assert wav_bytes[8:12] == b"WAVE"

    def test_audio_only_pcm_history_requires_layout(self):
        """Reject replay of raw PCM when its rate and channel count are unknown.

        :return: None.
        ## WRITTEN BY AI ##
        """
        request = GenerationRequest(columns={"text_column": ["Speak."]})
        response = GenerationResponse(
            request_id=request.request_id,
            request_args=None,
            output_media=[{"modality": "audio", "data": b"\x00\x00", "format": "pcm"}],
        )

        with pytest.raises(ValueError, match="without sample rate and channels"):
            ChatCompletionsRequestHandler()._build_turn_messages(
                request, response, None
            )
