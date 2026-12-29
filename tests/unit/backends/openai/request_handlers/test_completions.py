"""
Unit tests for OpenAI request handlers.

### WRITTEN BY AI ###
"""

from __future__ import annotations

import json
import json as stdlib_json
from pathlib import Path

import pytest
from logot import Logot
from logot.logged import warning

from guidellm.backends.openai.request_handlers.chat_completions import (
    ChatCompletionsRequestHandler,
)
from guidellm.backends.openai.request_handlers.common import StreamAbortedError
from guidellm.backends.openai.request_handlers.completions import (
    TextCompletionsRequestHandler,
)
from guidellm.backends.openai.request_handlers.responses import ResponsesRequestHandler
from guidellm.benchmark.metrics.speculative import speculative_metric_definitions
from guidellm.schemas import (
    GenerationRequest,
    GenerationRequestArguments,
    GenerationResponse,
    GenerativeRequestStats,
    MetricFilter,
    RequestInfo,
    RequestTimings,
    UsageMetrics,
    VLLMRequestMetrics,
    VLLMSpeculativeDecodingMetrics,
)
from guidellm.utils.metrics import metric_key


def _compiled_metrics(stats):
    """Compile final entries from the request stats captured by a backend."""
    return {
        definition.key: definition.compute()
        for definition in speculative_metric_definitions([stats])
    }


def _pooled(entries, family, phase=None, position=None):
    filters = []
    if phase is not None:
        filters.append(MetricFilter(key="generation_phase", value=phase))
    if position is not None:
        filters.append(MetricFilter(key="draft_position", value=str(position)))
    value = entries[metric_key(f"speculative_decoding.pooled_{family}", filters)]
    return value.value if value is not None else None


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
    def test_server_fixtures_phase_metrics(self, streaming, level):
        """Real server payloads preserve usage and all phase ratios through replay.

        ## WRITTEN BY AI ##
        """
        payload = json.loads(
            (
                Path(__file__).parents[3]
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
        metrics = _compiled_metrics(restored)
        assert metrics == _compiled_metrics(stats)
        assert (
            stats.response_metrics.model_dump(exclude_unset=True) == payload["metrics"]
        )
        assert restored.response_metrics == stats.response_metrics
        if level != "detailed_reasoning":
            assert _pooled(metrics, "acceptance_length") == pytest.approx(109 / 79)
            assert _pooled(metrics, "acceptance_rate") == pytest.approx(100 * 30 / 237)
            for position, tail in enumerate((24, 4, 2), start=1):
                assert _pooled(
                    metrics, "cumulative_acceptance", position=position
                ) == pytest.approx(tail / 79)
        if level == "summary":
            assert all("generation_phase=" not in key for key in metrics)
            return
        if level == "detailed":
            assert _pooled(metrics, "acceptance_length", phase="reasoning") is None
            assert _pooled(metrics, "acceptance_rate", phase="reasoning") is None
            assert _pooled(metrics, "acceptance_length", phase="content") == _pooled(
                metrics, "acceptance_length"
            )
            assert _pooled(metrics, "acceptance_rate", phase="content") == _pooled(
                metrics, "acceptance_rate"
            )
            for family in ("cumulative_acceptance", "conditional_acceptance"):
                for position in (1, 2, 3):
                    assert _pooled(
                        metrics, family, phase="content", position=position
                    ) == _pooled(metrics, family, position=position)
        else:
            # Reconstructed step 102 starts at offset 158 and crosses the boundary
            # at 160; step 103 starts at 162 and belongs to content.
            assert _pooled(
                metrics, "acceptance_length", phase="reasoning"
            ) == pytest.approx(161 / 102)
            assert _pooled(
                metrics, "acceptance_rate", phase="reasoning"
            ) == pytest.approx(100 * 59 / 306)
            assert _pooled(metrics, "acceptance_length", phase="content") == 2.5
            assert _pooled(metrics, "acceptance_rate", phase="content") == 50
            for phase, cumulative, conditional in (
                (
                    "reasoning",
                    (38 / 102, 15 / 102, 6 / 102),
                    (38 / 102, 15 / 38, 6 / 15),
                ),
                ("content", (11 / 14, 6 / 14, 4 / 14), (11 / 14, 6 / 11, 4 / 6)),
            ):
                for position in (1, 2, 3):
                    assert _pooled(
                        metrics, "cumulative_acceptance", phase, position
                    ) == pytest.approx(cumulative[position - 1])
                    assert _pooled(
                        metrics, "conditional_acceptance", phase, position
                    ) == pytest.approx(conditional[position - 1])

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
    def test_derived_metrics_survive_stats_compilation(self, streaming, handler_type):
        """Final streamed and non-streamed vLLM counters feed shared calculations.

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
                "per_step_drafted": [3, 3, 3, 3],
                "num_verified_draft_tokens": 8,
                "per_step_verified": [1, 2, 2, 3],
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
        entries = _compiled_metrics(stats)
        assert _pooled(entries, "acceptance_length") == 2.5
        assert _pooled(entries, "acceptance_rate") == 50
        assert _pooled(entries, "verified_acceptance_rate") == 75
        assert _pooled(entries, "verification_length") == 2
        assert entries["speculative_decoding.per_step_verification_length"].count == 4
        for position in (1, 2):
            assert _pooled(entries, "cumulative_acceptance", position=position) == 0.75

    @pytest.mark.regression
    @pytest.mark.parametrize(
        "invalid",
        [
            {"num_spec_steps": "invalid"},
            {"num_verified_draft_tokens": -1},
            {"num_verified_draft_tokens": True},
            {"per_step_verified": [2, "invalid"]},
        ],
    )
    @pytest.mark.parametrize("previous_metrics", [False, True])
    def test_metrics_validation_failure_warns(
        self, logot: Logot, invalid, previous_metrics
    ):
        """Warn and skip invalid known fields when parsing the backend payload.

        ## WRITTEN BY AI ##
        """
        handler = TextCompletionsRequestHandler()
        if previous_metrics:
            handler.extract_choices_and_usage({"metrics": self.SPEC})
        choices, usage = handler.extract_choices_and_usage(
            {
                "choices": [],
                "metrics": {
                    "speculative_decoding": {
                        **self.SPEC["speculative_decoding"],
                        **invalid,
                    }
                },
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
    @pytest.mark.parametrize("finish_reason", ["abort", "stop", "length"])
    def test_stream_finish_reason_preserves_usage_and_id(self, finish_reason):
        """Keep metadata and reject abort. ## WRITTEN BY AI ##"""
        handler = TextCompletionsRequestHandler()
        choice = {
            "index": 0,
            "finish_reason": finish_reason,
            "text": "partial",
        }
        for event in (
            {"id": "response-123", "choices": [choice]},
            {"choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 3}},
        ):
            handler.add_streaming_line(f"data: {json.dumps(event)}")
        handler.add_streaming_line("data: [DONE]")
        response = handler.compile_streaming(
            GenerationRequest(), GenerationRequestArguments()
        )
        assert response.response_id == "response-123"
        assert response.text == "partial"
        assert response.input_metrics.total_tokens == 12
        assert response.output_metrics.total_tokens == 3
        if finish_reason == "abort":
            with pytest.raises(StreamAbortedError, match="abort"):
                handler.post_validation(response)
        else:
            handler.post_validation(response)

    @pytest.mark.regression
    def test_rejects_inconsistent_modality_counts_without_abort(self):
        """Keep normal completion usage validation strict. ## WRITTEN BY AI ##"""
        handler = TextCompletionsRequestHandler()
        usage = {
            "completion_tokens": 3,
            "completion_tokens_details": {"audio_tokens": 4},
        }
        with pytest.raises(ValueError, match="exceed the reported total"):
            handler.extract_metrics(usage, "text")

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
