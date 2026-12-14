"""
Unit tests for OpenAI request handlers.

### WRITTEN BY AI ###
"""

from __future__ import annotations

import pytest

from guidellm.backends.openai.request_handlers.audio import AudioRequestHandler
from guidellm.schemas import (
    GenerationRequest,
    GenerationRequestArguments,
    GenerationResponse,
    RequestInfo,
)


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
