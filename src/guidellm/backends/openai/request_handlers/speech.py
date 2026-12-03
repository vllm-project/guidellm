"""OpenAI speech."""

from __future__ import annotations

import asyncio
import base64
import binascii
import math
from collections.abc import Mapping
from typing import Any, ClassVar

from guidellm.backends.openai.request_handlers.audio_helpers import (
    PCM16_BYTES_PER_SAMPLE,
    PCM_WAV_HEADER_SIZE,
    _pcm16_layout,
    _playable_pcm_chunk_timings,
)
from guidellm.backends.openai.request_handlers.common import _check_streaming_error
from guidellm.backends.openai.request_handlers.request_handler import (
    OpenAIRequestHandler,
    OpenAIRequestHandlerFactory,
)
from guidellm.logger import logger
from guidellm.scheduler import HistoryT
from guidellm.schemas import (
    GenerationRequest,
    GenerationRequestArguments,
    GenerationResponse,
    UsageMetrics,
)
from guidellm.utils.audio import compute_audio_continuity, decode_audio_with_metadata
from guidellm.utils.imports import json


@OpenAIRequestHandlerFactory.register("/v1/audio/speech")
class SpeechRequestHandler(OpenAIRequestHandler):
    """
    Request handler for OpenAI / vLLM-Omni text-to-speech (TTS), for
    /v1/audio/speech OpenAI endpoint.
    Response shape depends on streaming mode:
      - Non-streaming (default, stream=false and no stream_format): raw binary audio;
        usage from response headers (x-vllm-omni-*),  via set_response_headers().
      - SSE streaming (with stream=true, the vLLM-Omni streaming default):
        speech.audio.delta/.done/.error text events -- reuses the existing
        line-oriented streaming loop with the underneath audio payload.
      - Raw byte streaming (stream_format="audio"): raw PCM/WAV bytes

      Response modes:
      - Non-streaming (stream=false and no stream_format): complete binary audio.
      - SSE (stream=true or stream_format="sse"): speech.audio.* events.
      - Raw audio (stream_format="audio"): streamed PCM or WAV bytes.
    """

    raw_response: ClassVar[bool] = True
    audio_rtf_uses_last_audio_payload: ClassVar[bool] = True

    def __init__(self) -> None:
        super().__init__()
        self.raw_streaming = False
        self._response_headers: dict[str, str] = {}
        self._last_iteration_had_audio = False
        self._output_sample_rate_hint: int | None = None
        self._output_channels_hint: int | None = None
        self._response_sample_rate: int | None = None
        self._response_channels: int | None = None
        self._response_audio_duration: float | None = None
        self._streaming_audio_duration: float | None = None
        self._requested_audio_format = "wav"
        self._streaming_arrival_time: float | None = None
        self._stream_complete = False
        self._streaming_response = False
        self._streamed_audio_header = b""
        self._streamed_audio_bytes_seen = 0
        self.streaming_audio_chunks: list[bytes] = []
        self.streaming_audio_arrivals: list[float | None] = []
        self.streaming_audio_format: str | None = None
        self.streaming_usage: dict[str, Any] | None = None

    @property
    def last_iteration_had_content(self) -> bool:
        """
        :return: False because audio has a separate flag.
        """
        return False

    @property
    def last_iteration_had_audio(self) -> bool:
        """
        Return whether the last chunk contained audio.
        :return: True if at least one additional PCM chunk arrived.
        """
        return self._last_iteration_had_audio

    def set_response_headers(self, headers: Mapping[str, str]) -> None:
        """
        Store usage, duration, and PCM layout from response headers.
        :param headers: HTTP response headers.
        :return: None.
        """
        self._response_headers = {key.lower(): value for key, value in headers.items()}
        self._response_audio_duration = self._parse_duration_seconds(
            self._response_headers.get("x-audio-duration-seconds")
        )
        self._update_audio_layout(
            self._response_headers.get("x-audio-sample-rate"),
            self._response_headers.get("x-audio-channels"),
        )

    @staticmethod
    def _parse_duration_seconds(value: object) -> float | None:
        """Parse non-negative finite duration metadata, or return None."""
        if not isinstance(value, (int, float, str)):
            return None

        try:
            duration: float = float(value)
        except (TypeError, ValueError, OverflowError):
            return None

        if not math.isfinite(duration) or duration < 0:
            return None
        return duration

    def _update_audio_layout(self, sample_rate: Any, channels: Any) -> None:
        """
        Merge server layout into the active layout.

        :param sample_rate: Sample rate from raw header or SSE event (or None).
        :param channels: Number of channels from raw header or SSE event (or None).
        :return: None.
        :raises ValueError: If invalid value or changes inside the response.
        """
        values: list[int | None] = []
        for name, raw, current in (
            ("sample_rate", sample_rate, self._response_sample_rate),
            ("channels", channels, self._response_channels),
        ):
            if raw is None:
                values.append(current)
                continue
            value = int(raw) if isinstance(raw, str) and raw.isdigit() else raw
            if type(value) is not int or value <= 0:
                raise ValueError(f"[UNUSABLE_BACKEND_RESPONSE] invalid audio {name}")
            if current is not None and value != current:
                raise ValueError(f"[UNUSABLE_BACKEND_RESPONSE] audio {name} changed")
            values.append(value)

        self._response_sample_rate, self._response_channels = values

    def set_streaming_arrival_time(self, timestamp_s: float) -> None:
        """
        Update the arrival timestamp.
        :param timestamp_s: Unix timestamp of the current stream item.
        :return: None.
        """
        self._streaming_arrival_time = timestamp_s

    def mark_stream_complete(self) -> None:
        """
        Record successful EOF for a raw audio stream.
        SSE completion is recorded only by speech.audio.done.
        :return: None.
        """
        if self.raw_streaming:
            self._stream_complete = True

    def format(
        self,
        data: GenerationRequest,
        history: HistoryT[GenerationRequest, GenerationResponse] | None = None,
        **kwargs,
    ) -> GenerationRequestArguments:
        """
        Format text synthesis and optional voice-cloning inputs.

        :param data: Request columns and requested generation limits.
        :param history: Unsupported prior conversation turns.
        :param kwargs: Model, streaming options, layout hints, and extras.
        :return: Speech request arguments.
        :raises ValueError: If history or reference columns are invalid.
        """
        if history:
            raise ValueError("SpeechRequestHandler does not support multiturn.")

        arguments = GenerationRequestArguments()
        arguments.body = {}

        self._output_sample_rate_hint = kwargs.get("audio_output_sample_rate")
        self._output_channels_hint = kwargs.get("audio_output_channels")
        if kwargs.get("model") is not None:
            arguments.body["model"] = kwargs["model"]

        text_parts = [
            *data.columns.get("prefix_column", []),
            *data.columns.get("text_column", []),
        ]
        if text_parts:
            arguments.body["input"] = " ".join(text_parts)

        # Voice cloning
        self._format_reference_audio(arguments, data)

        max_tokens = data.output_metrics.text_tokens
        if max_tokens is None:
            max_tokens = kwargs.get("max_tokens")
        if max_tokens is not None:
            arguments.body["max_new_tokens"] = max_tokens

        ref_text_columns = data.columns.get("ref_text_column", [])
        if ref_text_columns:
            if len(ref_text_columns) != 1 or not isinstance(ref_text_columns[0], str):
                raise ValueError(
                    "ref_text_column must contain one reference transcript"
                )
            arguments.body["ref_text"] = ref_text_columns[0]

        if kwargs.get("extras"):
            arguments.model_combine(
                kwargs["extras"]
            )  # task_type, voice, language, etc.

        self._configure_speech_streaming(arguments, kwargs)
        return arguments

    @staticmethod
    def _format_reference_audio(
        arguments: GenerationRequestArguments,
        data: GenerationRequest,
    ) -> None:
        """
        Add voice-cloning reference audio from the audio_column.
        :param arguments: Request arguments to be filled.
        :param data: Request columns containing reference audio.
        :return: None.
        :raises ValueError: If a reference item has no audio bytes.
        """
        # Voice cloning: reuse audio_column as the reference-audio input.
        ref_audio_columns = data.columns.get("audio_column", [])
        references: list[str] = []
        for ref_item in ref_audio_columns:
            audio = ref_item.get("audio")
            if not isinstance(audio, bytes) or not audio:
                raise ValueError("Reference audio must contain non-empty bytes")
            encoded = base64.b64encode(audio).decode("utf-8")
            fmt = ref_item.get("format") or "wav"
            references.append(f"data:audio/{fmt};base64,{encoded}")

        if references:
            body = arguments.body
            if body is None:
                body = {}
                arguments.body = body
            body["ref_audio"] = references[0] if len(references) == 1 else references

    def _configure_speech_streaming(
        self,
        arguments: GenerationRequestArguments,
        kwargs: dict[str, Any],
    ) -> None:
        """
        Set streaming options and the audio format.
        Streaming mode selection:
            stream_format="audio" -> raw bytes streaming;
            stream=True (and no stream_format or "sse" stream_format) -> SSE

        :param arguments: Request arguments being built.
        :param kwargs: Additional speech request options.
        :return: None.
        """
        body = arguments.body or {}
        self._requested_audio_format = body.get("response_format") or "wav"
        stream_format = body.get("stream_format")
        self.raw_streaming = stream_format == "audio"

        if stream_format in ("audio", "sse"):
            arguments.stream = True
            if stream_format == "sse":
                body["stream"] = True
        elif "stream" in body:
            arguments.stream = bool(body["stream"])
        elif arguments.stream is True or (
            arguments.stream is None and kwargs.get("stream")
        ):
            arguments.stream = True
            body["stream"] = True

    @staticmethod
    def extract_line_data(line: str) -> dict[str, Any] | None:
        if not line or not (line := line.strip()) or not line.startswith("data:"):
            return {}
        payload = line[len("data:") :].strip()
        if payload == "[DONE]":
            return None
        data = json.loads(payload)
        if data.get("type") != "speech.audio.error":
            _check_streaming_error(data)
        return data

    def _add_chunk(self, chunk: bytes, audio_format: str) -> None:
        """
        Append an audio bytes' chunk and update the payload.
        :param chunk: Non-empty encoded audio chunk.
        :param audio_format: Format of the accumulated response.
        :return: None.
        """
        previous_bytes = self._streamed_audio_bytes_seen
        self.streaming_audio_chunks.append(chunk)
        self.streaming_audio_arrivals.append(self._streaming_arrival_time)
        self._streamed_audio_bytes_seen += len(chunk)

        # Keep encoded chunks, but don't interpret them as pcm for TTFP.
        if audio_format not in ("pcm", "pcm16", "wav"):
            self._last_iteration_had_audio = False
            return

        header_bytes = PCM_WAV_HEADER_SIZE if audio_format == "wav" else 0
        channels = self._response_channels or self._output_channels_hint
        if audio_format == "wav":
            self._streamed_audio_header = (self._streamed_audio_header + chunk)[
                :PCM_WAV_HEADER_SIZE
            ]
            if len(self._streamed_audio_header) < PCM_WAV_HEADER_SIZE:
                self._last_iteration_had_audio = False
                return

            wav_layout = _pcm16_layout(
                self._streamed_audio_header,
                audio_format,
                None,
                None,
                complete=False,
                allow_unknown_length=True,
            )
            if wav_layout is None:
                # Do not count container/header bytes as playable audio.
                self._last_iteration_had_audio = False
                return

            channels = wav_layout[1]

        if type(channels) is not int or channels <= 0:
            self._last_iteration_had_audio = False
            return

        bytes_per_frame = PCM16_BYTES_PER_SAMPLE * channels
        previous_frames = max(0, previous_bytes - header_bytes) // bytes_per_frame
        current_frames = (
            max(0, self._streamed_audio_bytes_seen - header_bytes) // bytes_per_frame
        )
        self._last_iteration_had_audio = current_frames > previous_frames

    def _populate_audio_duration(
        self,
        output_metrics: UsageMetrics,
        data: bytes,
        audio_format: str,
        arguments: GenerationRequestArguments,
        complete: bool = True,
        duration_hint: float | None = None,
    ) -> tuple[int, int, int, int] | None:
        """
        Populate audio sample and duration metrics from PCM/WAV frames.
        Headerless PCM remains with unknown layout-dependent metrics when
        no server metadata or configured layout hints are available. Encoded
        containers are decoded in a separate call after having the complete response.

        :param output_metrics: Metrics updated in place.
        :param data: Accumulated encoded audio or PCM16 bytes.
        :param audio_format: Response audio format.
        :param arguments: Request arguments containing optional layout hints.
        :param complete: Whether all response bytes have been received.
        :param duration_hint: Optional server-provided duration in seconds.
        :return: PCM16 layout, or None for other or unknown layouts.
        :raises ValueError: If completed audio is malformed or cannot be decoded.
        """
        if duration_hint is not None:
            output_metrics.audio_seconds = duration_hint

        if not data:
            return None

        body = arguments.body or {}
        sample_rate = (
            self._response_sample_rate
            or self._output_sample_rate_hint
            or body.get("sample_rate")
        )
        channels = self._response_channels or self._output_channels_hint
        layout = _pcm16_layout(
            data,
            audio_format,
            sample_rate,
            channels,
            complete=complete,
            allow_unknown_length=self._streaming_response,
        )
        if layout is not None:
            rate, _, _, frames = layout
            output_metrics.audio_samples = frames
            output_metrics.audio_seconds = frames / rate
            return layout

        if not complete:
            return None

        if audio_format in ("pcm", "pcm16"):
            if len(data) % PCM16_BYTES_PER_SAMPLE:
                raise ValueError("[UNUSABLE_BACKEND_RESPONSE] incomplete PCM16 sample")

            if type(channels) is int and channels > 0:
                bytes_per_frame = PCM16_BYTES_PER_SAMPLE * channels
                if len(data) % bytes_per_frame:
                    raise ValueError(
                        "[UNUSABLE_BACKEND_RESPONSE] incomplete PCM16 frame"
                    )

            if output_metrics.audio_seconds is None:
                logger.warning(
                    "PCM speech output has no usable sample-rate/channel layout; "
                    "preserving audio bytes and leaving sample count and duration "
                    "unknown. Configure audio_output_sample_rate and "
                    "audio_output_channels to calculate them."
                )
            else:
                logger.warning(
                    "PCM speech output has no usable sample-rate/channel layout; "
                    "preserving server-provided duration and leaving sample count "
                    "unknown."
                )
        return None

    async def _populate_decoded_audio_metrics_async(
        self,
        output_metrics: UsageMetrics,
        data: bytes,
        audio_format: str,
        complete: bool,
    ) -> None:
        """
        Decode completed audio outside the event loop (when metrics actually need it).

        Use decoding to get the exact sample count and duration, from encoded audio,
        when unavailable from server's sources.

        :param output_metrics: Output metrics to update (in place)
        :param data: Complete audio response bytes.
        :param audio_format: Declared response format.
        :param complete: Whether the response is completed (incomplete audio
            not decoded)
        :return: None.
        :raises ValueError: If no duration is available from the server AND
            decoding has failed.
        """
        if (
            not complete
            or not data
            or output_metrics.audio_samples is not None
            or audio_format in ("pcm", "pcm16")
        ):
            return

        try:
            decoded_result: tuple[Any, int, float] = await asyncio.to_thread(
                decode_audio_with_metadata,
                data,
            )
        except Exception as exc:
            if output_metrics.audio_seconds is None:
                raise ValueError(
                    "[UNUSABLE_BACKEND_RESPONSE] audio decoding failed"
                ) from exc

            logger.warning(
                "Could not decode speech audio to count samples; preserving "
                "server-provided audio duration. Error: %s",
                exc,
            )
            return

        decoded_samples: Any = decoded_result[0]
        decoded_duration: float = decoded_result[2]
        output_metrics.audio_samples = int(decoded_samples.shape[-1])

        if output_metrics.audio_seconds is None:
            output_metrics.audio_seconds = decoded_duration

    def compile_non_streaming(
        self,
        request: GenerationRequest,
        arguments: GenerationRequestArguments,
        response: bytes,
    ) -> GenerationResponse:
        """
        Compile a non-streaming speech response and its available metrics.

         :param request: Original generation request.
         :param arguments: Formatted request arguments for the speech request.
         :param response: Complete audio response body.
         :return: Compiled generation response containing the audio and usage
             and audio metrics available without decoding.
         :raises ValueError: If PCM/WAV data is malformed or incomplete.
        """
        audio_format = (arguments.body or {}).get("response_format") or "wav"

        def _hdr_int(name: str) -> int | None:
            raw = self._response_headers.get(name)
            return int(raw) if raw is not None and raw.isdigit() else None

        input_metrics = UsageMetrics(
            text_tokens=_hdr_int("x-vllm-omni-input-text-tokens"),
            audio_tokens=_hdr_int("x-vllm-omni-input-audio-tokens"),
        )
        output_metrics = UsageMetrics(
            audio_tokens=_hdr_int("x-vllm-omni-output-tokens"),
            audio_bytes=len(response),
        )

        self._populate_audio_duration(
            output_metrics,
            response,
            audio_format,
            arguments,
            duration_hint=self._response_audio_duration,
        )

        return GenerationResponse(
            request_id=request.request_id,
            request_args=arguments.model_dump_json(),
            text=None,
            use_request_output_metrics=False,
            output_media=[
                {"modality": "audio", "data": response, "format": audio_format}
            ],
            input_metrics=input_metrics,
            output_metrics=output_metrics,
        )

    async def compile_non_streaming_async(
        self,
        request: GenerationRequest,
        arguments: GenerationRequestArguments,
        response: bytes,
    ) -> GenerationResponse:
        """
        Compile a non-streaming response and asynchronously finalize metrics.

        :param request: Original generation request.
        :param arguments: Formatted request arguments for the speech request.
        :param response: Complete audio response body.
        :return: Compiled generation response with all available audio metrics.
        :raises ValueError: If PCM/WAV data is malformed, or encoded-audio
            decoding fails when server duration metadata is unavailable.
        """

        generation_response: GenerationResponse = self.compile_non_streaming(
            request,
            arguments,
            response,
        )
        audio_format: str = (arguments.body or {}).get("response_format") or "wav"

        await self._populate_decoded_audio_metrics_async(
            generation_response.output_metrics,
            response,
            audio_format,
            complete=True,
        )
        return generation_response

    def add_streaming_line(self, line: str) -> int | None:
        """
        Parse one speech SSE line and update the handler's audio state.

        :param line: One line from the server's speech SSE response.
        :return: None for a terminal event; otherwise, the token-iteration count
            (zero for speech audio events).
        :raises ValueError: If the event JSON or audio payload is malformed, the
        server reports an audio error, or audio layout metadata is invalid.
        """

        self._last_iteration_had_audio = False
        if not (data := self.extract_line_data(line)):
            return None if data is None else 0

        event_type = data.get("type")
        if event_type == "speech.audio.delta":
            self._update_audio_layout(data.get("sample_rate"), data.get("channels"))
            encoded = data.get("audio")
            if not encoded:
                return 0
            try:
                chunk = base64.b64decode(encoded, validate=True)
            except (binascii.Error, ValueError, TypeError) as exc:
                raise ValueError(
                    f"[UNUSABLE_BACKEND_RESPONSE] invalid speech audio delta: {exc}"
                ) from exc
            if not chunk:
                return 0
            self.streaming_audio_format = (
                data.get("response_format") or self.streaming_audio_format
            )
            self._add_chunk(
                chunk,
                self.streaming_audio_format or self._requested_audio_format,
            )
            return 0

        if event_type == "speech.audio.done":
            self.streaming_usage = data.get("usage")
            self._streaming_audio_duration = self._parse_duration_seconds(
                data.get("duration")
            )
            self._stream_complete = True
            return None

        if event_type == "speech.audio.error":
            raise ValueError(
                f"Streaming speech response returned an error: "
                f"{data.get('error') or {}}"
            )
        return 0

    def add_streaming_chunk(self, chunk: bytes) -> int | None:
        """
        Accumulate a raw speech chunk.
        :param chunk: Audio bytes received from the HTTP stream.
        :return: Zero because audio chunks are not counted as text-token.
        """
        if not chunk:
            return 0
        self._add_chunk(chunk, self._requested_audio_format)
        return 0

    def compile_streaming(
        self, request: GenerationRequest, arguments: GenerationRequestArguments
    ) -> GenerationResponse:
        """
        Compile the accumulated speech stream and its available metrics.

        :param request: Original generation request.
        :param arguments: Formatted request arguments for the speech request.
        :return: Compiled generation response containing accumulated audio and
            available usage and audio metrics.
        :raises ValueError: If completed PCM/WAV data is malformed or incomplete.
        """

        self._streaming_response = True
        audio_bytes = b"".join(self.streaming_audio_chunks)
        # speech.audio.done's usage uses input_tokens/output_tokens naming,
        # NOT prompt_tokens/completion_tokens -- deliberately not reusing
        # TextCompletionsRequestHandler.extract_metrics() here, since that
        # would silently record zero usage against the wrong keys.

        audio_format = (
            self.streaming_audio_format
            or (arguments.body or {}).get("response_format")
            or "wav"
        )
        usage = self.streaming_usage or {}
        details = usage.get("input_token_details") or {}
        input_metrics = UsageMetrics(
            text_tokens=details.get("text_tokens"),
            audio_tokens=details.get("audio_tokens"),
        )
        output_metrics = UsageMetrics(
            audio_tokens=usage.get("output_tokens"),
            audio_bytes=len(audio_bytes),
        )
        layout = self._populate_audio_duration(
            output_metrics,
            audio_bytes,
            audio_format,
            arguments,
            complete=self._stream_complete,
            duration_hint=self._streaming_audio_duration,
        )

        if self._stream_complete and layout is not None:
            sample_rate, channels, header_bytes, _ = layout
            chunk_timings = _playable_pcm_chunk_timings(
                self.streaming_audio_chunks,
                self.streaming_audio_arrivals,
                header_bytes,
                PCM16_BYTES_PER_SAMPLE * channels,
            )

            if chunk_timings is not None:
                times, sizes = chunk_timings
                if sizes:
                    continuity = compute_audio_continuity(
                        times,
                        sizes,
                        sample_rate=sample_rate,
                        channels=channels,
                    )
                    output_metrics.audio_underrun_seconds = (
                        continuity.max_underrun_seconds
                    )
                    output_metrics.audio_continuity_ok = int(continuity.is_continuous)

        return GenerationResponse(
            request_id=request.request_id,
            request_args=arguments.model_dump_json(),
            text=None,
            use_request_output_metrics=False,
            output_media=[
                {
                    "modality": "audio",
                    "data": audio_bytes,
                    "format": audio_format,
                }
            ],
            input_metrics=input_metrics,
            output_metrics=output_metrics,
        )

    async def compile_streaming_async(
        self,
        request: GenerationRequest,
        arguments: GenerationRequestArguments,
    ) -> GenerationResponse:
        """Compile a speech stream and asynchronously finalize audio metrics.

        :param request: Original generation request.
        :param arguments: Formatted request arguments for the speech request.
        :return: Compiled generation response with available audio metrics.
        :raises ValueError: If streamed PCM/WAV data is malformed, or
            encoded-audio decoding fails when server duration metadata is
            unavailable.
        """
        generation_response: GenerationResponse = self.compile_streaming(
            request,
            arguments,
        )
        media: list[dict[str, Any]] = generation_response.output_media or []
        if not media:
            return generation_response

        audio_data: object = media[0].get("data")
        if not isinstance(audio_data, bytes):
            return generation_response

        audio_format: str = (
            media[0].get("format")
            or (arguments.body or {}).get("response_format")
            or "wav"
        )
        await self._populate_decoded_audio_metrics_async(
            generation_response.output_metrics,
            audio_data,
            audio_format,
            complete=self._stream_complete,
        )
        return generation_response

    def post_validation(self, response: GenerationResponse) -> None:
        """
        Reject responses with no generated audio bytes.

        :param response: Compiled speech response.
        :return: None.
        :raises ValueError: If completion or usable audio is missing.
        """
        if self._streaming_response and not self._stream_complete:
            raise ValueError(
                "[UNUSABLE_BACKEND_RESPONSE] speech stream ended "
                "before speech.audio.done"
            )

        if (
            not response.output_media
            or not response.output_media[0].get("data")
            or response.output_metrics.audio_samples == 0
        ):
            raise ValueError(
                "[UNUSABLE_BACKEND_RESPONSE] backend resolved with empty audio payload"
            )
