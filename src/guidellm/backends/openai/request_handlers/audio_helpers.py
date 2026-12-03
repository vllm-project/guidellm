"""OpenAI audio helpers."""

from __future__ import annotations

from typing import Any

PCM_WAV_HEADER_SIZE = 44


WAV_FMT_CHUNK_SIZE = 16


WAV_RIFF_HEADER_SIZE = 12


WAV_UNKNOWN_SIZE = 0xFFFFFFFF


PCM_BITS_PER_SAMPLE = 16


PCM16_BYTES_PER_SAMPLE = PCM_BITS_PER_SAMPLE // 8


def _apply_audio_metadata(item: dict[str, Any], metadata: Any) -> None:
    if not isinstance(metadata, dict):
        return

    audio_format = metadata.get("format")
    sample_rate = metadata.get("sample_rate_hz")
    frame_count = metadata.get("frame_count")
    channels = metadata.get("channels")
    if (
        not isinstance(audio_format, str)
        or not audio_format
        or type(sample_rate) is not int
        or sample_rate <= 0
        or type(frame_count) is not int
        or frame_count < 0
        or type(channels) is not int
        or channels <= 0
    ):
        return

    item.update(
        format=audio_format,
        sample_rate=sample_rate,
        channels=channels,
        audio_samples=frame_count,
        audio_seconds=frame_count / sample_rate,
    )


def _validate_wav_trailing_chunks(
    data: bytes,
    offset: int,
    riff_end: int,
) -> None:
    """
    Validate the RIFF chunks following the WAV data chunk.

    :param data: Complete WAV response bytes.
    :param offset: Byte offset where the trailing chunks begin.
    :param riff_end: Exclusive byte offset at the end of the RIFF container.
    :return: None.
    :raises ValueError: If a trailing chunk is incomplete, truncated, or extends
        beyond the RIFF container.
    """

    while offset < riff_end:
        if offset + 8 > riff_end:
            raise ValueError(
                "[UNUSABLE_BACKEND_RESPONSE] incomplete WAV trailing chunk header"
            )
        if offset + 8 > len(data):
            raise ValueError(
                "[UNUSABLE_BACKEND_RESPONSE] truncated WAV trailing chunk header"
            )

        chunk_size: int = int.from_bytes(data[offset + 4 : offset + 8], "little")
        chunk_end: int = offset + 8 + chunk_size
        padded_end: int = chunk_end + (chunk_size & 1)

        if padded_end > riff_end:
            raise ValueError(
                "[UNUSABLE_BACKEND_RESPONSE] WAV trailing chunk exceeds RIFF boundary"
            )
        if padded_end > len(data):
            raise ValueError("[UNUSABLE_BACKEND_RESPONSE] truncated WAV trailing chunk")

        offset = padded_end


def _is_riff_wave(data: bytes) -> bool:
    """
    Return whether the bytes begin with a WAV header.
    This checks for the RIFF/WAVE container signature.
    :param data: Audio response bytes.
    :return: True if the WAV header is present; otherwise, False.
    """
    return (
        len(data) >= WAV_RIFF_HEADER_SIZE
        and data[:4] == b"RIFF"
        and data[8:WAV_RIFF_HEADER_SIZE] == b"WAVE"
    )


def _is_canonical_pcm16_wav_header(data: bytes) -> bool:
    """
    Return whether the WAV header uses the supported canonical PCM16 layout.

    :param data: WAV response bytes.
    :return: True if the header describes canonical PCM16 data; otherwise, False.
    """
    return (
        len(data) >= PCM_WAV_HEADER_SIZE
        and data[12:16] == b"fmt "
        and int.from_bytes(data[16:20], "little") == WAV_FMT_CHUNK_SIZE
        and int.from_bytes(data[20:22], "little") == 1
        and int.from_bytes(data[34:36], "little") == PCM_BITS_PER_SAMPLE
        and data[36:40] == b"data"
    )


def _validated_pcm16_dimensions(
    sample_rate: object, channels: object
) -> tuple[int, int] | None:
    """
    Return valid PCM16 sample-rate and channel values.

    :param sample_rate: Sample rate parsed from metadata or a WAV header.
    :param channels: Channel count parsed from metadata or a WAV header.
    :return: The positive integer values, or None if either value is invalid.
    """
    if type(sample_rate) is not int or sample_rate <= 0:
        return None
    if type(channels) is not int or channels <= 0:
        return None
    return sample_rate, channels


def _finite_wav_pcm16_payload_bytes(
    data: bytes,
    riff_size: int,
    data_size: int,
    complete: bool,
) -> int:
    """
    Validate finite WAV chunk sizes and return available PCM payload bytes.

    :param data: WAV response bytes received so far.
    :param riff_size: Finite RIFF size from the WAV header.
    :param data_size: Finite data chunk size from the WAV header.
    :param complete: Whether the full response body has arrived.
    :return: Available bytes belonging to the WAV data chunk.
    :raises ValueError: If chunk boundaries are invalid or a complete WAV is
        truncated or contains malformed trailing chunks.
    """
    riff_end: int = riff_size + 8
    data_end: int = PCM_WAV_HEADER_SIZE + data_size
    padded_data_end: int = data_end + (data_size & 1)

    if riff_end < PCM_WAV_HEADER_SIZE or padded_data_end > riff_end:
        raise ValueError(
            "[UNUSABLE_BACKEND_RESPONSE] WAV data chunk exceeds RIFF boundary"
        )

    if complete:
        if data_end > len(data):
            raise ValueError("[UNUSABLE_BACKEND_RESPONSE] truncated WAV data chunk")
        if riff_end > len(data):
            raise ValueError("[UNUSABLE_BACKEND_RESPONSE] truncated WAV RIFF container")
        _validate_wav_trailing_chunks(data, padded_data_end, riff_end)

    # Bytes after the declared data chunk belong to other RIFF chunks.
    return min(max(0, len(data) - PCM_WAV_HEADER_SIZE), data_size)


def _wav_pcm16_payload_bytes(
    data: bytes,
    *,
    complete: bool,
    allow_unknown_length: bool,
) -> int | None:
    """
    Validate a WAV header and return its PCM payload size when supported.

    :param data: WAV response bytes received so far.
    :param complete: Whether the full response body has arrived.
    :param allow_unknown_length: Whether streaming WAV headers may use unknown
        RIFF and data sizes.
    :return: PCM payload size in bytes, or None for non-PCM16 WAV data or an
        incomplete header received during streaming.
    :raises ValueError: If the complete WAV header is truncated, its chunk
        boundaries are malformed, or unknown sizes are not allowed.
    """
    if not _is_riff_wave(data):
        return None

    if len(data) < PCM_WAV_HEADER_SIZE:
        if complete:
            raise ValueError("[UNUSABLE_BACKEND_RESPONSE] truncated PCM16 WAV header")
        return None

    if not _is_canonical_pcm16_wav_header(data):
        return None

    riff_size: int = int.from_bytes(data[4:8], "little")
    data_size: int = int.from_bytes(data[40:44], "little")
    has_unknown_riff_size: bool = riff_size == WAV_UNKNOWN_SIZE
    has_unknown_data_size: bool = data_size == WAV_UNKNOWN_SIZE

    if has_unknown_riff_size or has_unknown_data_size:
        if allow_unknown_length and has_unknown_riff_size and has_unknown_data_size:
            # Omni streaming WAVs end at transport EOF, so count bytes received
            # after the data header.
            return len(data) - PCM_WAV_HEADER_SIZE
        raise ValueError(
            "[UNUSABLE_BACKEND_RESPONSE] unknown-length WAV header "
            "outside a streaming response"
        )

    return _finite_wav_pcm16_payload_bytes(
        data,
        riff_size,
        data_size,
        complete,
    )


def _pcm16_layout(
    data: bytes,
    audio_format: str,
    sample_rate_hint: int | None,
    channels_hint: int | None,
    *,
    complete: bool = True,
    allow_unknown_length: bool = False,
) -> tuple[int, int, int, int] | None:
    """
    Return (sample_rate, channels, header_bytes, frame_count) for PCM16 audio.
    Finite WAV sizes are validated when complete. Unknown WAV sizes are accepted
    only when the caller identifies a streaming response.

    :param data: PCM or WAV response bytes.
    :param audio_format: Response format, such as ``"pcm"`` or ``"wav"``.
    :param sample_rate_hint: Sample rate for headerless PCM data.
    :param channels_hint: Channel count for headerless PCM data.
    :param complete: Whether the full response body has arrived.
    :param allow_unknown_length: Whether streaming WAV headers may use unknown
        RIFF and data sizes.
    :return: ``(sample_rate, channels, header_bytes, frame_count)``, or None
        when the format, layout, or incomplete streaming payload is unsupported.
    :raises ValueError: If a completed PCM payload has an incomplete frame or
        WAV data has an invalid or truncated container.
    """
    sample_rate: int | None
    channels: int | None
    header_bytes: int
    payload_bytes: int | None

    if audio_format == "wav":
        payload_bytes = _wav_pcm16_payload_bytes(
            data,
            complete=complete,
            allow_unknown_length=allow_unknown_length,
        )
        if payload_bytes is None:
            return None

        sample_rate = int.from_bytes(data[24:28], "little")
        channels = int.from_bytes(data[22:24], "little")
        header_bytes = PCM_WAV_HEADER_SIZE
    elif audio_format in ("pcm", "pcm16"):
        sample_rate = sample_rate_hint
        channels = channels_hint
        header_bytes = 0
        payload_bytes = len(data)
    else:
        return None

    if payload_bytes < 0:
        return None

    dimensions = _validated_pcm16_dimensions(sample_rate, channels)
    if dimensions is None:
        return None
    sample_rate, channels = dimensions

    bytes_per_frame: int = PCM16_BYTES_PER_SAMPLE * channels
    if payload_bytes % bytes_per_frame:
        if complete:
            raise ValueError("[UNUSABLE_BACKEND_RESPONSE] incomplete PCM16 frame")
        return None

    return sample_rate, channels, header_bytes, payload_bytes // bytes_per_frame


def _playable_pcm_chunk_timings(
    chunks: list[bytes],
    arrivals: list[float | None],
    header_bytes: int,
    bytes_per_frame: int,
) -> tuple[list[float], list[int]] | None:
    """Group network chunks by when they complete playable PCM frames.

    :param chunks: Audio byte chunks in arrival order.
    :param arrivals: Arrival timestamp for each corresponding chunk.
    :param header_bytes: Leading container bytes to exclude, such as a WAV header.
    :param bytes_per_frame: Bytes required to complete one PCM frame.
    :return: Arrival times and aligned byte counts, or None if a playable chunk
        has no arrival timestamp.
    :raises ValueError: If bytes_per_frame is not positive or the chunk and
        arrival lists have different lengths.
    """
    if bytes_per_frame <= 0:
        raise ValueError("bytes_per_frame must be positive")

    header_remaining: int = header_bytes
    pending_frame_bytes: int = 0
    times: list[float] = []
    sizes: list[int] = []

    for chunk, arrival in zip(chunks, arrivals, strict=True):
        skipped: int = min(len(chunk), header_remaining)
        header_remaining -= skipped
        pcm_bytes: int = len(chunk) - skipped

        available_bytes: int = pending_frame_bytes + pcm_bytes
        playable_bytes: int = available_bytes - available_bytes % bytes_per_frame
        pending_frame_bytes = available_bytes - playable_bytes

        # A partial frame cannot be played yet; carry its bytes to the next chunk.
        if playable_bytes == 0:
            continue
        if arrival is None:
            return None

        times.append(arrival)
        sizes.append(playable_bytes)

    return times, sizes
