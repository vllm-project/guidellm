---
weight: 45
---

# Synthetic Audio Data

GuideLLM can synthesize audio clips on the fly so you can benchmark audio-serving configurations without providing a dataset of recordings. The `synthetic_audio` data source generates encoded mono audio in an `audio` column. You can combine it with text data for multimodal requests.

Synthetic audio lets you control clip duration, sample rate, waveform content, and format. Sine waves, noise, and silence do not contain meaningful speech: use actual recordings when evaluating transcription accuracy, audio understanding, or voice cloning.

## Prerequisites

Install GuideLLM with the `audio` extra:

```bash
pip install 'guidellm[audio]'
```

You also need a server and model that support the selected endpoint. To try these examples with simulated responses, follow the [Audio Mock Server setup](audio_mock_server.md#setup). TorchCodec encoding depends on a compatible PyTorch and FFmpeg installation; see the [TorchCodec installation instructions](https://github.com/pytorch/torchcodec#installing-torchcodec).

## Synthetic audio

Use `--data kind=synthetic_audio` to generate an audio clip for each dataset row. The defaults produce one second of a 16 kHz sine wave encoded as WAV. Configure the source to choose a different duration, rate, content, or format.

### Example commands

Send two-second WAV clips to a compatible transcription endpoint:

```bash
guidellm run \
  --backend kind=openai_http,target=http://localhost:8000,request_format=/v1/audio/transcriptions,stream=false \
  --data kind=synthetic_audio,duration_seconds=2,sample_rate=16000,content=sine,format=wav \
  --profile kind=synchronous \
  --constraint kind=max_requests,count=10
```

Combine audio with synthetic text for a Chat request. This example maps the synthetic text source's conversation payload and the audio source to the same request:

```bash
guidellm run \
  --backend kind=openai_http,target=http://localhost:8000,request_format=/v1/chat/completions \
  --data kind=synthetic_text,prompt_tokens=32,output_tokens=64 \
  --data kind=synthetic_audio,duration_seconds=2,sample_rate=16000,content=noise,format=wav \
  --data-column-mapper '{"kind":"generative_column_mapper","column_mappings":{"conversation_turns_column":"0.conversation_turns","audio_column":"1.audio"}}' \
  --profile kind=synchronous \
  --constraint kind=max_requests,count=10
```

The selected model must support audio input for its Chat endpoint. The benchmark uses the model's tokenizer by default; specify `--tokenizer kind=huggingface_auto,model=<path-or-id>` if that tokenizer is unavailable. For an example with the mock server and an explicit tokenizer, see [Chat Audio Input](audio_mock_server.md#chat-audio-input-with-text-output).

### Configuration options

| Parameter          | Default | Description                                                                                                     |
| ------------------ | ------- | --------------------------------------------------------------------------------------------------------------- |
| `duration_seconds` | `1.0`   | Positive duration of each clip in seconds. The sample count is rounded to the configured sample rate.           |
| `sample_rate`      | `16000` | Positive sample rate in Hz.                                                                                     |
| `content`          | `sine`  | `sine`, `noise`, or `silence`. Sine frequency and noise are generated per row.                                  |
| `format`           | `wav`   | Encoded format: `wav`, `mp3`, `flac`, `ogg`, or `aac`. Codec availability depends on the installed audio stack. |

## Notes

- Synthetic audio is an unbounded source. Use a request or duration constraint to stop a benchmark. `--data-loader kind=pytorch,samples=100` creates a fixed pool of generated rows for reuse across dataset iterations.
- To reproduce per-source sine or noise waveforms, keep `--seed`, the order of all `--data` sources, the generated row index, and the audio settings in a fixed order. GuideLLM assigns each source a seed in source order (audio alone receives a different seed than audio after synthetic_text, so sine and noise waveforms differ).
- Synthetic audio is already encoded. The `encode_media` preprocessor passes it through unchanged, so set the output `format` and `sample_rate` on `synthetic_audio` itself.
- Input audio metrics and available token counts depend on the endpoint and server response. See [Input Audio Metrics](audio_metrics.md#input-audio-metrics).
- For reference audio in speech generation, map `audio_column` to a reference recording and `ref_text_column` to its transcript when required by the model. See [Voice Cloning](audio_output.md#voice-cloning).
