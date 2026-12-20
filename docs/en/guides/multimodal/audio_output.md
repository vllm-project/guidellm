---
weight: 5
---

# Audio Output Benchmarking

Use `/v1/audio/speech` for text-to-speech and voice cloning, or `/v1/chat/completions` for conversational responses containing audio. This guide covers complete responses, Speech SSE, raw audio streaming, and Chat audio. For recordings sent to ASR or Chat models, see [Audio Input](audio_input.md).

## Setup

Install [GuideLLM audio dependencies](audio.md#setup). Audio decoding and encoding use TorchCodec and require a compatible PyTorch installation and FFmpeg libraries. See the [TorchCodec installation instructions](https://github.com/pytorch/torchcodec#installing-torchcodec). The inference server can run in a separate environment and on another machine.

The examples use vLLM-Omni. Follow its [installation instructions](https://docs.vllm.ai/projects/vllm-omni/en/latest/getting_started/installation/) and the serving instructions for your model and installed release. GuideLLM's audio extra does not install the inference server.

Examples below describe supported request shapes; they are not results from a live model validation. Server launch examples follow current official documentation, reviewed December 16, 2026. Record server/package versions and deployment configuration with any benchmark used for comparison.

## Model and backend support

### GuideLLM backends

| GuideLLM backend and server                       | Audio guidance                                                                                                                   |
| ------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| `openai_http` targeting vLLM-Omni                 | Speech and supported single-choice Chat audio responses described here.                                                          |
| `openai_http` targeting standard vLLM             | Existing ASR, translation, and Chat input depend on the selected model. Do not infer generated audio support from input support. |
| `openai_http` targeting another compatible server | The request fields, response shape, stream protocol, and usage fields must match GuideLLM's handlers.                            |
| `vllm_python_async`, `vllm_python_batch`          | The HTTP Speech and Chat audio output handlers are not added to these backends.                                                  |
| `openai_websocket`                                | Existing realtime transcription uses a separate protocol; it is not Omni full-duplex audio generation.                           |

### Model examples

| Model                                  | Endpoint and use                        | Compatibility evidence                                                                  |
| -------------------------------------- | --------------------------------------- | --------------------------------------------------------------------------------------- |
| `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` | Speech with preset voices               | Official Speech API and TTS serving examples.                                           |
| `Qwen/Qwen3-TTS-12Hz-1.7B-Base`        | Speech conditioned on reference audio   | Official voice-cloning task. Check required reference fields.                           |
| `mistralai/Voxtral-4B-TTS-2603`        | Dedicated speech generation             | Listed by the official Speech API.                                                      |
| `k2-fsa/OmniVoice`                     | Speech with model-specific conditioning | Listed by the official Speech API; use its model-specific voice/reference instructions. |
| `Qwen/Qwen3-Omni-30B-A3B-Instruct`     | Chat text, audio, or both               | Official guide documents both fields in one choice and streaming output.                |

These are documented server contracts that align with the client paths, not an exhaustive list of models tested with GuideLLM. Additional speech families and their restrictions are maintained in the [Speech API](https://docs.vllm.ai/projects/vllm-omni/en/latest/serving/speech_api/) and [TTS serving guide](https://docs.vllm.ai/projects/vllm-omni/en/latest/user_guide/examples/online_serving/text_to_speech/).

The handler accepts a single completion choice with index zero. The [Qwen2.5-Omni complete text/audio example](https://docs.vllm.ai/projects/vllm-omni/en/latest/user_guide/examples/online_serving/qwen2_5_omni/) uses separate text and audio choices; that documented response is incompatible with this handler. Do not treat the model family's presence in Omni as a blanket GuideLLM compatibility claim.

## Complete speech response

Start Qwen3-TTS in the vLLM-Omni environment. Run the command from a checkout where the deployment config exists:

```bash
vllm serve Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice \
  --deploy-config vllm_omni/deploy/qwen3_tts.yaml \
  --omni --port 8091 --trust-remote-code \
  --stage-overrides '{"0":{"enforce_eager":true},"1":{"enforce_eager":true}}'
```

This launch follows the [official Speech quick start](https://docs.vllm.ai/projects/vllm-omni/en/latest/serving/speech_api/#quick-start); deployment flags and hardware requirements can differ by release.

In the GuideLLM environment, benchmark a natural-language utterance:

```bash
guidellm run \
  --backend '{"kind":"openai_http","target":"http://localhost:8091","model":"Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice","request_format":"/v1/audio/speech","stream":false,"extras":{"body":{"response_format":"wav","voice":"vivian","language":"English","max_new_tokens":512}}}' \
  --tokenizer kind=huggingface_auto,model=gpt2 \
  --data '{"kind":"in_memory_dict","data":{"prompt":["Welcome to this demonstration of generated speech."]}}' \
  --profile kind=synchronous \
  --constraint kind=max_requests,count=10 \
  --output kind=json,path=speech_complete.json \
  --output kind=csv,path=speech_complete.csv \
  --output kind=html,path=speech_complete.html
```

`stream=false` requests the complete binary clip. `voice`, `language`, and `max_new_tokens` are sent through `extras.body`. The repeated utterance makes this a small functional example; use varied representative prompts for performance comparisons. `max_requests` is a cap; finite source data may end the run earlier.

The explicit GPT-2 tokenizer provides client text processing without requiring a TTS checkpoint to expose an AutoTokenizer-compatible tokenizer. It does not change the server model. Client token counts use this tokenizer and may differ from server counts; the default metric preference uses reported response values when available. For controlled token-length workloads, select and record the tokenizer appropriate to the experiment.

## Speech streaming

### Speech SSE

Using the same server, select Speech events explicitly:

```bash
guidellm run \
  --backend '{"kind":"openai_http","target":"http://localhost:8091","model":"Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice","request_format":"/v1/audio/speech","stream":true,"extras":{"body":{"response_format":"pcm","stream_format":"sse","voice":"vivian","language":"English","max_new_tokens":512}}}' \
  --tokenizer kind=huggingface_auto,model=gpt2 \
  --data '{"kind":"in_memory_dict","data":{"prompt":["Welcome to this demonstration of generated speech."]}}' \
  --profile kind=synchronous \
  --constraint kind=max_requests,count=10 \
  --output kind=json,path=speech_sse.json \
  --output kind=csv,path=speech_sse.csv \
  --output kind=html,path=speech_sse.html
```

GuideLLM reads base64 audio from `speech.audio.delta` events and usage/duration from `speech.audio.done` when supplied. The stream must reach the done event. This mode can provide both audio timing and server token usage; their availability still depends on the response fields.

### Raw audio streaming

Use `stream_format=audio` for raw bytes:

```bash
guidellm run \
  --backend '{"kind":"openai_http","target":"http://localhost:8091","model":"Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice","request_format":"/v1/audio/speech","stream":true,"extras":{"body":{"response_format":"pcm","stream_format":"audio","voice":"vivian","language":"English","max_new_tokens":512}}}' \
  --tokenizer kind=huggingface_auto,model=gpt2 \
  --data '{"kind":"in_memory_dict","data":{"prompt":["Welcome to this demonstration of generated speech."]}}' \
  --profile kind=synchronous \
  --constraint kind=max_requests,count=10 \
  --output kind=json,path=speech_raw.json \
  --output kind=csv,path=speech_raw.csv \
  --output kind=html,path=speech_raw.html
```

The handler collects received bytes and PCM/WAV frame timing. It does not extract token usage for raw Speech streams. Known request-side input metrics can remain available, but output audio tokens are unavailable. See the [output availability table](audio_metrics.md#output-metric-availability).

For Omni HTTP streaming, use PCM or WAV and omit `speed` or set it to `1.0`; individual models can narrow these options. [Official response format contract](https://docs.vllm.ai/projects/vllm-omni/en/latest/serving/speech_api/#response-format)

| Desired mode  | Backend `stream` | `extras.body.stream_format` |
| ------------- | ---------------- | --------------------------- |
| Complete clip | `false`          | Omit                        |
| Speech SSE    | `true`           | `sse`                       |
| Raw bytes     | `true`           | `audio`                     |

An explicit `stream_format` enables streaming even when `stream` is false. With no format, `stream=true` selects SSE. Use consistent settings to make benchmark configurations reproducible.

## Chat audio output

Start the model in the vLLM-Omni environment:

```bash
vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni --port 8091
```

See the [Qwen3-Omni serving guide](https://docs.vllm.ai/projects/vllm-omni/en/latest/user_guide/examples/online_serving/qwen3_omni/) for deployment and hardware requirements. Then request combined output:

```bash
guidellm run \
  --backend '{"kind":"openai_http","target":"http://localhost:8091","model":"Qwen/Qwen3-Omni-30B-A3B-Instruct","request_format":"/v1/chat/completions","stream":true,"extras":{"body":{"modalities":["text","audio"],"max_tokens":128}}}' \
  --tokenizer kind=huggingface_auto,model=gpt2 \
  --data '{"kind":"in_memory_dict","data":{"prompt":["Briefly explain why the sky looks blue."]}}' \
  --profile kind=synchronous \
  --constraint kind=max_requests,count=10 \
  --output kind=json,path=chat_audio.json \
  --output kind=csv,path=chat_audio.csv \
  --output kind=html,path=chat_audio.html
```

Use `modalities=["audio"]` for audio output or `["text"]` for text output when supported by the deployment. Set `stream=false` for a complete response. Audio and text can coexist in one choice. Audio-only payloads do not become text token events. For a complete response, `message.audio.transcript` is stored with the audio in `output_media`; it does not populate `response.text`. If `message.content` is absent, text-specific metrics remain **unset**. Audio packet count is separate from a text token count.

To include input audio, repeat `--data` with a recording source and map its audio column alongside the prompt. The [combined mock example](audio_mock_server.md#audio-input-and-output-in-one-chat-run) demonstrates the complete CLI shape. Replace its synthetic waveform with real speech for representative conversational workloads.

## Voice cloning

Use a model and deployment that support reference conditioning, such as the Qwen3-TTS Base variant described by the [official TTS examples](https://docs.vllm.ai/projects/vllm-omni/en/latest/user_guide/examples/online_serving/text_to_speech/). Start the model in the Omni environment, replacing the CustomVoice server on port 8091:

```bash
vllm serve Qwen/Qwen3-TTS-12Hz-1.7B-Base \
  --omni --port 8091
```

In the GuideLLM environment, this example reads a real recording from LibriSpeech and its matching transcript:

```bash
guidellm run \
  --backend '{"kind":"openai_http","target":"http://localhost:8091","model":"Qwen/Qwen3-TTS-12Hz-1.7B-Base","request_format":"/v1/audio/speech","stream":false,"extras":{"body":{"task_type":"Base","response_format":"wav","max_new_tokens":512}}}' \
  --tokenizer kind=huggingface_auto,model=gpt2 \
  --data '{"kind":"in_memory_dict","data":{"prompt":["This sentence should use the reference voice."]}}' \
  --data '{"kind":"huggingface","source":"openslr/librispeech_asr","load_kwargs":{"name":"clean","split":"test"}}' \
  --data-column-mapper '{"kind":"generative_column_mapper","column_mappings":{"text_column":"0.prompt","audio_column":"1.audio","ref_text_column":"1.text"}}' \
  --profile kind=synchronous \
  --constraint kind=max_requests,count=10 \
  --output kind=json,path=voice_clone.json \
  --output kind=csv,path=voice_clone.csv
```

| GuideLLM column                          | Speech field | Meaning                                                  |
| ---------------------------------------- | ------------ | -------------------------------------------------------- |
| `text_column` (with any `prefix_column`) | `input`      | Text to synthesize.                                      |
| `audio_column`                           | `ref_audio`  | Reference recording, encoded as a base64 audio data URL. |
| `ref_text_column`                        | `ref_text`   | Transcript of the reference recording.                   |

`ref_text` and `reference_text` are recognized transcript aliases, but explicit mappings avoid confusing a transcript with synthesis text. Reference requirements, supported languages, number of recordings, and voice controls belong to the selected model. The Speech handler does not support multiturn history.

## Workload size and generation limits

For controlled synthetic text, replace the data source with `--data kind=synthetic_text,prompt_tokens=32,output_tokens=512`. The Speech handler maps `output_tokens` to `max_new_tokens`. This is a generation limit, not requested audio seconds or measured output tokens. Avoid specifying a second conflicting limit in `extras.body`.

Text length, reference duration, model settings, and generation limits can all change the workload. For load comparisons, keep them fixed and change the profile, for example `--profile kind=concurrent,streams=4`. Start with `synchronous` to inspect individual requests, then compare concurrent runs using audio throughput and aggregate RTF. Do not compare token rates across different audio tokenizers as though the tokens represented equal durations.

Servers may stop speech at a token budget. GuideLLM does not expose `x-audio-truncated` or the SSE `truncated` flag as a metric in this implementation. An HTTP success alone does not establish that the full sentence was spoken; inspect representative clips and the server's generation limits. [Omni truncation behavior](https://docs.vllm.ai/projects/vllm-omni/en/latest/serving/speech_api/#truncated-audio)

## Find the results

The commands explicitly save JSON, CSV, and optionally HTML. Specifying any `--output` replaces the default file output list, so repeat it for each desired format. Files are written relative to the command's working directory unless an absolute output path is supplied. Repeating a command with the same paths replaces its reports.

Look for **Audio Metrics Statistics**, **Audio Generation Statistics**, and **Audio Benchmark Summary** in the console. See [Audio Metrics](audio_metrics.md#output-audio-metrics) for the full matrix, units, JSON paths, and CSV/HTML locations. Complete responses provide no stream TTFP or continuity measurements.

## Troubleshooting

### Missing PCM layout

Headerless PCM16 needs its actual sample rate and channel count. When response metadata is missing, add backend fields such as `audio_output_sample_rate=24000,audio_output_channels=1`. These are measurement hints, not server conversion settings. A wrong hint produces wrong duration and RTF. Without usable layout, bytes and any known server duration can survive while frame count remains unavailable.

### Incomplete streams

Speech SSE must contain `speech.audio.done`; `speech.audio.error` fails the request. Chat audio must include a choice finish reason and `[DONE]`. A disconnected stream is not equivalent to a completed clip. Raw byte streams cannot provide the same terminal usage or structured error information.

### Unsupported response shapes

Use a single Chat choice with index zero. Complete responses carry generated audio in `message.audio`; supported streams carry it in `delta.audio` or in an audio-marked delta’s base64 `content`. Audio in content-list parts is not parsed. A matching endpoint name alone does not guarantee a matching response shape. Unsupported/malformed audio or undecodable payloads can fail the request.

The new output handling covers HTTP Speech and Chat. It does not implement Omni's dedicated Speech batch endpoint, incremental text-input Speech WebSocket, full-duplex realtime protocol, or generated audio parsing for `/v1/responses`.
