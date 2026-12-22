---
weight: 7
---

# Audio Mock Server

Use GuideLLM's built-in mock server to exercise audio requests, response parsing, and reports without loading an inference model. This guide covers input audio mocks first, then generated audio mocks. The responses are simulated; the resulting measurements do not characterize a real speech model.

## Setup

Install [GuideLLM with audio support](audio.md#setup). Start the mock server in a terminal:

```bash
guidellm mock-server \
  --host 127.0.0.1 \
  --port 8000 \
  --model gpt2 \
  --processor gpt2 \
  --workers 1
```

`gpt2` identifies a tokenizer and the mock model name; no GPT-2 inference weights are loaded. The server's `--processor` and the benchmark's `--tokenizer` use the same tokenizer for consistent text counts. An initial download may be required. If `--processor` is omitted, the server uses its built-in approximate tokenizer instead.

In another terminal, check the server:

```bash
curl http://localhost:8000/health
curl http://localhost:8000/v1/models
```

The health response should indicate `healthy`, and the model list should include `gpt2`. Keep the server running while issuing benchmark commands below. Stop it with Ctrl-C. Each example saves JSON, CSV, and HTML with distinct names in the working directory. Repeating an example replaces those files.

## Input audio mocks

### Transcription

Generate a two-second 16 kHz mono clip and send it as a multipart upload:

```bash
guidellm run \
  --backend kind=openai_http,target=http://localhost:8000,model=gpt2,request_format=/v1/audio/transcriptions,stream=false \
  --tokenizer kind=huggingface_auto,model=gpt2 \
  --data kind=synthetic_audio,duration_seconds=2,sample_rate=16000,content=sine,format=wav \
  --profile kind=synchronous \
  --constraint kind=max_requests,count=5 \
  --output kind=json,path=mock_transcription.json \
  --output kind=csv,path=mock_transcription.csv \
  --output kind=html,path=mock_transcription.html
```

The server returns fabricated transcription text. Input metrics should describe two seconds and 32,000 frames of prepared audio; byte size includes the WAV container. Token usage is simulated. This complete response has request latency and text counts, with no text stream timing or output audio metrics.

### Translation

The translation route accepts the same input upload shape:

```bash
guidellm run \
  --backend kind=openai_http,target=http://localhost:8000,model=gpt2,request_format=/v1/audio/translations,stream=false \
  --tokenizer kind=huggingface_auto,model=gpt2 \
  --data kind=synthetic_audio,duration_seconds=2,sample_rate=16000,content=noise,format=wav \
  --profile kind=synchronous \
  --constraint kind=max_requests,count=5 \
  --output kind=json,path=mock_translation.json \
  --output kind=csv,path=mock_translation.csv \
  --output kind=html,path=mock_translation.html
```

The returned text is a fixed mock translation. Changing `content` does not test translation correctness. The mock transcription and translation routes return JSON responses, so explicitly use `stream=false` for both.

### Chat audio input with text output

Combine a text source with synthetic audio and explicitly map both:

```bash
guidellm run \
  --backend '{"kind":"openai_http","target":"http://localhost:8000","model":"gpt2","request_format":"/v1/chat/completions","stream":true,"extras":{"body":{"max_tokens":16}}}' \
  --tokenizer kind=huggingface_auto,model=gpt2 \
  --data '{"kind":"in_memory_dict","data":{"prompt":["Describe the sound in this recording."]}}' \
  --data kind=synthetic_audio,duration_seconds=2,sample_rate=16000,content=sine,format=wav \
  --data-column-mapper '{"kind":"generative_column_mapper","column_mappings":{"text_column":"0.prompt","audio_column":"1.audio"}}' \
  --profile kind=synchronous \
  --constraint kind=max_requests,count=5 \
  --output kind=json,path=mock_chat_input.json \
  --output kind=csv,path=mock_chat_input.csv \
  --output kind=html,path=mock_chat_input.html
```

The mock generates text independently of the recording's content. Input audio is sent as a base64 `input_audio` Chat part. Text streaming can produce TTFT and applicable token latency measurements. It produces no output audio because no audio output modality was requested.

### Input controls and limitations

| Setting                                                     | Effect                                                                                                                                |
| ----------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------- |
| Data `duration_seconds`, `sample_rate`, `content`, `format` | Controls the generated input clip. Defaults and supported formats are in [Synthetic Audio Data](../datasets.md#synthetic-audio-data). |
| Server `--audio-tokens-per-second`                          | Controls approximate audio input token charging; default `25.0`.                                                                      |
| Server `--processor`                                        | Selects tokenization of mock text.                                                                                                    |
| Backend `stream=false`                                      | Required for the mock transcription/translation JSON responses.                                                                       |
| Chat `max_tokens` and server `--output-tokens`              | Bound simulated text output; they do not set input audio duration.                                                                    |

Mock audio usage estimates duration from payload size and format, rather than decoding the recording as an inference model would. It can differ from the prepared waveform duration, especially for compressed formats or different sample rates. With default response preference, a supported returned input duration can override the prepared duration. Use [metric preference](audio_metrics.md#input-metric-availability) when investigating this difference, and inspect both sent data and reported metrics.

The transcription/translation mock usage reports aggregate prompt tokens without a modality breakdown. The request can therefore have a known total while its audio token count remains unavailable. Chat usage accounting follows its own response shape. Do not treat mock token counts as a real model's audio tokenizer output.

## Output audio mocks

### Complete Speech response

```bash
guidellm run \
  --backend '{"kind":"openai_http","target":"http://localhost:8000","model":"gpt2","request_format":"/v1/audio/speech","stream":false,"extras":{"body":{"response_format":"wav"}}}' \
  --tokenizer kind=huggingface_auto,model=gpt2 \
  --data kind=synthetic_text,prompt_tokens=16,output_tokens=32 \
  --profile kind=synchronous \
  --constraint kind=max_requests,count=5 \
  --output kind=json,path=mock_speech_complete.json \
  --output kind=csv,path=mock_speech_complete.csv \
  --output kind=html,path=mock_speech_complete.html
```

The server returns approximately 0.4 seconds of mono PCM16 silence in a WAV container, at 16 kHz by default: 6,400 frames. Expect bytes, frames, duration, RTF, and benchmark audio aggregates. Complete responses have no audio TTFP or continuity observations. The mock explicitly reports zero input/output token usage for this Speech response.

The synthetic text `output_tokens=32` becomes Speech `max_new_tokens`, but the mock always generates its fixed clip. It does not use the budget to synthesize 32 audio tokens or a corresponding duration.

### Speech SSE

```bash
guidellm run \
  --backend '{"kind":"openai_http","target":"http://localhost:8000","model":"gpt2","request_format":"/v1/audio/speech","stream":true,"extras":{"body":{"response_format":"pcm","stream_format":"sse"}}}' \
  --tokenizer kind=huggingface_auto,model=gpt2 \
  --data kind=synthetic_text,prompt_tokens=16,output_tokens=32 \
  --profile kind=synchronous \
  --constraint kind=max_requests,count=5 \
  --output kind=json,path=mock_speech_sse.json \
  --output kind=csv,path=mock_speech_sse.csv \
  --output kind=html,path=mock_speech_sse.html
```

The server sends two PCM payloads, layout metadata, and `speech.audio.done` with zero usage counts. Expect the same duration/frame totals as the complete response, plus audio TTFP and continuity measurements when timing/layout are usable. These audio events do not create text token iterations.

### Raw Speech stream

```bash
guidellm run \
  --backend '{"kind":"openai_http","target":"http://localhost:8000","model":"gpt2","request_format":"/v1/audio/speech","stream":true,"extras":{"body":{"response_format":"pcm","stream_format":"audio"}}}' \
  --tokenizer kind=huggingface_auto,model=gpt2 \
  --data kind=synthetic_text,prompt_tokens=16,output_tokens=32 \
  --profile kind=synchronous \
  --constraint kind=max_requests,count=5 \
  --output kind=json,path=mock_speech_raw.json \
  --output kind=csv,path=mock_speech_raw.csv \
  --output kind=html,path=mock_speech_raw.html
```

The server supplies sample rate/channel headers and raw PCM bytes. Expect generated duration and frame metrics and applicable audio timing. Output audio token usage is unavailable in this handler path, rather than the explicit zero reported in complete/SSE mock responses. Prepared input text counts can remain in final request metrics.

For either stream example, `response_format=wav` requests a WAV header followed by PCM payloads. Header-only bytes do not trigger Speech TTFP. The mock speech route accepts only `wav` and `pcm`; unsupported formats return HTTP 400.

### Chat text and audio output

```bash
guidellm run \
  --backend '{"kind":"openai_http","target":"http://localhost:8000","model":"gpt2","request_format":"/v1/chat/completions","stream":true,"extras":{"body":{"modalities":["text","audio"],"max_tokens":16}}}' \
  --tokenizer kind=huggingface_auto,model=gpt2 \
  --data kind=synthetic_text,prompt_tokens=16,output_tokens=16 \
  --profile kind=synchronous \
  --constraint kind=max_requests,count=5 \
  --output kind=json,path=mock_chat_output.json \
  --output kind=csv,path=mock_chat_output.csv \
  --output kind=html,path=mock_chat_output.html
```

Text is simulated using the ordinary Chat timing path. The mock then emits silent audio packets with waveform metadata. Its Chat audio defaults to 32 kHz mono and approximately 0.4 seconds total, or 12,800 frames. This differs from the Speech mock's default 16 kHz. Each streamed Chat packet is an independently wrapped WAV; byte totals therefore include multiple headers.

Repeat with `stream=false` for a complete Chat response, or set `modalities` to `["audio"]` to exercise audio-only output. The audio-only variant removes visible text content; it does not establish generated audio token usage. The mock's Chat usage does not provide a separate generated audio token count. Omit audio from `modalities` for text-only behavior. Tool-call response paths do not generate the mock audio described here.

For a complete audio-only response, use:

```bash
guidellm run \
  --backend '{"kind":"openai_http","target":"http://localhost:8000","model":"gpt2","request_format":"/v1/chat/completions","stream":false,"extras":{"body":{"modalities":["audio"]}}}' \
  --tokenizer kind=huggingface_auto,model=gpt2 \
  --data kind=synthetic_text,prompt_tokens=16,output_tokens=16 \
  --profile kind=synchronous \
  --constraint kind=max_requests,count=5 \
  --output kind=json,path=mock_chat_audio_only.json \
  --output kind=csv,path=mock_chat_audio_only.csv \
  --output kind=html,path=mock_chat_audio_only.html
```

Expect audio bytes, frames, duration, and RTF, with no stream TTFP or continuity. Inspect `output_metrics` to distinguish the missing audio token breakdown from any aggregate token total returned by the mock.

### Audio input and output in one Chat run

```bash
guidellm run \
  --backend '{"kind":"openai_http","target":"http://localhost:8000","model":"gpt2","request_format":"/v1/chat/completions","stream":true,"extras":{"body":{"modalities":["text","audio"],"max_tokens":16}}}' \
  --tokenizer kind=huggingface_auto,model=gpt2 \
  --data '{"kind":"in_memory_dict","data":{"prompt":["Listen and answer with a short spoken description."]}}' \
  --data kind=synthetic_audio,duration_seconds=2,sample_rate=16000,content=sine,format=wav \
  --data-column-mapper '{"kind":"generative_column_mapper","column_mappings":{"text_column":"0.prompt","audio_column":"1.audio"}}' \
  --profile kind=synchronous \
  --constraint kind=max_requests,count=5 \
  --output kind=json,path=mock_chat_both.json \
  --output kind=csv,path=mock_chat_both.csv \
  --output kind=html,path=mock_chat_both.html
```

Inspect input and output seconds separately: they describe a two-second prepared input and a fixed approximately 0.4-second generated clip. The output is not conditioned on the sound. A finite source in a combined dataset can end the run before the request cap.

### Output controls and limitations

| Control                                              | Speech mock                          | Chat mock                                                                                                                                   |
| ---------------------------------------------------- | ------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------- |
| `response_format`                                    | `wav` or `pcm`                       | Generated payloads follow the mock's WAV implementation.                                                                                    |
| Request body `sample_rate`                           | Positive integer; default 16 kHz     | Does not select the fixed Chat mock's rate.                                                                                                 |
| Server `--request-latency`                           | Not applied                          | Not applied to Chat completions.                                                                                                            |
| Server `--ttft-ms`, `--itl-ms` and their deviations  | Not applied                          | TTFT delays complete and streamed Chat responses; ITL adds waits when text tokens are generated. Neither independently paces audio packets. |
| Server `--output-tokens`                             | Does not change fixed audio duration | Controls simulated text, subject to request limits.                                                                                         |
| Voice/reference fields                               | Do not perform voice cloning         | Do not perform voice conditioning.                                                                                                          |
| `--fail-after-requests`, `--max-concurrent-requests` | Common generation wrapper applies    | Common generation wrapper applies.                                                                                                          |

The mock emits Speech packets without configured audio delays. Chat audio packets also have no independent pacing control. HTTP buffering can coalesce packets into one client arrival. Very small TTFP/RTF, zero underrun, or continuity `1` therefore demonstrate this simulated path only. The mock cannot exercise a tunable audio underrun scenario through its current CLI.

Failure counts and concurrency limits use the generation wrapper for Speech/Chat. The transcription/translation routes do not use that wrapper. Use one worker for deterministic counter behavior, restart to reset accepted-request counts, and remember that generation requests during backend validation can also consume the count. For example, restart with `--fail-after-requests 2` to inspect a Speech/Chat error path; the exact number of measured successes depends on setup requests.

## Inspect and compare results

| Example                   | Expected distinguishing observations                                         |
| ------------------------- | ---------------------------------------------------------------------------- |
| Transcription/translation | Input waveform metrics and fabricated text; no generated audio.              |
| Input Chat                | Input audio and streamed text metrics; no generated audio.                   |
| Complete Speech           | Generated audio, explicit zero audio tokens, no TTFP/continuity.             |
| Speech SSE                | Generated audio, explicit zero audio tokens, applicable TTFP/continuity.     |
| Raw Speech                | Generated audio and applicable timing, unavailable output audio token usage. |
| Streamed Chat output      | Text/audio metrics together; audio usage count not supplied.                 |
| Combined Chat             | Separate input/output audio size and duration measurements.                  |

With `jq` installed, inspect request measurements without printing audio payloads:

```bash
jq '.benchmarks[].requests.successful[]? | {
  request_id,
  input_metrics,
  output_metrics
}' mock_speech_sse.json
```

Compare the same selection against `mock_speech_raw.json`. Inspect `metrics.audio` for aggregate distributions and rates. See [Audio Metrics](audio_metrics.md#finding-audio-results) for exact paths, missing-value handling, and console/CSV/HTML sections.

The commands in this page provide manual checks of the documented flows: confirm successful records, expected durations/frames, missing-versus-zero usage, and the presence/absence of streaming metrics. They do not establish real-model compatibility or speech quality. For real servers and meaningful recordings/prompts, continue with [Audio Input](audio_input.md) and [Audio Output](audio_output.md).
