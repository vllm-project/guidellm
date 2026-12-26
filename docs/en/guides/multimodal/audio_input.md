---
weight: 4
---

# Audio Input Benchmarking

This guide demonstrates how to benchmark audio models for tasks like Automatic Speech Recognition (ASR) (`audio/transcriptions`), Translation (`audio/translations`), and Audio Chat (`chat/completions`).

For generated speech, including Chat responses containing audio, see [Audio Output Benchmarking](audio_output.md). See [Audio Metrics](audio_metrics.md#input-audio-metrics) for input metric availability and [Audio Mock Server](audio_mock_server.md#input-audio-mocks) for examples without an inference model.

## Setup

First, ensure you have a running inference server and model compatible with the desired audio APIs. GuideLLM supports any OpenAI-compatible server that can handle audio inputs through chat/completions, audio/transcriptions, or audio/translations endpoints. For the benchmarking examples below, we’ll use vLLM serving a Whisper model for transcription and translation tasks and Ultravox for chat. Here are sample commands to start each of these servers:

```bash
# Whisper ASR/Translation
vllm serve openai/whisper-small

# Ultravox Audio Chat
vllm serve fixie-ai/ultravox-v0_5-llama-3_2-1b
```

Next, either on the same instance or another machine that can reach your server (recommended), install GuideLLM with audio support:

```bash
pip install 'guidellm[audio,recommended]'
```

Audio support also needs FFmpeg installed on that machine. See the multimodal [prerequisites](index.md#prerequisites).

Finally, ensure you have a dataset with supported audio files for benchmarking. GuideLLM can handle audio data from Hugging Face datasets, local files, URLs, etc. The transcription and Chat examples below use `openslr/librispeech_asr`; the translation example uses French audio from `google/fleurs`.

## Processing Options

All of the standard arguments for benchmarking apply to audio tasks as well, such as `--profile`, profile rate parameters, and `--constraint kind=max_requests,count=<n>`, among others. There are a few additional options that help control audio-specific data handling and request formatting.

### Data Loading

GuideLLM supports multiple methods for loading audio data. First, the overall data source must be deserializable by GuideLLM into a Hugging Face dataset. This includes local files, Hugging Face datasets, JSON files, etc.

Next, the desired audio column within the deserializable data source must be supported by GuideLLM’s audio data decoder/encoder. Supported formats include:

- Hugging Face Audio feature (preferred)
- Local file paths (e.g., .wav, .mp3, .flac)
- URLs pointing to audio files
- Encoded audio bytes (decode base64 text to bytes before supplying it; a base64 string is not accepted)
- Floating-point NumPy or PyTorch arrays with raw audio samples (one-dimensional mono or channel-first arrays)

Convert integer sample arrays to floating point before encoding. Raw floating-point arrays require a sample rate and are converted to float32 for encoding. For example, an audio item can be provided as `{"data": samples, "sample_rate": 16000}`, where `samples` has shape `(num_samples,)` for mono or `(num_channels, num_samples)` for multiple channels.

You can also generate audio without a dataset using `--data kind=synthetic_audio,duration_seconds=2,sample_rate=16000,content=sine,format=wav`. The generated column is `audio`. Supported content types are `sine`, `noise`, and `silence`; see [Synthetic Audio Data](../datasets.md#synthetic-audio-data) for all parameters. Synthetic waveforms exercise the serving path but do not contain meaningful speech for recognition or conversational tasks.

### Data Column Mapping

When specifying the dataset, generally, you will want to map the specific audio column to GuideLLM’s expected audio_column so it knows which data to process as audio. If nothing is specified, GuideLLM will attempt to auto-detect an audio column based on commonly used names such as audio, speech, wav, etc.

To specify the mapping, use the `--data-column-mapper` argument with a JSON string that specifies an existing column name for audio_column. For example, if your dataset has an audio column named speech_data, you would use:

```bash
--data-column-mapper '{"kind":"generative_column_mapper","column_mappings": {"audio_column": "speech_data"}}'
```

If you are combining multiple datasets (e.g., for prompts and audio), prepend the column name with the dataset index (starting at 0) or the dataset alias followed by a dot. For example, if the audio column is in the second dataset (index 1):

```bash
--data-column-mapper '{"kind":"generative_column_mapper","column_mappings": {"audio_column": "1.speech_data"}}'
```

### Media Encoding and Request Options

Already encoded audio records, including `synthetic_audio` output, pass through the media encoder unchanged. Set synthetic audio format and sample rate on the data source itself.

Audio data is encoded by the `encode_media` data preprocessor, which is part of the default data pipeline. Pass `audio_kwargs` to control how audio is preprocessed before it is included in requests. For example, to convert audio to 16 kHz WAV:

```bash
guidellm run \
  --backend "kind=openai_http,target=http://localhost:8000,request_format=/v1/audio/transcriptions" \
  --profile kind=synchronous \
  --data '{"kind":"huggingface","source":"openslr/librispeech_asr","load_kwargs":{"name":"clean","split":"test"}}' \
  --data-column-mapper '{"kind":"generative_column_mapper","column_mappings":{"audio_column":"audio"}}' \
  --data-preprocessor kind=encode_media,audio_kwargs.audio_format=wav,audio_kwargs.encode_sample_rate=16000
```

Or using JSON:

```bash
--data-preprocessor '{"kind":"encode_media","audio_kwargs":{"audio_format":"wav","encode_sample_rate":16000}}'
```

Supported `audio_kwargs` include:

- `sample_rate`: Sample rate of the input audio. Only required when it cannot be inferred, such as for raw NumPy or PyTorch arrays.
- `encode_sample_rate`: Target sample rate for the encoded audio (default: `16000` Hz).
- `audio_format`: Output format, for example `wav`, `mp3`, or `flac`. When omitted, the format is detected from the source codec and falls back to `wav`.
- `bitrate`: Bitrate for lossy formats such as mp3 (default: `64k`).
- `max_duration`: Truncate audio longer than this many seconds.
- `mono`: Whether to convert audio to mono (default: `true`).
- `file_name`: Optional file name to include in the output metadata, useful for endpoints that rely on filename extensions.

> [!WARNING]\
> Specifying any `--data-preprocessor` replaces the default preprocessors except for the column mapper. Include every preprocessor the run needs, for example `--data-preprocessor kind=encode_media,audio_kwargs.audio_format=wav`.

Request body parameters and headers are configured on the backend `extras` field. For example, when using vLLM's translation endpoint, identify French as the input language:

```bash
--backend '{"kind":"openai_http","target":"http://localhost:8000","request_format":"/v1/audio/translations","extras":{"body":{"language":"fr"}}}'
```

The `language` field describes the source audio. Whisper translation models produce English text. vLLM's separate `to_language` extension is supported only by some models; see the [vLLM Translations API](https://docs.vllm.ai/en/stable/serving/online_serving/speech_to_text/#translations-api) for model-specific options.

`extras` supports the `body`, `content`, `headers`, `params`, and `files` fields; see [Structured Chat Content Payloads](../backends.md#structured-chat-content-payloads).

To disable streaming responses (when the backend supports it), pass `stream=false` in the backend configuration:

```bash
--backend kind=openai_http,target=http://localhost:8000,stream=false
```

## Expected Results

GuideLLM captures comprehensive metrics across the entire request lifecycle, stored in `GenerativeRequestStats` and aggregated into `GenerativeMetrics`. Results are displayed in the console and saved to local files for further analysis.

### Output Files

- **`benchmarks.json`**: The complete hierarchical statistics object containing scheduler timings, request distributions, and detailed metric summaries for text and audio.
- **`benchmarks.csv`**: A one-row-per-benchmark export of summary metrics and distributions, useful for comparing strategies and sharing results.
- **`benchmarks.html`**: An optional visual report summarizing performance, written when `--output kind=html` is requested.

### Captured Metrics

In addition to request latency and applicable text response metrics such as Time to First Token (TTFT) and Inter-Token Latency (ITL), input audio benchmarks track:

- **Audio Tokens**: Number of audio tokens processed, when server usage provides or permits deriving the audio count. An unsplit input token total does not establish an audio token count.
- **Audio Frames**: Count of waveform frames, stored as `audio_samples`. Each frame contains one sample per channel.
- **Audio Seconds**: Total duration of audio content in seconds.
- **Audio Bytes**: Size of the audio payload in bytes.
- **Text Metrics**: Standard counts for Tokens, Words, and Characters are also tracked for transcriptions or chat responses.

TTFT and ITL require applicable streamed text events. Input audio alone does not produce output audio TTFP, RTF, or continuity metrics. A Chat run can also produce those metrics if the model generates audio; see [Audio Metrics](audio_metrics.md).

### Statistical Analysis

For available audio usage measurements, GuideLLM calculates statistical distributions including:

- **Values**: Mean, Median, P95, P99, Min, Max.
- **Rates**: Throughput per second (e.g., `audio_seconds/sec`).
- **Concurrency**: Measures of concurrent active processing.

These use the `StatusDistributionSummary` structure to track Successful, Incomplete, and Errored requests separately.

Unavailable measurements are excluded from distributions rather than treated as measured zeros. See [Audio Metrics](audio_metrics.md#missing-measurements-and-status-groups) for report paths and interpretation. The console excerpts below illustrate the existing input workflows; current reports label audio samples as **Frames**.

## Examples

### 1. Audio Transcription (ASR)

This benchmark tests Automatic Speech Recognition (ASR) models, such as Whisper, for converting audio to text. Use the Whisper vLLM serving command above or a similar model that supports the audio transcription endpoint. For this example, we use only the audio data from the LibriSpeech dataset. For text combined with audio in a Chat request, see the Audio Chat example.

**Command:**

```bash
guidellm run \
  --backend kind=openai_http,target=http://localhost:8000,request_format=/v1/audio/transcriptions \
  --profile kind=synchronous \
  --constraint kind=max_requests,count=20 \
  --data '{"kind":"huggingface","source":"openslr/librispeech_asr","load_kwargs":{"name":"clean","split":"test"}}' \
  --data-column-mapper '{"kind":"generative_column_mapper","column_mappings":{"audio_column":"audio"}}'
```

**Key Parameters**

- `--backend`: Server URL and `request_format=/v1/audio/transcriptions` for ASR
- `--profile kind=synchronous`: Run requests sequentially
- `--constraint kind=max_requests,count=20`: Limits the benchmark to 20 total requests
- `--data`: HuggingFace dataset with `load_kwargs` selecting the "clean" config and "test" split
- `--data-column-mapper`: Maps the dataset's audio column to GuideLLM's `audio_column`

The above command benchmarks the audio/transcriptions endpoint on the target server using audio from the LibriSpeech dataset for ASR. It will result in an output similar to the following:

```bash
✔ OpenAIHTTPBackend backend validated with model openai/whisper-small

......
......
✔ Setup complete, starting benchmarks...

......
......

ℹ Audio Metrics Statistics (Completed Requests)
|=============|=======|========|========|========|==========|==========|===========|===========|======|======|======|======|=========|==========|==========|==========|
| Benchmark   |           Input Tokens           |                Input Frames                 |       Input Seconds       |               Input Bytes                |
| Strategy    |  Per Request   |   Per Second    |     Per Request     |      Per Second       | Per Request | Per Second  |    Per Request     |     Per Second      |
|             | Mdn   | p95    | Mdn    | Mean   | Mdn      | p95      | Mdn       | Mean      | Mdn  | p95  | Mdn  | Mean | Mdn     | p95      | Mdn      | Mean     |
|-------------|-------|--------|--------|--------|----------|----------|-----------|-----------|------|------|------|------|---------|----------|----------|----------|
| synchronous | 642.0 | 1688.0 | 7565.1 | 7329.1 | 102400.0 | 268800.0 | 1204800.0 | 1166400.0 | 6.4  | 16.8 | 75.3 | 72.9 | 52172.0 | 135692.0 | 610195.0 | 592749.4 |
|=============|=======|========|========|========|==========|==========|===========|===========|======|======|======|======|=========|==========|==========|==========|

......
......

✔ Benchmarking complete, generated 1 benchmark(s)
…   json    : /Users/markkurtz/code/github/vllm-project/guidellm/benchmarks.json
…   csv     : /Users/markkurtz/code/github/vllm-project/guidellm/benchmarks.csv
```

### 2. Audio Translation

This benchmark tests audio translation models like Whisper at converting audio in one language to text in another. Use the Whisper vLLM serving command above or a similar model that supports the audio translation endpoint. For this example, we use only the French audio data from the `google/fleurs` dataset. For text combined with audio in a Chat request, see the Audio Chat example.

**Command:**

```bash
guidellm run \
  --backend '{"kind":"openai_http","target":"http://localhost:8000","request_format":"/v1/audio/translations","extras":{"body":{"language":"fr"}}}' \
  --profile kind=synchronous \
  --constraint kind=max_requests,count=20 \
  --data '{"kind":"huggingface","source":"google/fleurs","load_kwargs":{"name":"fr_fr","split":"test"}}' \
  --data-column-mapper '{"kind":"generative_column_mapper","column_mappings":{"audio_column":"audio"}}'
```

**Key Parameters:**

- `--backend`: Server URL, translation endpoint, and source language via `extras.body`
- `--profile kind=synchronous`: Sequential execution mode
- `--constraint kind=max_requests,count=20`: Limits the test to 20 requests
- `--data`: HuggingFace dataset with `load_kwargs` for the "fr_fr" config and "test" split. See [`datasets.load_dataset`](https://huggingface.co/docs/datasets/v4.5.0/en/package_reference/loading_methods#datasets.load_dataset) for full list of valid options.
- `--data-column-mapper`: Identifies the audio column for audio processing

The above command benchmarks the audio/translations endpoint on the target server using audio from the `google/fleurs` dataset and requesting translations from French to English. It will result in an output similar to the following:

```bash
✔ OpenAIHTTPBackend backend validated with model openai/whisper-small

......
......
✔ Setup complete, starting benchmarks...

......
......

ℹ Audio Metrics Statistics (Completed Requests)
|=============|=======|========|========|========|==========|==========|===========|===========|======|======|======|======|=========|==========|==========|==========|
| Benchmark   |           Input Tokens           |                Input Frames                 |       Input Seconds       |               Input Bytes                |
| Strategy    |  Per Request   |   Per Second    |     Per Request     |      Per Second       | Per Request | Per Second  |    Per Request     |     Per Second      |
|             | Mdn   | p95    | Mdn    | Mean   | Mdn      | p95      | Mdn       | Mean      | Mdn  | p95  | Mdn  | Mean | Mdn     | p95      | Mdn      | Mean     |
|-------------|-------|--------|--------|--------|----------|----------|-----------|-----------|------|------|------|------|---------|----------|----------|----------|
| synchronous | 642.0 | 1688.0 | 7483.6 | 7563.5 | 102400.0 | 268800.0 | 1192000.0 | 1203200.0 | 6.4  | 16.8 | 74.5 | 75.2 | 52172.0 | 135692.0 | 603620.5 | 611706.4 |
|=============|=======|========|========|========|==========|==========|===========|===========|======|======|======|======|=========|==========|==========|==========|

......
......

✔ Benchmarking complete, generated 1 benchmark(s)
…   json    : /Users/markkurtz/code/github/vllm-project/guidellm/benchmarks.json
…   csv     : /Users/markkurtz/code/github/vllm-project/guidellm/benchmarks.csv

```

### 3. Audio Chat Completions

This benchmark tests models that can handle audio inputs in a conversational format, such as Ultravox. Use the Ultravox vLLM serving command above, or a similar model that supports audio formats in chat-completion pathways. In addition to the LibriSpeech dataset, the following example adds a synthetic dataset for text prompts. Replace the datasets and column mappings as needed for your use case.

**Command:**

```bash
guidellm run \
  --backend kind=openai_http,target=http://localhost:8000,request_format=/v1/chat/completions \
  --profile kind=synchronous \
  --constraint kind=max_requests,count=20 \
  --data kind=synthetic_text,prompt_tokens=256,output_tokens=128 \
  --data '{"kind":"huggingface","source":"openslr/librispeech_asr","load_kwargs":{"name":"clean","split":"test"}}' \
  --data-column-mapper '{"kind":"generative_column_mapper","column_mappings":{"audio_column":"1.audio","conversation_turns_column":"0.conversation_turns"}}'
```

**Key Parameters**

- `--backend`: Server URL and chat completions endpoint for multimodal inputs
- `--profile kind=synchronous`: Sequential execution
- `--constraint kind=max_requests,count=20`: Limits to 20 requests
- `--data`: Specified twice — first for synthetic prompts (`kind=synthetic_text`), second for real audio from `openslr/librispeech_asr` (`kind=huggingface` with `load_kwargs` for dataset config)
- `--data-column-mapper`: Maps audio from dataset index 1 (`"1.audio"`, LibriSpeech) and the conversation from dataset index 0 (`"0.conversation_turns"`, synthetic text) into each request. The current synthetic text source carries its prompt and output limit inside that conversation payload.

The above command benchmarks the chat/completions endpoint on the target server using the prompt text from the synthetic dataset and audio from the LibriSpeech dataset. It will result in an output similar to the following:

```bash
✔ OpenAIHTTPBackend backend validated with model fixie-ai/ultravox-v0_5-llama-3_2-1b

......
......
✔ Setup complete, starting benchmarks...

......
......

ℹ Audio Metrics Statistics (Completed Requests)
|=============|=======|========|========|========|==========|==========|===========|===========|======|======|======|======|=========|==========|==========|==========|
| Benchmark   |           Input Tokens           |                Input Frames                 |       Input Seconds       |               Input Bytes                |
| Strategy    |  Per Request   |   Per Second    |     Per Request     |      Per Second       | Per Request | Per Second  |    Per Request     |     Per Second      |
|             | Mdn   | p95    | Mdn    | Mean   | Mdn      | p95      | Mdn       | Mean      | Mdn  | p95  | Mdn  | Mean | Mdn     | p95      | Mdn      | Mean     |
|-------------|-------|--------|--------|--------|----------|----------|-----------|-----------|------|------|------|------|---------|----------|----------|----------|
| synchronous | 642.0 | 1688.0 | 7565.1 | 7329.1 | 102400.0 | 268800.0 | 1204800.0 | 1166400.0 | 6.4  | 16.8 | 75.3 | 72.9 | 52172.0 | 135692.0 | 610195.0 | 592749.4 |
|=============|=======|========|========|========|==========|==========|===========|===========|======|======|======|======|=========|==========|==========|==========|

ℹ Request Latency Statistics (Completed Requests)
|=============|========|========|========|======|======|======|======|======|======|======|======|======|======|======|======|
| Benchmark   |  Request Latency (Sec)   |     TTFT (ms)      |     TTFOT (ms)     |      ITL (ms)      |     TPOT (ms)      |
| Strategy    | Mean   | Mdn    | p95    | Mean | Mdn  | p95  | Mean | Mdn  | p95  | Mean | Mdn  | p95  | Mean | Mdn  | p95  |
|-------------|--------|--------|--------|------|------|------|------|------|------|------|------|------|------|------|------|
| synchronous | 0.1302 | 0.1254 | 0.1502 | 26.5 | 25.1 | 32.5 | 26.5 | 25.1 | 32.5 | 22.3 | 22.1 | 24.1 | 22.3 | 22.1 | 24.1 |
|=============|========|========|========|======|======|======|======|======|======|======|======|======|======|======|======|

✔ Benchmarking complete, generated 1 benchmark(s)
…   json    : /Users/markkurtz/code/github/vllm-project/guidellm/benchmarks.json
…   csv     : /Users/markkurtz/code/github/vllm-project/guidellm/benchmarks.csv
```
