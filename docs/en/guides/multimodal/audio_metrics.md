---
weight: 6
---

# Audio Metrics

Audio input and output measurements answer different questions. Input metrics describe the recording sent to a server; output metrics describe generated audio and its delivery. A Chat run can produce both sets. Use the tables below to determine what a particular endpoint and response mode can measure.

## Input audio metrics

### Definitions and sources

| Request field in `input_metrics` | Unit    | Source and interpretation                                                                                                                                           |
| -------------------------------- | ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `audio_bytes`                    | Bytes   | Encoded audio payload size recorded during preparation or supplied with a pre-encoded `audio_file` item. **Excludes base64 expansion and HTTP/multipart overhead.** |
| `audio_samples`                  | Frames  | Waveform frame count at the encoded sample rate. One frame contains one sample per channel.                                                                         |
| `audio_seconds`                  | Seconds | Prepared recording duration; supported server usage can supply a response-side value when metrics are merged.                                                       |
| `audio_tokens`                   | Tokens  | Server usage identifying audio tokens, or a count derivable from reported usage. Not inferred from bytes or duration.                                               |

The input guide's `encode_sample_rate` controls the rate of media it re-encodes. Already encoded records such as `synthetic_audio` output pass through unchanged. For those records, configure sample rate on the generator. Input bytes/frames/seconds describe the prepared workload, which can differ from the original file after resampling, channel conversion, or truncation.

Frames and scalar samples differ for multichannel audio: one second at 24 kHz has 24,000 frames whether it is mono or stereo. Stereo has two scalar samples per frame. Report labels say **Frames**; the serialized field remains `audio_samples`.

### Input metric availability

GuideLLM records bytes, frames, and duration when it encodes an input. A pre-encoded `audio_file` item containing audio bytes passes through unchanged. For that item, each input measurement is available only if its `audio_bytes`, `audio_samples`, or `audio_seconds` field is also supplied. A server response may independently provide supported duration or token usage.

| Workload                                                                                                                                                                                                 | Input bytes, frames, seconds                                        | Audio tokens                                                                     | Returned output measurements                                 |
| -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------- | -------------------------------------------------------------------------------- | ------------------------------------------------------------ |
| Transcription, complete response                                                                                                                                                                         | Available when the corresponding field is present on the audio item | Conditional on usable server usage                                               | Text counts and request latency; no audio generation timing. |
| Transcription, streamed text                                                                                                                                                                             | Available when the corresponding field is present on the audio item | Conditional on usable server usage                                               | Text counts and applicable text stream timing.               |
| Translation, complete or supported text stream                                                                                                                                                           | Available when the corresponding field is present on the audio item | Conditional on usable server usage                                               | Translated text and applicable text timing.                  |
| Chat with audio input and text output                                                                                                                                                                    | Available when the corresponding field is present on the audio item | Conditional on usage breakdown                                                   | Text output metrics.                                         |
| Speech with reference audio                                                                                                                                                                              | Available when the corresponding field is present on the audio item | Supported Speech usage headers or SSE details; raw stream does not extract usage | Generated audio metrics described below.                     |
| Chat with audio input and output                                                                                                                                                                         | Available when the corresponding field is present on the audio item | Conditional on usage breakdown                                                   | Both input metrics and generated audio metrics.              |
| “Corresponding field” here means `audio_bytes` for bytes, `audio_samples` for frames, and `audio_seconds` for duration. The fields are independent: an item can provide one without providing all three. |                                                                     |                                                                                  |                                                              |

For transcription/translation, usage can identify token counts or only duration. Supported usage keys include input/output token totals and detail objects as well as prompt/completion naming. If an input total is known without a modality split, GuideLLM can preserve it as `unclassified_total_tokens` while `audio_tokens` remains unknown. It does not count the entire total as both text and audio. Contradictory or invalid usage fields can fail response parsing.

Final request metrics merge prepared input measurements with response measurements. By default, `--metrics kind=generative,prefer_response_metrics=true` prefers known response values; missing response values can fall back to prepared input values. Choosing `false` changes that preference. A response missing audio usage therefore does not erase known input waveform size.

### Text responses to audio input

Request latency is measured for the HTTP request. TTFT and TTFOT require applicable streamed token events; ITL needs sufficient text token/timing data. Complete transcript responses do not supply streamed token arrivals. ITL and TPOT use output text token counts, with a stream-iteration fallback when counts are unavailable, rather than using output audio tokens.

An input recording does not itself produce output audio TTFP, RTF, underrun, or continuity. These metrics require generated audio. See [Audio Input](audio_input.md) for running these workloads.

## Output audio metrics

### Definitions and sources

| Request field in `output_metrics` | Unit         | Meaning and required data                                                                                                                |
| --------------------------------- | ------------ | ---------------------------------------------------------------------------------------------------------------------------------------- |
| `audio_bytes`                     | Bytes        | Received audio payload bytes, after base64 decoding for Chat/SSE. Container headers count; protocol framing and base64 expansion do not. |
| `audio_samples`                   | Frames       | Generated waveform frames from metadata, supported PCM/WAV layout, or decoding.                                                          |
| `audio_seconds`                   | Seconds      | Generated duration from supported metadata, frame count/rate, or decoding.                                                               |
| `audio_tokens`                    | Tokens       | Reported audio/codec token count. Payload length does not establish a token count.                                                       |
| `audio_ttfp_ms`                   | Milliseconds | Client request start to the first qualifying audio arrival; streaming only.                                                              |
| `audio_rtf`                       | Ratio        | Elapsed client time to audio completion divided by positive generated duration.                                                          |
| `audio_underrun_seconds`          | Seconds      | Largest individual starvation gap in a simulated playback buffer.                                                                        |
| `audio_continuity_ok`             | `0` or `1`   | `1` if the largest simulated gap is at most `0.1` seconds, otherwise `0`. Unknown when the simulation cannot be performed.               |

### Output metric availability

“Conditional” means that the response must supply the required metadata, usable waveform/layout, or usage. The table assumes a successfully parsed response; failed or partial requests can retain fewer measurements.

| Response mode                        | Bytes              | Frames / duration                                               | Audio tokens                    | TTFP                      | RTF                    | Underrun / continuity                                                      |
| ------------------------------------ | ------------------ | --------------------------------------------------------------- | ------------------------------- | ------------------------- | ---------------------- | -------------------------------------------------------------------------- |
| Speech, complete WAV                 | Yes                | From supported WAV layout or decode                             | Conditional on usage headers    | No                        | With positive duration | No                                                                         |
| Speech, complete encoded audio       | Yes                | Metadata and/or decode                                          | Conditional on usage headers    | No                        | With positive duration | No                                                                         |
| Speech, complete headerless PCM      | Yes                | Conditional on layout; server duration may exist without frames | Conditional on usage headers    | No                        | With positive duration | No                                                                         |
| Speech, raw PCM/WAV stream           | Yes                | Conditional on layout                                           | Not extracted                   | With qualifying frames    | With positive duration | With complete stream, layout, and arrival timing                           |
| Speech SSE                           | Yes                | Conditional on layout, metadata, or supported decode            | Conditional on done-event usage | With qualifying frames    | With positive duration | With complete stream, layout, and arrival timing                           |
| Chat, complete audio                 | Yes                | Conditional on metadata, layout, or decode                      | Conditional on usage breakdown  | No                        | With positive duration | No                                                                         |
| Chat, streamed audio                 | Yes                | Conditional on packet metadata, layout, or decode               | Conditional on usage breakdown  | With parsed audio payload | With positive duration | With complete stream, packet frames, consistent layout, and arrival timing |
| Text-only response to an audio input | No generated audio | No generated audio                                              | No generated audio              | No                        | No                     | No                                                                         |

#### Token usage by response mode

- **Complete Speech:** the handler reads `x-vllm-omni-input-text-tokens`, `x-vllm-omni-input-audio-tokens`, and `x-vllm-omni-output-tokens` when present.
- **Speech SSE:** `speech.audio.done.usage.input_token_details` provides text/audio input counts, and `usage.output_tokens` provides generated audio tokens when present. The handler does not derive missing detail counts from the input total.
- **Raw Speech:** the raw-stream handler does not extract token usage from audio bytes or usage headers. Output audio token counts remain unavailable; known prepared input measurements may remain.
- **Chat:** usage detail fields can identify audio tokens, including `audio_tokens` and supported `multimodal_tokens.audio` entries. An unsplit aggregate total does not establish the audio share.

For Speech, requested `max_new_tokens` is a budget. It is not used as measured generated token usage when the server omits usage. Audio-only Chat output likewise avoids filling missing output counts from requested text limits.

#### Waveform metadata and decoding

Speech can use duration/layout headers, SSE metadata, and a terminal duration. A valid PCM/WAV layout provides frame-derived duration. Completed encoded Speech audio is decoded outside the event loop when sample metrics need it; server duration can survive a decoding failure while frames remain unknown.

Chat can use `audio_metadata` with `format`, `sample_rate_hz`, `frame_count`, and `channels`. Otherwise it attempts supported layout parsing or decoding as needed. Chat's decode fallback runs synchronously while compiling the response. This client processing can affect workload delivery at high load even though request timing is recorded before that compilation.

For headerless PCM, supply the actual backend `audio_output_sample_rate` and `audio_output_channels` if the server omits them. These hints do not alter the generated waveform. Missing layout is not equivalent to zero-duration audio. See [Missing PCM Layout](audio_output.md#missing-pcm-layout).

### TTFP and RTF timing boundaries

The two handlers currently identify the first audio arrival differently:

- **Speech:** waits for additional playable PCM16 frames. WAV header-only chunks do not trigger TTFP. Encoded chunks without playable-frame interpretation do not qualify.
- **Chat:** a parsed audio-bearing payload triggers audio arrival timing. Metadata-only/transcript-only updates do not. This is an audio payload arrival measurement, without Speech's PCM playable-frame gate.

For request `i`:

```text
audio_rtf_i = (audio_end_i - request_start_i) / audio_seconds_i
```

Complete responses use request completion as `audio_end`. Streams use the last qualifying audio arrival when recorded, with request completion as a fallback. Speech's qualifying arrivals use its playable-frame detection; Chat uses its parsed audio payloads. RTF requires positive duration and usable timings. An RTF of `0.5` means the client received that audio in half its playback duration; it does not guarantee smooth playback.

Text and audio timings can coexist in a mixed response. Do not substitute text TTFT for audio TTFP or assume a shared completion boundary.

These are client observations. vLLM-Omni also exposes server/stage measurements with different timing boundaries; compare definitions before comparing values. See [Omni metrics](https://docs.vllm.ai/projects/vllm-omni/en/latest/design/metrics/).

### Playback continuity

GuideLLM simulates playback beginning at the first audio chunk, with no added startup buffer. Each arrival adds its PCM-equivalent duration to the buffer. If the next packet arrives after the buffer would empty, the gap is an underrun. The reported value is the maximum such gap, not the sum of all gaps.

Continuity requires usable packet timing and waveform layout. Speech uses PCM16/WAV frame layout; Chat uses packet frame counts with consistent sample rate and channel count. Decodable encoded Chat packets can therefore supply continuity inputs. WAV/container headers do not represent playback duration. Fewer than two usable chunks are trivially continuous in the simulation.

The threshold is fixed at `0.1` seconds in this implementation; there is no CLI threshold setting. A `0.05` second gap passes this threshold. The metric is a timing model, not an audio quality score or a guarantee about an actual playback device.

### Benchmark audio throughput and aggregate RTF

Two scalar fields live directly under `metrics.audio`:

```text
audio_throughput = successful generated audio seconds / measurement seconds

aggregate_rtf = sum(request_rtf_i * generated_audio_seconds_i)
                / sum(generated_audio_seconds_i)
```

Audio throughput has units of **audio seconds per wall second**. It includes successful output duration measurements and needs a positive finite measurement window. Aggregate RTF includes successful requests with finite positive duration and finite nonnegative RTF. Their denominators may therefore cover different subsets when RTF is missing for some requests.

Example: a one-second clip with RTF `1.0` and a nine-second clip with RTF `1/3` yield aggregate RTF `(1 + 3) / 10 = 0.4`; the arithmetic mean is about `0.667`. If concurrent execution produces both clips in a three-second measurement window, audio throughput is `10 / 3`, about `3.33` audio seconds per wall second. It is not the reciprocal of aggregate RTF.

These scalars are separate from the generic `seconds.output_per_second` distributions produced by the shared metric machinery. Use `audio_throughput` for the benchmark ratio defined above. Generic per-second/concurrency fields on timing ratios or indicators are not additional audio service metrics.

Audio distributions use requests whose lifetimes overlap the measurement window. Whole audio durations from requests crossing a warmup/cooldown boundary are not trimmed to the fraction of waveform delivered inside that window. See [Measurement Windows](../metrics.md#measurement-window-warmup-and-cooldown).

## Missing measurements and status groups

An unavailable metric can be `null`, an absent report column/section, or a status distribution with `count: 0`. Check both the field and its count. A measured zero is valid: zero underrun means no simulated starvation; zero token usage can be an explicit server value.

Distributions group observations as `successful`, `incomplete`, and `errored`. Console audio tables summarize completed requests. Benchmark audio throughput and aggregate RTF use eligible successful requests. Partial/failed requests may retain payload or timing observations without qualifying for these successful aggregates.

`continuity_ok_rate.output.successful.mean` is the fraction of successful **measured** requests that pass the continuity threshold. Missing observations are excluded; inspect `count` alongside the mean. A rate of `1.0` does not imply every request in the benchmark was measured or completed successfully.

The audio summaries provide distribution statistics, but do not add confidence intervals for these new modality measurements. See the general [statistical summaries](../metrics.md#statistical-summaries) for definitions and the metrics that do report intervals.

## Finding audio results

### Console, CSV, and HTML

| Output             | Where to look                                                                                                                                                                          |
| ------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Console usage      | `Audio Metrics Statistics (Completed Requests)` for tokens, frames, seconds, bytes, and usage rates.                                                                                   |
| Console generation | `Audio Generation Statistics (Completed Requests)` for available TTFP, RTF, underrun, and continuity. Timing distributions show median, mean, and p95; continuity shows its mean rate. |
| Console aggregates | `Audio Benchmark Summary` for generated seconds, measured duration, audio throughput, and aggregate RTF.                                                                               |
| CSV distributions  | `Audio Frames`, `Audio Seconds`, `Audio TTFP (ms)`, `Audio RTF`, `Audio Underrun (seconds)`, and `Audio Continuity OK rate (0-1)`, along with tokens/bytes when known.                 |
| CSV aggregates     | `Audio Summary` groups: `Generated Output Audio`, `Measured Benchmark Duration`, `Audio Throughput`, `Aggregate RTF`.                                                                  |
| HTML               | Audio modality details and benchmark summary rows. Audio zeros are retained when measured.                                                                                             |

CSV uses multiple header rows identifying the group, status/direction, and statistic, rather than simple dotted JSON paths. Missing measurements can omit their columns.

### JSON and YAML

For benchmark index `i` and retained request index `j`:

| Measurement                  | Path                                                                             |
| ---------------------------- | -------------------------------------------------------------------------------- |
| Input request audio          | `benchmarks[i].requests.<status>[j].input_metrics.audio_*`                       |
| Output request audio         | `benchmarks[i].requests.<status>[j].output_metrics.audio_*`                      |
| Retained audio payloads      | `benchmarks[i].requests.<status>[j].output_media`                                |
| Input duration summary       | `benchmarks[i].metrics.audio.seconds.input.<status>`                             |
| Output duration summary      | `benchmarks[i].metrics.audio.seconds.output.<status>`                            |
| Generated successful seconds | `benchmarks[i].metrics.audio.seconds.output.successful.total_sum`                |
| TTFP mean                    | `benchmarks[i].metrics.audio.ttfp_ms.output.successful.mean`                     |
| RTF mean                     | `benchmarks[i].metrics.audio.rtf.output.successful.mean`                         |
| Underrun p95                 | `benchmarks[i].metrics.audio.underrun_seconds.output.successful.percentiles.p95` |
| Continuity pass fraction     | `benchmarks[i].metrics.audio.continuity_ok_rate.output.successful.mean`          |
| Audio throughput             | `benchmarks[i].metrics.audio.audio_throughput`                                   |
| Aggregate RTF                | `benchmarks[i].metrics.audio.aggregate_rtf`                                      |

`<status>` is `successful`, `incomplete`, or `errored`. Summary objects contain counts and distribution statistics; percentile values are nested under `percentiles`. Request fields use `audio_ttfp_ms`, while the summary key is `ttfp_ms`; request `audio_continuity_ok` becomes summary `continuity_ok_rate`.

With `jq` installed, inspect any of the JSON files generated by the [output guide](audio_output.md):

```bash
jq '.benchmarks[] | .metrics.audio | {
  input_seconds: .seconds.input.successful.mean,
  output_seconds: .seconds.output.successful.total_sum,
  ttfp_count: .ttfp_ms.output.successful.count,
  ttfp_ms: .ttfp_ms.output.successful.mean,
  rtf: .rtf.output.successful.mean,
  continuity_count: .continuity_ok_rate.output.successful.count,
  continuity_rate: .continuity_ok_rate.output.successful.mean,
  audio_throughput,
  aggregate_rtf
}' speech_sse.json
```

Missing fields evaluate to `null`; do not replace them with zero for comparison. To inspect individual measurements without printing payloads:

```bash
jq '.benchmarks[].requests.successful[]? | {
  request_id,
  input_metrics,
  output_metrics
}' speech_sse.json
```

`output_media` contains generated artifacts; serialized binary data uses base64. Chat streaming packets can retain separate containers rather than one concatenated clip. GuideLLM does not automatically write `.wav` files.

The default retains all request data. With `--metrics kind=generative,sample_size=0`, payloads are cleared while lightweight request statistics remain. A positive sample size exports sampled request records per status; aggregate metrics still use all collected observations. Inspect retained records separately from aggregate counts. See [Output File Size](../outputs.md#controlling-output-file-size).
