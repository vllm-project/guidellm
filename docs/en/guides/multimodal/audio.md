---
weight: 3
---

# Audio Benchmarking

GuideLLM benchmarks audio input and generated audio through model-serving APIs. Choose a guide based on the direction of the audio in your workload. A conversational run can include both directions.

| Task                                                                           | Guide                                     |
| ------------------------------------------------------------------------------ | ----------------------------------------- |
| Transcribe or translate recordings, or send audio to a conversational model    | [Audio Input](audio_input.md)             |
| Generate speech, clone a voice, or receive audio in Chat responses             | [Audio Output](audio_output.md)           |
| Understand input/output measurements, their availability, and report locations | [Audio Metrics](audio_metrics.md)         |
| Exercise input and output audio without loading an inference model             | [Audio Mock Server](audio_mock_server.md) |

## Setup

Install audio support in the environment used to run GuideLLM:

```bash
pip install 'guidellm[audio,recommended]'
```

Audio support also needs FFmpeg installed on the machine that runs GuideLLM. See the multimodal [prerequisites](index.md#prerequisites).

Start a model server that implements the selected endpoint and response mode, or use the [mock server](audio_mock_server.md#setup). The GuideLLM HTTP backend is `openai_http`; vLLM and vLLM-Omni are inference servers it can target. Model support for an endpoint does not establish support for every format or streaming mode.

## Choose an endpoint

| Endpoint                   | Audio direction                       | Typical workload                                     |
| -------------------------- | ------------------------------------- | ---------------------------------------------------- |
| `/v1/audio/transcriptions` | Input                                 | Audio to transcription text                          |
| `/v1/audio/translations`   | Input                                 | Audio to translated text                             |
| `/v1/audio/speech`         | Output, with optional reference input | Text to speech and voice cloning                     |
| `/v1/chat/completions`     | Input, output, or both                | Audio conversation and combined text/audio responses |

Audio measurements describe workload size and serving performance. They do not score transcription accuracy, intelligibility, speaker similarity, or perceptual quality. For the distinction between text token timing and audio timing, see [Audio Metrics](audio_metrics.md).
