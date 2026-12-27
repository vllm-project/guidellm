# Output Types

GuideLLM provides flexible options for outputting benchmark results, catering to both console-based summaries and file-based detailed reports. This document outlines the supported output types, their configurations, and how to utilize them effectively.

## CLI Output Configuration

Without any `--output` options, `guidellm run` writes `benchmarks.json` and `benchmarks.csv` to the [default results directory](#configuring-file-outputs).

Output configuration follows the typed registry-backed CLI pattern. Specifying any `--output` replaces the default JSON and CSV outputs, so repeat the option for every file format you want. This example keeps both default formats and adds HTML:

```bash
guidellm run \
  --backend kind=openai_http,target=http://localhost:8000 \
  --data kind=synthetic_text,prompt_tokens=256,output_tokens=128 \
  --profile kind=sweep \
  --constraint kind=max_duration,seconds=60 \
  --output kind=json \
  --output kind=csv \
  --output kind=html
```

Choose from the [supported file formats](#supported-file-formats) and see [configuring file outputs](#configuring-file-outputs) to set paths. Console output is controlled separately as described below.

## Console Output

By default, GuideLLM displays benchmark results and progress directly in the console. Console output is an implicit default: it is not replaced by explicit `--output` options. While `console` is a registered output kind, it is rarely useful to pass it explicitly because the console prints the final report regardless; providing a file output instead adds a report format without changing the console display. Use `--disable-console-interactive` or `--disable-console` to control console output, as described below. The console progress and outputs are divided into multiple sections:

1. **Initial Setup Progress**: Displays the progress of the initial setup, including server connection and data preparation.
2. **Benchmark Progress**: Shows the progress of the benchmark runs, including the number of requests completed and the current rate.
3. **Final Results**: Summarizes the benchmark results, including average latency, throughput, and other key metrics.
   1. **Run Summary Info**: Strategy, timings, request totals, and input/output token totals.
   2. **Modality Statistics**: Text, image, video, audio, and tool-call metrics for the data in the run.
   3. **Request Latency Statistics**: Request latency, TTFT, TTFOT, ITL, and TPOT.
   4. **Server Throughput Statistics**: Concurrency, requests per second, token throughput, and SLO attainment or goodput when objectives are configured.

See [Audio Metrics](multimodal/audio_metrics.md#finding-audio-results) for audio-specific console tables and saved report fields.

### Disabling Console Output

To disable interactive progress updates, use `--disable-console-interactive` (alias `--disable-progress`):

```bash
guidellm run \
  --backend kind=openai_http,target=http://localhost:8000 \
  --profile kind=sweep \
  --constraint kind=max_duration,seconds=30 \
  --data kind=synthetic_text,prompt_tokens=256,output_tokens=128 \
  --disable-console-interactive
```

To disable all console output, use `--disable-console` (alias `--disable-console-outputs`):

```bash
guidellm run \
  --backend kind=openai_http,target=http://localhost:8000 \
  --profile kind=sweep \
  --constraint kind=max_duration,seconds=30 \
  --data kind=synthetic_text,prompt_tokens=256,output_tokens=128 \
  --disable-console
```

## File-Based Outputs

GuideLLM supports saving benchmark results to files in various formats, including JSON, YAML, and CSV. These files can be used for further analysis, reporting, or reloading into Python for detailed exploration.

### Supported File Formats

| Format (`kind`) | Default filename  | Contents                                                                                                                                          |
| --------------- | ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| `json`          | `benchmarks.json` | Configuration, metadata, benchmark statistics, and retained request data for debugging or reloading into Python.                                  |
| `yaml`          | `benchmarks.yaml` | The same detailed benchmark data as JSON in a human-readable YAML representation.                                                                 |
| `csv`           | `benchmarks.csv`  | A tabular summary of throughput, latency, token counts, and rates for spreadsheets and comparisons. Does not include detailed request-level data. |
| `html`          | `benchmarks.html` | A self-contained report with throughput and latency charts and tables. CSS and JavaScript are embedded for offline sharing.                       |
| `plot`          | `benchmarks.png`  | Static benchmark performance graphs.                                                                                                              |

For `plot`, the `path` extension selects the image format: PNG, JPG/JPEG, SVG, or PDF. For example, `--output kind=plot,path=benchmarks.pdf` creates a PDF. A path without an extension defaults to `.png`; unsupported extensions raise an error. The `dpi` parameter (default `100`) controls image resolution, for example `--output kind=plot,path=benchmarks.jpg,dpi=72`.

CSV preserves measured zero values in statistics and confidence intervals. Statuses with no measurements do not produce statistics columns.

Round-trip latency distributions include only requests with recorded send and receive timings. Backends without those timings report no round-trip observations in JSON (`count: 0`), and CSV omits the corresponding statistics and confidence intervals.

### Configuring File Outputs

Omit `path` to use the format's default filename in the directory configured by `GUIDELLM__DEFAULT_RESULTS_DIR`, or in the current directory when the variable is not set. Specify `path=` to set the filename or destination.

For example, this command writes JSON to a custom path, in addition to the independent console output:

```bash
guidellm run \
  --backend kind=openai_http,target=http://localhost:8000 \
  --profile kind=sweep \
  --constraint kind=max_duration,seconds=30 \
  --data kind=synthetic_text,prompt_tokens=256,output_tokens=128 \
  --output kind=json,path=results/benchmark.json
```

### Controlling Output File Size

Long benchmark runs with thousands of requests can produce large JSON and YAML output files because, by default, every request's full data (prompt text, output text, tool calls, and generated audio in `output_media`) is retained. With a positive `sample_size`, the `--metrics` option limits exported request records using reservoir sampling. `sample_size=0` clears payloads while retaining lightweight request records. Aggregate metrics still use all collected request statistics.

Use `sample_size` to set the maximum number of requests **per status group** (completed, errored, incomplete) that retain their full data:

| Value             | Behavior                                                   |
| ----------------- | ---------------------------------------------------------- |
| Not set (default) | Keep full data for all requests                            |
| `0`               | Strip all request data (stats only)                        |
| `N` (e.g. `100`)  | Retain full data for N randomly sampled requests per group |

To retain full request data for at most 100 randomly sampled requests per status group, use:

```bash
guidellm run \
  --backend kind=openai_http,target=http://localhost:8000 \
  --profile kind=sweep \
  --constraint kind=max_requests,count=10000 \
  --data kind=synthetic_text,prompt_tokens=256,output_tokens=128 \
  --metrics kind=generative,sample_size=100 \
  --output kind=json,path=results/benchmark.json
```

The `--metrics` option also accepts `prefer_response_metrics` (default `true`), which controls whether server-reported token counts are preferred over client-calculated counts when both are available. This rarely needs to be changed.

When a response has no token usage, its output tokens are counted from the response text (reasoning and content) with the configured `--tokenizer` once the benchmark's requests finish, and a warning is logged. Responses with no text, such as tool-call-only responses, are not counted, and with `prefer_response_metrics` set to `false` the requested output length is kept. Live progress during the run still uses the requested output length for those responses. If the tokenizer cannot be loaded, output token counts fall back to the requested output length, which overstates throughput when generation stops early.

### Reloading Results

Use `guidellm export` to load a saved JSON or YAML report and generate new outputs. GuideLLM uses the format specified by a `.json`, `.yaml`, or `.yml` extension. For other filenames, it detects the format from the file contents.

```bash
guidellm export results/run1 --output kind=json,path=copy.json
```

To reload a report into Python for further analysis, use the `GenerativeBenchmarksReport` class.

```python
from guidellm.benchmark import GenerativeBenchmarksReport

report = GenerativeBenchmarksReport.load_file(
    path="benchmarks.json",
)
benchmarks = report.benchmarks

for benchmark in benchmarks:
    print(benchmark.config.id_)
```

For more details on the `GenerativeBenchmarksReport` class and its methods, refer to the [source code](https://github.com/vllm-project/guidellm/blob/main/src/guidellm/benchmark/schemas/report.py).
