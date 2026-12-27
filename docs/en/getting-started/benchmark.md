---
weight: -6
---

# Run a Benchmark

1. [Install GuideLLM](install.md)
2. You can run GuideLLM two ways:
   1. Targeting a running OpenAI-compatible LLM server
      - The most common setup.
   2. Using the vLLM Python backend, with vLLM running in the same process
      - Requires knowledge on how to setup vLLM in addition to the knowledge on how to run GuideLLM.
      - Simplifies orchestration due to the lack of need for a separate server.

> [!NOTE]\
> Everything in this guide applies to both backends except the backend-specific inputs.
>
> This guide assumes you're using the OpenAI HTTP backend with an OpenAI-compatible LLM server. For information on using the vLLM Python backend see [vLLM Python backend](../guides/vllm-python-backend.md)

After [starting a server](server.md), you're ready to run benchmarks to evaluate your LLM deployment's performance.

## CLI option format

The GuideLLM CLI provides options using a common registry-backed format. The registered implementation is selected with `kind=<type>` and parameters are configured with key=value pairs:

```bash
guidellm run --<option> kind=<TYPE>,key=value,...
```

Use comma-separated key=value pairs for flat settings (for example, `--data kind=synthetic_text,prompt_tokens=256,output_tokens=128`). Use serialized JSON or YAML when any value is nested (for example, `--data '{"kind":"huggingface","source":"org/dataset","load_kwargs":{"split":"test"}}'`). Do not mix inline key=value and JSON/YAML in the same option. Some options can be repeated to supply multiple values (for example, multiple `--data` or `--constraint` entries).

### Basic Example

To run a benchmark against your local vLLM server with default settings:

```bash
guidellm run \
  --backend kind=openai_http,target=http://localhost:8000 \
  --profile kind=sweep \
  --data kind=synthetic_text,prompt_tokens=256,output_tokens=128 \
  --constraint kind=max_duration,seconds=60
```

This command:

- Connects to your vLLM server running at `http://localhost:8000`
- Uses synthetic data with 256 prompt tokens and 128 output tokens per request
- Automatically determines the available model on the server
- Runs a `sweep` profile to find optimal performance points
- Stops each strategy after 60 seconds

During the benchmark, you'll see a progress display similar to this:

![Benchmark Progress](../assets/sample-benchmarks.gif)

Learn more about dataset options in the [Datasets documentation](../guides/datasets.md) and backend configuration in the [Backends documentation](../guides/backends.md).

## Understanding Benchmark Options

GuideLLM offers a wide range of configuration options to customize your benchmarks. Here are the most important parameters you should know:

### Key Parameters

| Parameter       | Description                           | Example                                                                                    |
| --------------- | ------------------------------------- | ------------------------------------------------------------------------------------------ |
| `--backend`     | Backend type and connection settings  | `--backend kind=openai_http,target=http://localhost:8000,model=Meta-Llama-3.1-8B-Instruct` |
| `--data`        | Data type and configuration           | `--data kind=synthetic_text,prompt_tokens=256,output_tokens=128`                           |
| `--profile`     | Benchmark profile type and parameters | `--profile kind=sweep,sweep_size=10`                                                       |
| `--constraint`  | Execution limits (repeatable)         | `--constraint kind=max_requests,count=1000`                                                |
| `--seed`        | Random seed for reproducibility       | `--seed kind=static,value=42`                                                              |
| `--data-loader` | Sample count and loader settings      | `--data-loader kind=pytorch,samples=1000`                                                  |
| `--output`      | Output format and path (repeatable)   | `--output kind=json,path=results/benchmark.json`                                           |
| `--tokenizer`   | Tokenizer for token counting          | `--tokenizer kind=huggingface_auto,model=gpt2`                                             |

### Random seed (`--seed`)

The random seed is used for any operation in GuideLLM that involves randomness, such as synthetic data generation or Poisson strategy scheduling. By default it is a fixed value, so rerunning GuideLLM with the same arguments should produce the same results:

```bash
--seed kind=static,value=42
```

By default, a repeat of the same command sends the same prompts: synthetic data (such as `synthetic_text`) is generated deterministically, and other datasets are read in the same order. If the server has a prefix cache and stays up between runs, the repeat run can find its prompts still cached, which can lower the reported TTFT. To compare runs from a cold cache, empty the server's cache between them, for example by restarting the server. The [prefix cache hit rate](../guides/metrics.md#prefix-cache-hit-rate) shows how much of each prompt the server had cached.

### Constraints (`--constraint`)

Constraints control when each strategy in a profile stops. Add one or more `--constraint` options. Constraints apply individually to each strategy in a profile. Profiles with multiple strategies include `sweep` and any profile whose primary parameter is a list (for example, `{"streams":[10,20]}` on `concurrent`).

| Constraint type         | Config parameters            | Example                                                          |
| ----------------------- | ---------------------------- | ---------------------------------------------------------------- |
| `max_duration`          | `seconds`                    | `--constraint kind=max_duration,seconds=30`                      |
| `max_requests`          | `count`                      | `--constraint kind=max_requests,count=1000`                      |
| `min_requests`          | `count`                      | `--constraint kind=min_requests,count=1000`                      |
| `max_errors`            | `count`                      | `--constraint kind=max_errors,count=10`                          |
| `max_error_rate`        | `rate`, `window`             | `--constraint kind=max_error_rate,rate=0.05,window=10`           |
| `max_global_error_rate` | `rate`, `minimum`            | `--constraint kind=max_global_error_rate,rate=0.05,minimum=1000` |
| `over_saturation`       | detection parameters         | `--constraint kind=over_saturation,min_seconds=30,mode=enforce`  |
| `target_moe`            | `moe`, `metric`, `statistic` | `--constraint kind=target_moe,statistic=p95,moe=0.05`            |

Profiles do not add a default duration or request limit. Synthetic data is infinite unless capped by a positive data-loader sample count (for example, `--data-loader kind=pytorch,samples=1000`), so specify a stopping constraint for an otherwise unbounded run.

For example, `--constraint kind=max_requests,count=1000` with `--profile kind=sweep` runs up to 1000 requests for each strategy in the sweep (synchronous, throughput, and each interpolated rate). `--constraint kind=min_requests,count=1000` is like `max_requests`, but keeps queuing until 1000 requests have been processed, which avoids throughput tail-off at the end of rate-based benchmarks. `--constraint kind=max_duration,seconds=30` with `--profile '{"kind":"concurrent","streams":[10,20]}'` runs 10 concurrent streams for 30 seconds, then 20 concurrent streams for 30 seconds.

See [Over-Saturation Stopping](../guides/over_saturation_stopping.md) for over-saturation constraint details, and [Target Margin of Error Stopping](../guides/target_moe_stopping.md) for stopping once a statistic reaches a requested precision.

### Sub-benchmark (per-strategy) Constraints

When you use the `sweep` profile, or specify multiple `rate` values in the `async`/`constant`/`poisson` profiles, multiple `streams` values in the `concurrent` profile, or multiple `users` values in the `users` profile, you are running multiple "benchmark strategies" within the profile. GuideLLM allows you to specify distinct control parameters for your constraints using the `--override` option. For example, `--profile kind=sweep,sweep_size=5 --constraint kind=max_duration,seconds=30` runs 5 strategies (synchronous, throughput, and three interpolated constant rates) for 30 seconds each. You can use `--override constraint[0].seconds 10,20,10,15,20` to run the synchronous strategy for 10 seconds, the throughput strategy for 20 seconds, and the three interpolated constant rates for 10 seconds, 15 seconds, and 20 seconds. Note that specifying fewer values, e.g. `--override constraint[0].seconds 10,20,10`, will reuse the final value of 10 seconds for all three constant strategies.

### Benchmark Profiles

GuideLLM supports several benchmark profiles, which are described in detail below. Profile-specific parameters go in the same `--profile` configuration string after `kind=<type>`.

#### Synchronous Profile

Runs requests one at a time (sequential).

```bash
guidellm run --profile kind=synchronous
```

| Profile parameter | Description       | Example |
| ----------------- | ----------------- | ------- |
| —                 | No rate parameter |         |

#### Throughput Profile

Attempts to discover the server's maximum throughput by continually making requests in parallel.

```bash
guidellm run --profile kind=throughput,max_concurrency=10
```

| Profile parameter | Description                              | Example                                                           |
| ----------------- | ---------------------------------------- | ----------------------------------------------------------------- |
| `max_concurrency` | Number of concurrent request streams     | `--profile kind=throughput,max_concurrency=10`                    |
| `rampup_duration` | Seconds to ramp up to maximum throughput | `--profile kind=throughput,max_concurrency=10,rampup_duration=10` |

#### Concurrent Profile

Runs a fixed number of parallel request streams.

```bash
guidellm run --profile kind=concurrent,streams=10
```

| Profile parameter | Description                                   | Example                                                                                         |
| ----------------- | --------------------------------------------- | ----------------------------------------------------------------------------------------------- |
| `streams`         | Concurrent streams to maintain; may be a list | `--profile kind=concurrent,streams=10` or `--profile '{"kind":"concurrent","streams":[16,32]}'` |
| `rampup_duration` | Seconds to spread initial requests            | `--profile kind=concurrent,streams=10,rampup_duration=10`                                       |
| `max_concurrency` | Maximum concurrent requests to schedule       | `--profile kind=concurrent,streams=10,max_concurrency=10`                                       |

You can use the `--override` option to specify a list of stream values, to run a set of concurrent "strategies" (sub-benchmarks) with different stream values. For example, `--profile kind=concurrent --override profile.streams 10,20,30` will run a concurrent strategy with 10 streams, a concurrent strategy with 20 streams, and a concurrent strategy with 30 streams.

#### Users Profile

Simulates a fixed number of users, each holding one session (conversation) from the dataset at a time. This profile behaves much like `concurrent` with one major difference: a user's slot stays bound to their session. When a turn is made, the user slot waits out the dataset's requeue delay, sends the next turn of the same conversation, and only starts a new conversation when that one finishes. Use it to answer questions like "server X with model Y can support Z concurrent users".

```bash
guidellm run --profile kind=users,users=10 \
  --data kind=synthetic_text,prompt_tokens=256,output_tokens=128,turns=5,delay=5
```

| Profile parameter | Description                                 | Example                                            |
| ----------------- | ------------------------------------------- | -------------------------------------------------- |
| `users`           | Simulated users to maintain                 | `--profile kind=users,users=10`                    |
| `rampup_duration` | Seconds to spread the initial user sessions | `--profile kind=users,users=10,rampup_duration=10` |

Think time comes from the dataset: each turn's `requeue_delay` gates the next turn of the same conversation. With synthetic data, the `delay*` options (`delay`, `delay_stdev`, `delay_min`, `delay_max`) define that delay, including its distribution.

Delay only gates turns *within* a conversation: when a session ends, the user immediately starts the next conversation. Single-turn data therefore has no between-turn gap to gate — with no delay configured it chains conversations as fast as the server responds, behaving like `concurrent`.

Because a user's slot stays idle for the think time instead of immediately scheduling another conversation, `users` can offer a lower request rate than `concurrent` with the same number of slots, and the conversations interleave differently.

Trace datasets derive a `requeue_delay` from request timestamps and durations by default, so a `users` run over a multi-turn trace paces turns by the recorded gap. Single-turn traces still have no between-turn gap. The `replay` profile ignores the derived delay and schedules from trace timestamps directly. Set `calculate_requeue_delay=false` to restore the previous behavior where traces had no dataset think time.

`rampup_duration` staggers only the first turn of each new session; follow-up turns are not ramped.

The next turn is scheduled `delay` seconds after the previous response finishes, like a person who reads the reply and then thinks. This is closed-loop pacing: as latency rises, each user slows down, so the offered request rate falls near capacity. When comparing user counts, compare the achieved request rate rather than assuming it is constant.

You can use the `--override` option to specify a list of user counts, to run a set of users "strategies" (sub-benchmarks) with different user counts. For example, `--profile kind=users --override profile.users 10,20,30` will run a users strategy with 10 users, a users strategy with 20 users, and a users strategy with 30 users. As with the other multi-value profiles, a constraint configured with `stopping_scope="all"` skips the remaining counts once it triggers, so specify counts in ascending order.

#### Knee Profile

Measures an initial set of concurrency points and estimates where output throughput stops increasing substantially. Set `adaptive=true` to run one additional set of points around that estimate. Adaptive refinement is disabled by default.

```bash
guidellm run \
  --profile '{"kind":"knee","initial_streams":[1,5,10,20,40,80,160],"adaptive":true,"points_each_side":5,"max_step":3}'
```

The profile uses concurrent strategies for both phases and stores its initial analysis, adaptive plan, and final analysis in the report's `conclusions` list. See the [Knee Profile Guide](../guides/knee_detection.md) for configuration and calculation details.

For evenly spaced starting points, use `--profile '{"kind":"knee","min_streams":1,"max_streams":9,"count":5}'`. Use `initial_streams` when you need to choose every concurrency point yourself.

#### Constant Profile

Sends asynchronous requests at a fixed rate per second.

(The profile names `async` and `constant` are aliases.)

```bash
guidellm run --profile '{"kind":"constant","rate":[16,32]}'
```

| Profile parameter | Description                                    | Example                                                                               |
| ----------------- | ---------------------------------------------- | ------------------------------------------------------------------------------------- |
| `rate`            | Requests per second; may be a list             | `--profile kind=constant,rate=10` or `--profile '{"kind":"constant","rate":[16,32]}'` |
| `rampup_duration` | Seconds to linearly ramp from 0 to target rate | `--profile kind=constant,rate=10,rampup_duration=10`                                  |
| `max_concurrency` | Maximum concurrent requests to schedule        | `--profile kind=constant,rate=10,max_concurrency=32`                                  |

You can use the `--override` option to specify a list of rate values, to run a set of constant "strategies" (sub-benchmarks) with different rate values. For example, `--profile kind=constant --override profile.rate 10,20,30` will run a constant strategy with 10 requests per second, a constant strategy with 20 requests per second, and a constant strategy with 30 requests per second.

#### Poisson Profile

Sends asynchronous requests at varying rates using a Poisson distribution around the specified target rate(s). This probabilistic pattern is useful for simulating more realistic real-world traffic patterns.

```bash
guidellm run --profile kind=poisson,rate=16 --seed kind=static,value=42
```

| Profile parameter | Description                             | Example                                                                             |
| ----------------- | --------------------------------------- | ----------------------------------------------------------------------------------- |
| `rate`            | Target rate(s) in requests per second   | `--profile kind=poisson,rate=10` or `--profile '{"kind":"poisson","rate":[10,20]}'` |
| `max_concurrency` | Maximum concurrent requests to schedule | `--profile kind=poisson,rate=10,max_concurrency=32`                                 |

When multiple rates are specified and a constraint with `stopping_scope="all"` is configured (e.g., over-saturation or error rate limits), triggering that constraint will skip all remaining rates in the list. For best results, specify rates in ascending order so that only higher (harder) rates are skipped. With non-ascending order, easier rates that follow a failed rate will also be skipped.

Use `--seed kind=static,value=42` for reproducible Poisson scheduling.

You can use the `--override` option to specify a list of rate values, to run a set of Poisson "strategies" (sub-benchmarks) with different rate values. For example, `--profile kind=poisson --override profile.rate 10,20,30` will run a Poisson strategy with 10 requests per second, a Poisson strategy with 20 requests per second, and a Poisson strategy with 30 requests per second.

#### Sweep Profile

The sweep profile applies a sequence of benchmark strategies to find the optimal performance points for the given model and data.

1. It runs a `synchronous` strategy to measure the baseline rate,
2. then runs a `throughput` strategy to determine peak throughput,
3. and finally runs a series of asynchronous strategies with rates interpolated between the baseline and maximum throughput. (The number of interpolated strategies is `sweep_size` minus 2.) The asynchronous strategy type is determined by the `strategy_type` profile parameter. The default strategy type is `constant`. During the async phase, if a constraint with `stopping_scope="all"` triggers at a given rate, remaining rates are skipped.

For example, to run a sweep with 10 strategies, 10 seconds of rampup, and a strategy type of `poisson`:

```bash
guidellm run --profile kind=sweep,sweep_size=10,rampup_duration=10,strategy_type=poisson
```

| Profile parameter | Description                                                                | Example                                                 |
| ----------------- | -------------------------------------------------------------------------- | ------------------------------------------------------- |
| `sweep_size`      | Number of strategies in the sweep (including synchronous and throughput)   | `--profile kind=sweep,sweep_size=10`                    |
| `rampup_duration` | Rate rampup duration in seconds for throughput and constant strategy steps | `--profile kind=sweep,sweep_size=10,rampup_duration=10` |
| `strategy_type`   | Strategy type for interpolated steps (`constant` or `poisson`)             | `--profile kind=sweep,strategy_type=poisson`            |
| `max_concurrency` | Maximum concurrent requests to schedule                                    | `--profile kind=sweep,max_concurrency=10`               |

#### Replay Profile

Replays trace events using timestamps from a trace file dataset. See [Trace Replay Benchmarking](#trace-replay-benchmarking) below for data setup.

```bash
guidellm run --profile kind=replay,time_scale=1.0
```

| Profile parameter | Description                                                                                                            | Example                                         |
| ----------------- | ---------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------- |
| `time_scale`      | Time scale for intervals between trace events                                                                          | `--profile kind=replay,time_scale=2.0`          |
| `schedule_turn`   | `idle_gap` (default) keeps the idle gap after each recorded request duration. `timestamp` targets each trace timestamp | `--profile kind=replay,schedule_turn=timestamp` |
| `prefetch`        | Requests to load before the run clock starts. Defaults to 0 (no pre-fetch)                                             | `--profile kind=replay,prefetch=all`            |

Wait and concurrency options, along with a data-side `time_scale`, are set on `--data`. The profile `time_scale` is applied by the scheduler after those dataset timestamps are built, allowing multiple runs with different time scales.

`schedule_turn=idle_gap` (the default) keeps the gap that followed the recorded duration: if a request was recorded as 1 second and the next timestamp is 5 seconds later, the next request starts 4 seconds after this one actually finishes. A late or slow request shifts everything after it. When the trace has no duration column, the loader logs one warning and each request is treated as instantaneous, so that same example starts the next request 5 seconds after this one finishes. Set the column name with `duration_column` on `--data` (default `duration`; WEKA defaults to `api_time`). `schedule_turn=timestamp` runs each request at its trace time and holds it only while a prior turn is still in progress.

## Data Options

### Synthetic Data Options

For synthetic text data, use the `synthetic_text` data type with the desired parameters. Some key options include:

- `prompt_tokens`: Average number of tokens for prompts (required)
- `output_tokens`: Average number of tokens for outputs (optional; omit for endpoints such as embeddings that do not produce output tokens)

For example, to benchmark with a prompt length of 100 tokens and an output length of 50 tokens:

```bash
guidellm run \
  --backend kind=openai_http,target=http://localhost:8000 \
  --data kind=synthetic_text,prompt_tokens=100,output_tokens=50 \
  --profile kind=constant,rate=5
```

You can customize synthetic data generation with additional parameters such as standard deviation, minimum, and maximum values. See the [Datasets Synthetic data documentation](../guides/datasets.md#synthetic-data) for more details.

For multimodal workloads, GuideLLM also supports synthetic images, video, and audio. For example, to send two-second audio clips to a compatible transcription endpoint:

```bash
guidellm run \
  --backend kind=openai_http,target=http://localhost:8000,request_format=/v1/audio/transcriptions,stream=false \
  --data kind=synthetic_audio,duration_seconds=2,sample_rate=16000,content=sine,format=wav \
  --profile kind=synchronous \
  --constraint kind=max_requests,count=10
```

See [Synthetic Audio Data](../guides/multimodal/synthetic_audio.md) and [Synthetic Visual Data](../guides/multimodal/synthetic_vision.md) for configuration options and more examples.

### Trace Replay Benchmarking

For realistic load testing, replay trace events using each row's timestamp and token lengths. Trace data is loaded from a local file or HuggingFace dataset via a nested `source` config on `--data`, using a supported [trace file format](../guides/trace_replay.md#supported-formats). Timestamps may be absolute or monotonic values; GuideLLM sorts them and converts them to offsets from the first event before scheduling:

```json
{"timestamp": 1234500.0, "input_length": 256, "output_length": 128}
{"timestamp": 1234500.5, "input_length": 512, "output_length": 64}
```

In this example, the second request is scheduled 0.5 seconds after the first request.

Run with the `replay` profile:

```bash
guidellm run \
  --backend kind=openai_http,target=http://localhost:8000 \
  --data kind=trace_synthetic,source.kind=json_file,source.path=path/to/trace.jsonl,time_scale=1.0 \
  --profile kind=replay,time_scale=0.5
```

The data parameter `time_scale` acts as a scaling factor for the intervals between trace events after the wait and concurrency options: `1.0` preserves the original timing, `2.0` doubles the intervals and runs twice as long, and `0.5` halves the intervals and runs twice as fast. The wait and concurrency options (`max_wait`, `max_session_wait`, `min_concurrent_sessions`, `max_concurrent_sessions`) are applied in original trace seconds before `time_scale`.

Raise parallelism with `min_concurrent_sessions`, or limit simultaneous sessions with `max_concurrent_sessions`. Use `copies` when the re-timed dataset is not large enough to sustain that load for the whole benchmark. By default (`copy_offset=1`) `copies` replays the full re-timed trace sequentially: the next pass starts at the previous pass's last scheduled request. `copy_offset` can overlay or gap copies relative to that prior span. Synthetic data traces re-salt the synthetic data to ensure cache-unique conversations for the copies.

Strategically choose between increasing parallelism and affecting request timings for your use case. Higher parallelism increases concurrent simultaneous requests, and increases the chance of cache evictions affecting your benchmark.

`--constraint kind=max_duration,seconds=<n>` stops in-flight waits as well as new request starts. Workers sleeping until a future replay timestamp are cancelled when the duration elapses.

GuideLLM schedules trace rows in timestamp order. Use `--data-loader kind=pytorch,samples=1000` to limit how many trace rows are loaded and replayed. `--constraint kind=max_requests,count=1000` remains a runtime completion constraint; it does not truncate the trace dataset.

Set `prefetch` on the replay profile when requests are due before their graphs are built. `0` (default) does not pre-load requests, and instead loads them as the run consumes them. A positive integer input loads that many request nodes. `start` matches startup concurrency when the strategy defines one. `all` loads every request from a finite dataset. WEKA traces should typically use `prefetch=all`.

Every format by default looks for the columns "timestamp", "input_length", and "output_length". If your trace uses different column names, include `timestamp_column`, `prompt_tokens_column`, and `output_tokens_column` in the data config:

```bash
guidellm run \
  --backend kind=openai_http,target=http://localhost:8000 \
  --data kind=trace_synthetic,source.kind=json_file,source.path=replay.jsonl,timestamp_column=timestamp,prompt_tokens_column=input_length,output_tokens_column=output_length \
  --profile kind=replay
```

This functionality extends to columns required by specific formats. These additional columns and other format-specific arguments are described in the [Trace File Formats documentation](../guides/trace_replay.md)

### Working with Real Data

While synthetic data is convenient for quick tests, you can benchmark with real-world data:

```bash
guidellm run \
  --backend kind=openai_http,target=http://localhost:8000 \
  --data kind=json_file,path=/path/to/your/dataset.json \
  --profile kind=constant,rate=5
```

You can also use datasets from HuggingFace:

```bash
guidellm run \
  --backend kind=openai_http,target=http://localhost:8000 \
  --data kind=huggingface,source=garage-bAInd/Open-Platypus \
  --profile kind=constant,rate=5
```

## Output Options

By default, benchmark results are saved to `benchmarks.json` and `benchmarks.csv`. Specifying `--output` replaces this default selection. See [output configuration](../guides/outputs.md#cli-output-configuration) for examples of selecting formats and [configuring file outputs](../guides/outputs.md#configuring-file-outputs) for default directories and custom paths.

### Progress logging

Benchmark progress is logged automatically at INFO, including in non-interactive shells. No extra progress options are needed. Each strategy logs its start, periodic statistics (at most once every ten seconds during updates), and completion. Records include elapsed time, successful/errored/incomplete request counts, and request/output-token throughput. Updates depend on scheduler callbacks and are not an independent heartbeat during a stall.

Rich progress continues to work alongside logging. `--disable-console` and `--disable-console-interactive` control displays, not logging. Existing logger levels control which records are emitted. To redirect only logs, use `2>progress.log`; to retain structured file logs, configure `GUIDELLM__LOGGING__LOG_FILE_LEVEL=INFO` and `GUIDELLM__LOGGING__LOG_FILE=progress.jsonl`.

## Authentication

When benchmarking against servers that require authentication (such as OpenAI's API), provide an API key in the backend configuration. See the [API Key Configuration](../guides/backends.md#api-key-configuration) section in the Backends documentation for details.

## Using configuration ("scenario") files

You can load a saved scenario (YAML or JSON file) with `--config` (alias `--scenario`, `-c`) to preserve a repeatable GuideLLM test configuration.

Configuration files follow the internal format of the GuideLLM `BenchmarkScenario` object, with the following format:

```yaml
---
metadata:
  labels:
    key1: value1
    key2: value2
spec:
  backend:
    kind: openai_http
    target: http://localhost:8000
  profile:
    kind: concurrent
  constraints:
  - kind: max_duration
    seconds: 60
  tokenizer:
    kind: huggingface_auto
  data:
  - kind: synthetic_text
    prompt_tokens: 256
    output_tokens: 128
  data_column_mapper:
    kind: generative_column_mapper
  data_preprocessors:
  - kind: encode_media
  data_finalizer:
    kind: generative
  data_loader:
    kind: pytorch
  seed:
    kind: static
    value: 42
  outputs:
  - kind: json
    path: output.json
  - kind: csv
    path: output.csv
  metrics:
    kind: generative
benchmarks:
- profile.streams: 1
```

Options specified on the command line override scenario values.

### Merging configuration files

Each successive configuration replaces options from the previous. Lists (for example, multiple `--output` options) are generally replaced rather than merged. However you can override parameters from a typed option where the `kind=` value matches. For example, a base configuration might specify the `openai_http` backend with `request_format=/v1/chat/completions` and other options, but you can layer another configuration file which adds or overrides individual parameters such as the target URL and an API key:

```yaml
---
spec:
  backend:
    kind: openai_http
    target: http://localhost:8000
    api_key: "your-api-key"
```

You can combine multiple configuration files and CLI options. For example, a base workload configuration, with a second configuration file to specify the target, and a third to specify constraints.

### Built-in configuration files

#### Red Hat AI Inference Server configurations

This is a set of configurations that specify common testing scenarios for enterprise inference. You can use these as starting points, overriding parameters with other configuration files or with CLI options.

These names are builtin to GuideLLM. Specify the full name as shown below, like `rhaiis/concurrent-1k-1k-equal`.

- `rhaiis/concurrent-1k-1k-equal`: Prefill/Decode balanced scenario. Concurrent workload with 1,000 prompt and output tokens.
- `rhaiis/concurrent-1k-1k-multiturn`: Multi-turn conversation scenario with prefix caching. 1,000 input and output tokens, plus 512 prefix tokens, with a 5 turn conversation.
- `rhaiis/concurrent-2ki-128-equal`: Prefill heavy scenario. 2k input tokens and 128 output tokens.
- `rhaiis/concurrent-8k-1k-equal`: Large context scenario. 8,000 input tokens, 1,000 output tokens.
- `rhaiis/concurrent-8k-800-norm`: Large context scenario with sequence length variance. Mean 8,000 input tokens and 800 output tokens, but with large statistical variance.
- `rhaiis/concurrent-100k-1k-equal`: Very large context scenario. 100,000 prompt tokens with 1,000 output tokens.
- `rhaiis/concurrent-512-2ki-norm`: Generation heavy scenario with sequence length variance. Mean 512 prompt tokens with 2,048 output tokens, but with very large statistical variance.

## Troubleshooting

See the [Troubleshooting guide](../guides/troubleshooting.md) for common issues.
