# Over-Saturation Stopping

GuideLLM provides over-saturation detection (OSD) to automatically stop benchmarks when a model becomes over-saturated. This feature helps prevent wasted compute resources and ensures that benchmark results remain valid by detecting when the response rate can no longer keep up with the request rate.

## What is Over-Saturation?

Over-saturation occurs when an LLM inference server receives requests faster than it can process them, causing a queue to build up. As the queue grows, the server takes progressively longer to start handling each request, leading to degraded performance metrics. When a performance benchmarking tool oversaturates an LLM inference server, the metrics it measures become significantly skewed, rendering them useless.

Think of it like a cashier getting flustered during a sudden rush. As the line grows (the load), the cashier can't keep up, the line gets longer, and there is no room for additional customers. This waste of costly machine time can be prevented by automatically detecting and stopping benchmarks when over-saturation is detected.

## How It Works

GuideLLM's Over-Saturation Detection (OSD) algorithm uses statistical slope detection to identify when a model becomes over-saturated. The algorithm tracks two key metrics over time:

1. **Concurrent Requests**: The number of requests being processed simultaneously
2. **Time-to-First-Token (TTFT)**: The latency for the first token of each response

For each metric, the algorithm:

- Maintains a sliding window of recent data points
- Calculates the linear regression slope using online statistics
- Computes the margin of error (MOE) using t-distribution confidence intervals
- Detects positive slopes with low MOE, indicating degradation

Over-saturation is detected only when **all** of the following hold:

- The minimum duration has been met (`duration >= min_seconds`) and the run has lasted at least `minimum_ttft` seconds
- There are enough concurrent-request samples for reliable slope estimation (`concurrent_n >= minimum_window_size`)
- At least half of the TTFT samples **currently retained in the sliding window** exceed `minimum_ttft` (the violation gate described below)
- The concurrent-request slope is a statistically significant positive slope, **and either** the TTFT slope is also a statistically significant positive slope, **or** fewer than `minimum_window_size` TTFT samples are available, in which case detection falls back to the concurrent-request slope alone

### The two easy-to-miss conditions

1. **At least half of the retained TTFT samples must exceed `minimum_ttft`.** Each retained TTFT sample above `minimum_ttft` is counted as a *violation* (`ttft_violations`). Before any slope is considered, detection is suppressed while `ttft_n > ttft_violations * 2`, which is equivalent to requiring `ttft_violations >= ceil(ttft_n / 2)` — at least half. The counter and the sample window are pruned together, so this ratio always describes the current window, not the whole run. A run whose TTFT is rising but has not yet pushed more than half of its retained samples above `minimum_ttft` will not be reported as over-saturated.

2. **Too few TTFT samples fall back to the concurrent-request slope alone.** If fewer than `minimum_window_size` TTFT samples have been retained (for example, a short run or a very slow first-token stream), the TTFT slope is not used. Once the gates above pass, `is_over_saturated` is decided by the concurrent-request slope by itself, so a stop can occur without a positive TTFT slope.

Condition 1 is evaluated before condition 2: the concurrent-slope-only fallback is **still subject to** the "at least half of the retained TTFT samples exceed `minimum_ttft`" gate.

When over-saturation is detected, the constraint automatically stops request queuing and optionally stops processing of existing requests, preventing further resource waste.

## Usage

Over-saturation is configured with `kind=over_saturation` in the constraint configuration:

```bash
--constraint kind=over_saturation,...
```

### Basic Usage

Enable over-saturation detection with default settings:

```bash
guidellm run \
  --backend kind=openai_http,target=http://localhost:8000 \
  --profile kind=throughput,max_concurrency=10 \
  --constraint kind=over_saturation
```

### Advanced Configuration

Configure detection parameters in the constraint config string:

```bash
guidellm run \
  --backend kind=openai_http,target=http://localhost:8000 \
  --profile kind=concurrent,streams=16 \
  --constraint kind=over_saturation,mode=enforce,min_seconds=60,max_window_seconds=300,moe_threshold=1.5
```

Or with JSON:

```bash
--constraint '{"kind":"over_saturation","mode":"enforce","min_seconds":60,"max_window_seconds":300,"moe_threshold":1.5}'
```

## Configuration Options

The following parameters can be configured when enabling over-saturation detection:

- **`mode`** (`"enforce"` | `"monitor"`, default: `"enforce"`): Controls behavior when over-saturation is detected. `"enforce"` stops the benchmark, `"monitor"` only monitors and reports.
- **`min_seconds`** (float, default: `30.0`): Minimum seconds before checking for over-saturation. This prevents false positives during the initial warm-up phase.
- **`max_window_seconds`** (float, default: `120.0`): Maximum time window in seconds for data retention. Older data points are automatically pruned to maintain bounded memory usage.
- **`moe_threshold`** (float, default: `2.0`): Margin of error threshold for slope detection. Lower values make detection more sensitive to degradation.
- **`minimum_ttft`** (float, default: `2.5`): TTFT threshold in seconds used to count violations. A retained TTFT sample counts as a violation when its TTFT is greater than this value, and detection is suppressed unless **at least half** of the retained TTFT samples are violations. It therefore filters on how *many* slow first tokens are present, not only on the TTFT slope. The benchmark must also have run for at least this many seconds before detection is evaluated.
- **`maximum_window_ratio`** (float, default: `0.75`): Maximum window size as a ratio of total requests. Limits memory usage by capping the number of tracked requests.
- **`minimum_window_size`** (int, default: `5`): Minimum data points required for slope estimation. Ensures statistical reliability before making detection decisions.
- **`confidence`** (float, default: `0.95`): Statistical confidence level for t-distribution calculations (0-1). Higher values require stronger evidence before detecting over-saturation.

## Use Cases

Over-saturation detection is particularly useful in the following scenarios:

### Stress Testing and Capacity Planning

When testing how your system handles increasing load, over-saturation detection automatically stops benchmarks once the system can no longer keep up, preventing wasted compute time on invalid results.

```bash
guidellm run \
  --backend kind=openai_http,target=http://localhost:8000 \
  --profile kind=sweep,sweep_size=5 \
  --constraint kind=over_saturation
```

### Cost-Effective Benchmarking

When running large-scale benchmark matrices across multiple models, GPUs, and configurations, over-saturation detection can significantly reduce costs by stopping invalid runs early.

### Finding Safe Operating Ranges

Use over-saturation detection to identify the maximum sustainable throughput for your deployment, helping you set appropriate rate limits and capacity planning targets.

## Interpreting Results

When over-saturation detection is configured (in either `"enforce"` or `"monitor"` mode), the benchmark output includes metadata about the detection state. This metadata is available in the scheduler action metadata and includes:

- **`is_over_saturated`** (bool): Whether over-saturation was detected at the time of evaluation
- **`concurrent_slope`** (float): The calculated slope for concurrent requests
- **`concurrent_slope_moe`** (float): The margin of error for the concurrent requests slope
- **`concurrent_n`** (int): The number of data points used for concurrent requests slope calculation
- **`ttft_slope`** (float): The calculated slope for TTFT
- **`ttft_slope_moe`** (float): The margin of error for the TTFT slope
- **`ttft_n`** (int): The number of data points used for TTFT slope calculation
- **`ttft_violations`** (int): The count of TTFT values exceeding the minimum threshold

These metrics can help you understand why over-saturation was detected and fine-tune the detection parameters if needed.

### Diagnosing a stop or a missed detection

Because of the conditions above, `is_over_saturated` cannot be inferred from the slopes alone. When reviewing metadata (both fields are computed over the current, pruned window):

- If `ttft_violations * 2 < ttft_n`, the half-of-samples gate suppressed detection: the slopes may look positive while `is_over_saturated` is `false`. This often means most retained first tokens are still faster than `minimum_ttft`.
- If `ttft_n < minimum_window_size` (default `5`), the TTFT slope was not used and `is_over_saturated` reflects the concurrent-request slope alone. In that case `ttft_slope` can be `None` or stale from an earlier evaluation, so a missing or negative `ttft_slope` does not by itself mean TTFT was healthy.
- A `true` `is_over_saturated` therefore means either both slopes were positive, or there were too few TTFT samples and the concurrent-request slope was positive.

## Example: Complete Benchmark with Over-Saturation Detection

```bash
guidellm run \
  --backend kind=openai_http,target=http://localhost:8000 \
  --profile kind=concurrent,streams=16 \
  --data kind=synthetic_text,prompt_tokens=256,output_tokens=128 \
  --constraint kind=max_duration,seconds=300 \
  --constraint kind=over_saturation,mode=enforce,min_seconds=30,max_window_seconds=120 \
  --output kind=json,path=benchmark.json \
  --output kind=html,path=benchmark.html
```

This example:

- Runs a concurrent benchmark with 16 simultaneous requests
- Uses synthetic data with 256 prompt tokens and 128 output tokens
- Enables over-saturation detection with custom timing parameters
- Sets a maximum duration of 300 seconds (as a fallback)
- Outputs results in both JSON and HTML formats

## Additional Resources

For more in-depth information about over-saturation detection, including the algorithm development, evaluation metrics, and implementation details, see the following Red Hat Developer blog posts:

- [Reduce LLM benchmarking costs with oversaturation detection](https://developers.redhat.com/articles/2025/11/18/reduce-llm-benchmarking-costs-oversaturation-detection) - An introduction to the problem of over-saturation and why it matters for LLM benchmarking
- [Defining success: Evaluation metrics and data augmentation for oversaturation detection](https://developers.redhat.com/articles/2025/11/20/oversaturation-detection-evaluation-metrics) - How to evaluate the performance of an OSD algorithm through custom metrics, dataset labeling, and load augmentation techniques
- [Building an oversaturation detector with iterative error analysis](https://developers.redhat.com/articles/2025/11/24/building-oversaturation-detector-iterative-error-analysis) - A detailed walkthrough of how the OSD algorithm was built
