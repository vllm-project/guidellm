# Warnings

After each benchmark, GuideLLM can report a warning when a metric, or the ratio of two metrics, passes a comparison. The run still completes. Warnings are printed after the console tables and stored on each benchmark in the JSON report.

Rules live on the generative metrics configuration, under `metrics.warnings`. Set them in a scenario file or with `--metrics`. Omitting the field keeps the built-in rules. Setting the field replaces those rules, so include every rule you still want.

## Built-in rules

These rules run when `metrics.warnings` is omitted:

- `generation_delay_ttft`:
  - Warn when the mean `generation_delay` is more than 1% of mean `time_to_first_token_ms.total`, and `strategy_type` is not `trace`.
  - Means that the data generation is lagging by a great enough fraction of the server's TTFT that it's likely slowing down the benchmark. See [Requests load after they are due](troubleshooting.md#requests-load-after-they-are-due).
- `trace_generation_delay_root_late`:
  - Trace replay only. Warn when mean `generation_delay` is more than 1% of mean `time_to_first_token_ms.total` and `root_dispatch_delay` is high (mean greater than 0.25 seconds or p95 greater than 0.75 seconds).
  - Means late first turns coincide with slow dataset generation, so root dispatch delay is likely due to data loading. See [Requests load after they are due](troubleshooting.md#requests-load-after-they-are-due).
- `worker_loop_lag_ttft`:
  - Warn when the 95th percentile of `worker_loop_lag` is more than 10% of mean `time_to_first_token_ms.total`.
  - This means that GuideLLM's worker event loops ran late, which may overstate time to first token. Run GuideLLM with more CPU, or raise `GUIDELLM__MAX_WORKER_PROCESSES` (default 10). Short bursts, such as every stream of a fixed-length concurrent run receiving its first token at once, can overstate time to first token without raising the 95th percentile.
- `root_late`:
  - Warn when the mean of `root_dispatch_delay` is greater than 0.25 seconds or the p95 is greater than 0.75 seconds.
  - This means that the first turn of conversations arrived later than the scheduler scheduled them, often due to data lag. See [Requests load after they are due](troubleshooting.md#requests-load-after-they-are-due).
- `dataset_incomplete`:
  - Warn when `dataset_incomplete` is true during trace strategies.
  - This means that the trace dataset was not fully loaded, which can result in late and missing arrivals of trace conversations, as many trace conversations have turns that are supposed to start at the beginning of the benchmark. See [Requests load after they are due](troubleshooting.md#requests-load-after-they-are-due).
- `error_rate`:
  - Warn when `request_totals.errored` is more than 5% of `request_totals.total`.
  - The latency and token tables cover only the requests that succeeded, while the throughput table counts errored requests too. When every request errored, the latency tables have nothing to summarize and the run still finishes normally, so this warning is the signal to check the backend.

On trace replay, `trace_generation_delay_root_late` and `root_late` can both warn, and `generation_delay_ttft` does not run.

See `default_warning_rules()` in `src/guidellm/schemas/benchmark/warnings.py` for where the defaults are set.

## Rule fields

Each entry in `metrics.warnings` has:

- `code`: free-form tag stored on the warning. Any string is accepted. Short snake_case tags are the convention, and the tag does not have to match the metric name. Intended for easy identification in the machine readable output.
- `checks`: optional tree of comparisons. A leaf has `metric`, optional `relative_to`, `operator`, and `target`. A group has `match` (`all` or `any`, default `all`) and nested `checks`. When `checks` is omitted, set top-level `metric`, optional `relative_to`, `operator`, and `target` for one comparison. A rule warns once. The message lists the comparisons that contributed to the passing result; a comparison that passed inside an `all` group that failed is not listed. The reported `observed`, `operator`, `target`, `unit`, and `sample_count` come from the first contributing comparison.
- `metric.name`: dotted path into the compiled scheduler metrics or generative metrics (top-level shorthand when `checks` is omitted).
- `metric.statistic`: `mean`, `max`, `p95`, or `sum`. The default is `mean`.
- `relative_to`: optional second metric. When set, the observed value is `metric / relative_to` and `target` is a fraction. When omitted, the observed value is the metric itself and `target` is in that metric's units.
- `operator`: how the observed value is compared with `target`: `gt` (default), `ge`, `lt`, `le`, `eq`, or `ne`. For example, `operator: lt` warns when the metric falls below the target. Comparisons use the resolved number, so a boolean metric is `1.0` or `0.0` and `eq`/`ne` use exact float equality; prefer `ge`/`le` for ratios and means. Rule messages name the operator when it is not `gt`. Targets may be negative.
- `target`: the number the observed value is compared against. The comparison passes when `operator` evaluates to true between the two values.
- `metric.scale` / `relative_to.scale`: multiply the statistic before comparing. The default is `1`. Use `0.001` when a millisecond metric is compared with a seconds metric.
- `enabled`: set to `false` to keep the rule in the file without reporting it.
- `note`: extra context printed under the measured sentence. Use it for what to change, or for a link.
- `when`: optional path, `operator` (`eq` default, or `ne`), and `value`. The rule runs only when that path matches. The comparison uses the raw value, so `True` is not equal to `1` and text such as a strategy type is supported. Use `when` for non-numeric metrics; comparisons are numeric.

A boolean metric compares as true or false. In a comparison it is `1.0` or `0.0`, so `operator: eq` with `target: 1` matches true. In `when`, the value stays a boolean and `True` does not match `1`. A path that ends on a count, such as `request_totals.errored`, is used as that number: the statistic does not apply, the count prints as a whole number, and the warning unit is `count`.

A status breakdown is not one distribution. `time_to_first_token_ms` has a separate summary for `successful`, `incomplete`, `errored`, and `total`. The path segment `.total` selects the summary that includes every status. `statistic: mean` then selects the mean of that summary. The two are independent, so the mean of time to first token is `time_to_first_token_ms.total` with `statistic: mean`. `request_latency.total` has the same shape. `generation_delay` is already one distribution, so its path has no status segment.

A path that is not on the compiled schemas is logged and printed with the other warnings after the progress display finishes. A field that exists but is null is skipped. `root_dispatch_delay` covers only the first request of each conversation. It is null when none of those requests have a dispatch delay, which is the case for a profile with no arrival schedule.

## Common metric paths

- `generation_delay`: seconds spent waiting for the dataset to yield the next conversation. Scheduler metric.
- `request_latency.total`: request duration in seconds, across every status.
- `request_totals.total`, `request_totals.successful`, `request_totals.incomplete`, `request_totals.errored`: request counts by status.
- `time_to_first_token_ms.total`: time to first token, in milliseconds.
- `time_to_first_output_token_ms.total`: time to the first content token, in milliseconds.
- `time_per_output_token_ms.total`: average time per output token, in milliseconds.
- `inter_token_latency_ms.total`: inter-token latency, in milliseconds.
- `request_dispatch_delay.total`: lateness against the scheduled start, in seconds. Null when the profile does not define an arrival schedule.
- `root_dispatch_delay`: lateness of the first request of each conversation, in seconds. Later turns are omitted. Null when no first turn has a dispatch delay.
- `worker_loop_lag`: how late a timer fired on the worker event loops while they ran requests, in seconds. Scheduler metric.
- `dataset_incomplete`: `true` when the scheduler stops queueing before the request iterator is exhausted. The scheduler records that the iterator finished only after the loader has yielded every conversation. A `max_requests` or `max_duration` stop therefore marks the dataset incomplete, and the built-in trace rule can fire on a run that was meant to stop early. `data_loader.samples` caps the iterator itself, so a run that consumes every yielded sample looks complete and does not fire.
- `strategy_type`: strategy type identifier, such as `trace` or `concurrent`.

A trace run can warn when the dataset was not fully loaded, and stay quiet for every other strategy type:

```yaml
spec:
  metrics:
    kind: generative
    warnings:
      - code: dataset_incomplete
        metric:
          name: dataset_incomplete
        operator: eq
        target: 1
        when:
          name: strategy_type
          value: trace
        note: The trace dataset was not fully loaded.
```

A rule can combine comparisons. This one warns when dataset generation is slow and either root dispatch statistic is high, and runs only on trace replay:

```yaml
spec:
  metrics:
    kind: generative
    warnings:
      - code: trace_generation_delay_root_late
        checks:
          match: all
          checks:
            - metric:
                name: generation_delay
              relative_to:
                name: time_to_first_token_ms.total
                scale: 0.001
              target: 0.01
            - match: any
              checks:
                - metric:
                    name: root_dispatch_delay
                    statistic: mean
                  target: 0.25
                - metric:
                    name: root_dispatch_delay
                    statistic: p95
                  target: 0.75
        when:
          name: strategy_type
          value: trace
        note: Late first turns coincide with slow dataset generation.
```

## Scenario file

```yaml
spec:
  metrics:
    kind: generative
    warnings:
      - code: generation_delay
        metric:
          name: generation_delay
          statistic: mean
        relative_to:
          name: request_latency.total
          statistic: mean
        target: 0.25
        note: >-
          Dataset generation is a large share of request time.
          https://github.com/vllm-project/guidellm/blob/main/docs/en/guides/warnings.md
      - code: slow_ttft
        metric:
          name: time_to_first_token_ms.total
          statistic: mean
        target: 250
        note: Time to first token is above 250 ms.
```

Load it with the rest of the scenario:

```bash
guidellm run \
  --config scenario.yaml \
  --backend kind=openai_http,target=http://localhost:8000 \
  --profile kind=sweep \
  --constraint kind=max_duration,seconds=60 \
  --data kind=synthetic_text,prompt_tokens=128,output_tokens=256
```

`metrics.warnings` replaces the [built-in rules](#built-in-rules). Include every rule you still want.

The same list can be passed on the command line. A JSON object is the practical form, the same way a service-level objective is passed:

```bash
guidellm run \
  --backend kind=openai_http,target=http://localhost:8000 \
  --profile kind=concurrent,streams=5 \
  --constraint kind=max_duration,seconds=20 \
  --data kind=synthetic_text,prompt_tokens=128,output_tokens=256  --metrics '{"kind":"generative","warnings":[{"code":"slow_ttft","metric":{"name":"time_to_first_token_ms.total"},"target":250,"note":"Time to first token is above 250 ms."}]}'
```

## Environment variable

`GUIDELLM__SPEC__METRICS__WARNINGS` sets the same list for one run. The value is a JSON list.

You must also set `GUIDELLM__SPEC__METRICS__KIND=generative` for this to work.

```bash
GUIDELLM__SPEC__METRICS__KIND=generative GUIDELLM__SPEC__METRICS__WARNINGS='[{"code":"generation_delay","metric":{"name":"generation_delay","statistic":"mean"},"relative_to":{"name":"request_latency.total","statistic":"mean"},"target":0.25,"note":"Dataset generation is a large share of request time."}]' \
  guidellm run \
  --backend kind=openai_http,target=http://localhost:8000 \
  --profile kind=concurrent,streams=5 \
  --constraint kind=max_duration,seconds=20 \
  --data kind=synthetic_text,prompt_tokens=128,output_tokens=256
```

An explicit `metrics.warnings` value from the scenario file or `--metrics` overrides the environment variable. Omitting `warnings` keeps the built-in rules.

## Where warnings appear

The console prints a group per strategy. Each warning starts with a warning icon, and the measured sentence and note sit in the column to the right of that icon:

```text
Warnings (constant@2.00)
⚠ mean generation delay was 40% of mean request latency.total (0.040s / 0.100s; target 25%).
  Dataset generation is a large share of request time.
```

The JSON report stores the same record on each benchmark under `warnings`, including `code`, `message`, `observed`, `operator`, `target`, `unit`, `sample_count`, and `note`.

The HTML report shows each warning as a card under the header. The card shows the message, and the note when one is set. A report with more than one run labels the card with that run's strategy.

The CSV report stores that list in a single `Warnings` column. The cell is a JSON list of the same records, or `[]` when the run has none.
