---
weight: -4
source_sha256: !!str "896c152892b63d69892138aa395f5ee1fb0a24f67332b5f1f773c18d0af454ec"
---

# 결과 분석

[벤치마크 실행](benchmark.md)을 완료하면 GuideLLM은 LLM 배포 환경의 성능을 파악하는 데 도움이 되는 종합적인 결과를 제공합니다. 이 가이드에서는 콘솔 출력과 파일로 저장된 결과를 해석하는 방법을 설명합니다.

## 콘솔 출력 이해하기

GuideLLM은 실행 준비 단계에서 설정을 표시합니다. 벤치마크가 끝나면 결과 표를 출력하고, Knee 지점 감지 결과와 경고가 있으면 이어서 표시합니다.

### 초기 설정 출력

벤치마크를 시작하기 전에 다음 항목의 최종 설정을 확인할 수 있습니다.

- **백엔드 설정:** 대상 URL, 모델 이름, 백엔드 세부 정보
- **토크나이저 설정:** 토크나이저와 로드 인자
- **데이터 설정:** 데이터 소스, 토큰 수 및 데이터셋 속성
- **전처리기 설정:** 선택한 전처리기
- **최종 처리기 설정:** 요청을 처리할 최종 처리기
- **요청 로더 설정:** 데이터 로더에 전달할 파라미터
- **프로파일 설정:** 벤치마크 실행에 사용할 프로파일과 설정값
- **출력 형식 설정:** 선택한 출력 형식과 저장 경로

예제:

```
✔ OpenAIHTTPBackend backend validated with model Qwen/Qwen3-0.6B
  {'kind': 'openai_http', 'target': 'http://localhost:8000', 'model': 'Qwen/Qwen3-0.6B', 'request_format': '/v1/chat/completions', 'api_key': None, 'api_routes': {'/health': 'health',
  '/v1/models': 'v1/models', '/v1/completions': 'v1/completions', '/v1/chat/completions': 'v1/chat/completions', '/v1/embeddings': 'v1/embeddings', '/v1/responses': 'v1/responses', '/v1/audio/transcriptions':
  'v1/audio/transcriptions', '/v1/audio/translations': 'v1/audio/translations', '/pooling': 'pooling'}, 'timeout': None, 'timeout_connect': 5.0, 'http2': True, 'follow_redirects': True, 'verify': False, 'validate_backend': True,
  'stream': True, 'extras': None, 'max_tokens': None, 'server_history': False, 'tool_call_missing_behavior': 'error_stop', 'multiturn_reasoning': False}
✔ Tokenizer resolved, using model 'Qwen/Qwen3-0.6B' as tokenizer
  {'kind': 'huggingface_auto', 'model': 'Qwen/Qwen3-0.6B', 'load_kwargs': {}}
✔ 1 datasets resolved
  [{'kind': 'synthetic_text', 'load_kwargs': {}, 'prompt_tokens': 128, 'prompt_tokens_stdev': 4, 'prompt_tokens_min': None, 'prompt_tokens_max': None, 'output_tokens': 128, 'output_tokens_stdev': None, 'output_tokens_min': None,
  'output_tokens_max': None, 'first_prompt_tokens': None, 'first_prompt_tokens_stdev': None, 'first_prompt_tokens_min': None, 'first_prompt_tokens_max': None, 'first_output_tokens': None, 'first_output_tokens_stdev': None,
  'first_output_tokens_min': None, 'first_output_tokens_max': None, 'delay': None, 'delay_stdev': None, 'delay_min': None, 'delay_max': None, 'turns': 1, 'tool_call_turns': [], 'tools': None, 'tool_response_tokens': None,
  'tool_response_tokens_stdev': None, 'tool_response_tokens_min': None, 'tool_response_tokens_max': None, 'server_tool_call_turns': [], 'branches': [], 'prefix_buckets': None}]
✔ 2 preprocessors resolved
  [{'kind': 'generative_column_mapper', 'column_mappings': None}, {'kind': 'encode_media', 'audio_kwargs': {}, 'image_kwargs': {}, 'video_kwargs': {}}]
✔ Finalizer resolved
  {'kind': 'generative', 'tool_call_mode': 'client'}
✔ Request loader resolved with inf unique requests
  {'kind': 'pytorch', 'samples': -1, 'shuffle': False, 'num_workers': 1, 'prefetch_factor': 4096}
✔ ConcurrentProfile profile resolved
  {'kind': 'concurrent', 'rampup_duration': 0.0, 'prefetch': 0, 'warmup': {'percent': None, 'value': None, 'mode': 'prefer_duration'}, 'cooldown': {'percent': None, 'value': None, 'mode': 'prefer_duration'}, 'streams': [20]}
✔ Output formats resolved
  [{'kind': 'json', 'path': '/home/dbutenho/ai/cleanup/benchmarks.json'}, {'kind': 'csv', 'path': '/home/dbutenho/ai/cleanup/benchmarks.csv'}]
```

### 실행 요약

`Run Summary Info` 표는 벤치마크 실행 구성마다 한 행을 표시하며 다음 정보를 담고 있습니다.

- **실행 구성(`Benchmark`):** 실행한 벤치마크 구성(예: `synchronous`, `throughput`, `constant@10.00`)
- **측정 시간(`Timings`):** 워밍업과 쿨다운을 제외한 측정 시작·종료 시각과 측정 시간. 워밍업과 쿨다운 시간은 별도로 표시합니다.
- **요청 수(`Requests`):** 완료된 요청, 미완료 요청, 오류가 발생한 요청의 수
- **입력·출력 토큰 수(`Input Tokens / Output Tokens`):** 요청 상태별 입력·출력 토큰 수

### 모달리티별 통계

텍스트, 이미지, 비디오, 오디오 또는 도구 호출 데이터가 있으면 GuideLLM은 해당 모달리티별로 통계 표를 출력합니다(예: `Text Metrics Statistics (Completed Requests)`). 표에는 토큰·단어·문자 수, 이미지 픽셀 수와 바이트 수, 비디오 프레임 수와 재생 시간(초), 오디오 샘플 수와 재생 시간(초), 도구 호출 수 등 각 모달리티의 측정값이 요청당 수치와 초당 수치로 표시됩니다.

### 요청 토큰 통계

`Request Token Statistics (Completed Requests)`는 요청당 입력·출력·전체 토큰 수, 스트리밍 반복 횟수, 스트리밍 반복당 출력 토큰 수를 보여줍니다.

### 요청 지연 시간 통계

`Request Latency Statistics (Completed Requests)`는 요청 지연 시간, 첫 토큰 생성까지 걸리는 시간(TTFT), 첫 출력 토큰 생성까지 걸리는 시간(TTFOT), 토큰 간 지연 시간(ITL), 출력 토큰당 소요 시간(TPOT)의 분포를 평균, 중앙값, p95로 보여줍니다. 요청 지연 시간, TTFT, TTFOT에는 계산 가능한 경우 평균의 오차 한계도 표시합니다. ITL과 TPOT에는 이 값이 없습니다. 신뢰 구간을 활성화하면 표본만으로 구간의 양 끝을 정할 수 없는 p95 추정치에 표시가 붙습니다. 콘솔에는 백분위수 구간의 경곗값이 나오지 않습니다. 계산된 신뢰 구간과 p99 등 추가 백분위수는 JSON 및 CSV 보고서에서 확인할 수 있습니다.

p99(99번째 백분위수) 값은 요청의 99%에 대한 최악의 성능을 나타내므로, SLO 분석에서 특히 중요합니다.

### 서버 처리량 통계

`Server Throughput Statistics (All Requests)`에는 동시 요청 수, 초당 요청 수, 초당 입력·출력·전체 토큰 수가 표시됩니다. `--metrics`로 서비스 수준 목표(SLO)를 설정하면 이 표에 SLO 달성률과 유효 처리량(goodput)이 추가되고, 별도의 `Per-Objective SLO Attainment` 표에서 목표별 달성률을 확인할 수 있습니다.

콘솔 표에는 모든 실행 구성의 결과가 요약됩니다. Knee 지점 감지나 유효 처리량 탐색 등 프로파일별 분석 결과는 보고서의 `conclusions` 목록에 저장됩니다. Knee 지점 감지 결과는 콘솔 표 다음에도 표시되며, 유효 처리량 탐색 결과는 저장한 JSON 또는 YAML 보고서에서 확인할 수 있습니다. 경고 규칙이 발동하면 마지막 경고(`Warnings`) 섹션에 표시됩니다.

JSON 및 YAML 보고서에는 요청별 기록과 지표 요약이 담깁니다. CSV에는 벤치마크마다 한 행씩 집계 통계와 백분위수 요약이 기록됩니다. `metrics.sample_size`는 요청 페이로드 전체를 보관할 표본 크기를 정합니다. 이 설정과 관계없이 JSON과 YAML에는 간략한 요청별 통계가 남습니다.

## 저장된 결과 분석하기

GuideLLM은 더 심층적인 분석을 위해 기본적으로 다음 파일에 상세 결과를 저장합니다:

- `benchmarks.json`: JSON 형식의 전체 벤치마크 데이터
- `benchmarks.csv`: CSV 형식의 주요 지표 요약

파일은 `GUIDELLM__DEFAULT_RESULTS_DIR`로 설정한 디렉터리에 저장되며, 이 변수가 설정되어 있지 않으면 현재 디렉터리에 저장됩니다. 파일 이름과 저장 위치를 선택하려면 [파일 출력 설정](../guides/outputs.md#configuring-file-outputs)을 참고하세요.

### 파일 형식

사용 가능한 보고서는 [지원되는 파일 형식](../guides/outputs.md#supported-file-formats)을, 보고서를 선택하는 예시는 [출력 설정](../guides/outputs.md#cli-output-configuration)을 참고하세요. `--output` 옵션을 명시적으로 지정하면 기본 JSON 및 CSV 출력 대신 지정한 출력을 사용합니다. 콘솔 표시를 제어하는 방법은 [콘솔 출력](../guides/outputs.md#console-output)에 설명되어 있습니다.

### 프로그램을 통한 분석

사용자 지정 분석을 위해 Python에서 결과를 다시 불러올 수 있습니다:

```python
from guidellm.benchmark import GenerativeBenchmarksReport

# Load results from file
report = GenerativeBenchmarksReport.load_file("benchmarks.json")

# Access individual benchmarks
for benchmark in report.benchmarks:
    # Print basic info
    print(f"Benchmark: {benchmark.config.id_}")
    print(f"Type: {benchmark.type_}")

    # Access metrics
    print(f"Avg RPS: {benchmark.metrics.requests_per_second.successful.mean}")
    print(
        f"p99 latency: {benchmark.metrics.request_latency.successful.percentiles.p99}"
    )
    print(
        f"TTFT (p99): {benchmark.metrics.time_to_first_token_ms.successful.percentiles.p99}"
    )
```

## 주요 성능 지표

결과를 분석할 때는 다음 주요 지표에 집중하세요:

### 1. 처리량 및 처리 용량

- **최대 RPS:** 서버가 처리할 수 있는 최대 요청률은 얼마인가요?
- **동시 요청 수:** 서버가 동시에 처리할 수 있는 요청은 몇 개인가요?
- **토큰 처리량:** 서버가 초당 생성할 수 있는 토큰은 몇 개인가요?

### 2. 지연 시간 및 응답성

- **첫 토큰 생성까지 걸리는 시간(TTFT):** 모델이 얼마나 빠르게 출력 생성을 시작하나요?
- **토큰 간 지연 시간(ITL):** 모델이 후속 토큰을 얼마나 매끄럽게 생성하나요?
- **전체 요청 지연 시간:** 요청을 처음부터 끝까지 완료하는 데 얼마나 걸리나요?

### 3. 신뢰성 및 오류율

- **성공률:** 성공적으로 완료되는 요청의 비율은 얼마인가요?
- **오류 분포:** 어떤 유형의 오류가 발생하며, 각 오류의 발생 비율은 얼마인가요?

## 추가 분석 기법

### 서로 다른 모델 또는 하드웨어 비교

서로 다른 모델이나 하드웨어 설정으로 벤치마크를 실행한 후 비교하세요:

```bash
guidellm run \
  --backend kind=openai_http,target=http://server1:8000 \
  --data kind=synthetic_text,prompt_tokens=256,output_tokens=128 \
  --profile kind=sweep \
  --constraint kind=max_duration,seconds=60 \
  --output kind=json,path=model1/benchmarks.json

guidellm run \
  --backend kind=openai_http,target=http://server2:8000 \
  --data kind=synthetic_text,prompt_tokens=256,output_tokens=128 \
  --profile kind=sweep \
  --constraint kind=max_duration,seconds=60 \
  --output kind=json,path=model2/benchmarks.json
```

### 비용 최적화

다음 항목을 분석하여 비용 효율성을 계산하세요:

- 하드웨어 비용 1달러당 초당 생성 토큰 수
- 하드웨어 설정별 최대 처리량
- 최적의 배치 크기와 지연 시간 사이의 상충 관계

### 확장 요구 사항 파악

벤치마크 결과를 활용하여 다음 사항을 계획하세요:

- 예상 부하를 처리하는 데 필요한 서버 수
- 수요에 따라 서버 규모를 자동으로 확장하거나 축소할 시점
- 워크로드에서 가격 대비 성능이 가장 뛰어난 하드웨어
