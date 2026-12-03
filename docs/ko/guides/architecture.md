---
weight: -4
source_sha256: !!str "cd0e1a6863a25569808d8a404aeefef208076c9fe3fae048f229b812fbe3f8f4"
---

# 아키텍처

GuideLLM은 실제 추론 워크로드를 시뮬레이션해 대규모 언어 모델(LLM) 배포 성능을 평가하고 최적화합니다. 데이터 소스, 백엔드, 스케줄링 전략, 결과 보고 방식을 독립적으로 바꿀 수 있도록 구성 요소를 분리했습니다.

## 구성 요소 간의 흐름

```mermaid
flowchart LR
    A["Configuration<br/>CLI, scenario file, or env vars"] --> B["Data pipeline<br/>conversation graphs"]
    A --> P["Profile<br/>generate strategies"]
    P --> G["Benchmarker<br/>run strategies and accumulate results"]
    B --> C["Scheduler<br/>execute one strategy and enforce constraints"]
    G --> C
    C --> D["Worker processes"]
    D --> E["Backend"]
    G --> F["Collectors"]
    E --> C
    C --> G
    F --> G
    G --> H["GenerativeBenchmarksReport"]
    H --> I["Outputs<br/>console, JSON/YAML, CSV, HTML, plot"]
```

## 핵심 구성 요소

### 1. **설정**

벤치마크는 CLI(`guidellm run`), 하나 이상의 시나리오 파일(`--config`), 또는 `GUIDELLM__SPEC__...` 환경 변수로 설정합니다. 세 방식은 모두 동일한 `BenchmarkScenario` 스키마를 사용합니다. 스키마의 `spec` 필드는 백엔드, 프로파일, 제약 조건, 데이터 파이프라인, 토크나이저, 지표, 수집기, 출력을 담는 `BenchmarkArgs` 객체입니다.

- **역할:**
  - `kind=` 접두사로 등록된 구현체 선택(예: `--profile kind=sweep`)
  - 시나리오 파일과 명령줄에서 재정의한 값을 순서대로 병합
  - 요청을 보내기 전에 전체 설정 검증

### 2. **데이터 파이프라인**

`guidellm/data`의 데이터 파이프라인은 데이터셋 정의를 `GenerativeConversationGraph` 객체의 스트림으로 변환합니다. 각 그래프는 `GenerationRequest` 노드로 구성되며, 단일 턴 데이터도 요청 노드 하나를 가진 대화 그래프로 표현합니다.

- **역직렬화기**는 데이터 소스를 Hugging Face 데이터셋으로 변환합니다. `synthetic_text`, `synthetic_image`, `synthetic_video`, `huggingface`/`hf`, `json_file`·`parquet_file` 등의 파일 형식, 메모리 내 데이터, `trace_synthetic`·`otel` 등의 트레이스 형식을 지원합니다.
- **전처리기**는 데이터셋 열을 매핑하고(`generative_column_mapper`, `pooling_column_mapper`), 미디어를 인코딩하고(`encode_media`), 턴 단위로 열을 전치하고(`turn_pivot`), 메시지에서 도구 호출 데이터를 추출합니다(`tool_calling_message_extractor`).
- **`generative` 최종 처리기**는 요청 노드와 대화 그래프를 구성하며, 클라이언트가 관리하는 도구 호출 턴도 확장합니다. `conversation_graph`는 내부 보조 모듈이며 최종 처리기 종류로 선택할 수 없습니다.
- **데이터 로더**(`pytorch`)는 행을 스트리밍하고 `samples`에 지정한 수만큼 읽습니다.
- **토크나이저**(`huggingface_auto`)는 토큰 수를 계산합니다. 기본값은 백엔드가 알려준 모델입니다.

### 3. **스케줄러**

프로파일이 스케줄링 전략을 생성하고 `Benchmarker`가 이를 순회합니다. `guidellm/scheduler`의 `Scheduler`는 한 번에 하나의 전략을 실행하며, 실행 중 제약 조건을 적용합니다.

- **역할:**
  - 프로파일이 생성한 전략 실행(`synchronous`, `throughput`, `concurrent`, `constant`/`poisson`, `sweep`, `knee`, `goodput`, `replay`)
  - `max_duration`, `max_requests`, `min_requests`, `max_errors`, `max_error_rate`, `max_global_error_rate`, `over_saturation` 등의 제약 조건 적용
  - 측정 결과에서 제외할 워밍업 및 쿨다운 구간 추적
  - 요청을 작업 프로세스에 배정하고 멀티턴 대화의 선행 턴이 완료된 후 다음 턴이 실행되도록 순서 보장

### 4. **작업 프로세스**

작업 프로세스는 여러 요청을 동시에 보내고 응답과 시간 정보를 스케줄러에 반환합니다. 작업자는 멀티프로세싱의 `spawn` 또는 `forkserver` 방식으로 시작하며 `fork`는 지원하지 않습니다. 작업 프로세스 풀 크기와 메시지 전달 방식은 `GUIDELLM__MAX_WORKER_PROCESSES` 등 `GUIDELLM__...` 설정으로 제어합니다.

### 5. **백엔드**

`Backend`는 추론 서버 및 로컬 추론 엔진과 통신하는 추상 인터페이스입니다. GuideLLM은 OpenAI 호환 HTTP(`openai_http`) 및 웹소켓(`openai_websocket`) 백엔드, 프로세스 내 vLLM Python 백엔드(`vllm_python_async` 또는 별칭 `vllm_python`), vLLM Python 배치 백엔드(`vllm_python_batch`)를 제공합니다.

- **역할:**
  - 백엔드 준비 상태를 확인하고, 모델을 명시하지 않았으면 사용할 모델 결정
  - 요청 형식 지정 및 전송
  - 스트리밍 및 비스트리밍 응답에서 토큰 사용량과 도구 호출 등을 파싱

### 6. **수집기**

`guidellm/collectors`의 수집기는 벤치마크 실행 중 GuideLLM 외부의 데이터를 수집합니다. 내장 `prometheus` 수집기는 별도 프로세스에서 지표 엔드포인트를 주기적으로 조회하고 각 벤치마크 결과에 요약을 추가합니다.

### 7. **벤치마크 실행 및 결과**

`guidellm/benchmark`의 `Benchmarker`는 프로파일의 전략을 실행합니다. 각 전략의 결과를 `GenerativeBenchmarkAccumulator`로 집계해 `GenerativeBenchmark`에 저장합니다. 각 벤치마크는 `SchedulerMetrics`와 `GenerativeMetrics`를 포함하며 상태별 내역, 백분위수 분포, 신뢰 구간, SLO 달성률, 경고, 수집 결과를 담습니다.

`GenerativeBenchmarksReport`는 벤치마크 결과, 병합된 설정, Knee 지점·유효 처리량 분석 등의 프로파일 결론을 모읍니다. `guidellm/benchmark/outputs`를 통해 요청한 형식(콘솔, CSV, HTML, 그래프, JSON/YAML)으로 출력합니다.

### 8. **진행 상황 및 경고**

`guidellm/benchmark/progress.py`는 준비 단계와 실행 진행 상황을 콘솔과 로그에 표시합니다. 각 벤치마크가 끝나면 `guidellm/schemas/benchmark/warnings.py`의 경고 규칙을 집계 지표에 적용해 결과를 보고서에 기록합니다. 경고가 발생해도 실행은 계속됩니다.

## 패키지 구성

| 패키지                | 역할                                                        |
| --------------------- | ----------------------------------------------------------- |
| `guidellm.cli`        | `run`, `preprocess`, `export` 등의 Click 기반 명령          |
| `guidellm.schemas`    | 인자, 요청, 응답, 지표 및 보고서를 정의하는 Pydantic 스키마 |
| `guidellm.data`       | 역직렬화기, 전처리기, 최종 처리기, 로더, 토크나이저         |
| `guidellm.backends`   | 백엔드 구현체와 요청 핸들러                                 |
| `guidellm.scheduler`  | 스케줄링 전략, 제약 조건, 작업 프로세스 및 DAG 실행         |
| `guidellm.collectors` | 벤치마크 실행 중 외부 데이터를 수집하는 수집기              |
| `guidellm.benchmark`  | 벤치마크 실행 제어, 지표, 진행 상황, 경고 및 출력           |
