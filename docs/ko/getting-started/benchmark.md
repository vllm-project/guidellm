---
weight: -6
source_sha256: !!str "ea1bcf5179eff0c9ddc18714431405be7c0fcc17db1daf88912e3608516c99f0"
---

# 벤치마크 실행

1. [GuideLLM 설치](install.md)
2. GuideLLM은 두 가지 방식으로 실행할 수 있습니다:
   1. 실행 중인 OpenAI 호환 LLM 서버 대상으로 실행
      - 가장 일반적인 방법입니다.
   2. vLLM Python 백엔드를 사용하여 동일한 프로세스에서 vLLM과 함께 실행
      - GuideLLM 실행 방법뿐 아니라 vLLM 설정 방법도 알아야 합니다.
      - 별도의 서버가 필요하지 않아 실행 및 관리가 간편해집니다.

> [!NOTE]\
> 백엔드별 입력 항목을 제외하면, 이 가이드의 모든 내용은 두 백엔드에 동일하게 적용됩니다.
>
> 이 가이드는 OpenAI 호환 LLM 서버와 함께 OpenAI HTTP 백엔드 사용을 전제로 합니다. vLLM Python 백엔드 사용 방법은 [vLLM Python 백엔드](../guides/vllm-python-backend.md)를 참고하세요.

[서버 시작](server.md) 이후에는 벤치마크를 실행하여 배포한 LLM의 성능을 평가할 수 있습니다.

## CLI 옵션 형식 {#cli-option-format}

GuideLLM CLI는 레지스트리 기반의 공통 형식으로 옵션을 제공합니다. `kind=<type>`으로 등록된 구현체를 선택하고, key=value 쌍으로 파라미터를 설정합니다:

```bash
guidellm run --<option> kind=<TYPE>,key=value,...
```

중첩되지 않은 설정에는 쉼표로 구분한 key=value 쌍을 사용하세요(예: `--data kind=synthetic_text,prompt_tokens=256,output_tokens=128`). 중첩된 값이 있으면 JSON 또는 YAML 문자열을 사용하세요(예: `--data '{"kind":"huggingface","source":"org/dataset","load_kwargs":{"split":"test"}}'`). 같은 옵션 안에서 인라인 key=value 형식과 JSON/YAML을 혼용하지 마세요. `--data`나 `--constraint`처럼 여러 번 지정해 값을 추가할 수 있는 옵션도 있습니다.

### 기본 예제

기본 설정으로 로컬 vLLM 서버를 대상으로 벤치마크를 실행하려면 다음 명령어를 사용하세요:

```bash
guidellm run \
  --backend kind=openai_http,target=http://localhost:8000 \
  --profile kind=sweep \
  --data kind=synthetic_text,prompt_tokens=256,output_tokens=128 \
  --constraint kind=max_duration,seconds=60
```

이 명령어는 다음과 같이 동작합니다:

- `http://localhost:8000`에서 실행 중인 vLLM 서버에 연결
- 요청당 프롬프트 토큰 256개와 출력 토큰 128개로 구성된 합성 데이터 사용
- 서버에서 사용 가능한 모델 자동 확인
- `sweep` 프로파일을 실행하여 최적의 성능 지점 탐색
- 각 실행 구성을 60초 동안 실행한 후 종료

벤치마크 실행 중에는 다음과 비슷한 진행 상황이 표시됩니다:

![벤치마크 진행 상황](../../assets/sample-benchmarks.gif)

데이터셋 옵션에 대한 자세한 내용은 [데이터셋 문서](../guides/datasets.md)를, 백엔드 설정에 대한 자세한 내용은 [백엔드 문서](../guides/backends.md)를 참고하세요.

## 벤치마크 옵션 이해하기

GuideLLM은 벤치마크를 원하는 대로 구성할 수 있도록 다양한 설정 옵션을 제공합니다. 알아두어야 할 주요 파라미터는 다음과 같습니다:

### 핵심 파라미터

| 파라미터        | 설명                                  | 예제                                                                                       |
| --------------- | ------------------------------------- | ------------------------------------------------------------------------------------------ |
| `--backend`     | 백엔드 유형 및 연결 설정              | `--backend kind=openai_http,target=http://localhost:8000,model=Meta-Llama-3.1-8B-Instruct` |
| `--data`        | 데이터 유형 및 설정                   | `--data kind=synthetic_text,prompt_tokens=256,output_tokens=128`                           |
| `--profile`     | 벤치마크 프로파일 유형 및 파라미터    | `--profile kind=sweep,sweep_size=10`                                                       |
| `--constraint`  | 실행 제한 (여러 번 지정 가능)         | `--constraint kind=max_requests,count=1000`                                                |
| `--seed`        | 재현성을 위한 난수 시드               | `--seed kind=static,value=42`                                                              |
| `--data-loader` | 샘플 수 및 데이터 로더 설정           | `--data-loader kind=pytorch,samples=1000`                                                  |
| `--output`      | 출력 형식 및 경로 (여러 번 지정 가능) | `--output kind=json,path=results/benchmark.json`                                           |
| `--tokenizer`   | 토큰 수 계산에 사용할 토크나이저      | `--tokenizer kind=huggingface_auto,model=gpt2`                                             |

### 난수 시드 (`--seed`)

난수 시드는 합성 데이터 생성이나 Poisson 방식의 요청 스케줄링 등 GuideLLM에서 무작위성이 필요한 모든 작업에 사용됩니다. 기본적으로 고정된 값을 사용하므로, 동일한 인자로 GuideLLM을 다시 실행하면 동일한 결과를 얻을 수 있습니다:

```bash
--seed kind=static,value=42
```

기본 설정에서는 같은 명령을 다시 실행하면 같은 프롬프트를 보냅니다. `synthetic_text` 등의 합성 데이터는 같은 조건에서 동일하게 생성되며, 다른 데이터셋도 같은 순서로 읽습니다. 서버가 접두사 캐시를 사용하고 실행 사이에 재시작되지 않았다면 이전 프롬프트가 캐시에 남아 측정된 TTFT가 짧아질 수 있습니다. 빈 캐시에서의 성능을 비교하려면 실행 사이에 서버를 재시작하는 등의 방법으로 캐시를 비우세요. [접두사 캐시 적중률](../guides/metrics.md#prefix-cache-hit-rate)은 각 프롬프트에서 서버가 이미 캐시한 토큰의 비율을 보여줍니다.

### 제약 조건 (`--constraint`)

제약 조건은 프로파일에 포함된 각 실행 구성의 종료 시점을 제어합니다. 하나 이상의 `--constraint` 옵션을 추가하세요. 제약 조건은 프로파일의 각 실행 구성에 개별적으로 적용됩니다. 여러 실행 구성을 포함하는 프로파일에는 `sweep`과 주요 파라미터가 리스트로 지정된 프로파일이 있습니다(예: `concurrent`에서 `{"streams":[10,20]}`로 지정한 경우).

| 제약 조건 유형          | 설정 파라미터     | 예제                                                             |
| ----------------------- | ----------------- | ---------------------------------------------------------------- |
| `max_duration`          | `seconds`         | `--constraint kind=max_duration,seconds=30`                      |
| `max_requests`          | `count`           | `--constraint kind=max_requests,count=1000`                      |
| `min_requests`          | `count`           | `--constraint kind=min_requests,count=1000`                      |
| `max_errors`            | `count`           | `--constraint kind=max_errors,count=10`                          |
| `max_error_rate`        | `rate`, `window`  | `--constraint kind=max_error_rate,rate=0.05,window=10`           |
| `max_global_error_rate` | `rate`, `minimum` | `--constraint kind=max_global_error_rate,rate=0.05,minimum=1000` |
| `over_saturation`       | 감지 파라미터     | `--constraint kind=over_saturation,min_seconds=30,mode=enforce`  |

프로파일에는 기본 실행 시간이나 요청 수 제한이 없습니다. 합성 데이터는 데이터 로더에 양수의 샘플 수를 지정하지 않으면(예: `--data-loader kind=pytorch,samples=1000`) 무한히 생성됩니다. 실행이 끝날 조건이 따로 없다면 중지 제약 조건을 지정하세요.

예를 들어, `--constraint kind=max_requests,count=1000`을 `--profile kind=sweep`과 함께 사용하면 Sweep의 각 실행 구성(동기식, 처리량, 중간 요청률)에 대해 최대 1000개의 요청을 실행합니다. `--constraint kind=min_requests,count=1000`은 `max_requests`와 비슷하지만, 요청 1000개가 처리될 때까지 큐에 요청을 계속 추가하여 요청률 기반 벤치마크의 종료 시점에 처리량이 감소하는 현상을 방지합니다. `--constraint kind=max_duration,seconds=30`을 `--profile '{"kind":"concurrent","streams":[10,20]}'`과 함께 사용하면 동시 스트림 10개로 30초 동안 실행한 다음, 동시 스트림 20개로 30초 동안 실행합니다.

과포화 제약 조건에 대한 자세한 내용은 [과포화 시 중단](../guides/over_saturation_stopping.md)을 참고하세요.

### 하위 벤치마크(실행 구성별) 제약 조건

`sweep`을 사용하거나, `async`/`constant`/`poisson`에 여러 `rate` 값, `concurrent`에 여러 `streams` 값, `users`에 여러 `users` 값을 지정하면 한 프로파일 안에서 여러 벤치마크 실행 구성을 차례로 실행합니다. `--override`로 실행 구성마다 제약 조건을 다르게 설정할 수 있습니다. 예를 들어 `--profile kind=sweep,sweep_size=5 --constraint kind=max_duration,seconds=30`은 동기식 실행 구성, 처리량 실행 구성, 그 사이를 보간한 세 가지 고정 요청률 실행 구성을 각각 30초씩 실행합니다. `--override constraint[0].seconds 10,20,10,15,20`을 추가하면 각 실행 구성을 순서대로 10초, 20초, 10초, 15초, 20초 동안 실행합니다. `--override constraint[0].seconds 10,20,10`처럼 값이 부족하면 마지막 값인 10초를 세 고정 요청률 실행 구성에 모두 적용합니다.

### 벤치마크 프로파일 {#benchmark-profiles}

GuideLLM이 지원하는 벤치마크 프로파일은 다음과 같습니다. 프로파일별 파라미터는 동일한 `--profile` 설정 문자열에서 `kind=<type>` 뒤에 지정합니다.

#### 동기식 프로파일

요청을 한 번에 하나씩 순차적으로 실행합니다.

```bash
guidellm run --profile kind=synchronous
```

| 프로파일 파라미터 | 설명                 | 예제 |
| ----------------- | -------------------- | ---- |
| —                 | 요청률 파라미터 없음 |      |

#### 처리량 프로파일

요청을 지속적으로 병렬 실행하여 서버의 최대 처리량을 탐색합니다.

```bash
guidellm run --profile kind=throughput,max_concurrency=10
```

| 프로파일 파라미터 | 설명                                              | 예제                                                              |
| ----------------- | ------------------------------------------------- | ----------------------------------------------------------------- |
| `max_concurrency` | 동시 요청 스트림 수                               | `--profile kind=throughput,max_concurrency=10`                    |
| `rampup_duration` | 최대 처리량까지 부하를 점진적으로 높이는 시간(초) | `--profile kind=throughput,max_concurrency=10,rampup_duration=10` |

#### 동시 실행 프로파일

고정된 수의 요청 스트림을 병렬로 실행합니다.

```bash
guidellm run --profile kind=concurrent,streams=10
```

| 프로파일 파라미터 | 설명                                      | 예제                                                                                              |
| ----------------- | ----------------------------------------- | ------------------------------------------------------------------------------------------------- |
| `streams`         | 유지할 동시 스트림 수; 리스트로 지정 가능 | `--profile kind=concurrent,streams=10` 또는 `--profile '{"kind":"concurrent","streams":[16,32]}'` |
| `rampup_duration` | 초기 요청을 분산하여 전송하는 시간(초)    | `--profile kind=concurrent,streams=10,rampup_duration=10`                                         |
| `max_concurrency` | 스케줄링할 최대 동시 요청 수              | `--profile kind=concurrent,streams=10,max_concurrency=10`                                         |

`--override` 옵션으로 스트림 수를 리스트로 지정하면, 서로 다른 스트림 수를 사용하는 여러 동시 실행 구성(하위 벤치마크)을 실행할 수 있습니다. 예를 들어, `--profile kind=concurrent --override profile.streams 10,20,30`은 스트림 수가 각각 10개, 20개, 30개인 동시 실행 구성을 실행합니다.

#### 사용자 수 프로파일 (`users`) {#users-profile}

일정한 수의 사용자를 시뮬레이션합니다. 사용자마다 데이터셋의 세션(대화) 하나를 맡습니다. `concurrent`와 달리 한 사용자의 슬롯은 해당 세션이 끝날 때까지 유지됩니다. 한 턴이 끝나면 데이터셋에서 지정한 대기 시간이 지난 뒤 같은 대화의 다음 턴을 보냅니다. 대화가 끝나야 다음 대화를 시작합니다. 특정 서버와 모델이 동시 사용자 몇 명을 감당할 수 있는지 측정할 때 유용합니다.

```bash
guidellm run --profile kind=users,users=10 \
  --data kind=synthetic_text,prompt_tokens=256,output_tokens=128,turns=5,delay=5
```

| 프로파일 파라미터 | 설명                                      | 예제                                               |
| ----------------- | ----------------------------------------- | -------------------------------------------------- |
| `users`           | 유지할 가상 사용자 수                     | `--profile kind=users,users=10`                    |
| `rampup_duration` | 첫 사용자 세션들의 시작을 분산할 시간(초) | `--profile kind=users,users=10,rampup_duration=10` |

사용자가 응답을 받고 다음 턴을 보내기까지의 대기 시간(think time)은 데이터셋에서 결정합니다. 각 턴의 `requeue_delay`가 지나야 같은 대화의 다음 턴이 시작됩니다. 합성 데이터에서는 `delay`, `delay_stdev`, `delay_min`, `delay_max` 등 `delay*` 옵션으로 지연 시간과 그 분포를 지정합니다.

이 지연은 한 대화 **안에서** 턴 사이에만 적용됩니다. 세션이 끝나면 사용자는 곧바로 다음 대화를 시작합니다. 단일 턴 데이터에는 대화 안에서 기다릴 다음 턴이 없으므로, 지연을 설정하지 않으면 `concurrent`처럼 서버가 응답하는 즉시 다음 대화로 넘어갑니다.

사용자가 생각하는 동안에는 그 슬롯에 다른 대화를 배정하지 않습니다. 따라서 슬롯 수가 같아도 `users`의 요청률은 `concurrent`보다 낮을 수 있으며, 여러 대화의 턴이 섞이는 순서도 달라집니다.

트레이스 데이터셋에는 요청 시각과 소요 시간은 있지만 `requeue_delay`는 없습니다. 따라서 트레이스에 `users`를 적용하면 턴 사이 대기 없이 `concurrent`처럼 동작합니다. 턴 사이의 간격을 재현하려면 `delay*`를 설정한 합성 데이터나 `replay` 프로파일을 사용하세요.

`rampup_duration`은 새 세션의 첫 턴 시작만 분산합니다. 이후 턴에는 적용되지 않습니다.

다음 턴은 이전 응답이 끝나고 `delay`초가 지난 뒤에 예약됩니다. 사람이 답을 읽고 생각한 다음 질문하는 것과 같은 폐루프 방식입니다. 지연 시간이 길어지면 사용자별 요청도 느려져 서버 용량 한계 부근에서는 유입 요청률이 낮아집니다. 사용자 수에 따른 성능을 비교할 때는 요청률이 일정하다고 가정하지 말고 실제 달성한 요청률을 비교하세요.

`--override`로 사용자 수 목록을 지정하면 서로 다른 사용자 수로 하위 벤치마크를 실행할 수 있습니다. 예를 들어 `--profile kind=users --override profile.users 10,20,30`은 각각 10명, 20명, 30명으로 실행합니다. 여러 값을 지정하는 다른 프로파일과 마찬가지로 `stopping_scope="all"`인 제약 조건이 발동하면 남은 사용자 수는 건너뛰므로 오름차순으로 지정하세요.

#### Knee 프로파일

초기에 여러 동시 스트림 수에서 성능을 측정하고, 출력 처리량의 증가 폭이 작아지기 시작하는 지점을 추정합니다. `adaptive=true`로 설정하면 추정 지점 주변의 여러 지점을 한 차례 더 측정합니다. 이러한 적응형 추가 측정은 기본적으로 비활성화되어 있습니다.

```bash
guidellm run \
  --profile '{"kind":"knee","initial_streams":[1,5,10,20,40,80,160],"adaptive":true,"points_each_side":5,"max_step":3}'
```

이 프로파일은 두 단계 모두 동시 실행 구성을 사용하며, 초기 분석 결과, 적응형 측정 계획, 최종 분석 결과를 보고서의 `conclusions` 리스트에 저장합니다. 설정 및 계산 방식에 대한 자세한 내용은 [Knee 프로파일 가이드](../guides/knee_detection.md)를 참고하세요.

초기 동시 스트림 수를 일정한 간격으로 설정하려면 `--profile '{"kind":"knee","min_streams":1,"max_streams":9,"count":5}'`를 사용하세요. 각 측정 지점의 동시 스트림 수를 직접 지정하려면 `initial_streams`를 사용하세요.

#### 고정 요청률 프로파일

고정된 초당 요청 수에 맞춰 비동기 요청을 전송합니다.

(프로파일 이름 `async`와 `constant`는 같은 프로파일을 가리키는 별칭입니다.)

```bash
guidellm run --profile '{"kind":"constant","rate":[16,32]}'
```

| 프로파일 파라미터 | 설명                                                 | 예제                                                                                    |
| ----------------- | ---------------------------------------------------- | --------------------------------------------------------------------------------------- |
| `rate`            | 초당 요청 수; 리스트로 지정 가능                     | `--profile kind=constant,rate=10` 또는 `--profile '{"kind":"constant","rate":[16,32]}'` |
| `rampup_duration` | 요청률을 0에서 목표값까지 선형적으로 높이는 시간(초) | `--profile kind=constant,rate=10,rampup_duration=10`                                    |
| `max_concurrency` | 스케줄링할 최대 동시 요청 수                         | `--profile kind=constant,rate=10,max_concurrency=32`                                    |

`--override` 옵션으로 요청률을 리스트로 지정하면, 서로 다른 요청률을 사용하는 여러 실행 구성(하위 벤치마크)을 실행할 수 있습니다. 예를 들어, `--profile kind=constant --override profile.rate 10,20,30`은 초당 요청 수가 각각 10개, 20개, 30개인 고정 요청률 실행 구성을 실행합니다.

#### Poisson 프로파일

지정한 목표 요청률을 기준으로 Poisson 분포에 따라 요청률을 변화시키며 비동기 요청을 전송합니다. 이러한 확률적 패턴은 실제 환경의 트래픽 패턴을 보다 현실적으로 재현하는 데 유용합니다.

```bash
guidellm run --profile kind=poisson,rate=16 --seed kind=static,value=42
```

| 프로파일 파라미터 | 설명                         | 예제                                                                                  |
| ----------------- | ---------------------------- | ------------------------------------------------------------------------------------- |
| `rate`            | 목표 초당 요청 수(하나 이상) | `--profile kind=poisson,rate=10` 또는 `--profile '{"kind":"poisson","rate":[10,20]}'` |
| `max_concurrency` | 스케줄링할 최대 동시 요청 수 | `--profile kind=poisson,rate=10,max_concurrency=32`                                   |

여러 요청률을 지정하고 `stopping_scope="all"`이 설정된 제약 조건(예: 과포화 또는 오류율 제한)을 사용하면, 해당 제약 조건으로 실행이 중단될 때 목록에 남은 모든 요청률을 건너뜁니다. 더 높은(부하가 큰) 요청률만 건너뛰도록 요청률을 오름차순으로 지정하는 것이 좋습니다. 오름차순이 아니라면 중단이 발생한 요청률 뒤에 있는 더 낮은(부하가 작은) 요청률도 건너뜁니다.

Poisson 스케줄링의 재현성을 확보하려면 `--seed kind=static,value=42`를 사용하세요.

`--override` 옵션으로 요청률을 리스트로 지정하면, 서로 다른 요청률을 사용하는 여러 Poisson 실행 구성(하위 벤치마크)을 실행할 수 있습니다. 예를 들어, `--profile kind=poisson --override profile.rate 10,20,30`은 초당 요청 수가 각각 10개, 20개, 30개인 Poisson 실행 구성을 실행합니다.

#### Sweep 프로파일

Sweep 프로파일은 일련의 벤치마크 실행 구성을 순서대로 적용하여 주어진 모델과 데이터에 대한 최적의 성능 지점을 찾습니다.

1. `synchronous` 실행 구성으로 기준 요청률을 측정합니다.
2. 이어서 `throughput` 실행 구성으로 최대 처리량을 확인합니다.
3. 마지막으로 기준 요청률과 최대 처리량 사이에서 계산한 중간 요청률을 적용하여 여러 비동기 실행 구성을 실행합니다(중간 요청률을 적용하는 실행 구성의 수는 `sweep_size`에서 2를 뺀 값). 비동기 실행 구성의 유형은 프로파일 파라미터인 `strategy_type`으로 지정하며, 기본값은 `constant`입니다. 비동기 실행 단계에서 `stopping_scope="all"`로 설정된 제약 조건이 특정 요청률에서 충족되면 나머지 요청률의 실행은 건너뜁니다.

예를 들어, 실행 구성 10개, 요청률 증가 시간 10초, 비동기 실행 구성 유형 `poisson`으로 Sweep 프로파일을 실행하려면 다음과 같이 설정합니다:

```bash
guidellm run --profile kind=sweep,sweep_size=10,rampup_duration=10,strategy_type=poisson
```

| 프로파일 파라미터 | 설명                                                                    | 예제                                                    |
| ----------------- | ----------------------------------------------------------------------- | ------------------------------------------------------- |
| `sweep_size`      | Sweep에 포함할 실행 구성의 수(동기식 및 처리량 실행 구성 포함)          | `--profile kind=sweep,sweep_size=10`                    |
| `rampup_duration` | 처리량 및 고정 요청률 실행 단계에서 요청률을 점진적으로 높이는 시간(초) | `--profile kind=sweep,sweep_size=10,rampup_duration=10` |
| `strategy_type`   | 중간 요청률을 적용하는 단계의 실행 구성 유형(`constant` 또는 `poisson`) | `--profile kind=sweep,strategy_type=poisson`            |
| `max_concurrency` | 스케줄링할 최대 동시 요청 수                                            | `--profile kind=sweep,max_concurrency=10`               |

#### 재생 프로파일(`replay`) {#replay}

트레이스 파일 데이터셋의 타임스탬프에 따라 트레이스 이벤트를 재생합니다. 데이터 설정 방법은 아래의 [트레이스 재생 벤치마킹](#trace-replay-benchmarking)을 참고하세요.

```bash
guidellm run --profile kind=replay,time_scale=1.0
```

| 프로파일 파라미터 | 설명                                                                                                                                            | 예제                                            |
| ----------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------- |
| `time_scale`      | 트레이스 이벤트 사이의 시간 간격에 적용할 배율                                                                                                  | `--profile kind=replay,time_scale=2.0`          |
| `schedule_turn`   | `idle_gap`(기본값)은 기록된 각 요청의 소요 시간 이후에 이어지는 유휴 간격을 유지합니다. `timestamp`는 각 트레이스 타임스탬프에 맞춰 실행합니다. | `--profile kind=replay,schedule_turn=timestamp` |
| `prefetch`        | 실행 시간 측정을 시작하기 전에 미리 불러올 요청 수. 기본값은 0(미리 불러오지 않음)                                                              | `--profile kind=replay,prefetch=all`            |

대기 및 동시성 옵션과 데이터 측의 `time_scale`은 `--data`에서 설정합니다. 스케줄러는 데이터셋의 타임스탬프가 만들어진 뒤 프로파일의 `time_scale`을 적용하므로, 같은 데이터셋으로 시간 배율을 달리해 여러 번 실행할 수 있습니다.

기본값인 `schedule_turn=idle_gap`은 기록된 요청이 끝난 뒤의 간격을 보존합니다. 예를 들어 기록상 요청이 1초 걸렸고 다음 요청의 시작 시각이 5초 뒤였다면, 재생할 때는 실제 응답이 끝난 뒤 4초를 기다립니다. 요청이 늦어지면 이후 일정도 밀립니다. 소요 시간 열이 없으면 로더가 경고를 한 번 기록하고 각 요청의 소요 시간을 0으로 간주합니다. 이때 이 예에서는 응답 후 5초를 기다립니다. 소요 시간 열은 `--data`의 `duration_column`으로 지정합니다(기본값 `duration`, WEKA는 `api_time`). `schedule_turn=timestamp`는 트레이스에 기록된 시각에 요청을 보내되, 이전 턴이 진행 중이면 끝날 때까지 기다립니다.

## 데이터 옵션

### 합성 데이터 옵션

합성 데이터를 사용하려면 `synthetic_text` 데이터 유형과 원하는 파라미터를 지정하세요. 주요 옵션은 다음과 같습니다:

- `prompt_tokens`: 프롬프트의 평균 토큰 수(필수)
- `output_tokens`: 출력의 평균 토큰 수(선택 사항; 임베딩처럼 출력 토큰을 생성하지 않는 엔드포인트에서는 생략)

예를 들어, 프롬프트 길이 100토큰, 출력 길이 50토큰으로 벤치마크를 실행하려면 다음과 같이 설정합니다:

```bash
guidellm run \
  --backend kind=openai_http,target=http://localhost:8000 \
  --data kind=synthetic_text,prompt_tokens=100,output_tokens=50 \
  --profile kind=constant,rate=5
```

표준편차, 최솟값, 최댓값 등의 추가 파라미터로 합성 데이터 생성을 조정할 수 있습니다. 자세한 내용은 [데이터셋 문서의 합성 데이터 항목](../guides/datasets.md#synthetic-data)을 참고하세요.

### 트레이스 재생 벤치마킹 {#trace-replay-benchmarking}

실제 환경과 유사한 부하 테스트를 수행하려면 각 행의 타임스탬프와 토큰 길이를 사용하여 트레이스 이벤트를 재생하세요. 트레이스 데이터는 지원되는 [트레이스 파일 형식](../guides/trace_replay.md#supported-formats)을 사용하며, `--data`의 중첩된 `source` 설정을 통해 로컬 파일이나 Hugging Face 데이터셋에서 불러옵니다. 타임스탬프는 절대 시각 또는 단조 시계 기준의 값일 수 있습니다. GuideLLM은 타임스탬프를 정렬하고 첫 번째 이벤트를 기준으로 한 상대 시간으로 변환한 후 요청을 스케줄링합니다:

```json
{"timestamp": 1234500.0, "input_length": 256, "output_length": 128}
{"timestamp": 1234500.5, "input_length": 512, "output_length": 64}
```

이 예시에서 두 번째 요청은 첫 번째 요청으로부터 0.5초 후에 실행되도록 예약됩니다.

`replay` 프로파일로 실행합니다:

```bash
guidellm run \
  --backend kind=openai_http,target=http://localhost:8000 \
  --data kind=trace_synthetic,source.kind=json_file,source.path=path/to/trace.jsonl,time_scale=1.0 \
  --profile kind=replay,time_scale=0.5
```

데이터 파라미터 `time_scale`은 대기·동시성 옵션을 적용한 뒤 트레이스 이벤트 사이의 간격을 조정합니다. `1.0`은 원래 간격을 유지하고, `2.0`은 간격과 재생 시간을 두 배로, `0.5`는 절반으로 줄입니다. `max_wait`, `max_session_wait`, `min_concurrent_sessions`, `max_concurrent_sessions`는 `time_scale` 적용 전 원본 트레이스의 초 단위 시간을 기준으로 적용합니다.

`min_concurrent_sessions`로 병렬도를 높이거나 `max_concurrent_sessions`로 동시 세션 수를 제한하세요. 시간을 조정한 데이터셋이 이 부하를 벤치마크 내내 유지하기에 짧으면 `copies`를 사용하세요. 기본값 `copy_offset=1`에서는 조정된 트레이스 전체를 순서대로 반복하며, 다음 복사본은 이전 복사본의 마지막 요청이 예약된 시각에 시작합니다. `copy_offset`으로 복사본끼리 겹치게 하거나 간격을 둘 수 있습니다. 합성 데이터 트레이스는 복사본마다 생성 시드를 다르게 해 각 대화가 같은 캐시 항목을 재사용하지 않도록 합니다.

사용 사례에 맞게 병렬성을 높일지, 요청 타이밍을 조정할지 신중하게 선택하세요. 병렬성을 높이면 동시에 실행되는 요청이 늘어나고, 캐시 항목이 제거되어 벤치마크에 영향을 줄 가능성도 커집니다.

`--constraint kind=max_duration,seconds=<n>`은 새 요청의 시작뿐 아니라 진행 중인 대기 작업도 중단합니다. 지정한 시간이 경과하면 이후의 재생 타임스탬프까지 대기 중인 작업자도 취소됩니다.

GuideLLM은 타임스탬프 순서대로 트레이스 행을 스케줄링합니다. 불러와서 재생할 트레이스 행의 수를 제한하려면 `--data-loader kind=pytorch,samples=1000`을 사용하세요. `--constraint kind=max_requests,count=1000`은 실행 중 요청 완료 수를 기준으로 종료하는 제약 조건이며, 트레이스 데이터셋 자체를 잘라내지는 않습니다.

요청 그래프가 구성되기 전에 요청의 실행 예정 시각이 도래하는 경우, 재생 프로파일의 `prefetch`를 설정하세요. `0`(기본값)은 요청을 미리 불러오지 않고, 실행 중 요청이 필요해질 때 불러옵니다. 양의 정수를 지정하면 해당 개수만큼 요청 노드를 미리 불러옵니다. `start`는 실행 구성에 시작 시 동시 실행 수가 정의되어 있으면 그 수만큼 미리 불러옵니다. `all`은 크기가 유한한 데이터셋의 모든 요청을 미리 불러옵니다. WEKA 트레이스에는 일반적으로 `prefetch=all`을 사용하세요.

모든 형식은 기본적으로 "timestamp", "input_length", "output_length" 열을 찾습니다. 트레이스에서 다른 열 이름을 사용한다면 데이터 설정에 `timestamp_column`, `prompt_tokens_column`, `output_tokens_column`을 포함하세요:

```bash
guidellm run \
  --backend kind=openai_http,target=http://localhost:8000 \
  --data kind=trace_synthetic,source.kind=json_file,source.path=replay.jsonl,timestamp_column=timestamp,prompt_tokens_column=input_length,output_tokens_column=output_length \
  --profile kind=replay
```

이 기능은 특정 형식에서 요구하는 열에도 적용됩니다. 이러한 추가 열과 형식별 인자에 대한 설명은 [트레이스 파일 형식 문서](../guides/trace_replay.md)를 참고하세요.

### 실제 데이터 사용하기

합성 데이터는 빠른 테스트에 편리하지만, 실제 데이터로도 벤치마크를 실행할 수 있습니다:

```bash
guidellm run \
  --backend kind=openai_http,target=http://localhost:8000 \
  --data kind=json_file,path=/path/to/your/dataset.json \
  --profile kind=constant,rate=5
```

Hugging Face의 데이터셋도 사용할 수 있습니다:

```bash
guidellm run \
  --backend kind=openai_http,target=http://localhost:8000 \
  --data kind=huggingface,source=garage-bAInd/Open-Platypus \
  --profile kind=constant,rate=5
```

## 출력 옵션

기본적으로 벤치마크 결과는 `benchmarks.json`과 `benchmarks.csv`에 저장됩니다. `--output`을 지정하면 기본 설정 대신 지정한 출력 설정을 사용합니다. 출력 형식을 선택하는 예시는 [출력 설정](../guides/outputs.md#cli-output-configuration)을, 기본 디렉터리와 사용자 지정 경로에 대한 내용은 [파일 출력 설정](../guides/outputs.md#configuring-file-outputs)을 참고하세요.

### 진행 상황 로깅

벤치마크 진행 상황은 비대화형 셸에서도 INFO 수준으로 자동 기록됩니다. 별도의 진행 상황 옵션은 필요하지 않습니다. 각 실행 구성의 시작과 완료, 주기적인 통계(갱신 시 최대 10초에 한 번)가 로그에 기록됩니다. 로그에는 경과 시간, 성공한 요청 수, 오류가 발생한 요청 수, 완료되지 않은 요청 수, 요청 및 출력 토큰 처리량이 포함됩니다. 진행 상황 갱신은 스케줄러 콜백에 따라 이루어지며, 실행이 정체된 상태에서 별도로 주기적인 상태 신호를 보내지는 않습니다.

로깅을 사용해도 Rich의 진행 상황 표시는 계속 작동합니다. `--disable-console`과 `--disable-console-interactive`는 화면 표시를 제어하며, 로깅에는 영향을 주지 않습니다. 어떤 로그가 출력되는지는 기존 로거 수준 설정에 따라 결정됩니다. 로그만 리디렉션하려면 `2>progress.log`를 사용하세요. 구조화된 로그를 파일로 저장하려면 `GUIDELLM__LOGGING__LOG_FILE_LEVEL=INFO`와 `GUIDELLM__LOGGING__LOG_FILE=progress.jsonl`을 설정하세요.

## 인증

OpenAI API처럼 인증이 필요한 서버를 대상으로 벤치마크를 실행할 때는 백엔드 설정에 API 키를 지정하세요. 자세한 내용은 백엔드 문서의 [API 키 설정](../guides/backends.md#api-key-configuration) 항목을 참고하세요.

## 설정 파일("시나리오") 사용하기

`--config`(별칭: `--scenario`, `-c`)를 사용하면 저장된 시나리오(YAML 또는 JSON 파일)를 불러와 동일한 GuideLLM 테스트 설정을 반복해서 사용할 수 있습니다.

설정 파일은 GuideLLM의 `BenchmarkScenario` 객체 내부 형식을 따르며, 다음과 같이 작성합니다:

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

CLI 옵션은 시나리오에 설정된 값보다 우선 적용됩니다.

### 설정 파일 병합하기

설정을 차례로 적용하면 나중에 적용한 설정이 이전 설정의 옵션을 대체합니다. 리스트(예: 여러 `--output` 옵션)는 일반적으로 병합되지 않고 대체됩니다. 다만 유형이 지정된 옵션의 `kind=` 값이 같으면 해당 옵션의 파라미터를 덮어쓸 수 있습니다. 예를 들어, 기본 설정에서 `openai_http` 백엔드에 `request_format=/v1/chat/completions`와 다른 옵션을 지정한 뒤, 다른 설정 파일을 추가로 적용하여 대상 URL이나 API 키 같은 개별 파라미터를 추가하거나 덮어쓸 수 있습니다:

```yaml
---
spec:
  backend:
    kind: openai_http
    target: http://localhost:8000
    api_key: "your-api-key"
```

여러 설정 파일과 CLI 옵션을 함께 사용할 수 있습니다. 예를 들어, 기본 워크로드 설정에 두 번째 설정 파일로 대상을 지정하고, 세 번째 설정 파일로 제약 조건을 지정할 수 있습니다.

### 내장 설정 파일

#### Red Hat AI Inference Server 설정

기업용 추론 환경에서 일반적으로 사용하는 테스트 시나리오를 정의한 설정 모음입니다. 이 설정을 기본으로 사용하고, 다른 설정 파일이나 CLI 옵션으로 파라미터를 덮어쓸 수 있습니다.

이 이름들은 GuideLLM에 내장되어 있습니다. `rhaiis/concurrent-1k-1k-equal`처럼 아래에 표시된 전체 이름을 지정하세요.

- `rhaiis/concurrent-1k-1k-equal`: Prefill/Decode 균형 시나리오. 프롬프트 토큰과 출력 토큰이 각각 1,000개인 동시 워크로드입니다.
- `rhaiis/concurrent-1k-1k-multiturn`: 접두사 캐싱을 사용하는 멀티턴 대화 시나리오. 입력 토큰과 출력 토큰이 각각 1,000개이고, 접두사 토큰 512개가 추가되는 5턴 대화입니다.
- `rhaiis/concurrent-2ki-128-equal`: 프리필 중심 시나리오. 입력 토큰은 2k개, 출력 토큰은 128개입니다.
- `rhaiis/concurrent-8k-1k-equal`: 긴 컨텍스트 시나리오. 입력 토큰은 8,000개, 출력 토큰은 1,000개입니다.
- `rhaiis/concurrent-8k-800-norm`: 시퀀스 길이에 분산이 있는 긴 컨텍스트 시나리오. 입력 토큰은 평균 8,000개, 출력 토큰은 평균 800개이며, 통계적 분산이 큽니다.
- `rhaiis/concurrent-100k-1k-equal`: 매우 긴 컨텍스트 시나리오. 프롬프트 토큰은 100,000개, 출력 토큰은 1,000개입니다.
- `rhaiis/concurrent-512-2ki-norm`: 시퀀스 길이의 변동이 큰 생성 중심 시나리오입니다. 평균 프롬프트 길이는 512토큰, 평균 출력 길이는 2,048토큰이며 분산이 매우 큽니다.

## 문제 해결

일반적인 문제는 [문제 해결 가이드](../guides/troubleshooting.md)를 참고하세요.
