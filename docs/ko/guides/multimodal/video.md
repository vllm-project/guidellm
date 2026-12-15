---
source_sha256: !!str "1be916bfe6e586385d7f9b1af16b82b232a30a2177b0de79b185cdc03804266c"
---

# 비디오 벤치마킹

이 가이드에서는 비디오 언어 모델(Video-LLM)의 비디오 질의응답(Video QA, `chat/completions`)과 비디오 설명 생성(`chat/completions`) 성능을 벤치마킹하는 방법을 설명합니다.

## 설정

먼저 OpenAI Chat API와 호환되는 모델이 추론 서버에서 실행 중인지 확인하세요. GuideLLM은 `chat/completions` 엔드포인트를 통해 비디오를 입력받을 수 있는 모든 OpenAI 호환 서버를 지원합니다. 아래 예제에서는 vLLM으로 Qwen3-VL 모델을 실행합니다.

```bash
# Qwen3-VL Video QA/Captioning
vllm serve Qwen/Qwen3-VL-2B-Instruct
```

다음으로, 같은 인스턴스나 서버에 접근할 수 있는 다른 장비(권장)에 시각 데이터 처리에 필요한 의존성과 함께 GuideLLM을 설치하세요:

```bash
pip install guidellm[vision,recommended]
```

예제에서는 주석 데이터와 개별 MP4 파일을 함께 제공하는 [`ngqtrung/IMAVB`](https://huggingface.co/datasets/ngqtrung/IMAVB)를 사용합니다. 영상에 관한 질문에는 `standard_vision` 분할을 사용하세요.

### IMAVB 프롬프트와 URL 준비

IMAVB의 `video` 열에는 저장소 기준 상대 경로가 들어 있습니다. 아래 스크립트는 이 경로를 MP4 파일의 직접 URL로 바꾸고 질문마다 여섯 개의 선택지를 붙입니다. 준비 단계에서는 주석 데이터만 내려받아 `imavb.jsonl`을 작성하므로 영상을 내려받거나 압축을 풀 필요가 없습니다.

```python
import json

from datasets import load_dataset
from huggingface_hub import hf_hub_url

repo_id = "ngqtrung/IMAVB"
annotations = load_dataset(repo_id, split="standard_vision")
with open("imavb.jsonl", "w", encoding="utf-8") as output:
    for row in annotations:
        options = "\n".join(
            f"{letter.upper()}. {row[f'option_{letter}']}" for letter in "abcdef"
        )
        record = {
            "video": hf_hub_url(repo_id, row["video"], repo_type="dataset"),
            "prompt": f"{row['question']}\n{options}",
            "caption": "Describe the events in this video.",
            "output_tokens_count": 128,
        }
        output.write(json.dumps(record) + "\n")
```

아래 예제는 `encode_type=url`을 사용하므로 추론 서버가 Hugging Face에서 MP4 파일을 직접 가져옵니다. 서버가 원격 비디오 URL을 지원하고 해당 주소에 접속할 수 있어야 합니다. 기본값인 `encode_type=base64`에서는 GuideLLM이 영상을 내려받아 요청에 바이트로 포함합니다.

## 처리 옵션

`--profile`, 프로파일의 요청률 파라미터, `--constraint kind=max_requests,count=<n>` 등 일반 벤치마크 인자는 비디오 작업에도 동일하게 적용됩니다. 비디오 데이터를 처리하고 요청을 구성하는 방식은 다음 추가 옵션으로 설정할 수 있습니다.

### 데이터 로딩

GuideLLM은 여러 방식으로 비디오 데이터를 불러올 수 있습니다. 먼저 GuideLLM이 데이터 소스를 역직렬화하여 Hugging Face 데이터셋으로 변환할 수 있어야 합니다. 로컬 파일, Hugging Face 데이터셋, JSON 파일 등을 사용할 수 있습니다.

데이터 소스에서 사용할 비디오 열은 GuideLLM의 비디오 디코더와 인코더가 지원하는 형식이어야 합니다. 지원되는 형식은 다음과 같습니다:

- Hugging Face의 Video 특성
- 로컬 파일 경로
- 비디오 파일의 URL
- Base64로 인코딩한 비디오 데이터
- 원본 비디오 바이트 데이터

### 데이터 열 매핑

데이터셋을 지정할 때는 사용할 비디오 열을 GuideLLM의 `video_column`에 매핑하여 어떤 데이터를 비디오로 처리할지 알려주세요. 지정하지 않으면 GuideLLM이 video, clip 등 일반적으로 사용하는 이름을 기준으로 비디오 열을 자동으로 찾습니다.

열 매핑은 `--data-column-mapper` 인자에 JSON 문자열로 전달합니다. `video_column`의 값으로 데이터셋에 있는 열 이름을 지정하세요. 예를 들어 비디오 열의 이름이 `url`이면 다음과 같이 설정합니다:

```bash
--data-column-mapper '{"kind":"generative_column_mapper","column_mappings": {"video_column": "url"}}'
```

여러 데이터셋을 결합하는 경우(예: 프롬프트와 비디오를 각각 다른 데이터셋에서 가져오는 경우) 열 이름 앞에 0부터 시작하는 데이터셋 인덱스나 데이터셋 별칭을 붙이고 점으로 구분하세요. 예를 들어 비디오 열이 두 번째 데이터셋(인덱스 1)에 있으면 다음과 같이 지정합니다:

```bash
--data-column-mapper '{"kind":"generative_column_mapper","column_mappings": {"1.video_column": "url"}}'
```

### 미디어 인코딩 및 요청 옵션

기본 데이터 파이프라인의 `encode_media` 전처리기가 비디오를 인코딩합니다. 요청을 보내기 전 적용할 설정은 `video_kwargs`로 전달합니다. MP4의 직접 URL을 보내려면 `encode_type=url`을 사용하세요. 아래 단일 클립 예제는 IMAVB에서 제공하는 MP4를 사용하므로 앞의 준비 단계 없이 실행할 수 있습니다.

```bash
guidellm run \
  --backend kind=openai_http,target=http://localhost:8000,model=Qwen/Qwen3-VL-2B-Instruct,request_format=/v1/chat/completions \
  --profile kind=synchronous \
  --constraint kind=max_requests,count=1 \
  --data '{"kind":"in_memory_dict_list","data":[{"video":"https://huggingface.co/datasets/ngqtrung/IMAVB/resolve/main/videos/--aqjaJyZLk.mp4","prompt":"Describe the events in this video.","output_tokens_count":128}]}' \
  --data-preprocessor kind=encode_media,video_kwargs.encode_type=url
```

JSON으로도 같은 설정을 전달할 수 있습니다.

```bash
--data-preprocessor '{"kind":"encode_media","video_kwargs":{"encode_type":"url"}}'
```

`video_kwargs`에서 지원하는 옵션은 다음과 같습니다.

- `encode_type`: 기본값인 `base64`는 로컬 파일을 읽거나 URL에서 영상을 내려받아 바이트를 인코딩합니다. `url`은 URL을 그대로 보내므로 추론 서버가 해당 주소에 접속할 수 있어야 합니다. YouTube 시청 페이지나 ZIP 파일의 URL 대신 미디어 파일의 직접 URL을 사용하세요.

> [!WARNING]\
> `--data-preprocessor`를 하나라도 지정하면 열 매퍼를 제외한 기본 전처리기가 교체됩니다. 실행에 필요한 전처리기를 모두 명시하세요(예: `--data-preprocessor kind=encode_media,video_kwargs.encode_type=url`).

요청 본문의 파라미터와 헤더는 백엔드의 `extras` 필드에서 설정합니다. 예를 들어 요청 본문의 `temperature`는 다음과 같이 지정하세요.

```bash
--backend '{"kind":"openai_http","target":"http://localhost:8000","extras":{"body":{"temperature":0.7}}}'
```

`extras`는 `body`, `content`, `headers`, `params`, `files` 필드를 지원합니다. [구조화된 채팅 콘텐츠 페이로드](../backends.md#structured-chat-content-payloads)를 참고하세요.

백엔드가 지원하는 경우 백엔드 설정에 `stream=false`를 전달해 스트리밍 응답을 끌 수 있습니다.

```bash
--backend kind=openai_http,target=http://localhost:8000,stream=false
```

## 예상 결과

GuideLLM은 요청의 전체 처리 과정에서 지표를 수집하여 `GenerativeRequestStats`에 저장하고 `GenerativeMetrics`에 집계합니다. 결과는 콘솔에 표시되며, 추가 분석을 위해 로컬 파일에도 저장됩니다.

### 출력 파일

- **`benchmarks.json`:** 스케줄러의 시간 정보, 요청 분포, 텍스트와 비디오에 대한 상세 지표 요약을 포함하는 전체 통계 객체를 계층 구조로 저장합니다.
- **`benchmarks.csv`:** 벤치마크마다 한 행에 요약 지표와 분포를 담습니다. 전략을 비교하거나 결과를 공유할 때 유용합니다.
- **`benchmarks.html`:** 성능을 시각적으로 요약한 선택적 보고서입니다. `--output kind=html`을 지정하면 생성됩니다.

### 수집되는 지표

비디오 벤치마크에서는 지연 시간, 첫 토큰 생성까지 걸리는 시간(TTFT), 토큰 간 지연 시간(ITL) 등 일반적인 성능 지표와 함께 입력과 출력에 대해 다음 사용량 지표를 추적합니다:

- **비디오 프레임 수:** 감지하거나 처리한 프레임 수입니다.
- **비디오 길이:** 비디오 콘텐츠의 재생 시간(초)입니다.
- **비디오 바이트 수:** 비디오 페이로드의 크기입니다.
- **비디오 토큰 수:** 모델이나 서버에서 이 정보를 제공하는 경우, 처리한 비디오 토큰의 수입니다.
- **텍스트 지표:** 프롬프트와 응답의 토큰 수, 단어 수 및 문자 수도 추적합니다.

### 통계 분석

GuideLLM은 위의 각 지표에 대해 다음 통계를 계산합니다:

- **측정값:** 평균, 중앙값, P95, P99, 최솟값 및 최댓값입니다.
- **처리율:** 초당 처리량입니다(예: `video_frames/sec`).
- **동시 처리 수:** 동시에 처리 중인 작업의 수를 나타냅니다.

이 통계는 `StatusDistributionSummary` 구조를 사용하여 성공한 요청, 완료되지 않은 요청, 오류가 발생한 요청을 구분하여 추적합니다.

## 예제

### 1. 비디오 질의응답(Video QA)

이 벤치마크는 IMAVB 영상에 관한 질문에 답할 때의 추론 성능을 측정합니다. 위에서 준비한 `imavb.jsonl`을 사용하세요. GuideLLM은 답변을 데이터셋의 정답과 대조해 채점하지 않습니다.

**명령어:**

```bash
guidellm run \
  --backend kind=openai_http,target=http://localhost:8000,model=Qwen/Qwen3-VL-2B-Instruct,request_format=/v1/chat/completions \
  --profile kind=synchronous \
  --constraint kind=max_requests,count=50 \
  --data kind=json_file,path=imavb.jsonl \
  --data-preprocessor kind=encode_media,video_kwargs.encode_type=url
```

**주요 파라미터**

- `--backend`: 서버 URL, 모델 및 chat completions 엔드포인트
- `--data`: MP4 직접 URL, 질문과 선택지, 128토큰의 출력 상한이 담긴 준비된 JSONL 파일을 읽습니다.
- 열 매핑은 자동입니다. `video`는 `video_column`, `prompt`는 `text_column`, `output_tokens_count`는 `output_tokens_count_column`에 매핑됩니다.
- `--data-preprocessor`: 각 MP4 URL을 추론 서버로 전달합니다.

### 2. 비디오 설명 생성

이 벤치마크도 같은 `imavb.jsonl`을 사용합니다. 질문과 선택지 대신 일반적인 영상 설명을 요청하는 `caption` 프롬프트를 선택합니다.

**명령어:**

```bash
guidellm run \
  --backend kind=openai_http,target=http://localhost:8000,model=Qwen/Qwen3-VL-2B-Instruct,request_format=/v1/chat/completions \
  --profile kind=synchronous \
  --constraint kind=max_requests,count=50 \
  --data kind=json_file,path=imavb.jsonl \
  --data-column-mapper '{"kind":"generative_column_mapper","column_mappings":{"video_column":"video","text_column":"caption","output_tokens_count_column":"output_tokens_count"}}' \
  --data-preprocessor kind=encode_media,video_kwargs.encode_type=url
```

**주요 파라미터:**

- `--data-column-mapper`: 각 행에서 비디오 URL, 영상 설명 프롬프트, 출력 토큰 상한을 가져올 열을 지정합니다.
- `--data-preprocessor`: 각 MP4 URL을 추론 서버로 전달합니다.
