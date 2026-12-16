# SAM 3 API

[English](README.en.md) · [Codex](#codex로-라벨링하기) · [터미널](#터미널에서-직접-라벨링하기) · [REST API](#rest-api로-이미지-한-장-분석하기) · [비동기 작업](#비동기-추론) · [빌드](#직접-빌드하는-경우)

**SAM 3.1 추론 서버를 한 번 실행하면 여러 프로젝트에서 함께 쓸 수 있습니다.**
서버는 업로드한 이미지와 프롬프트를 받아 박스, 점수, 마스크를 반환합니다.
이미지 폴더 선택, 검수, COCO·YOLO 저장은 각 프로젝트에서 처리합니다.

Docker 이미지 `sam3-api:3.1` 하나로 GPU 서버와 Codex용 라벨링 클라이언트를 모두 실행합니다.
호스트에 Python을 설치하거나 별도 Skill을 복사할 필요가 없습니다.

## Docker 실행하기

NVIDIA GPU를 사용할 수 있는 Docker에서 실행하세요. 아래 예제는 Linux의 Docker Engine 기준입니다.
이미지가 없다면 [먼저 빌드](#직접-빌드하는-경우)하세요. 가중치가 포함되어 있어 실행할 때 Hugging Face 로그인은 필요 없습니다.

어느 폴더에서 실행해도 됩니다. **서버에 데이터셋을 마운트하지 않습니다.**
다른 GPU를 쓰려면 `device=0`의 번호를 바꾸세요. 서비스에 인증이 없으므로 포트는 로컬에서만 엽니다.

```bash
docker run -d --name sam3-api --pull=never --restart unless-stopped \
  --gpus device=0 -p 127.0.0.1:8000:8000 sam3-api:3.1
```

아래 명령으로 **HTTP 200**이 나오는지 확인하세요. 시작 직후 연결이 안 되거나
`503`이 나오면 모델이 준비될 때까지 기다렸다가 다시 확인합니다.

```bash
curl -i http://127.0.0.1:8000/health/ready
```

[REST API](#rest-api로-이미지-한-장-분석하기)만 쓴다면 여기까지 준비하면 됩니다.
서버가 다른 PC에 있으면 [원격 서버 연결](docs/AGENT_LABELING.md#원격-서버-연결)을 참고하세요.

## Codex로 라벨링하기

### 1. MCP 클라이언트 한 번 등록

Codex를 쓰는 PC에서 다음 명령을 한 번 실행합니다. 예전에 `sam3`를 HTTP URL로 등록했다면
`codex mcp remove sam3`로 기존 등록을 제거한 뒤 실행하세요.

```bash
codex mcp add sam3 -- docker run --rm -i --network host --no-healthcheck \
  --user "$(id -u):$(id -g)" -v .:/work -w /work \
  --entrypoint sam3-label sam3-api:3.1 mcp
codex mcp get sam3
```

`enabled: true`와 `transport: stdio`를 확인하세요. **라벨링할 프로젝트 폴더에서 새 Codex 세션을 시작**합니다.
Codex가 실행하는 클라이언트만 현재 폴더(`.`)를 `/work`로 연결합니다. GPU 모델은 서버에 한 번만 올라갑니다.
다른 프로젝트를 열 때도 서버와 등록 명령은 그대로 둡니다.

예를 들어 현재 프로젝트가 아래 구조라면 도구에는 `images/01.jpg` 또는 폴더 이름 `images`만 전달합니다.

```text
project/
└── images/
    ├── 01.jpg
    ├── 02.jpg
    └── ...
```

클라이언트가 작업 순서와 입력 예시를 전달하고 파일을 읽어 업로드합니다.
[다른 모델 연결과 HTTP MCP 사용법](docs/AGENT_LABELING.md#다른-모델-연결)도 참고하세요.

### 2. 먼저 5장 검수

> SAM3로 `images` 폴더의 이미지 수를 확인하고, 처음 5장에서만 `person`과 `car`를 찾아 라벨링해 줘.
> 첫 번째 이미지에 객체 번호와 마스크를 표시해서 보여 줘.
> 객체를 찾지 못한 이미지 수와 처리에 실패한 이미지 수를 구분해서 알려 주고 멈춰 줘.

미리보기에서 놓친 객체와 중복 마스크를 확인하세요. 작은 차량이 빠졌다면
“같은 5장을 `tile_size=1024`로 다시 처리해서 첫 결과를 비교해 줘”라고 요청할 수 있습니다.
이미지를 표시하지 못하는 클라이언트에서는 `sam3-output/im-*.jpg`를 직접 열어 보세요.

### 3. 전체 폴더 처리 및 내보내기

> 방금 확인한 설정으로 `images`와 하위 폴더 전체를 라벨링해 줘.
> 전체 결과를 COCO로 내보내고, 저장 경로와 이미지 수, 객체 수, 실패 건수를 알려 줘. 실패가 있으면 오류가 기록된 파일 경로도 알려 줘.

입력 파일과 설정이 같으면 앞에서 처리한 이미지를 재사용합니다.
바운딩 박스만 필요하면 위 요청에서 COCO를 **YOLO Detection**으로 바꾸세요.

## 결과 파일 확인하기

현재 프로젝트의 `sam3-output/`에 결과가 남습니다. 원본 이미지는 복사하거나 수정하지 않습니다.

| 찾는 결과 | `sam3-output/` 아래 경로 |
| --- | --- |
| 이미지별 마스크와 객체 정보 | `im-*.json` |
| 미리보기를 요청한 이미지 | `im-*.jpg` |
| 이미지별 결과 ID와 실패 사유 | `batch-*.json` |
| COCO 박스와 RLE 마스크 | `coco-*/annotations.json` |
| YOLO Detection 박스 | `yolo_detection-*/labels/images/01.txt` 등 |
| YOLO Segmentation 다각형 | `yolo_segmentation-*/labels/images/01.txt` 등 |

내보낼 때마다 새 폴더가 생깁니다. 객체를 찾지 못한 이미지(`empty`)는 포함하고 처리에 실패한 이미지(`failed`)는 제외합니다.
마스크에 구멍이 있거나 여러 조각으로 나뉘면 YOLO Segmentation으로 내보낼 수 없습니다. 이때는 COCO를 사용하세요.

## 터미널에서 직접 라벨링하기

Codex 없이도 라벨링할 프로젝트에서 같은 도구를 호출할 수 있습니다.
현재 셸에 아래 함수를 정의하면 매번 실행한 위치가 작업 폴더가 됩니다.

```bash
sam3_label() {
  docker run --rm --network host --no-healthcheck \
    --user "$(id -u):$(id -g)" -v .:/work -w /work \
    --entrypoint sam3-label sam3-api:3.1 "$@"
}
```

| MCP 도구 | CLI 명령 | 용도 |
| --- | --- | --- |
| `sam3_status` | `status` | 모델 준비 상태, 폴더 내 이미지 수와 경로 확인 |
| `sam3_segment` | `segment` | 이미지 한 장에서 클래스 이름으로 객체 분할 |
| `sam3_batch` | `batch` | 하위 폴더까지 일괄 처리 |
| `sam3_visualize` | `visualize` | 객체 번호와 마스크를 겹친 JPEG 생성 |
| `sam3_refine` | `refine` | 원본 이미지의 점이나 박스 좌표로 객체 하나 보정 |
| `sam3_export` | `export` | 한 장 또는 배치 결과를 COCO나 YOLO로 저장 |

먼저 `images` 폴더를 확인하고 최대 5장을 처리합니다. 클래스 이름은 영어로 지정하세요.

```bash
sam3_label status '{"folder":"images"}'
sam3_label batch '{"folder":"images","labels":["person","car"],"limit":5}'
```

두 번째 명령의 응답에서 `sample[0].result`를 찾으세요.
**`im-`으로 시작하는 ID** 전체를 복사해 아래 `IM_ID` 자리에 넣습니다.

```bash
sam3_label visualize '{"result":"IM_ID"}'
```

반환된 `preview` 경로에서 JPEG를 확인하세요. **전체 폴더를 처리하려면** `limit`을 `0`으로 지정하거나 생략합니다.

```bash
sam3_label batch '{"folder":"images","labels":["person","car"],"limit":0}'
```

이번 응답의 최상위 `result`에 있는 **`batch-`로 시작하는 ID**를 `BATCH_ID` 자리에 넣으세요.
내보낸 폴더는 응답의 `directory`에서 확인합니다.

```bash
sam3_label export '{"result":"BATCH_ID","format":"coco"}'
```

[객체 하나 보정하기](docs/AGENT_LABELING.md#한-객체-보정) · [보정 결과 반영과 YOLO 옵션](docs/AGENT_LABELING.md#전체-실행과-내보내기)

## REST API로 이미지 한 장 분석하기

같은 서버에 파일과 프롬프트를 직접 보낼 수 있습니다. 아래 명령은 `images/01.jpg`가 있는 프로젝트에서 실행합니다.

```bash
curl -fsS http://127.0.0.1:8000/v1/images/segmentations \
  -F 'image=@images/01.jpg;type=image/jpeg' \
  -F 'request_json={"mode":"concept","text":"person"}'
```

응답의 `items[0].candidates`에 점수, 박스 좌표, RLE 마스크가 들어옵니다.
응답을 파일로 저장하려면 클라이언트에서 `curl` 명령에 `-o result.json`을 추가하세요.
비디오 추적도 쓰려면 실행 명령의 이미지 이름 앞에 `-e SAM3_SERVICE_MODE=all`을 추가하세요.

[Swagger UI](http://127.0.0.1:8000/docs) · [이미지·비디오 API 예제](docs/API_USAGE.md)

## 비동기 추론

오래 걸리는 이미지 분할, 이미지 배치, 비디오 추적은 작업으로 제출할 수 있습니다.
기존 POST 경로의 `/v1/` 뒤에 `async/`를 넣고 같은 입력을 보내세요.
서버는 업로드와 입력 검증이 끝나면 HTTP `202`와 `job_id`를 반환합니다.
응답의 `Location` 헤더에서 작업 조회 경로 `/v1/jobs/{job_id}`를 확인할 수 있습니다.

```bash
curl -fsS http://127.0.0.1:8000/v1/async/images/segmentations \
  -F 'image=@images/01.jpg;type=image/jpeg' \
  -F 'request_json={"mode":"concept","text":"person"}'
curl -fsS http://127.0.0.1:8000/v1/jobs/JOB_ID
curl -fsS http://127.0.0.1:8000/v1/jobs/JOB_ID/result
```

`JOB_ID`를 응답의 실제 ID로 바꾸세요. 상태가 `succeeded`이면 결과를 받을 수 있습니다.
저장한 뒤에는 `DELETE /v1/jobs/{job_id}`로 슬롯을 비우세요. 기본값은 완료된 작업을 포함해
8개이며, 완료 후 15분이 지나거나 서버가 재시작되면 결과가 사라집니다.

응답을 받기 전에 연결이 끊길 수 있다면 첫 제출부터 `Idempotency-Key` 헤더에 고유한 값을 넣으세요.
같은 입력과 키로 다시 제출하면 작업이 보관된 동안 기존 `job_id`를 돌려줍니다.
동기 요청은 비동기 배치의 이미지 사이에 실행될 수 있습니다.
[동시 요청과 장애 대응](docs/CONTAINER.md#비동기-작업-한도)에서 대기 시간과 재시도 설정을 확인하세요.

[배치와 비디오 예제, 상태 조회, 취소 및 결과 저장](docs/API_USAGE.md#비동기-추론-작업)

## 서버 중지와 재시작

`docker stop sam3-api`로 중지하고 `docker start sam3-api`로 다시 시작합니다.
재시작하면 GPU 세션은 사라지지만 각 프로젝트의 `sam3-output/`은 그대로 남습니다.

## 직접 빌드하는 경우

[facebook/sam3.1](https://huggingface.co/facebook/sam3.1) 접근 권한이 있는 계정과 `uvx`를 사용합니다.
저장소 루트에서 가중치(약 3.50 GB)를 한 번 받고 이미지를 빌드합니다. 이미 로그인했다면 첫 줄을 건너뛰세요.

```bash
uvx hf auth login
uvx hf download facebook/sam3.1 sam3.1_multiplex.pt \
  --revision daa63191845a41281374e725f4c9e51c7a824460 \
  --local-dir huggingface_facebook_sam3
docker build -t sam3-api:3.1 .
```

빌드한 이미지는 가중치와 토크나이저를 포함합니다. 이제 [추론 서버를 실행](#docker-실행하기)하세요.

[Docker Compose와 운영](docs/CONTAINER.md) · [개발용 검사](docs/CONTAINER.md#개발용-검사) · [모델 구조](docs/MODEL_ARCHITECTURE.md) · [모델 파일과 해시](models.lock.json) · [SAM License](huggingface_facebook_sam3/LICENSE)
