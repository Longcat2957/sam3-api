# SAM 3 API 사용 안내

이 문서는 `sam3_api.main:app`에 실제로 연결된 API만 실행 가능한 것으로
설명한다. `SAM3_SERVICE_MODE=image`(기본)는 image route만, `video`는 video
route만, `all`은 둘 다 노출한다. GPU worker가 준비되기 전에는 추론을 보내지
말고 `/health/ready`가 `200`인지 먼저 확인한다.

GPU 서비스는 인증, 사용자별 권한, 외부 URL 입력을 제공하지 않는다.
`image`와 `all` 모드에서는 이미지 데이터를 직접 받는 [추론용 HTTP MCP](AGENT_LABELING.md#추론용-http-mcp)도 제공한다.
`/mcp`는 Streamable HTTP용 ASGI 경로이며 REST OpenAPI 문서에는 포함되지 않는다.
프로젝트 경로를 다루는 [라벨링 도구](../README.md#codex로-라벨링하기)는 클라이언트에서 실행한다.
서버는 데이터셋 경로나 출력 경로를 받지 않는다.
사설 ingress 또는 network policy 뒤에서 운영하고, session ID를 권한 토큰으로
취급하지 않는다.

## OpenAPI와 기동

GPU가 연결된 Docker에서 서버를 시작한다. 자세한 설정은 [컨테이너 안내](CONTAINER.md)를 참고한다.

```bash
docker run --rm --gpus device=0 -p 127.0.0.1:8000:8000 sam3-api:3.1
```

FastAPI는 실제 route/schema로 다음 문서를 자동 생성한다.

| 경로 | 용도 |
|---|---|
| `GET /openapi.json` | client generator와 코딩 에이전트가 읽는 기계용 API 계약 |
| `GET /docs` | Swagger UI |
| `GET /health/live` | 모델 load 여부와 무관한 process 생존 확인 |
| `GET /health/ready` | CUDA·자산·model load·warm-up·복구를 반영한 신규 요청 허용 여부 |
| `GET /v1/runtime` | 실행 profile, revision, capability, queue/session/upload 한도 |
| `GET /metrics` | Prometheus text exposition |

```bash
BASE_URL=http://127.0.0.1:8000
curl -sS "$BASE_URL/health/live"
curl -i "$BASE_URL/health/ready"
curl -sS "$BASE_URL/openapi.json"
```

`/health/live`가 `200`이어도 `/health/ready`는 startup 또는 GPU 복구 중
`503`일 수 있다. 새 추론 요청은 readiness가 `200`이 된 뒤에만 보낸다.
ASGI lifespan은 HTTP worker를 먼저 열고 local checkpoint load/warm-up을
관리되는 background task에서 수행하므로, 긴 model startup 중에도 liveness와
OpenAPI는 응답한다.

## 비동기 추론 작업

추론이 끝날 때까지 HTTP 연결을 열어 두기 어려우면 작업으로 제출한다.
이 방식은 REST 클라이언트가 선택한다. 기존 라벨링 CLI와 MCP 도구의 호출 방식은 그대로 유지된다.
기존 동기 경로와 입력 필드, 업로드 제한, 결과 형식이 같다. **업로드는 요청 중에 완료**한다.
업로드와 요청 형식 검증이 끝나면 서버가 `202 Accepted`, `Location`, `Retry-After: 1`을 반환한다.
파일 디코딩과 GPU 추론은 제출 후에 실행하므로 유효하지 않은 이미지나 만료된 비디오 세션은 작업 실패로 보고될 수 있다.

| 제출 경로 (POST) | 실행 모드 | 입력 | 완료된 결과 |
| --- | --- | --- | --- |
| `/v1/async/images/segmentations` | `image`, `all` | multipart `image`와 `request_json` | JSON `items` 1개 |
| `/v1/async/image-batches/segmentations` | `image`, `all` | 반복 `images`와 `requests_json` | 입력 순서대로 JSON `items` |
| `/v1/async/videos/sessions/{session_id}/propagations` | `video`, `all` | 추적 방향, 선택적 시작 프레임과 객체 ID | 프레임별 NDJSON |

### 중복 제출 방지

세 가지 비동기 제출 경로에 선택적으로 `Idempotency-Key` 헤더를 보낼 수 있다.
새 작업마다 고유한 키를 만들고, **응답을 잃어버린 경우에만 같은 요청과 같은 키로 재전송**한다.
키는 공백 없는 인쇄 가능 ASCII 1~128자다. 키가 없으면 매번 새 작업을 제출한다.

- 같은 키와 입력이면 기존 상태와 `job_id`를 `202`로 받는다. 동시에 제출하거나 작업 슬롯이 모두 찼을 때도 같다.
- 같은 키로 경로, 파일 내용, 이미지 순서, 프롬프트, 비디오 세션 ID 또는 추적 옵션을 바꾸면 `409`가 반환된다.
  이미지 파일 이름과 JSON 공백은 비교하지 않는다.
- 키는 워커 하나에서 작업을 보관하는 동안 유효하다. 실패·취소된 작업을 새로 실행할 때는 새 키를 쓴다.
  작업 삭제·만료·프로세스 재시작 후에는 같은 키로 새 작업을 만들 수 있다. 재전송 도중 원래 작업이
  사라지면 `410`이 반환된다.

### 이미지 배치 제출

```bash
BASE_URL=http://127.0.0.1:8000
KEY=$(python3 -c 'import uuid; print(uuid.uuid4())')
curl -i "$BASE_URL/v1/async/image-batches/segmentations" \
  -H "Idempotency-Key: $KEY" \
  -F 'images=@images/01.jpg;type=image/jpeg' \
  -F 'images=@images/02.jpg;type=image/jpeg' \
  -F 'requests_json=[{"text":"person"},{"text":"car"}]'
```

응답 예시에서 `job_id`는 요청마다 다르다. `Location` 헤더에는 작업 조회 경로 `/v1/jobs/{job_id}`가 들어 있다.

```json
{
  "job_id": "83d5bcdf25d244c3b71a6332d2a99951",
  "kind": "image_batch",
  "status": "queued",
  "completed": 0,
  "retries": 0,
  "total": 2,
  "error": null,
  "expires_at": null
}
```

### 상태 확인과 결과 저장

아래 `JOB_ID`를 응답의 실제 ID로 바꾼다. `completed`는 처리한 이미지 수 또는 출력 프레임 수다.
`total`은 한 장이면 1, 배치이면 이미지 수, 비디오는 `null`이다.

```bash
JOB_URL="$BASE_URL/v1/jobs/JOB_ID"
curl -fsS "$JOB_URL"
```

- `queued`는 앞선 비동기 작업을 기다린다. `running`에는 GPU 실행 순서 대기와 재시도도 포함한다.
  `cancelling`은 취소 처리 중이다. `Retry-After` 초 뒤에 다시 조회한다.
- `retries`는 작업 전체에서 사용한 자동 재시도 횟수다. 이미지 한 장을 실행하기 전이나 비디오 추적을
  시작하기 전에 일시적으로 GPU 사용이 거절되면 기본 2회까지 재시도한다. 이미 처리한 이미지와
  진행 중이던 비디오 추적, 실제 CUDA 메모리 부족으로 실패한 연산은 자동으로 반복하지 않는다.
- `succeeded`이면 `/result`에서 결과를 여러 번 받을 수 있다. `failed`이면 `error.code`, `error.message`, `error.retryable`을 확인한다.
- `cancelled` 또는 `failed` 상태의 부분 결과는 제공하지 않는다. 배치 중 한 장이 실패하면 해당 배치가 실패한다.
- `GET /result`는 처리 중이면 상태와 `202`, 성공하면 결과와 `200`, 실패 또는 취소 시 `409`를 반환한다.
  만료되거나 삭제된 작업은 `404`다. 다운로드를 자동화한다면 `200` 응답일 때만 결과로 저장한다.

다음 명령은 `succeeded`를 확인한 후 실행한다. 저장에 성공한 후 작업을 삭제하면 즉시 슬롯을 다시 사용할 수 있다.

```bash
curl -fsS "$JOB_URL/result" -o result.json && \
  curl -fsS -X DELETE "$JOB_URL"
```

### Python에서 결과를 기다리는 예제

아래 예제는 프로젝트 의존성인 `httpx2`를 사용한다. 응답의 `Location`으로 상태를 확인하고
`Retry-After`에 맞춰 다시 조회한다. 10분 안에 끝나지 않으면 작업 주소를 남기고 대기를 멈춘다.
클라이언트가 대기를 멈춰도 서버의 작업은 계속 실행된다.

```python
import json
import time
from pathlib import Path

import httpx2

with httpx2.Client(base_url="http://127.0.0.1:8000", timeout=120) as client:
    with Path("images/01.jpg").open("rb") as image:
        accepted = client.post(
            "/v1/async/images/segmentations",
            files={"image": ("01.jpg", image, "image/jpeg")},
            data={"request_json": json.dumps({"text": "person"})},
        )
    accepted.raise_for_status()
    path = accepted.headers["Location"]
    print(path)
    deadline = time.monotonic() + 600
    while True:
        response = client.get(path)
        response.raise_for_status()
        job = response.json()
        if job["status"] == "succeeded":
            break
        if job["status"] in ("failed", "cancelled"):
            raise RuntimeError(job)
        if time.monotonic() >= deadline:
            raise TimeoutError(path)
        time.sleep(int(response.headers.get("Retry-After", "1")))

    result = client.get(path + "/result")
    result.raise_for_status()
    if result.status_code == 200:
        Path("result.json").write_bytes(result.content)
        client.delete(path).raise_for_status()
```

### 비디오 추적과 취소

먼저 기존 비디오 API로 세션을 생성하고 추적할 객체에 프롬프트를 지정한다.
아래 `SESSION_ID`를 비디오 세션 ID로 바꾼다. 작업은 실행을 시작할 때 세션의 상태를 사용하므로
완료될 때까지 프롬프트를 변경하거나 세션을 삭제하지 않는다. 장시간 대기하면 세션이 만료될 수 있다.

```bash
curl -i "$BASE_URL/v1/async/videos/sessions/SESSION_ID/propagations" \
  -H 'Content-Type: application/json' -d '{"direction":"forward"}'
```

반환된 **작업 ID**로 위와 같이 `JOB_URL`을 지정하고 상태를 조회한다.
완료된 추적 결과는 `curl -fsS "$JOB_URL/result" -o frames.ndjson`으로 저장한다.
추적 도중에 프레임을 바로 읽거나 보관 한도를 초과할 것으로 예상되면 기존 스트리밍 경로를 사용한다.

이미지와 비디오 작업 모두 다음 명령으로 취소한다.

```bash
curl -fsS -X POST "$JOB_URL/cancel"
```

대기 작업은 즉시 취소한다. 진행 중인 이미지의 GPU 연산은 마친 후 결과를 버리고 다음 이미지는 처리하지 않는다.
비디오는 실행 중인 추적기에 중단을 요청한다. 추적 도중 세션의 `/propagations` 또는 세션 자체를
삭제해도 해당 추적 작업은 `cancelled`로 종료된다. 이때 `/result`는 `409`를 반환한다.
대기 중인 추적 작업은 아직 세션을 점유하지 않으므로 작업 ID로 취소한다. 이미 종료한 작업은 취소해도 상태가 바뀌지 않는다.
`DELETE`는 종료한 작업만 삭제하며 실행 중에 요청하면 `409`가 반환된다. 작업을 삭제해도 비디오 세션은 유지된다.

### 보관과 용량

작업 ID는 현재 프로세스에서만 유효하다. 재시작하면 사라진다. 기본값은 **동시에 보관할 작업 8개, 작업당 결과 64 MiB,
종료 시점부터 15분**이다. 종료 후 `expires_at`은 UTC 시각으로 표시한다.
슬롯이 가득 차면 제출 시 `429`를 반환한다. 기존 작업을 정리하거나 만료를 기다린다.
서버가 준비되지 않았으면 `503`, 결과 크기를 초과하면 작업 오류 `result_too_large`를 반환한다.
[환경 변수 설정](CONTAINER.md#비동기-작업-한도)을 참고한다.

## 이미지 API (`image` 또는 `all` profile)

기본 앱은 다음 image route를 application service에 연결한다.

| 메서드 | 경로 | 입력 | 결과 |
|---|---|---|---|
| `POST` | `/v1/images/segmentations` | multipart `image`, `request_json` | `items` 하나를 담은 일회성 결과 |
| `POST` | `/v1/image-batches/segmentations` | 반복 `images`, JSON 배열 `requests_json` | 입력 순서를 보존한 `items` 배열 |
| `POST` | `/v1/images/sessions` | multipart `image` | embedding cache를 가진 numeric session 생성 |
| `GET` | `/v1/images/sessions/{session_id}` | path | 이미지 크기·생성/만료 시각 |
| `POST` | `/v1/images/sessions/{session_id}/prompts` | JSON `ImagePromptRequest` | 캐시된 이미지의 결과 갱신 |
| `DELETE` | `/v1/images/sessions/{session_id}` | path | session/GPU·CPU cache 제거 (`204`) |

현재 image session의 전체 prompt 상태만 지우는 별도 `DELETE .../prompts`
route는 없다. 후보와 embedding을 모두 버릴 때는 session을 삭제하고 새로
생성한다.

### 프롬프트와 좌표

모든 point와 box는 **원본 이미지의 0-indexed pixel** 좌표다. 서버가 모델
내부의 resize/normalized 좌표로 바꾼다. box는 `xyxy`이고 `x1 > x0`,
`y1 > y0`이어야 한다. point `label`은 foreground가 `1`, background가
`0`이다.

`ImagePromptRequest.mode`는 의도를 명시한다.

| `mode` | 의미 | 허용되는 핵심 prompt |
|---|---|---|
| `concept` (기본값) | SAM 3 detector의 텍스트/양성·음성 box 개념 분할 | `text`, `positive_boxes`, `negative_boxes` |
| `interactive` | static interactive SAM을 강제 | point, 양성 box 하나, 이전 mask/candidate |

point 또는 `previous_mask`가 있으면 `mode` 기본값이어도 static interactive
경로가 선택된다. 반면 일회성 positive-box-only static SAM을 의도할 때는
`"mode": "interactive"`를 반드시 넣는다. session에서 text가 없고 negative
box가 없는 양성 box 하나는 interactive로 해석될 수 있으므로, client는
혼동을 피하기 위해 interactive mode를 명시하는 것이 좋다.

interactive 요청에는 text나 negative box를 섞을 수 없고, positive box는
하나만 허용된다. `multimask_output` 기본값은 `true`이며 static interactive
후보를 여러 개 반환한다. concept 분할은 이 옵션을 사용하지 않는다.

### 일회성 concept 분할

일회성 요청은 파일 `image`와 JSON 문자열 `request_json`을 같은 multipart
body에 넣는다.

```bash
curl -sS "$BASE_URL/v1/images/segmentations" \
  -F 'image=@./example.jpg;type=image/jpeg' \
  -F 'request_json={"mode":"concept","text":"person","positive_boxes":[{"xyxy":[100,80,420,680]}],"confidence_threshold":0.5}'
```

응답은 파일 수와 무관하게 `items` 배열을 쓴다.

```json
{
  "items": [
    {
      "original_width": 1280,
      "original_height": 720,
      "candidates": [
        {
          "score": 0.91,
          "box_xyxy": [102.0, 82.0, 419.0, 679.0],
          "mask": {"size": [720, 1280], "counts": "..."},
          "candidate_id": null
        }
      ]
    }
  ]
}
```

배치는 `images` file part를 반복하고, 대응하는 요청을 `requests_json` JSON
배열에 같은 순서로 넣는다. 두 길이가 다르면 `422`다.
한 batch는 `SAM3_MAX_IMAGE_BATCH_ITEMS`(기본 `8`)와
`SAM3_MAX_IMAGE_BATCH_UPLOAD_BYTES`(기본 `64 MiB`)를 모두 만족해야 하며,
각 파일은 별도로 `SAM3_MAX_UPLOAD_BYTES` 이하이어야 한다. count/aggregate
초과는 model 호출 전에 `413`으로 거절된다. 승인된 batch는 기존처럼 입력
순서를 보존하고 모든 payload 검사가 끝난 뒤 처리한다.

```bash
curl -sS "$BASE_URL/v1/image-batches/segmentations" \
  -F 'images=@./one.jpg' \
  -F 'images=@./two.jpg' \
  -F 'requests_json=[{"mode":"concept","text":"cat"},{"mode":"concept","text":"dog"}]'
```

Python client에서는 server dependency와 무관한 client-side `requests`를
사용할 수 있다.

```python
import json
from pathlib import Path

import requests

with Path("example.jpg").open("rb") as image:
    response = requests.post(
        "http://127.0.0.1:8000/v1/images/segmentations",
        files={"image": ("example.jpg", image, "image/jpeg")},
        data={"request_json": json.dumps({"mode": "concept", "text": "person"})},
        timeout=120,
    )
response.raise_for_status()
print(response.json()["items"][0]["candidates"])
```

일회성 static interactive 요청도 같은 endpoint를 쓰되 `mode`를 명시한다.
session이 없으므로 반환 candidate를 다음 요청의 `candidate_id`로 재사용할 수는
없고, 필요하면 portable RLE를 `previous_mask.rle`로 보낸다.

```bash
curl -sS "$BASE_URL/v1/images/segmentations" \
  -F 'image=@./example.jpg;type=image/jpeg' \
  -F 'request_json={"mode":"interactive","points":[{"x":250,"y":330,"label":1}],"multimask_output":false}'
```

### Numeric image session과 static interactive 반복

session ID는 UUID가 아닌 양의 signed-64-bit JSON 정수다. 각 worker의 각
session store가 `1`부터 순차 발급하므로, image와 video의 ID 공간은 별개이며
재시작 후 번호가 다시 사용될 수 있다. 큰 숫자를 배열 index로 쓰거나 의미를
추론하지 말고, resource path 안에서만 opaque ID로 보관한다. process/container가
재시작되면 session과 candidate ID는 복원되지 않는다.

먼저 이미지를 올려 embedding cache를 만든다.

```bash
curl -sS "$BASE_URL/v1/images/sessions" \
  -F 'image=@./example.jpg;type=image/jpeg'
```

응답의 `session_id`를 사용해 click/box를 반복 적용한다.

```bash
SESSION_ID=123456789

curl -sS "$BASE_URL/v1/images/sessions/$SESSION_ID/prompts" \
  -H 'content-type: application/json' \
  --data '{
    "mode": "interactive",
    "points": [
      {"x": 250, "y": 330, "label": 1},
      {"x": 130, "y": 90, "label": 0}
    ],
    "multimask_output": true
  }'
```

text-free static box refinement도 같은 route를 쓴다.

```json
{
  "mode": "interactive",
  "positive_boxes": [{"xyxy": [100, 80, 420, 680]}],
  "multimask_output": false
}
```

static interactive session 결과의 각 candidate에는 session-local
`candidate_id`가 붙을 수 있다. 다음 요청에서 이 ID를 이전 low-resolution
logit으로 사용해 refinement한다.

```bash
curl -sS "$BASE_URL/v1/images/sessions/$SESSION_ID/prompts" \
  -H 'content-type: application/json' \
  --data '{
    "mode": "interactive",
    "points": [{"x": 255, "y": 335, "label": 1}],
    "previous_mask": {"candidate_id": "1"},
    "multimask_output": false
  }'
```

candidate ID는 image session에서만 유효하다. 일회성 요청에는 portable RLE
이전 mask만 사용한다. RLE `size`는 반드시 해당 원본 이미지의
`[height, width]`와 일치해야 하며, RLE가 함께 있으면 candidate ID보다 RLE가
우선한다.

```json
{
  "mode": "interactive",
  "points": [{"x": 255, "y": 335, "label": 1}],
  "previous_mask": {"rle": {"size": [720, 1280], "counts": "..."}}
}
```

session은 TTL과 capacity의 영향을 받는다. 끝났으면 즉시 삭제한다.

```bash
curl -i -X DELETE "$BASE_URL/v1/images/sessions/$SESSION_ID"
```

### RLE 결과

mask는 dense boolean array나 base64 image가 아니라 compressed COCO RLE이다.
`size`는 `[height, width]`, `counts`는 COCO compact string이다. RLE pixel
순서는 COCO 호환 column-major 규칙이므로 client decoder도 COCO RLE 규칙을
사용해야 한다.

## 오류와 복구

Pydantic request validation과 multipart parsing 오류는 FastAPI 기본
`{"detail": ...}` body를 쓴다. 도메인 오류는 다음 형태다.

```json
{
  "error": {
    "code": "session_not_found",
    "message": "...",
    "retryable": false
  }
}
```

| 상황 | 일반 status | client 동작 |
|---|---:|---|
| 잘못된 prompt/이미지 decode/좌표 | `422` | 입력을 고쳐 새 요청 |
| multipart 파일·batch count·batch aggregate 한도 초과 | `413` | 파일/배치 크기를 줄여 새 요청 |
| session 없음·만료·재시작 후 ID | `404` | 입력을 다시 올려 새 session 생성 |
| 같은 video session의 활성 propagation과 충돌하는 변경 | `409` | stream 종료/취소 후 재시도 |
| 동기 대기열 포화 또는 대기 시간 초과 | `429` | `Retry-After`를 기다린 뒤 다시 요청 |
| 동기 실행 시간 초과 | `504` | 배치를 줄이거나 비동기로 전환. 세션 변경은 먼저 상태 확인 |
| 모델 startup 중 또는 GPU 복구 중 | `503` | `/health/ready`가 `200`이 된 뒤 재시도 |

위 표는 HTTP 응답이 시작되기 전에 발생한 오류에 해당한다. 비동기 요청이 `202`로 접수된 뒤의
오류는 작업 조회 응답의 `error.code`에서 확인한다. `queue_timeout`은 대기 시간 초과,
`execution_timeout`은 실행 시간 초과다. 이미 시작한 NDJSON 스트림이 끊기면 전체 결과로 저장하지 않는다.

`retryable: true`인 `503`에는 `Retry-After` header가 포함될 수 있다.
복구 불가능한 CUDA context는 process를 non-zero로 종료하도록 분류하며,
orchestrator가 새 process를 시작한다. 이 경우 session, candidate ID, 진행 중
요청은 의도적으로 복원되지 않는다.

## 비디오 API (`video` 또는 `all` profile)

`video` 모드는 로컬 `sam3.1_multiplex.pt`에서 검출기 1,166개, 대화형 마스크
헤드 148개, 추적기 309개의 텐서를 검증하고 로드한다. `all` 모드에서는 이미지
요청도 같은 검출기, 마스크 헤드, GPU 실행 큐를 사용한다. 기본 `image` 모드에서는
비디오 경로가 비활성화된다.

SAM 3.1은 마지막 프롬프트 프레임이 같은 객체를 최대 16개씩 묶어 함께 추적한다.
프롬프트 한 번에 객체 하나를 만들거나 수정한다. 텍스트 프롬프트는 검출 점수가
가장 높은 후보 하나를 사용한다. 전파 도중 새 객체를 자동으로 등록하지 않는다.
이미지 보정 및 비디오 추적의 마스크 품질 점수는 sigmoid로 0~1 범위로 변환한다.
비디오 점수에는 객체 존재 확률도 곱한다.

```bash
docker run --rm --gpus device=0 -p 127.0.0.1:8000:8000 \
  -e SAM3_SERVICE_MODE=video sam3-api:3.1
# Use SAM3_SERVICE_MODE=all when one worker must expose both route groups.
```

| 메서드 | 경로 | 입력 | 결과 |
|---|---|---|---|
| `POST` | `/v1/videos/sessions` | multipart `video` | staged/decode된 numeric video session (`201`) |
| `GET` | `/v1/videos/sessions/{session_id}` | path | 입력 메타데이터와 active propagation 상태 |
| `POST` | `/v1/videos/sessions/{session_id}/prompts` | JSON `VideoPromptRequest` | frame-local object의 즉시 mask/RLE 결과 |
| `POST` | `/v1/videos/sessions/{session_id}/propagations` | JSON `VideoPropagationRequest` | frame당 한 줄인 `application/x-ndjson` stream |
| `DELETE` | `/v1/videos/sessions/{session_id}/propagations` | path | 해당 session의 active propagation 취소 (`204`) |
| `DELETE` | `/v1/videos/sessions/{session_id}/objects/{object_id}` | path | 한 tracked object 제거 (`204`) |
| `POST` | `/v1/videos/sessions/{session_id}/reset` | path | decoded input은 유지하고 prompt/tracker state 초기화 |
| `DELETE` | `/v1/videos/sessions/{session_id}` | path | session, tracker state, staged input 정리 (`204`) |

### Video session, prompt, propagation

video session ID도 worker-local 순차 양의 signed-64-bit 정수다. object ID는
video session 안에서만 `1`부터 순차 발급된다. 둘 다 인증 정보나 전역 ID가
아니며, restart/OOM cleanup 후 복원되지 않는다.

한 video session의 persistent tracked object 수는
`SAM3_MAX_VIDEO_OBJECTS_PER_SESSION`(기본 `16`)로 제한된다. 새 object prompt가
이 한도를 넘으면 native temporal memory를 할당하기 전에 retryable `429`로
거절된다. 기존 object의 refinement, object 삭제, 또는 session reset은 새
object quota를 소모하지 않거나 해제한다.

모든 video point와 box는 해당 **원본 source frame의 0-indexed pixel** 좌표다.
`frame_index`도 0-indexed다. prompt에는 text, positive/negative box, point 중
하나 이상이 필요하다. point `label`은 foreground `1`, background `0`이다.

```bash
BASE_URL=http://127.0.0.1:8000

curl -sS "$BASE_URL/v1/videos/sessions" \
  -F 'video=@./clip.mp4;type=video/mp4'

# Example response contains {"session_id": 1, ...}.
VIDEO_SESSION_ID=1

curl -sS "$BASE_URL/v1/videos/sessions/$VIDEO_SESSION_ID/prompts" \
  -H 'content-type: application/json' \
  --data '{
    "frame_index": 0,
    "text": "person",
    "points": [{"x": 320, "y": 240, "label": 1}]
  }'

# The prompt response contains object.object_id (for example 1).
curl -N -sS "$BASE_URL/v1/videos/sessions/$VIDEO_SESSION_ID/propagations" \
  -H 'content-type: application/json' \
  -H 'accept: application/x-ndjson' \
  --data '{"direction":"both","object_ids":[1]}'

curl -i -X DELETE "$BASE_URL/v1/videos/sessions/$VIDEO_SESSION_ID"
```

Each stream line has this shape; `objects` may be empty when no selected object
is present on an emitted frame.

```json
{"frame_index":0,"objects":[{"object_id":1,"score":0.91,"box_xyxy":[100.0,80.0,420.0,680.0],"mask":{"size":[720,1280],"counts":"..."}}],"elapsed_ms":12.4}
```

`forward` emits the prompt anchor then later frames. `backward` emits the
anchor then earlier frames in descending index order. `both` emits that backward
sequence once, then the later forward sequence. Reverse traversal spools its
bounded decoded prefix to a temporary disk file rather than retaining all prior
RGB frames in RAM. The HTTP adapter advances synchronous tracker work one frame
at a time in a worker thread, so the ASGI event loop can still accept a cancel
or readiness request between events.

stream을 만들기 전에 worker가 이미 draining 상태이거나 VRAM admission을
통과하지 못하면 일반 `503`/`429`로 응답하고 `200 NDJSON`을 시작하지 않는다.
다만 stream이 시작된 뒤의 CUDA fault나 client disconnect는 NDJSON 연결을
끝낼 수 있으므로, client는 마지막 event가 없는 경우 `/health/ready`를 확인한
뒤 필요하면 새 session에서 재시도해야 한다.

One session has at most one active propagation. While it runs, prompt/object/
reset mutations return `409`; `DELETE .../propagations` asks that stream to
stop. The stream releases its reservation on normal completion, cancellation,
disconnect/generator close, session deletion, or cleanup.

#### Common-anchor restriction

Native temporal memory is causal. For one propagation request, all selected
objects must have been most recently prompted on the same `frame_index`.
Omitting `start_frame_index` uses that shared anchor; supplying it is allowed
only when it equals the same anchor. A mixed-anchor object set or arbitrary
start index is rejected with `422`, rather than silently fabricating temporal
history. Propagate each anchor group separately after adding/refining prompts.

### Python client and Docker CLI

The following client consumes the response without buffering the complete
NDJSON stream.

```python
import json
from pathlib import Path

import requests

base_url = "http://127.0.0.1:8000"
with Path("clip.mp4").open("rb") as source:
    created = requests.post(
        f"{base_url}/v1/videos/sessions",
        files={"video": ("clip.mp4", source, "video/mp4")},
        timeout=120,
    )
created.raise_for_status()
session_id = created.json()["session_id"]

try:
    prompt = requests.post(
        f"{base_url}/v1/videos/sessions/{session_id}/prompts",
        json={"frame_index": 0, "text": "person"},
        timeout=120,
    )
    prompt.raise_for_status()
    object_id = prompt.json()["object"]["object_id"]
    with requests.post(
        f"{base_url}/v1/videos/sessions/{session_id}/propagations",
        json={"direction": "forward", "object_ids": [object_id]},
        stream=True,
        timeout=120,
    ) as stream:
        stream.raise_for_status()
        for line in stream.iter_lines():
            if line:
                print(json.loads(line))
finally:
    requests.delete(f"{base_url}/v1/videos/sessions/{session_id}", timeout=30)
```

실행 중인 API를 거치지 않고 비디오 CLI를 단독으로 검사할 때만 아래 예제를 사용한다.
이 일회성 컨테이너는 별도 GPU를 사용해 현재 폴더의 비디오를 읽고 NDJSON을 표준 출력에 쓴다.

```bash
docker run --rm --gpus device=0 --network none \
  --mount "type=bind,src=$PWD,dst=/work,readonly" \
  --entrypoint python sam3-api:3.1 -m sam3_api.cli video track /work/clip.mp4 \
  --frame 0 --text "person" --direction both > tracked.ndjson
```
