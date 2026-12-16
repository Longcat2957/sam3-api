# SAM 3.1 이미지 라벨링

[서버 실행과 Codex 등록](../README.md#docker-실행하기)을 마치면 프로젝트마다 같은 서버를 쓸 수 있다.
GPU 서버는 입력 이미지와 프롬프트를 받고 점수, 박스, RLE 마스크를 반환한다.
클라이언트는 파일 선택, 타일 분할, 결과 재사용, 검수와 내보내기를 담당한다.

| 실행 위치 | 실행 방법 | 입력과 출력 |
| --- | --- | --- |
| GPU PC | `docker run … sam3-api:3.1` | REST와 HTTP MCP로 전달한 요청을 추론하고 응답을 반환 |
| Codex PC | `sam3-label mcp`를 Docker에서 실행 | stdio MCP 도구 6개로 현재 프로젝트의 이미지를 처리하고 결과를 저장 |
| 터미널 | [`sam3_label` 함수](../README.md#터미널에서-직접-라벨링하기) | 같은 도구를 명령어와 JSON 인자로 호출 |

같은 PC에서도 GPU 서버는 한 번만 시작한다. 모든 예제의 `sam3_label`은 README의 셸 함수를 사용한다.

## 데이터셋과 경로 확인

```bash
sam3_label status '{"folder":"."}'
```

| 확인할 값 | 의미와 조치 |
| --- | --- |
| `ready` | `false`이면 서버의 `/health/ready`가 200인지 확인한다. 이미지 추론은 `image` 또는 `all` 모드가 필요하다. |
| `can_write` | `false`이면 현재 사용자가 프로젝트에 `sam3-output/`을 만들고 쓸 수 있는지 확인한다. |
| `images`, `sample` | 이미지 수와 최대 5개의 경로 예시를 표시한다. 파일이 보이지 않으면 클라이언트를 실행한 폴더를 확인한다. |

라벨링 클라이언트의 `-v .:/work -w /work`는 실행할 때의 현재 폴더를 작업 공간으로 사용한다.
Codex에서는 새 세션을 시작한 프로젝트가 기준이다. 세션 중에 셸에서 `cd`를 실행해도 이미 시작한 MCP 프로세스의 기준은 바뀌지 않는다.
프로젝트 A의 `im-` 또는 `batch-` ID는 A의 `sam3-output/` 안에서 찾는다. 서버 재시작 후에도
이 폴더와 원본이 남아 있으면 미리보기와 내보내기를 다시 실행할 수 있다.

`folder`에 `.`을 주면 프로젝트 전체, `images`를 주면 해당 하위 폴더를 처리한다.
절대 경로, 상위 경로(`..`), 숨김 경로, 심볼릭 링크, 출력 폴더는 입력으로 쓸 수 없다.
단일 프레임의 JPG, JPEG, PNG, BMP, TIF, TIFF, WebP 파일을 지원한다.

## 원격 서버 연결

GPU PC에서는 [기본 실행 명령](../README.md#docker-실행하기)대로 서버를 로컬 포트에 둔다.
예를 들어 클라이언트 PC에서 SSH로 GPU PC에 접속할 수 있다면 다음 터널을 열어 둔다.
`user@gpu-host`는 실제 접속 계정과 호스트로 바꾼다.

```bash
ssh -N -L 127.0.0.1:8000:127.0.0.1:8000 user@gpu-host
```

클라이언트 PC에서 `curl -i http://127.0.0.1:8000/health/ready`를 확인한 뒤
[README의 Codex 또는 CLI 명령](../README.md#codex로-라벨링하기)을 그대로 사용한다.
클라이언트도 같은 Docker 이미지를 사용하며 GPU는 필요 없다. 서버와 데이터 폴더를 공유하지 않는다.

서버 주소나 포트가 다르면 클라이언트의 `docker run`에서 `--entrypoint` 앞에
`-e SAM3_API_URL=http://127.0.0.1:18000`처럼 **REST 기본 주소**를 넣는다.
경로에 `/mcp`나 `/v1`을 붙이지 않는다. 주소는 클라이언트 실행자가 정하며 도구 인자로는 바꿀 수 없다.
기본 예제의 `--network host`는 Linux Docker Engine 기준이다.

## 다른 모델 연결

프로젝트 파일을 다루려면 [Codex 등록 명령](../README.md#codex로-라벨링하기)에서
`-- docker` 뒤의 인자를 사용해 호스트가 프로젝트 폴더에서 `docker`를 시작하고 stdio MCP로 연결한다.
`-i`는 표준 입력을 유지하며 `--entrypoint sam3-label`은 CUDA 시작 배너가 MCP 메시지에 섞이는 것을 막는다.
서버가 전달한 `instructions`를 모델에게 전달하지 않는 호스트는 다음 지침을 사용할 수 있다.

> Start with sam3_status. Use project-relative paths and full English class names.
> Run sam3_batch with limit 5, then inspect a sam3_visualize preview.
> Copy returned result IDs exactly. Report failures separately from empty images.

함수 호출만 지원하는 모델에는 `sam3_label tools`가 출력하는 함수 목록을 전달한다.
호스트 프로그램이 선택된 함수 이름과 JSON 인자를 별도 인자로 넘긴다. 모델이 만든 문자열을 셸 명령으로 실행하지 않는다.
예를 들어 `sam3_label sam3_status '{"folder":"."}'`와 `sam3_label status '{"folder":"."}'`는 같은 호출이다.

## 추론용 HTTP MCP

이미지 바이트를 직접 전달할 수 있는 호스트는 `http://127.0.0.1:8000/mcp`에
Streamable HTTP로 연결할 수 있다. 이 주소에서는 세 가지 추론 도구만 제공한다.

| 도구 | 인자 | 응답 |
| --- | --- | --- |
| `sam3_status` | `{}` | 준비 상태, 모델과 입력 한도 |
| `sam3_segment` | `image_base64`, `labels`, 선택적 `threshold` | `items`에 클래스별 `label`, 원본 크기와 `candidates` |
| `sam3_refine` | `image_base64`, `box` 또는 `points` | 원본 크기와 `candidates` |

`image_base64`는 클라이언트 코드가 파일을 읽어 만든 표준 Base64 문자열이다.
경로, URL, `data:` 접두사와 줄바꿈은 넣지 않는다. 모델에게 긴 문자열을 복사시키지 않는다.
후보마다 `score`, `box_xyxy`, `mask`가 있다. 파일로 남기려면 응답을 클라이언트에서 저장한다.
일반 업로드에는 Base64 변환이 필요 없는 [REST multipart](API_USAGE.md)를 사용할 수 있다.

아래 예제는 Python 표준 라이브러리로 이미지 한 장을 보내고 응답을 현재 폴더에 저장한다.

```python
import base64
import json
from pathlib import Path
from urllib.request import Request, urlopen

args = {
    "image_base64": base64.b64encode(Path("images/01.jpg").read_bytes()).decode("ascii"),
    "labels": ["person", "car"],
}
payload = {
    "jsonrpc": "2.0", "id": 1, "method": "tools/call",
    "params": {"name": "sam3_segment", "arguments": args},
}
headers = {
    "Content-Type": "application/json",
    "Accept": "application/json, text/event-stream",
    "MCP-Protocol-Version": "2025-06-18",
}
request = Request("http://127.0.0.1:8000/mcp", json.dumps(payload).encode(), headers)
with urlopen(request, timeout=120) as response:
    result = json.load(response)["result"]
if result.get("isError"):
    raise RuntimeError(result["content"])
Path("result.json").write_text(json.dumps(result["structuredContent"]))
```

## 샘플과 검수

| 도구 | 필수 입력 | 결과 |
| --- | --- | --- |
| `sam3_status` | 없음. `folder` 선택 | 준비 상태, 체크포인트, 이미지 수와 경로 최대 5개 |
| `sam3_segment` | `image`, `labels` | `im-` ID, 원본 크기, 객체 수, 객체 요약 최대 8개 |
| `sam3_refine` | `image`, `label`, `box` 또는 `points` | 새 `im-` ID. 기존 객체 보정 시 `previous`와 `object_id` 추가 |
| `sam3_visualize` | `result`에 `im-` ID | 번호가 붙은 JPEG와 작업 폴더에 저장된 미리보기 |
| `sam3_batch` | `folder`, `labels` | `batch-` ID, 클래스별 개수, 빈 이미지·실패·재사용 수, 결과 예시 최대 3개 |
| `sam3_export` | `result`에 `im-` 또는 `batch-` ID | 새 출력 폴더, 이미지·객체 수, 실패로 제외된 이미지 수 |

이하 예제는 로컬 파일을 다루는 [클라이언트 CLI](../README.md#터미널에서-직접-라벨링하기)를 사용한다.
`IM_ID`는 한 장을 처리한 응답의 `result` 또는 배치 응답의 `sample[0].result`다.
`BATCH_ID`는 배치 응답의 최상위 `result`, `EDIT_ID`는 보정 후 반환된 새 `result`다.

```bash
sam3_label segment '{"image":"images/01.jpg","labels":["person","car"]}'
sam3_label visualize '{"result":"IM_ID"}'
sam3_label batch '{"folder":"images","labels":["person","car"],"limit":5}'
```

- `labels`의 구체적인 명사구를 그대로 클래스 이름으로 사용한다. 여러 클래스는 한 이미지
  세션을 공유한다. 분할이 끝나면 GPU 세션을 닫는다.
- `threshold` 기본값은 `0.5`이고 범위는 `0..1`이다. 누락이 많으면 낮추고 오탐이 많으면
  높여 같은 이미지로 비교한다. 점수만으로 정답 여부를 판단할 수 없다.
- 작은 객체는 큰 원본에서 `tile_size: 1024`를 시도한다. 기본값 `0`은 원본 전체다.
  타일은 약 25% 이상 겹치고 같은 클래스 내 마스크 IoU가 0.7 이상이면 높은 점수를 우선한다.
  경계에서 객체가 잘리거나 중복될 수 있어 미리보기로 확인한다. 원본 용량과 픽셀 제한도 적용한다.
- 텍스트 모델은 이미지 검수 여부를 구분해 보고한다. 마스크 전체는 `sam3-output/im-*.json`에
  COCO RLE로 남는다. 미리보기는 원본보다 크거나 작을 수 있다.

### 한 객체 보정

원본 픽셀 좌표를 쓴다. 박스는 `[x1,y1,x2,y2]`이고 점은 `[x,y,1]`이 포함,
`[x,y,0]`이 제외다. 다음은 첫 객체가 `person`인 경우다. `IM_ID`와 점 좌표를
실제 이미지에 맞게 바꾼다. 보정이 끝나면 새 `result` 값을 `EDIT_ID`에 넣어 미리 본다.

```bash
sam3_label refine '{"image":"images/01.jpg","label":"person","previous":"IM_ID","object_id":1,"points":[[120,180,1],[190,210,0]]}'
sam3_label visualize '{"result":"EDIT_ID"}'
```

`previous`를 지정하면 기존 마스크를 사용해 1부터 시작하는 해당 객체만 교체하고 나머지를
유지한다. 여러 번 수정할 때는 직전 결과를 사용한다. `previous`를 생략하고 박스나 점을
주면 한 객체만 담은 별도 결과가 만들어진다.

## 전체 실행과 내보내기

`limit`을 생략하거나 `0`으로 주면 폴더 전체를 처리한다. 큰 작업은 도구 호출 제한 시간을
늘리거나 하위 폴더별로 처리한다. 파일 경로와 내용, 클래스 순서, 임계값,
타일 크기, 체크포인트 파일명과 서버 코드 리비전이 같으면 기존 추론 결과를 재사용한다.
서비스 장애로 중단되어도 같은 명령으로 이어갈 수 있다.

첫 명령이 반환한 `result`를 `BATCH_ID`에 넣고 원하는 형식의 내보내기 명령을 실행한다.
아래 COCO 예제는 보정한 이미지 한 장을 반영한다. 보정이 없으면 `edits`를 생략한다.

```bash
sam3_label batch '{"folder":"images","labels":["person","car"],"limit":0}'
sam3_label export '{"result":"BATCH_ID","format":"coco","edits":["EDIT_ID"]}'
sam3_label export '{"result":"BATCH_ID","format":"yolo_detection"}'
sam3_label export '{"result":"BATCH_ID","format":"yolo_segmentation"}'
```

`edits`는 해당 내보내기에만 적용된다. 같은 클래스 목록으로 보정한 이미지별 최종 ID를
하나씩 넣는다. 배치의 전체 경로와 ID, 오류는 `sam3-output/batch-*.json`에서 확인한다.
검출이 없는 성공 이미지(`empty`)는 포함되고 실패 이미지(`failed`)는 제외된다.
파일이 바뀌면 다시 추론한다.

| `format` | 출력 |
| --- | --- |
| `coco` (기본) | `annotations.json`에 원본 상대 경로, 1부터 시작하는 클래스 ID, 픽셀 박스와 RLE 마스크 |
| `yolo_detection` | `labels/<원본 상대 경로>.txt`에 0부터 시작하는 클래스 ID와 정규화한 중심·너비·높이 |
| `yolo_segmentation` | 같은 구조에 정규화한 단일 다각형 좌표. 구멍이나 분리된 영역이 있으면 오류를 반환하므로 COCO 사용 |

결과는 매번 새 폴더에 저장하며 원본은 복사하거나 수정하지 않는다. YOLO 출력의 `classes.txt`는
입력 순서대로 클래스를 기록하고 `images.json`은 대응하는 이미지 경로를 기록한다.
YOLO에서는 같은 폴더의 `01.jpg`와 `01.png`처럼 라벨 경로가 충돌하면 내보내기를 중단한다.

## 개발용 검증

```bash
SAM3_TEST_IMAGE=sam3-api:3.1 SAM3_TEST_GPU=0 uv run pytest tests/labeling
```

테스트는 데이터셋 마운트 없이 GPU 서버를 띄우고, 임시 프로젝트에서 별도의 stdio 클라이언트를 시작한다.
합성 이미지로 라벨링 도구 6개와 내보내기 세 형식을 검증하고, 두 번째 프로젝트의 경로 분리와
HTTP MCP 직접 추론을 확인한다. 종료할 때 테스트 컨테이너를 정리한다.
