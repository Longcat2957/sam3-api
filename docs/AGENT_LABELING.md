# SAM 3.1 이미지 라벨링

처음이라면 [Docker 실행과 샘플 5장 검수](../README.md#docker-실행하기)부터 진행한다.
이 문서에서는 MCP 클라이언트 연결을 확인하고, 검수 중 발견한 오류를 보정한 뒤
전체 데이터셋을 COCO 또는 YOLO로 내보내는 방법을 다룬다.

## 데이터셋과 경로 확인

첫 명령으로 모델과 마운트 상태를 확인한다. `workspace_available`이 `true`이면
두 번째 명령으로 이미지 수와 경로를 확인한다.

```bash
docker exec sam3-api sam3-label status
docker exec sam3-api sam3-label status '{"folder":"."}'
```

| 확인할 값 | 의미와 조치 |
| --- | --- |
| `ready` | `false`이면 `curl -i http://127.0.0.1:8000/health/ready`가 200이 될 때까지 기다린다. 계속 실패하면 `docker logs --tail 50 sam3-api`로 확인한다. |
| `workspace_available` | `false`이면 실행 명령의 `--mount`가 호스트의 데이터셋을 `/data`에 연결하는지 확인한다. |
| `can_write` | `false`이면 컨테이너 실행 사용자가 데이터셋 폴더에 `sam3-output/`을 만들고 그 안에 쓸 수 있는지 확인한다. |
| `images`, `sample` | 전체 이미지 수와 최대 5개의 경로 예시를 표시한다. 파일을 찾지 못하면 아래 경로 규칙을 확인한다. |

`folder`는 `/data` 기준 상대 경로다. `.`은 데이터셋 전체, `images`는 그 아래의
`images/` 폴더를 뜻한다. 여러 데이터셋을 묶어서 마운트했다면 `folder`로 대상 폴더를 고른다.
절대 경로, 상위 경로(`..`), 숨김 경로, 심볼릭 링크, 출력 폴더는 입력으로 쓸 수 없다.
단일 프레임의 JPG, JPEG, PNG, BMP, TIF, TIFF, WebP 파일을 지원한다.

## MCP 클라이언트 연결

[Codex에 등록](../README.md#codex로-라벨링하기)한 뒤 새 세션에서 `/mcp`로 도구 목록을 확인한다.
`image`(기본)와 `all`에서 `/mcp`가 열리고 `video`에서는 열리지 않는다.
REST와 MCP가 같은 이미지 추론 객체와 GPU 대기열을 쓴다. 모델이 준비되기 전에도 도구 조회는 가능하다.

[Codex MCP 문서](https://developers.openai.com/codex/mcp/)에서 설명하는
`instructions`를 통해 서버가 연결 시 작업 순서를 전달한다. 도구 목록에는 각 도구의
입력 스키마와 예시가 포함된다. 별도의 Skill이나 프로젝트별 설정 파일을 만들지 않는다.
이전에 프로젝트에 등록한 같은 이름의 stdio 설정이 있으면 해당 항목을 정리한다.
예전에 복사한 Skill과 다른 사용자 파일은 서버가 변경하지 않는다.

다른 MCP 호스트에서는 전송 방식을 **Streamable HTTP**로 고르고 같은 URL을 등록한다.
`instructions`를 모델에게 전달하지 않는 호스트도 있으므로 짧은 프롬프트를 추가할 수 있다.

> Call one SAM tool at a time. Start with sam3_status. Copy relative paths,
> full class names and result IDs exactly. Use sam3_batch with limit 5 for a sample.
> Use sam3_refine for a box or clicks. Review before exporting.

### HTTP 연결 테스트

다음 요청은 MCP 초기화 응답을 확인한다. 브라우저에서 주소를 여는 GET 요청과 다르다.

```bash
curl -fsS http://127.0.0.1:8000/mcp \
  -H 'Content-Type: application/json' \
  -H 'Accept: application/json, text/event-stream' \
  -d '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"check","version":"1"}}}'
```

### 함수 호출을 지원하는 모델 연결

다음 명령은 도구 6개의 이름, 설명, 입력 스키마를 함수 목록으로 출력한다.

```bash
docker exec sam3-api sam3-label tools
```

호스트 프로그램은 이 목록을 모델에 제공할 수 있다. MCP로 직접 조회할 때는 `tools/list` 응답에서
각 도구의 `name`, `description`, `inputSchema`를 함수 이름, 설명, 매개변수로 매핑한다.
모델이 선택한 도구는 `tools/call`로 호출한다. 이 서버는 HTTP 요청 사이에 세션 ID를 유지할 필요가 없다.
아래 셸 함수로도 MCP 요청을 재현할 수 있다.

```bash
sam3_call() {
  curl -fsS http://127.0.0.1:8000/mcp \
    -H 'Content-Type: application/json' \
    -H 'Accept: application/json, text/event-stream' \
    -H 'MCP-Protocol-Version: 2025-06-18' \
    -d "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{\"name\":\"sam3_$1\",\"arguments\":$2}}"
}
sam3_call status '{"folder":"."}'
```

위 셸 함수는 고정된 도구 이름과 JSON을 사용한다. 모델이 만든 명령을 셸에서 실행하지 않는다.
JSON 응답은 `result.isError`를 확인한 뒤 `result.structuredContent`를 사용한다.
미리보기 응답의 `result.content`에는 JPEG가 포함된다. 텍스트 전용 호스트에서는
`sam3-output/IM_ID.jpg`를 열어 검수한다.

## 샘플과 검수

| 도구 | 필수 입력 | 결과 |
| --- | --- | --- |
| `sam3_status` | 없음. `folder` 선택 | 준비 상태, 체크포인트, 이미지 수와 경로 최대 5개 |
| `sam3_segment` | `image`, `labels` | `im-` ID, 원본 크기, 객체 수, 객체 요약 최대 8개 |
| `sam3_refine` | `image`, `label`, `box` 또는 `points` | 새 `im-` ID. 기존 객체 보정 시 `previous`와 `object_id` 추가 |
| `sam3_visualize` | `result`에 `im-` ID | 번호가 붙은 JPEG와 작업 폴더에 저장된 미리보기 |
| `sam3_batch` | `folder`, `labels` | `batch-` ID, 클래스별 개수, 빈 이미지·실패·재사용 수, 결과 예시 최대 3개 |
| `sam3_export` | `result`에 `im-` 또는 `batch-` ID | 새 출력 폴더, 이미지·객체 수, 실패로 제외된 이미지 수 |

아래 예제는 [컨테이너 CLI](../README.md#터미널에서-직접-라벨링하기)를 사용한다.
HTTP로 직접 호출하려면 `docker exec sam3-api sam3-label` 대신 앞에서 정의한
`sam3_call` 셸 함수를 쓴다. HTTP 응답에서 아래 ID는 `result.structuredContent` 안에 있다.

`IM_ID`는 한 장을 처리한 응답의 `result` 또는 배치 응답의 `sample[0].result`다.
`BATCH_ID`는 배치 응답의 최상위 `result`, `EDIT_ID`는 보정 후 반환된 새 `result`다.

```bash
docker exec sam3-api sam3-label segment '{"image":"images/01.jpg","labels":["person","car"]}'
docker exec sam3-api sam3-label visualize '{"result":"IM_ID"}'
docker exec sam3-api sam3-label batch '{"folder":"images","labels":["person","car"],"limit":5}'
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
docker exec sam3-api sam3-label refine '{"image":"images/01.jpg","label":"person","previous":"IM_ID","object_id":1,"points":[[120,180,1],[190,210,0]]}'
docker exec sam3-api sam3-label visualize '{"result":"EDIT_ID"}'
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
docker exec sam3-api sam3-label batch '{"folder":"images","labels":["person","car"],"limit":0}'
docker exec sam3-api sam3-label export '{"result":"BATCH_ID","format":"coco","edits":["EDIT_ID"]}'
docker exec sam3-api sam3-label export '{"result":"BATCH_ID","format":"yolo_detection"}'
docker exec sam3-api sam3-label export '{"result":"BATCH_ID","format":"yolo_segmentation"}'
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

GPU Docker 테스트는 임시 데이터셋만 연결한다. 로컬 포트로 MCP에 접속해서 사용 지침과
여섯 도구를 확인하고, 합성 이미지 두 장으로 추론부터 보정·검수·내보내기까지 실행한다.
종료할 때 테스트 컨테이너를 정리한다.
