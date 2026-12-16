# SAM 3.1 컨테이너 실행

`sam3-api:3.1`에 가중치와 GPU API가 포함되어 있다. 같은 FastAPI worker가
`/mcp`에서 Streamable HTTP와 사용 지침을 제공한다. 이미 빌드한 이미지로
라벨링을 시작하려면 [서버 실행과 Codex 연결](../README.md#docker-실행하기)을 따른다.

## 모델 자산

[가중치 다운로드 절차](../README.md#직접-빌드하는-경우)에 따라 빌드 전에 모델을 준비한다. 빌드 context의
`huggingface_facebook_sam3/`에서 검증된 네이티브 자산만 복사하고, 최종
stage의 `/app/models/`에는 다음 네 파일만 둔다.

| 파일 | 용도 |
|---|---|
| `sam3.1_multiplex.pt` | SAM 3.1 검출기와 Object Multiplex 추적기 |
| `merges.txt`, `vocab.json` | 로컬 CLIP BPE tokenizer |
| `LICENSE` | SAM License 원문 |

`config.json`, `tokenizer.json`,
`tokenizer_config.json`, `special_tokens_map.json`, `processor_config.json`은
원본의 provenance로만 `models.lock.json`에 남는다. Native runtime은 이
Transformers metadata를 읽지 않으므로 Docker context 및 최종 image에서
제외한다. 로컬 호환용 `sam3.pt`와 Hugging Face 캐시도 전송하지 않는다.

## 빌드 전 검사

```bash
python scripts/validate_container.py
python scripts/validate_container.py --check-source-assets
# sam3.1_multiplex.pt를 포함해 전체 SHA-256을 다시 계산하는 release 전 검사
python scripts/validate_container.py --verify-source-hashes
```

Dockerfile의 `asset-verifier` stage와 최종 stage도 같은 `doctor` 명령으로
lock의 byte size와 SHA-256을 각각 검증한다. 이 검증은 checkpoint를
`torch.load`하지 않는다.

의존성 baseline은 Python `3.12.13`, `torch==2.10.0+cu128`,
`torchvision==0.25.0+cu128`이다. Docker builder는 host `.venv`를 복사하지
않고 저장소의 `uv.lock`으로 REST, MCP, 라벨링 CLI 의존성을 한 환경에 설치한다.

## 이미지 빌드

빌드 시에는 CUDA와 uv 기반 이미지, OS 패키지, Python과 wheel을 받기 위해
네트워크를 사용한다. 모델은 로컬에서 복사하므로 Hugging Face 토큰을
빌드 인자나 환경 변수로 넘길 필요가 없다.

```bash
docker build -t sam3-api:3.1 -t sam3-api:local .
```

최종 이미지에는 빌드용 uv, 의존성 캐시, 호스트 가상환경을 복사하지 않는다.
기본 명령은 GPU 추론 서버를 시작한다. 라벨링은 같은 이미지에서 `sam3-label`을
진입점으로 실행한 별도 클라이언트가 담당한다. 이 프로세스에는 GPU를 할당하지 않는다.

## Docker 실행

이미지와 비디오 추론을 함께 사용하는 예제다. GPU 번호는 환경에 맞게 조정한다.
프로젝트 파일은 클라이언트가 관리하며 서버에 데이터셋을 마운트할 필요가 없다.

```bash
docker run -d --name sam3-api --pull=never --restart unless-stopped --gpus device=0 \
  -p 127.0.0.1:8000:8000 -e SAM3_SERVICE_MODE=all \
  -e PYTORCH_KERNEL_CACHE_PATH=/tmp/sam3-api \
  --read-only --cap-drop ALL --security-opt no-new-privileges \
  --tmpfs /tmp/sam3-api:rw,noexec,nosuid,nodev,size=8g,mode=0700,uid=10001,gid=10001 \
  sam3-api:3.1
curl -i http://127.0.0.1:8000/health/ready
```

처음에는 모델 로딩 중이라 `503`이 반환될 수 있다. `200`이 되면 입력 이미지와
비디오를 [HTTP API](API_USAGE.md)로 업로드한다. 위 포트는 호스트의 로컬
인터페이스에만 공개한다.

## Docker Compose

Docker Compose v2와 NVIDIA Container Toolkit이 준비된 GPU host에서는 다음
예제를 쓴다.

```bash
docker compose up -d --build
curl -fsS http://127.0.0.1:8000/health/live
curl -i http://127.0.0.1:8000/health/ready
```

Compose는 서버만 실행하며 포트를 `127.0.0.1:8000`에 공개한다.
[Codex 등록](../README.md#codex로-라벨링하기)과 [CLI](../README.md#터미널에서-직접-라벨링하기)는
클라이언트 PC에서 실행한다. Compose로 빌드한 이미지만 있는 경우 예제의 `sam3-api:3.1`을
`sam3-api:local`로 바꾼다.

[`compose.yaml`](../compose.yaml)은 GPU 한 장을 단일 Uvicorn worker에 주고,
read-only root filesystem과 `/tmp/sam3-api` 8 GiB tmpfs를 쓴다. 이 scratch는
업로드/FFmpeg 임시 파일용이며 session 영속 volume은 아니다. 실제 workload와
동시성 한도에 맞춰 tmpfs 크기와 `SAM3_MAX_*` 환경 변수를 조정한다.

기본 command는 `uvicorn ... --workers 1`이다. worker를 늘리면 각 worker가
독립 CUDA context와 모델을 추가로 로드하므로 GPU 한 장에 대해 늘리지 않는다.
여러 GPU는 worker 수를 늘리는 대신 GPU별 container/replica를 배치하고, 각
container에는 한 GPU만 노출한다. `ffmpeg`와 `ffprobe`는 final image의 OS package로
함께 설치된다.

컨테이너 내부의 모델이 외부 네트워크 없이 완전한지 확인하려면 API server
대신 CLI preflight를 실행한다. `--network none`에서는 HTTP port를 노출할 수
없으므로 이 명령은 API connectivity 검사가 아니라 offline model/runtime
검사다.

```bash
docker run --rm --gpus 1 --network none --read-only \
  --tmpfs /tmp/sam3-api:rw,noexec,nosuid,nodev,size=8g,uid=10001,gid=10001 \
  sam3-api:local \
  python -m sam3_api.cli doctor \
    --asset-lock /app/models.lock.json \
    --model-directory /app/models \
    --require-cuda
```

## Probe와 재시작 정책

Docker와 Compose는 `/health/live`로 서버가 응답하는지 확인한다. 컨테이너가 시작하면
백그라운드에서 가중치 해시 검증, CUDA 모델 로드, 워밍업을 진행한다. 추론 요청을 보내기 전에
`/health/ready`가 `200`을 반환하는지 확인한다.

- `starting`이면 로딩 중이다. 초기화가 실패해 `failed` 상태로 남으면
  `docker logs sam3-api`와 `/health/ready`의 `reason`을 확인한다.
  프로세스가 살아 있는 동안 Docker 재시작 정책은 작동하지 않는다.
- 첫 CUDA 메모리 부족 시 세션과 캐시를 정리하고 GPU 동작을 검사한다. 복구 중에는
  `/health/ready`가 `503`을 반환한다. 복구가 끝나면 필요한 세션을 다시 만든다.
- 복구 검사 실패, 정상 연산 없이 두 번 연속 발생한 메모리 부족, 복구 불가능한 CUDA 오류는
  워커 종료로 이어진다. 재시작 후 모델이 준비될 때까지 기다린다.

Compose 기본 한도는 이미지 배치 8개, 배치당 합산 64 MiB, 비디오 세션당 추적 객체 16개다.
`SAM3_MAX_IMAGE_BATCH_ITEMS`, `SAM3_MAX_IMAGE_BATCH_UPLOAD_BYTES`,
`SAM3_MAX_VIDEO_OBJECTS_PER_SESSION`으로 조정할 수 있다.

## 비동기 작업 한도

[비동기 추론 작업](API_USAGE.md#비동기-추론-작업)은 같은 서버 프로세스의 메모리에 보관한다.
외부 브로커나 데이터베이스는 사용하지 않는다. 한 번에 한 작업씩 제출 순서로 처리하고
GPU 한 대에서 연산을 한 번에 하나씩 실행한다. 동기 REST와 HTTP MCP 호출은 같은 순서로 대기한다.
이미지 한 장이나 비디오 한 프레임이 끝나면 다음 호출을 선택한다. 양쪽이 계속 대기하는 경우
동기 호출을 최대 세 번 처리한 뒤 비동기 작업에 한 번 차례를 준다. 이미 접수한 비동기 작업은
동기 대기열이 가득 차도 별도로 기다린다.

| 환경 변수 | 기본값 | 용도 |
| --- | --- | --- |
| `SAM3_MAX_JOBS` | `8` | 입력을 읽는 중인 작업, 대기, 실행, 보관 중인 종료 작업을 합한 최대 개수 |
| `SAM3_JOB_TTL_SECONDS` | `900` | 성공·실패·취소 후 작업 상태와 결과를 유지할 시간 |
| `SAM3_MAX_JOB_RESULT_BYTES` | `67108864` | 작업 하나에 보관할 JSON 또는 NDJSON의 최대 바이트 수 |
| `SAM3_MAX_QUEUE_DEPTH` | `1` | GPU를 기다릴 수 있는 동기 호출 수. 실행 중인 호출은 제외 |
| `SAM3_SYNC_WAIT_SECONDS` | `5` | 동기 호출 한 번의 GPU 대기 한도 |
| `SAM3_ASYNC_WAIT_SECONDS` | `300` | 접수부터 첫 GPU 실행까지, 이후 매 GPU 실행 전 대기 한도 |
| `SAM3_SYNC_TIMEOUT_SECONDS` | `300` | 동기 REST 요청의 처리 시간 한도 |
| `SAM3_JOB_TIMEOUT_SECONDS` | `1800` | 비동기 작업이 `running` 상태가 된 후의 시간 한도 |
| `SAM3_JOB_MAX_RETRIES` | `2` | 작업당 일시적인 GPU 사용 거절 재시도 횟수. `0`으로 끌 수 있음 |
| `SAM3_GPU_WATCHDOG_SECONDS` | `120` | 단일 GPU 호출이 이 시간 안에 반환되지 않으면 워커 종료 |

시간 단위는 초다. 재시도 횟수를 제외한 값은 양의 정수다. 실제 설정은 `GET /v1/runtime`의 `limits`에서 확인한다.
동기 대기열이 가득 차거나 대기 시간이 지나면 `429`를 받는다. 작업 슬롯이 가득 차도 동기 호출은 가능하다.

대기 중에는 업로드 바이트를, 완료 후에는 응답 바이트를 보관하므로 호스트 RAM에 맞춰 값을 조정한다.
예를 들어 기본 설정에서 8개 작업이 각각 결과 한도를 채우면 결과 데이터만 512 MiB를 차지한다.
클라이언트는 다운로드 후 작업을 삭제하면 다음 작업에 바로 해당 슬롯을 사용할 수 있다.

### 장애 대응과 모니터링

처리 시간 제한과 취소는 실행 단위 사이에서 확인한다. 동기 이미지 요청의 연결이 끊기면 대기 중인
연산과 배치의 남은 이미지를 중단한다. 이미 실행 중인 GPU 연산은 반환될 때까지 실행권을 유지한다.
비동기로 접수한 작업은 클라이언트가 연결을 끊어도 계속 실행한다.

GPU 호출 하나가 워치독 한도를 넘기면 로그를 남기고 워커가 코드 `70`으로 종료된다.
Compose는 `restart: unless-stopped`로 재시작한다. `docker run`에서 자동 재시작하려면
`--restart unless-stopped`를 사용하고 `--rm`은 빼야 한다. 워치독은 모델 로딩 전체나 HTTP 연결의
지연 시간을 감시하지 않는다. 프로세스가 재시작되면 세션, 작업, 결과, 중복 방지 키가 사라진다.
클라이언트는 완료된 결과를 로컬에 저장하고, 재시작 후 `/health/ready`가 `200`이 되면 누락된 작업을 새로 제출한다.
서버에 작업을 저장하고 재시작 후 복구하는 기능은 [P2 TODO](../TODO.md)에 남겨 두었다.

`/health/live`는 프로세스 생존 여부, `/health/ready`는 모델 준비 상태를 보여 준다. 대기열이 가득 차도
정상 워커는 준비 상태를 유지한다. 처리량과 포화 상태는 `/metrics`에서 관찰한다.

| 지표 | 의미 |
| --- | --- |
| `sam3_api_gpu_queue_depth` | 실행 중인 연산과 양쪽 대기 수의 합 |
| `sam3_api_gpu_waiting{lane="sync"}`, `sam3_api_gpu_waiting{lane="async"}` | GPU 실행을 기다리는 호출 수 |
| `sam3_api_gpu_running_seconds` | 현재 GPU 호출 경과 시간. 유휴 상태에서 0 |
| `sam3_api_jobs{status="queued"}` 등 | 작업 상태별 보관 개수 |
| `sam3_api_job_retries_total` | 워커 시작 후 재시도 횟수 |
| `sam3_api_job_failures_total{code="queue_timeout"}` 등 | 오류 코드별 작업 실패 누계 |

## 개발용 검사

저장소 루트에서 테스트와 정적 검사를 실행한다.

```bash
uv run pytest
uv run ruff check .
uv run mypy src
```

가중치와 GPU가 준비되면 이미지·비디오 추론을 검사한다. MP4 테스트에는 FFmpeg도 필요하다.

```bash
SAM3_RUN_GPU_PARITY=1 uv run pytest tests/gpu
```

빌드한 이미지에서 MCP 도구 6개와 내보내기까지 확인하려면
[라벨링 통합 테스트](AGENT_LABELING.md#개발용-검증)를 실행한다.
