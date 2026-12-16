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
docker run -d --name sam3-api --pull=never --gpus device=0 \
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

Docker healthcheck와 Compose healthcheck는 `/health/live`만 사용한다. 이는
process가 살아 있는지만 표현한다. 트래픽을 받을 수 있는지는 반드시
`/health/ready`가 `200`인지로 판정한다. checkpoint hash 검증, CUDA probe,
model load 또는 warm-up이 끝나지 않은 상태는 readiness가 열리면 안 된다.

복구 불가능한 CUDA error는 worker가 non-zero로 종료해야 한다. `restart:
unless-stopped`와 Docker의 backoff가 새 process/CUDA context를 시작하고,
새 process가 hash→load→warm-up을 통과한 뒤 readiness를 연다. 기존 image/video
session은 의도적으로 복원하지 않으며 client가 다시 업로드해야 한다. shell
wrapper로 in-process 재시작을 구현하지 않는다.

현재 Docker healthcheck가 liveness로만 동작하는 것은 의도적이다. production
FastAPI lifespan은 ASGI worker를 먼저 열고 local asset hash 검증→CUDA model
build→warm-up을 관리되는 background task에서 수행한다. 그 성공 뒤에만
`/health/ready`를 연다. 따라서 startup 중 `503`인 replica를 deployment의 ready
replica로 취급하면 안 된다.

Compose의 기본 runtime quota는 image batch `8`개/합산 `64 MiB`, video session당
tracked object `16`개다. `SAM3_MAX_IMAGE_BATCH_ITEMS`,
`SAM3_MAX_IMAGE_BATCH_UPLOAD_BYTES`, `SAM3_MAX_VIDEO_OBJECTS_PER_SESSION`으로
target GPU와 worker RAM에 맞게 조정하며, 실제 선택값은 `/v1/runtime`에서
확인한다.

## 비동기 작업 한도

[비동기 추론 작업](API_USAGE.md#비동기-추론-작업)은 같은 서버 프로세스의 메모리에 보관한다.
외부 브로커나 데이터베이스는 사용하지 않는다. 한 번에 한 작업씩 제출 순서로 처리하고
동기 요청과 같은 GPU 실행 제어를 적용한다. 작업을 여러 개 제출해도 모델 복사본이 늘어나지 않는다.

| 환경 변수 | 기본값 | 용도 |
| --- | --- | --- |
| `SAM3_MAX_JOBS` | `8` | 입력을 읽는 중인 작업, 대기, 실행, 보관 중인 종료 작업을 합한 최대 개수 |
| `SAM3_JOB_TTL_SECONDS` | `900` | 성공·실패·취소 후 작업 상태와 결과를 유지할 시간 |
| `SAM3_MAX_JOB_RESULT_BYTES` | `67108864` | 작업 하나에 보관할 JSON 또는 NDJSON의 최대 바이트 수 |

모두 양의 정수다. `SAM3_MAX_QUEUE_DEPTH`는 GPU 실행 대기열에 적용되는 별도 설정이다.
대기 중에는 업로드 바이트를, 완료 후에는 응답 바이트를 보관하므로 호스트 RAM에 맞춰 값을 조정한다.
예를 들어 기본 설정에서 8개 작업이 각각 결과 한도를 채우면 결과 데이터만 512 MiB를 차지한다.
클라이언트는 다운로드 후 작업을 삭제하면 다음 작업에 바로 해당 슬롯을 사용할 수 있다.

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
