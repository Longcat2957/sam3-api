# SAM 3.1 컨테이너 실행

`sam3-api:3.1`에 가중치와 GPU API가 포함되어 있다. 같은 FastAPI worker가
`/mcp`에서 Streamable HTTP와 사용 지침을 제공한다. 이미 빌드한 이미지로
라벨링을 시작하려면 [데이터셋 연결과 MCP 설정](../README.md#docker-실행하기)을 따른다.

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
기본 명령은 단일 GPU worker를 시작하고 MCP와 CLI는 같은 컨테이너의 API를 사용한다.

## Docker 실행

[이미지 라벨링](AGENT_LABELING.md)에는 작업 폴더를 `/data`로 연결한다.
아래 예시는 HTTP API만 실행할 때 사용한다. GPU 번호는 환경에 맞게 조정한다.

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
mkdir -p data
SAM3_DATA_DIR="$PWD/data" SAM3_UID="$(id -u)" SAM3_GID="$(id -g)" docker compose up -d --build
curl -fsS http://127.0.0.1:8000/health/live
curl -i http://127.0.0.1:8000/health/ready
```

`SAM3_DATA_DIR`의 기본값은 `./data`이며 컨테이너의 `/data`에 연결된다.
`SAM3_UID`와 `SAM3_GID`는 기본값이 각각 10001이다. 호스트 사용자로 실행하면
결과물을 해당 사용자가 직접 읽고 수정할 수 있다. Compose의 기본 포트는
`127.0.0.1:8000`에만 공개된다. `image` 또는 `all` 모드로 실행한 뒤
[Codex 연결 방법](../README.md#codex로-라벨링하기)에 따라 MCP URL을 한 번 등록한다.

Compose로 실행한 경우 [터미널 예제](../README.md#터미널에서-직접-라벨링하기)의
`docker exec sam3-api`를 `docker compose exec -T sam3-api`로 바꿔 저장소 루트에서 실행한다.

```bash
docker compose exec -T sam3-api sam3-label status '{"folder":"."}'
```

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
