# SAM 3.1 컨테이너 실행

[가중치 다운로드 절차](../README.md#빠른-시작)에 따라 빌드 전에 모델을 준비한다. 빌드 context의
`huggingface_facebook_sam3/`에서 검증된 네이티브 자산만 복사하고, 최종
stage에는 다음 네 파일만 둔다.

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
않고 committed `uv.lock`으로 이 환경을 새로 만든다.

## 이미지 빌드

빌드 시에는 CUDA와 uv 기반 이미지, OS 패키지, Python과 wheel을 받기 위해
네트워크를 사용한다. 모델은 로컬에서 복사하므로 Hugging Face 토큰을
빌드 인자나 환경 변수로 넘길 필요가 없다.

```bash
docker build -t sam3-api:3.1 -t sam3-api:local .
```

Dockerfile의 기본 CUDA와 uv image는 각각 manifest-list digest로 고정되어 있다.
새 base image가 필요하면 tag만 바꾸지 말고, 승인한 immutable digest를 review한
뒤 build argument와 릴리스 기록을 함께 갱신한다. 두 CUDA stage는 같은 image를
사용해야 managed Python/venv의 glibc 환경이 달라지지 않는다.

```bash
docker build \
  --build-arg CUDA_RUNTIME_IMAGE='nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04@sha256:ac55d124da4882b497f732d8dfd9a702d5447a5f29d08d56da6f64f0a1eb34bc' \
  --build-arg UV_IMAGE='ghcr.io/astral-sh/uv:0.11.29@sha256:eb2843a1e56fd9e30c7276ce1a52cba86e64c7b385f5e3279a0e08e02dd058fc' \
  -t registry.example/sam3-api:<release> .
```

최종 stage에는 `uv`, dependency cache, host `.venv`, test/dev package,
모델 원본의 Transformers artifacts를 복사하지 않는다. 다만 `sam3.1_multiplex.pt`
하나가 약 3.50 GB이므로 이미지 크기와 registry transfer 시간은 운영
용량 계획에 포함해야 한다.

## 가중치를 포함한 이미지 파일로 옮기기

빌드한 서버에서 프로젝트 루트를 기준으로 실행한다. `dist/`는 Git과 Docker
빌드 컨텍스트에서 제외된다. 파일에는 모델 가중치가 포함되므로 접근 권한을
관리한다.

```bash
mkdir -p dist
docker image save sam3-api:3.1 | zstd -T4 -3 -o dist/sam3-api-3.1.tar.zst
(cd dist && sha256sum sam3-api-3.1.tar.zst > sam3-api-3.1.tar.zst.sha256)
```

대상 서버에는 Docker와 GPU 드라이버, NVIDIA Container Toolkit이 필요하다.
압축 파일과 체크섬 파일을 같은 디렉터리에 두고 아래 명령을 실행한다.
소스 코드, 모델 볼륨, Hugging Face 로그인 없이 컨테이너가 시작된다.
GPU 번호는 대상 서버에 맞게 조정한다.

```bash
sha256sum -c sam3-api-3.1.tar.zst.sha256
docker image load -i sam3-api-3.1.tar.zst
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

## 실행

Docker Compose v2와 NVIDIA Container Toolkit이 준비된 GPU host에서는 다음
예제를 쓴다.

```bash
docker compose up --build
curl -fsS http://127.0.0.1:8000/health/live
curl -i http://127.0.0.1:8000/health/ready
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

Kubernetes를 쓰는 경우 같은 의미를 다음처럼 명시한다.

```yaml
startupProbe:
  httpGet: {path: /health/live, port: 8000}
  periodSeconds: 10
  failureThreshold: 60
livenessProbe:
  httpGet: {path: /health/live, port: 8000}
readinessProbe:
  httpGet: {path: /health/ready, port: 8000}
```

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

## 릴리스 확인 항목

```bash
python scripts/validate_container.py --verify-source-hashes
docker compose config
# 실제 image build 후: model allowlist와 provenance를 다시 확인
docker run --rm --entrypoint /bin/sh sam3-api:local -c \
  'test ! -e /app/models/model.safetensors && ls -l /app/models /app/models.lock.json'
```

실제 GPU image/video smoke, OOM/CUDA fault restart RTO, SBOM/취약점 scan, OCI
image digest 기록은 릴리스 인수 단계다. 이 문서는 그 단계의 offline packaging
및 process-supervision 기반을 제공한다.
