# SAM 3 API

> English: [README.en.md](README.en.md)

SAM 3.1 이미지·비디오 추론을 위한 무인증 GPU 마이크로서비스입니다. FastAPI와
동일 코어를 쓰는 CLI를 제공하며, 고정한 upstream 구현을 필요한 추론 경로만
재구성했습니다. 런타임에 공식 `sam3` 패키지나 Hugging Face 다운로드를 사용하지
않습니다.

## 개요 및 상태

- `SAM3_SERVICE_MODE=image`(기본), `video`, `all`로 이미지·비디오 API를 분리합니다.
  운영 환경은 GPU 여유에 맞춰 image/video 전용 profile을 권장합니다.
- image one-shot/batch/session, interactive refinement, video session/prompt/다중 객체
  전파를 제공합니다. FastAPI가 실제 profile의 `/docs`와 `/openapi.json`을 자동 생성합니다.
- native GPU smoke는 통과했지만, upstream golden parity, 장시간 soak/fault, 전체 offline
  Docker API acceptance는 릴리스 전 인수 항목으로 남아 있습니다.

## 빠른 시작

Python `3.12.13`, `uv`, CUDA가 보이는 NVIDIA GPU가 필요합니다. 비디오에는
`ffmpeg` (`-fps_mode` 지원)와 `ffprobe`도 필요합니다.

[facebook/sam3.1](https://huggingface.co/facebook/sam3.1)에서 접근 승인을 받은
계정으로 가중치(약 3.50 GB)를 한 번 받습니다. 이미 인증했다면 로그인은 건너뛰세요.
토크나이저와 라이선스는 이 저장소에 포함되어 있습니다.

```bash
uvx hf auth login
uvx hf download facebook/sam3.1 sam3.1_multiplex.pt \
  --revision daa63191845a41281374e725f4c9e51c7a824460 \
  --local-dir huggingface_facebook_sam3
python3 scripts/validate_container.py --verify-source-hashes
```

기본 모델은 모든 모드에서 SAM 3.1입니다. 로컬에 기존 SAM 3.0 가중치가 있으면
`SAM3_CHECKPOINT_FILENAME=sam3.pt`로 선택할 수 있습니다. Docker에는 3.1만 포함됩니다.

아래 명령은 이미지와 비디오 API를 함께 실행합니다.

```bash
uv python install 3.12.13
uv sync --all-groups
uv run python -m sam3_api.cli doctor --require-cuda

SAM3_SERVICE_MODE=all uv run uvicorn sam3_api.main:app --host 0.0.0.0 --port 8000
```

다른 터미널에서 readiness가 열릴 때까지 확인합니다.

```bash
BASE_URL=http://127.0.0.1:8000
curl -fsS "$BASE_URL/health/live"
curl -i "$BASE_URL/health/ready"
curl -sS "$BASE_URL/openapi.json"
```

## Docker

Docker 이미지는 검증된 로컬 allowlist 자산을 포함합니다. 런타임 모델 다운로드는
없습니다.

```bash
SAM3_SERVICE_MODE=all docker compose up --build
curl -i http://127.0.0.1:8000/health/ready
```

컨테이너 보안 설정, offline 검증, probe와 재시작 정책은
[docs/CONTAINER.md](docs/CONTAINER.md)를 참고하세요.

## 사용 예

CLI는 HTTP client가 아니라 API worker와 같은 native lifecycle을 직접 사용합니다.

```bash
uv run python -m sam3_api.cli image segment ./example.jpg --text "person"

uv run python -m sam3_api.cli video track ./clip.mp4 \
  --frame 0 --text "person" --direction forward > tracked.ndjson
```

HTTP image 요청은 파일과 JSON 문자열을 같은 multipart body에 보냅니다.

```bash
curl -sS http://127.0.0.1:8000/v1/images/segmentations \
  -F 'image=@./example.jpg;type=image/jpeg' \
  -F 'request_json={"mode":"concept","text":"person"}'
```

비디오·다중 객체·RLE·NDJSON·모든 request schema는
[docs/API_USAGE.md](docs/API_USAGE.md)에 있습니다.

## API·운영·자산

- `/health/live`는 process 생존만, `/health/ready`는 CUDA·자산 검증·model load·warm-up·복구를
  반영한 신규 요청 수락 상태입니다. 추론은 ready가 `200`일 때만 보내세요.
- image/video session ID는 worker-local 순차 정수입니다. OOM 정리나 worker/container 재시작 뒤에는
  session을 복원하지 않으므로 client가 입력을 다시 제출해야 합니다.
- 로컬 모델 디렉터리에는 `sam3.1_multiplex.pt`, `merges.txt`, `vocab.json`, `LICENSE`가 필요합니다.
  파일 hash/provenance는 [models.lock.json](models.lock.json), 라이선스는
  [SAM License](huggingface_facebook_sam3/LICENSE)에 고정되어 있습니다.

기본 검사는 아래 명령으로 실행합니다. 마지막 명령은 가중치와 GPU를 사용하는
이미지·비디오 테스트이며, 실제 MP4 테스트에는 FFmpeg도 필요합니다.

```bash
uv run pytest
uv run ruff check .
uv run mypy src
SAM3_RUN_GPU_PARITY=1 uv run pytest tests/gpu
```

추가 문서: [API 사용법](docs/API_USAGE.md) · [컨테이너](docs/CONTAINER.md) ·
[모델 구조](docs/MODEL_ARCHITECTURE.md)
