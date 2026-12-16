# SAM 3 API

> 한국어: [README.md](README.md)

An unauthenticated GPU microservice for SAM 3.1 image and video inference. It
provides FastAPI and a CLI backed by the same core, reconstructed from the
pinned upstream implementation with only the required inference paths. It does
not install the official `sam3` package or download from Hugging Face at runtime.

## Overview and status

- `SAM3_SERVICE_MODE=image` (default), `video`, and `all` separate the image and
  video APIs. Dedicated image/video profiles are recommended in production based
  on available GPU capacity.
- The service provides image one-shot/batch/session inference, interactive
  refinement, and video session/prompt/multi-object propagation. FastAPI
  automatically exposes `/docs` and `/openapi.json` for the active profile.
- Native GPU smoke tests pass, but upstream golden parity, long-running
  soak/fault testing, and full offline Docker API acceptance remain release
  gates.

## Quick start

You need Python `3.12.13`, `uv`, and a CUDA-visible NVIDIA GPU. Video also
requires `ffmpeg` with `-fps_mode` support and `ffprobe`.

Request access at [facebook/sam3.1](https://huggingface.co/facebook/sam3.1)
and download the pinned checkpoint (about 3.50 GB) once. Skip the login step
if already authenticated. The repository includes the tokenizer and license.

```bash
uvx hf auth login
uvx hf download facebook/sam3.1 sam3.1_multiplex.pt \
  --revision daa63191845a41281374e725f4c9e51c7a824460 \
  --local-dir huggingface_facebook_sam3
python3 scripts/validate_container.py --verify-source-hashes
```

All profiles default to SAM 3.1. To reuse an existing local SAM 3.0 checkpoint,
set `SAM3_CHECKPOINT_FILENAME=sam3.pt`. The Docker image ships only SAM 3.1.

Run both APIs in one worker with the following commands.

```bash
uv python install 3.12.13
uv sync --all-groups
uv run python -m sam3_api.cli doctor --require-cuda

SAM3_SERVICE_MODE=all uv run uvicorn sam3_api.main:app --host 0.0.0.0 --port 8000
```

Wait for readiness from another terminal.

```bash
BASE_URL=http://127.0.0.1:8000
curl -fsS "$BASE_URL/health/live"
curl -i "$BASE_URL/health/ready"
curl -sS "$BASE_URL/openapi.json"
```

## Docker

The Docker image embeds the verified local model allowlist. It never downloads
model files at runtime.

```bash
SAM3_SERVICE_MODE=all docker compose up --build
curl -i http://127.0.0.1:8000/health/ready
```

See [docs/CONTAINER.md](docs/CONTAINER.md) for container hardening, offline
verification, probes, and restart behavior.

## Usage examples

The CLI does not call the HTTP API; it uses the same native lifecycle as an API
worker.

```bash
uv run python -m sam3_api.cli image segment ./example.jpg --text "person"

uv run python -m sam3_api.cli video track ./clip.mp4 \
  --frame 0 --text "person" --direction forward > tracked.ndjson
```

An HTTP image request sends the file and JSON string in the same multipart body.

```bash
curl -sS http://127.0.0.1:8000/v1/images/segmentations \
  -F 'image=@./example.jpg;type=image/jpeg' \
  -F 'request_json={"mode":"concept","text":"person"}'
```

For video, multi-object tracking, RLE, NDJSON, and every request schema, see
[docs/API_USAGE.md](docs/API_USAGE.md).

## API, operations, and assets

- `/health/live` reports only process liveness. `/health/ready` reports whether
  CUDA, asset verification, model loading, warm-up, and recovery admit new work.
  Send inference only after it returns `200`.
- Image/video session IDs are worker-local sequential integers. Sessions are not
  restored after OOM cleanup or a worker/container restart; clients must submit
  the input again.
- The local model directory requires `sam3.1_multiplex.pt`, `merges.txt`, `vocab.json`, and
  `LICENSE`. File hashes/provenance are pinned in [models.lock.json](models.lock.json),
  and the license is [SAM License](huggingface_facebook_sam3/LICENSE).

Run the standard checks below. The last command runs the GPU tests with the
local weights. The MP4 integration test also requires FFmpeg.

```bash
uv run pytest
uv run ruff check .
uv run mypy src
SAM3_RUN_GPU_PARITY=1 uv run pytest tests/gpu
```

Further reading: [API usage](docs/API_USAGE.md) · [container](docs/CONTAINER.md) ·
[model architecture](docs/MODEL_ARCHITECTURE.md)
