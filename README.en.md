# SAM 3 API

> 한국어: [README.md](README.md)

An unauthenticated GPU microservice for SAM 3.1 image and video inference. It
provides FastAPI and a CLI backed by the same core, reconstructed from the
pinned upstream implementation with only the required inference paths. It does
not install the official `sam3` package or download from Hugging Face at runtime.

## Docker and HTTP MCP

The `sam3-api:3.1` image contains the weights, REST API and HTTP MCP labeling tools.
Run this in the dataset folder on a GPU-enabled Docker host. No host Python or uv is required.

```bash
docker run -d --name sam3-api --gpus device=0 \
  --user "$(id -u):$(id -g)" -p 127.0.0.1:8000:8000 \
  --mount "type=bind,src=$PWD,dst=/data" sam3-api:3.1
codex mcp add sam3 --url http://127.0.0.1:8000/mcp
```

Register the URL once per Codex user. In a new session, try the following prompt.

> Use SAM3 to label five images in the mounted dataset for person and car. Show the first preview.

Other Streamable HTTP clients use `http://127.0.0.1:8000/mcp` too. The endpoint supplies
workflow instructions and input examples. No project configuration or skill files are created.
All clients share the same mounted dataset, regardless of the current project. Results stay
in the host's `sam3-output/` folder.

Wait for `curl -i http://127.0.0.1:8000/health/ready` to return 200 before inference.
MCP runs in `image` (default) and `all` modes. Add `-e SAM3_SERVICE_MODE=all` for video
routes alongside MCP. The dataset mount is optional for REST-only use.

[Labeling guide](docs/AGENT_LABELING.md) · [Docker Compose and operations](docs/CONTAINER.md)

## Building the image from source

Request access at [facebook/sam3.1](https://huggingface.co/facebook/sam3.1)
and download the pinned checkpoint (about 3.50 GB) once. Skip the login step
if already authenticated. The repository includes the tokenizer and license.

```bash
uvx hf auth login
uvx hf download facebook/sam3.1 sam3.1_multiplex.pt \
  --revision daa63191845a41281374e725f4c9e51c7a824460 \
  --local-dir huggingface_facebook_sam3
docker build -t sam3-api:3.1 .
```

## HTTP example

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

## Development checks

Run the standard checks below. The last command runs the GPU tests with the
local weights. The MP4 integration test also requires FFmpeg.

```bash
uv run pytest
uv run ruff check .
uv run mypy src
SAM3_RUN_GPU_PARITY=1 uv run pytest tests/gpu
```

[API usage](docs/API_USAGE.md) · [container](docs/CONTAINER.md) ·
[model architecture](docs/MODEL_ARCHITECTURE.md)
