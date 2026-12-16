# SAM 3 API

[한국어](README.md) · [Codex](#label-images-with-codex) · [CLI](#label-images-from-the-terminal) · [REST API](#send-one-image-to-the-rest-api) · [Async jobs](#asynchronous-inference) · [Build](#build-the-docker-image)

**Run SAM 3.1 once and use it from multiple projects.** The GPU server accepts
uploaded images and prompts and returns boxes, scores, and masks. Each project
handles file selection, review, and COCO or YOLO export locally.

One Docker image, `sam3-api:3.1`, runs both the GPU service and the labeling client.
No Python installation or separate skill files are needed on the host.

## Start the container

The examples use Docker Engine on Linux. The server needs access to an NVIDIA GPU.
If the image is missing, [build it first](#build-the-docker-image). It includes
the weights, so the service can run without a Hugging Face login.

Run this command from any directory. **The server needs no dataset mount.**
Select your GPU with `device=0`. The service has no authentication, so bind the port to localhost.

```bash
docker run -d --name sam3-api --pull=never --restart unless-stopped \
  --gpus device=0 -p 127.0.0.1:8000:8000 sam3-api:3.1
```

Wait for **HTTP 200**. If the connection fails during startup or you get `503`,
give the model time to load and run the check again.

```bash
curl -i http://127.0.0.1:8000/health/ready
```

You can now [use REST directly](#send-one-image-to-the-rest-api). To run the
server on a separate GPU machine, see [remote setup](docs/AGENT_LABELING.md#원격-서버-연결).

## Label images with Codex

### 1. Register the MCP client once

Run this on the computer where you use Codex. If you previously registered
`sam3` with an HTTP URL, remove that registration first with `codex mcp remove sam3`.

```bash
codex mcp add sam3 -- docker run --rm -i --network host --no-healthcheck \
  --user "$(id -u):$(id -g)" -v .:/work -w /work \
  --entrypoint sam3-label sam3-api:3.1 mcp
codex mcp get sam3
```

Check for `enabled: true` and `transport: stdio`. **Start a new Codex session in
the project you want to label.** Codex launches a client container that mounts
its working directory (`.`) at `/work`. The model stays on the GPU server. Keep
the same server and Codex configuration when switching projects.

For this example, use `images/01.jpg` as a file path or `images` as the folder.

```text
project/
└── images/
    ├── 01.jpg
    ├── 02.jpg
    └── ...
```

The client supplies instructions and tool examples, reads files, and uploads
images on demand. See [other model hosts and HTTP MCP](docs/AGENT_LABELING.md#다른-모델-연결).

### 2. Review five images

> Use SAM3 to count the images in `images`. Label only the first five for `person`
> and `car`. Show me the first image with numbered masks. Report images with no
> detections separately from failures, then stop.

Look for missed objects and duplicate masks. If small cars are missing, try asking
“Run the same five images with `tile_size=1024` and compare the first preview.”
If your client cannot display images, open `sam3-output/im-*.jpg` on the host.

### 3. Process the full folder and export

> Use the settings we just reviewed to label all of `images`, including subfolders.
> Export the full batch to COCO. Report the output directory, image and object
> counts, and the number of failures. If any files failed, give me the path to the batch report.

The client reuses local results when the input files and settings match.
If you only need bounding boxes, ask for **YOLO Detection** instead of COCO.

## Find the output files

All results stay in `sam3-output/` in your project. The original images stay
in place and are never copied or modified by the labeling tools.

| Result | Path under `sam3-output/` |
| --- | --- |
| Per-image masks and object data | `im-*.json` |
| Requested previews | `im-*.jpg` |
| Image IDs and errors for a batch | `batch-*.json` |
| COCO boxes and RLE masks | `coco-*/annotations.json` |
| YOLO Detection boxes for `images/01.jpg` | `yolo_detection-*/labels/images/01.txt` |
| YOLO Segmentation polygons for `images/01.jpg` | `yolo_segmentation-*/labels/images/01.txt` |

Each export creates a new directory. It includes images with no detections
(`empty`) and skips failed inputs (`failed`). If a mask has holes or disconnected
parts, export to COCO. The YOLO Segmentation exporter accepts only a single polygon per object.

## Label images from the terminal

To run the same tools without Codex, define this function in your shell.
It uses the directory where you run each command.

```bash
sam3_label() {
  docker run --rm --network host --no-healthcheck \
    --user "$(id -u):$(id -g)" -v .:/work -w /work \
    --entrypoint sam3-label sam3-api:3.1 "$@"
}
```

| MCP tool | CLI command | What it does |
| --- | --- | --- |
| `sam3_status` | `status` | Check readiness, count images, and list sample paths |
| `sam3_segment` | `segment` | Find objects in one image by class name |
| `sam3_batch` | `batch` | Label a folder and its subfolders |
| `sam3_visualize` | `visualize` | Save a JPEG preview with numbered masks |
| `sam3_refine` | `refine` | Correct one mask using points or a box in original pixels |
| `sam3_export` | `export` | Save one result or a batch as COCO or YOLO annotations |

Check the folder and process up to five images. Use English class names.

```bash
sam3_label status '{"folder":"images"}'
sam3_label batch '{"folder":"images","labels":["person","car"],"limit":5}'
```

Find `sample[0].result` in the second response. Replace `IM_ID` below with the
**full ID starting with `im-`**.

```bash
sam3_label visualize '{"result":"IM_ID"}'
```

Open the JPEG at the returned `preview` path. To **process the whole folder**,
set `limit` to `0` or omit it.

```bash
sam3_label batch '{"folder":"images","labels":["person","car"],"limit":0}'
```

Replace `BATCH_ID` with the **full ID starting with `batch-`** from the top-level
`result` of this last response. The export command returns the output path in `directory`.

```bash
sam3_label export '{"result":"BATCH_ID","format":"coco"}'
```

[Correct an object](docs/AGENT_LABELING.md#한-객체-보정) · [Include edits and choose a YOLO format](docs/AGENT_LABELING.md#전체-실행과-내보내기)

## Send one image to the REST API

You can upload an image and a prompt directly to the same server. Run this from a project containing `images/01.jpg`.

```bash
curl -fsS http://127.0.0.1:8000/v1/images/segmentations \
  -F 'image=@images/01.jpg;type=image/jpeg' \
  -F 'request_json={"mode":"concept","text":"person"}'
```

The response lists scores, boxes, and RLE masks in `items[0].candidates`.
Add `-o result.json` to the curl command to save the response locally.
To enable video tracking alongside image labeling, add
`-e SAM3_SERVICE_MODE=all` before the image name in the Docker command.

[Swagger UI](http://127.0.0.1:8000/docs) · [Image and video API examples](docs/API_USAGE.md)

## Asynchronous inference

Submit single images, image batches, or video propagation as background jobs.
Insert `async/` after `/v1/` in the corresponding POST path and use the same inputs.
Once the upload and request validation finish, the server returns HTTP `202` and a `job_id`.
Use the `Location` response header to poll the job at `/v1/jobs/{job_id}`.

```bash
curl -fsS http://127.0.0.1:8000/v1/async/images/segmentations \
  -F 'image=@images/01.jpg;type=image/jpeg' \
  -F 'request_json={"mode":"concept","text":"person"}'
curl -fsS http://127.0.0.1:8000/v1/jobs/JOB_ID
curl -fsS http://127.0.0.1:8000/v1/jobs/JOB_ID/result
```

Replace `JOB_ID` with the returned ID. Fetch the result when the status is `succeeded`.
After saving it, free the slot with `DELETE /v1/jobs/{job_id}`. By default the server holds
eight jobs including finished jobs. Results expire 15 minutes after completion or on restart.

Send a unique `Idempotency-Key` header with the first submission. If the connection drops,
retry with the same key and inputs to retrieve the original `job_id` while the job is retained.
Synchronous requests can run between images in a batch.
See [concurrency and recovery settings](docs/CONTAINER.md#비동기-작업-한도) for timeouts and retries.

[Batch and video examples, polling, cancellation, and download](docs/API_USAGE.md#비동기-추론-작업)

## Stop and restart the server

Use `docker stop sam3-api` and `docker start sam3-api`. Restarting clears GPU sessions.
Each project's `sam3-output/` directory remains available on the client.

## Build the Docker image

Use `uvx` and an account with access to [facebook/sam3.1](https://huggingface.co/facebook/sam3.1).
From the repository root, download the checkpoint (about 3.50 GB) once and build the image.
Skip the first line if already signed in.

```bash
uvx hf auth login
uvx hf download facebook/sam3.1 sam3.1_multiplex.pt \
  --revision daa63191845a41281374e725f4c9e51c7a824460 \
  --local-dir huggingface_facebook_sam3
docker build -t sam3-api:3.1 .
```

The image includes the weights and tokenizer. [Start the inference service](#start-the-container).

[Docker Compose and operations](docs/CONTAINER.md) · [Development checks](docs/CONTAINER.md#개발용-검사) · [Model architecture](docs/MODEL_ARCHITECTURE.md) · [Model files and hashes](models.lock.json) · [SAM License](huggingface_facebook_sam3/LICENSE)
