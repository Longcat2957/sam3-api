# SAM 3 API

[한국어](README.md) · [Codex](#label-images-with-codex) · [CLI](#label-images-from-the-terminal) · [REST API](#send-one-image-to-the-rest-api) · [Build](#build-the-docker-image)

Give **SAM 3.1** a folder of images and the names of the objects you want to find.
Preview the masks over the original images, correct individual objects, and export
annotations in **COCO or YOLO** format.

This walkthrough labels people and cars in `images/`. Review five images first,
then process the entire folder with the same settings. You can ask Codex to run
the workflow or use the [six labeling tools](#label-images-from-the-terminal) from the terminal.

## Start the container

You need Docker with access to an NVIDIA GPU and a local copy of `sam3-api:3.1`.
If you don't have the image, [build it first](#build-the-docker-image). The image
includes the weights, so you can run it without installing Python or signing in to Hugging Face.

The examples use Linux or WSL. Start in **the parent directory of `images/`**.

```text
dataset/
└── images/
    ├── 01.jpg
    ├── 02.jpg
    └── ...
```

Replace `/path/to/dataset` with your dataset directory. Change `device=0` to select
a different GPU. The service has no authentication, so bind the port to localhost.

```bash
cd /path/to/dataset
docker run -d --rm --name sam3-api --pull=never --gpus device=0 \
  --user "$(id -u):$(id -g)" -p 127.0.0.1:8000:8000 \
  --mount "type=bind,src=$PWD,dst=/data" sam3-api:3.1
```

Wait for **HTTP 200**. If the connection fails during startup or you get `503`,
give the model time to load and run the check again.

```bash
curl -i http://127.0.0.1:8000/health/ready
```

Every MCP client shares the same mount. The container sees `dataset/` as `/data`,
so `images/01.jpg` refers to `dataset/images/01.jpg` even if you open another
project in Codex. If files are missing, [check the mount and write permissions](docs/AGENT_LABELING.md#데이터셋과-경로-확인).

## Label images with Codex

### 1. Connect to the MCP server

Register the URL once per Codex user on the machine running Docker.

```bash
codex mcp add sam3 --url http://127.0.0.1:8000/mcp
codex mcp get sam3
```

Check for `enabled: true` and the URL above, then **open a new Codex session**.
The server provides workflow instructions on connection and input examples for
each tool. No separate skill installation or MCP login is required. Other MCP
clients can use **Streamable HTTP** with the same URL. For a model that supports
function calling, see [how to retrieve the tool definitions](docs/AGENT_LABELING.md#함수-호출을-지원하는-모델-연결).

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

The service reuses results when the input files and settings match.
If you only need bounding boxes, ask for **YOLO Detection** instead of COCO.

## Find the output files

All results stay in `dataset/sam3-output/` on the host. The original images stay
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

Use `sam3-label` inside the running container to call the same six MCP tools.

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
docker exec sam3-api sam3-label status '{"folder":"images"}'
docker exec sam3-api sam3-label batch '{"folder":"images","labels":["person","car"],"limit":5}'
```

Find `sample[0].result` in the second response. Replace `IM_ID` below with the
**full ID starting with `im-`**.

```bash
docker exec sam3-api sam3-label visualize '{"result":"IM_ID"}'
```

Open the JPEG at the returned `preview` path. To **process the whole folder**,
set `limit` to `0` or omit it.

```bash
docker exec sam3-api sam3-label batch '{"folder":"images","labels":["person","car"],"limit":0}'
```

Replace `BATCH_ID` with the **full ID starting with `batch-`** from the top-level
`result` of this last response. The export command returns the output path in `directory`.

```bash
docker exec sam3-api sam3-label export '{"result":"BATCH_ID","format":"coco"}'
```

[Correct an object](docs/AGENT_LABELING.md#한-객체-보정) · [Include edits and choose a YOLO format](docs/AGENT_LABELING.md#전체-실행과-내보내기)

## Send one image to the REST API

You can upload an image and a prompt directly to the same server. Run this example from `dataset/`.

```bash
curl -fsS http://127.0.0.1:8000/v1/images/segmentations \
  -F 'image=@images/01.jpg;type=image/jpeg' \
  -F 'request_json={"mode":"concept","text":"person"}'
```

The response lists scores, boxes, and RLE masks in `items[0].candidates`.
This request writes no files to `sam3-output/`. You can omit `--mount` for
REST-only use. To enable video tracking alongside image labeling, add
`-e SAM3_SERVICE_MODE=all` before the image name in the Docker command.

[Swagger UI](http://127.0.0.1:8000/docs) · [Image and video API examples](docs/API_USAGE.md)

## Stop the service or switch datasets

```bash
docker stop sam3-api
```

With `--rm`, Docker removes the container when it stops. The images and outputs
remain on the host. To switch datasets, [start the container](#start-the-container)
from the new directory. If the URL stays the same, Codex can reuse the existing registration.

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

The image includes the weights and tokenizer. [Start it from your dataset directory](#start-the-container).

[Docker Compose and operations](docs/CONTAINER.md) · [Development checks](docs/CONTAINER.md#개발용-검사) · [Model architecture](docs/MODEL_ARCHITECTURE.md) · [Model files and hashes](models.lock.json) · [SAM License](huggingface_facebook_sam3/LICENSE)
