# SAM 3 API

> English: [README.en.md](README.en.md)

SAM 3.1 이미지·비디오 추론을 위한 무인증 GPU 마이크로서비스입니다. FastAPI와
동일 코어를 쓰는 CLI를 제공하며, 고정한 upstream 구현을 필요한 추론 경로만
재구성했습니다. 런타임에 공식 `sam3` 패키지나 Hugging Face 다운로드를 사용하지
않습니다.

## Docker와 HTTP MCP

`sam3-api:3.1` 이미지 하나에 가중치, REST API, HTTP MCP 서버와 라벨링 도구가 들어 있습니다.
NVIDIA GPU를 사용할 수 있는 Docker 환경에서 데이터셋 폴더로 이동한 뒤 실행하세요.
호스트에 Python이나 uv를 설치할 필요가 없습니다.

```bash
docker run -d --name sam3-api --gpus device=0 \
  --user "$(id -u):$(id -g)" -p 127.0.0.1:8000:8000 \
  --mount "type=bind,src=$PWD,dst=/data" sam3-api:3.1
codex mcp add sam3 --url http://127.0.0.1:8000/mcp
```

Codex 사용자별로 한 번 등록한 뒤 새 세션에서 요청하세요.

> SAM3로 마운트한 데이터셋의 person과 car를 5장만 라벨링하고 첫 결과를 보여 줘.

다른 클라이언트도 Streamable HTTP 주소 `http://127.0.0.1:8000/mcp`를 사용합니다.
서버가 연결할 때 사용 지침을 보내고 도구별 입력 예시를 제공합니다. 프로젝트 설정이나
Skill 파일은 만들지 않습니다. 어느 프로젝트에서 호출해도 경로 기준은 컨테이너의
`/data`이며 결과는 호스트의 `sam3-output/`에 남습니다.

첫 추론 전 `curl -i http://127.0.0.1:8000/health/ready`로 준비 상태를 확인하세요.
`image`(기본)와 `all` 모드에서 MCP를 사용할 수 있습니다. 비디오 API도 쓰려면
`-e SAM3_SERVICE_MODE=all`을 추가하세요. REST API만 사용하는 경우에는 마운트를 생략할 수 있습니다.

[라벨링 가이드](docs/AGENT_LABELING.md) · [Docker Compose 및 운영](docs/CONTAINER.md)

## 직접 빌드하는 경우

[facebook/sam3.1](https://huggingface.co/facebook/sam3.1)에서 접근 승인을 받은
계정으로 가중치(약 3.50 GB)를 한 번 받습니다. 이미 인증했다면 로그인은 건너뛰세요.
토크나이저와 라이선스는 이 저장소에 포함되어 있습니다.

```bash
uvx hf auth login
uvx hf download facebook/sam3.1 sam3.1_multiplex.pt \
  --revision daa63191845a41281374e725f4c9e51c7a824460 \
  --local-dir huggingface_facebook_sam3
docker build -t sam3-api:3.1 .
```

## HTTP 사용 예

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

## 개발용 검사

소스 코드 검사는 아래 명령으로 실행합니다. 마지막 명령은 가중치와 GPU를 사용하는
이미지·비디오 테스트이며, 실제 MP4 테스트에는 FFmpeg도 필요합니다.

```bash
uv run pytest
uv run ruff check .
uv run mypy src
SAM3_RUN_GPU_PARITY=1 uv run pytest tests/gpu
```

[API 사용법](docs/API_USAGE.md) · [컨테이너](docs/CONTAINER.md) ·
[모델 구조](docs/MODEL_ARCHITECTURE.md)
