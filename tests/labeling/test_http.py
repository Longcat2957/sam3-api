"""Test the actual /mcp HTTP boundary and optionally a GPU-enabled Docker image."""

import asyncio
import base64
import json
import os
import subprocess
import time
from contextlib import asynccontextmanager
from pathlib import Path

import httpx2
import pytest
from mcp import Client, StdioServerParameters
from PIL import Image, ImageDraw

from sam3_api import main
from sam3_api.api.mcp import INSTRUCTIONS as HTTP_INSTRUCTIONS
from sam3_api.labeling.server import INSTRUCTIONS

HEADERS = {"Accept": "application/json, text/event-stream"}


@pytest.mark.parametrize("mode", ["image", "all", "video"])
def test_mcp_profile_and_instructions(monkeypatch, tmp_path: Path, mode: str) -> None:
    """Check initialization and tool discovery before GPU readiness, including host filtering."""

    @asynccontextmanager
    async def no_model(app):
        yield

    monkeypatch.setenv("SAM3_SERVICE_MODE", mode)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(main, "native_lifespan", no_model)
    app = main.create_production_app()

    async def exercise():
        async with (
            app.router.lifespan_context(app),
            httpx2.AsyncClient(
                transport=httpx2.ASGITransport(app=app),
                base_url="http://127.0.0.1:8000",
                headers=HEADERS,
                follow_redirects=False,
            ) as client,
        ):

            def rpc(method, **params):
                return {"id": 1, "jsonrpc": "2.0", "method": method, "params": params}

            init = rpc(
                "initialize",
                protocolVersion="2025-06-18",
                capabilities={},
                clientInfo={"name": "test", "version": "1"},
            )
            response = await client.post("/mcp", json=init)
            if mode == "video":
                assert response.status_code == 404
                return
            assert response.status_code == 200
            assert response.json()["result"]["instructions"] == HTTP_INSTRUCTIONS
            assert max(len(HTTP_INSTRUCTIONS), len(INSTRUCTIONS)) <= 512
            tools = (await client.post("/mcp", json=rpc("tools/list"))).json()["result"]["tools"]
            assert {t["name"] for t in tools} == {
                "sam3_status",
                "sam3_segment",
                "sam3_refine",
            }
            for tool in tools:
                assert "{" in tool["description"]
                assert tool["inputSchema"]["additionalProperties"] is False
                assert "$defs" not in tool["inputSchema"]

            async def call(name, **arguments):
                body = rpc("tools/call", name=name, arguments=arguments)
                return (await client.post("/mcp", json=body)).json()["result"]

            status = await call("sam3_status")
            assert not status["structuredContent"]["ready"]
            assert "workspace" not in status["structuredContent"]
            assert (await call("sam3_status", folder="."))["isError"]
            assert (await call("sam3_segment", image="local.jpg", labels=["dog"]))["isError"]
            for value in ("", "images/a.jpg", "https://example.org/img.png"):
                bad = await call("sam3_segment", image_base64=value, labels=["dog"])
                assert bad["isError"]
            for headers, code in [
                ({"Origin": "https://other.example"}, 403),
                ({"Host": "other.example"}, 421),
            ]:
                forbidden = await client.post("/mcp", json=init, headers=headers)
                assert forbidden.status_code == code
            assert (await client.get("/health/live")).status_code == 200

    asyncio.run(exercise())
    assert not list(tmp_path.iterdir())


def _exercise_labeling(tmp_path: Path, connection: Client) -> None:
    for i in range(2):
        image = Image.new("RGB", (128, 96))
        draw = ImageDraw.Draw(image)
        draw.rectangle((12 + i, 20, 41 + i, 49), fill=(240, 60, 20))
        draw.rectangle((76 - i, 44, 114 - i, 77), fill=(20, 190, 220))
        image.save(tmp_path / f"{i}.png")

    async def exercise():
        async with connection as client:

            async def call(name, **params):
                response = await client.call_tool("sam3_" + name, params)
                assert not response.is_error, response.content
                assert '"counts":"' not in response.content[0].text
                return response.structured_content

            assert client.instructions == INSTRUCTIONS
            assert len((await client.list_tools()).tools) == 6
            status = await call("status", folder=".")
            assert status["ready"] and status["images"] == 2
            opts = dict(labels=["red rectangle", "blue rectangle"], threshold=0.2)
            result = await call("segment", image="0.png", **opts)
            assert "mask" not in json.dumps(result)
            red = next(item for item in result["objects"] if item["label"] == "red rectangle")
            edit = await call(
                "refine",
                image="0.png",
                label=red["label"],
                points=[[27, 35, 1]],
                previous=result["result"],
                object_id=red["id"],
            )
            assert edit["count"] == result["count"]
            preview = await client.call_tool("sam3_visualize", {"result": edit["result"]})
            assert preview.content[0].type == "image"
            batch = await call("batch", folder=".", **opts)
            assert batch["processed"] == 2 and batch["cached"] == 1
            for mode in ("coco", "yolo_detection", "yolo_segmentation"):
                output = await call(
                    "export", result=batch["result"], format=mode, edits=[edit["result"]]
                )
                assert output["images"] == 2 and output["objects"] >= 2
                assert (tmp_path / output["directory"]).is_dir()

    asyncio.run(exercise())


@pytest.mark.skipif(not os.getenv("SAM3_TEST_IMAGE"), reason="set SAM3_TEST_IMAGE to a built image")
def test_docker_http_mcp(tmp_path: Path) -> None:
    """Run a mount-free GPU worker, project-local stdio clients and HTTP MCP."""
    gpu = os.environ.get("SAM3_TEST_GPU", "0")
    container = subprocess.check_output(
        [
            "docker",
            "run",
            "-d",
            "--rm",
            "--pull=never",
            "-p",
            "127.0.0.1::8000",
            "--gpus",
            f"device={gpu}",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--tmpfs",
            "/tmp/sam3-api:mode=0700,uid=10001,gid=10001,size=8g",
            "-e",
            "PYTORCH_KERNEL_CACHE_PATH=/tmp/sam3-api",
            os.environ["SAM3_TEST_IMAGE"],
        ],
        text=True,
    ).strip()
    try:
        address = subprocess.check_output(
            ["docker", "port", container, "8000/tcp"], text=True
        ).strip()
        url = f"http://{address}"
        with httpx2.Client(base_url=url, trust_env=False, timeout=3) as http:
            for _ in range(120):
                try:
                    if http.get("/health/ready").status_code == 200:
                        break
                except httpx2.HTTPError:
                    pass
                time.sleep(1)
            else:
                logs = subprocess.check_output(
                    ["docker", "logs", "--tail", "15", container],
                    stderr=subprocess.STDOUT,
                    text=True,
                )
                pytest.fail(logs)
            assert http.get("/v1/runtime").json()["readiness"] == "ready"
        mounts = json.loads(subprocess.check_output(["docker", "inspect", container]))[0]["Mounts"]
        assert all(mount["Type"] != "bind" for mount in mounts)
        cli = [
            "docker",
            "run",
            "--rm",
            "-i",
            "--network",
            "host",
            "--no-healthcheck",
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "-v",
            ".:/work",
            "-w",
            "/work",
            "-e",
            f"SAM3_API_URL={url}",
            "--entrypoint",
            "sam3-label",
            os.environ["SAM3_TEST_IMAGE"],
        ]
        params = StdioServerParameters(command="docker", args=[*cli[1:], "mcp"], cwd=tmp_path)
        _exercise_labeling(tmp_path, Client(params))
        assert not (tmp_path / ".codex").exists() and not (tmp_path / ".agents").exists()
        assert len(json.loads(subprocess.check_output([*cli, "tools"], cwd=tmp_path))) == 6

        async def check_inference():
            encoded = base64.b64encode((tmp_path / "0.png").read_bytes()).decode()
            async with Client(url + "/mcp") as client:
                assert client.instructions == HTTP_INSTRUCTIONS
                response = await client.call_tool(
                    "sam3_segment",
                    {
                        "image_base64": encoded,
                        "labels": ["red rectangle", "blue rectangle"],
                        "threshold": 0.2,
                    },
                )
                assert not response.is_error, response.content
                items = response.structured_content["items"]
                assert len(items) == 2 and items[0]["candidates"][0]["mask"]["counts"]
                edited = await client.call_tool(
                    "sam3_refine", {"image_base64": encoded, "points": [[27, 35, 1]]}
                )
                assert edited.structured_content["candidates"][0]["mask"]["size"] == [96, 128]

        asyncio.run(check_inference())
        other = tmp_path / "other"
        other.mkdir()
        result = subprocess.check_output([*cli, "status", '{"folder":"."}'], cwd=other)
        assert json.loads(result)["images"] == 0
        assert not (other / "sam3-output").exists()
        typo = subprocess.run(
            [*cli, "batch", '{"folder":".","labels":["dog"],"limt":5}'],
            cwd=tmp_path,
            capture_output=True,
            check=False,
        )
        assert typo.returncode == 1 and not typo.stdout
        assert "limit" in json.loads(typo.stderr)["error"]
        assert (tmp_path / "sam3-output").stat().st_uid == os.getuid()
        assert list((tmp_path / "sam3-output").glob("*.jpg"))
    finally:
        subprocess.run(["docker", "stop", "-t", "45", container], check=False)


def test_remote_multilabel_upload_and_session_cleanup() -> None:
    """Send a single generic multipart upload and release the session on remote failure."""
    from sam3_api.errors import ErrorCode, Sam3ApiError
    from sam3_api.labeling.backend import ImageBackend

    requests = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        requests.append((request.method, request.url.path))
        if request.method == "DELETE":
            return httpx2.Response(204)
        if request.url.path.endswith("/sessions"):
            assert b'filename="image"' in request.content
            assert request.content.count(b"original image content") == 1
            return httpx2.Response(
                201,
                json={
                    "session_id": 9,
                    "original_width": 30,
                    "original_height": 20,
                    "created_at": "2026-01-01T00:00:00Z",
                    "expires_at": "2026-01-01T00:01:00Z",
                },
            )
        prompt = json.loads(request.content)
        assert prompt["confidence_threshold"] == 0.4
        if prompt["text"] == "car":
            return httpx2.Response(200, json={"original_width": 30, "original_height": 20})
        assert prompt["text"] == "dog"
        return httpx2.Response(429, json={"error": {"code": "request_rejected", "message": "busy"}})

    with httpx2.Client(base_url="http://worker", transport=httpx2.MockTransport(respond)) as http:
        with pytest.raises(Sam3ApiError, match="busy") as caught:
            ImageBackend(http).concepts(b"original image content", ["car", "dog"], 0.4)
        assert caught.value.code == ErrorCode.REQUEST_REJECTED
    assert requests == [
        ("POST", "/v1/images/sessions"),
        ("POST", "/v1/images/sessions/9/prompts"),
        ("POST", "/v1/images/sessions/9/prompts"),
        ("DELETE", "/v1/images/sessions/9"),
    ]


def test_standalone_http_mcp_rejects_oversized_upload() -> None:
    """Reject over-limit payloads even when padding gives the same encoded length."""
    from sam3_api.api.mcp import _decode_image

    assert _decode_image("YQ==", 1) == b"a"
    for data in ("YWI=", "YWJjZA==", "____", "data:image/png;base64,YQ==", ""):
        with pytest.raises(ValueError):
            _decode_image(data, 1)


def test_local_client_upload_and_offline_export(tmp_path: Path) -> None:
    """The HTTP worker receives image bytes and no paths. Export uses only client files."""
    from sam3_api.labeling.backend import ImageBackend
    from sam3_api.labeling.labeler import Labeler
    from sam3_api.runtime.state import RuntimeState

    state = RuntimeState()
    state.mark_ready()

    async def profile():
        app = main.create_app(runtime_state=state)
        async with httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=app), base_url="http://worker"
        ) as http:
            return (await http.get("/v1/runtime")).json()

    runtime = asyncio.run(profile())
    source = tmp_path / "private-name.png"
    Image.new("RGB", (24, 32)).save(source)
    uploads = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/v1/runtime":
            return httpx2.Response(200, json=runtime)
        assert request.url.path == "/v1/images/segmentations"
        assert source.read_bytes() in request.content
        assert source.name.encode() not in request.content
        assert str(tmp_path).encode() not in request.content
        assert b'"text":"car"' in request.content
        uploads.append(request)
        return httpx2.Response(
            200, json={"items": [{"original_width": 24, "original_height": 32, "candidates": []}]}
        )

    with httpx2.Client(base_url="http://worker", transport=httpx2.MockTransport(respond)) as http:
        labeler = Labeler(tmp_path, ImageBackend(http))
        first = labeler.batch(".", ["car"])
        assert first["empty"] == 1 and first["failed"] == 0
        assert labeler.batch(".", ["car"])["cached"] == 1
        assert len(uploads) == 1

    # No connection remains open here.
    export = labeler.export(first["result"])
    data = json.loads((tmp_path / export["directory"] / "annotations.json").read_text())
    assert data["images"][0]["file_name"] == source.name
    assert labeler.preview(first["sample"][0]["result"]).is_file()
