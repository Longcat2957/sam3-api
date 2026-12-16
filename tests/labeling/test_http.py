"""Test the actual /mcp HTTP boundary and optionally a GPU-enabled Docker image."""

import asyncio
import json
import os
import subprocess
import time
from contextlib import asynccontextmanager
from pathlib import Path

import httpx2
import pytest
from mcp import Client
from PIL import Image, ImageDraw

from sam3_api import main
from sam3_api.labeling.server import INSTRUCTIONS

HEADERS = {"Accept": "application/json, text/event-stream"}


@pytest.mark.parametrize("mode", ["image", "all", "video"])
def test_mcp_profile_and_instructions(monkeypatch, tmp_path: Path, mode: str) -> None:
    """Check initialization and tool discovery before GPU readiness, including host filtering."""

    @asynccontextmanager
    async def no_model(app):
        yield

    monkeypatch.setenv("SAM3_SERVICE_MODE", mode)
    monkeypatch.setenv("SAM3_WORKSPACE", str(tmp_path))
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
            assert response.json()["result"]["instructions"] == INSTRUCTIONS
            assert len(INSTRUCTIONS) <= 512
            tools = (await client.post("/mcp", json=rpc("tools/list"))).json()["result"]["tools"]
            assert {t["name"] for t in tools} == {
                "sam3_status",
                "sam3_segment",
                "sam3_refine",
                "sam3_visualize",
                "sam3_batch",
                "sam3_export",
            }
            for tool in tools:
                assert "{" in tool["description"]
                assert tool["inputSchema"]["additionalProperties"] is False
                assert "$defs" not in tool["inputSchema"]

            async def call(name, **arguments):
                body = rpc("tools/call", name=name, arguments=arguments)
                return (await client.post("/mcp", json=body)).json()["result"]

            status = await call("sam3_status", folder=".")
            assert not status["structuredContent"]["ready"]
            assert status["structuredContent"]["images"] == 0
            typo = await call("sam3_batch", folder=".", labels=["car"], limt=5)
            assert typo["isError"] and "limit" in typo["content"][0]["text"]
            bad = await call("sam3_export", result="../../other")
            assert bad["isError"] and "result ID" in bad["content"][0]["text"]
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
    """Run all six tools over loopback with only a dataset mounted on the host."""
    gpu = os.environ.get("SAM3_TEST_GPU", "0")
    container = subprocess.check_output(
        [
            "docker",
            "run",
            "-d",
            "--rm",
            "--pull=never",
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "-p",
            "127.0.0.1::8000",
            "--gpus",
            f"device={gpu}",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--tmpfs",
            f"/tmp/sam3-api:mode=0700,uid={os.getuid()},gid={os.getgid()},size=8g",
            "--mount",
            f"type=bind,src={tmp_path},dst=/data",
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
        _exercise_labeling(tmp_path, Client(url + "/mcp"))
        assert not (tmp_path / ".codex").exists() and not (tmp_path / ".agents").exists()
        cli = ["docker", "exec", container, "sam3-label"]
        assert len(json.loads(subprocess.check_output([*cli, "tools"]))) == 6
        typo = subprocess.run(
            [*cli, "batch", '{"folder":".","labels":["dog"],"limt":5}'],
            capture_output=True,
            check=False,
        )
        assert typo.returncode == 1 and not typo.stdout
        assert "limit" in json.loads(typo.stderr)["error"]
        assert (tmp_path / "sam3-output").stat().st_uid == os.getuid()
        assert list((tmp_path / "sam3-output").glob("*.jpg"))
    finally:
        subprocess.run(["docker", "stop", "-t", "45", container], check=False)
