"""Subprocess-free CLI tests for stable output and exit-code contracts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sam3_api.cli import EXIT_ASSET, EXIT_CUDA, EXIT_OK, EXIT_USAGE, main


@pytest.fixture
def doctor_args(tmp_path: Path) -> list[str]:
    """Use the real asset names and small local stand-ins on unauthenticated CI."""
    project_root = Path(__file__).resolve().parents[2]
    lock = json.loads((project_root / "models.lock.json").read_text())
    for item in lock["runtime_files"]:
        (tmp_path / item["path"]).write_bytes(b"fixture")
        item["bytes"] = len(b"fixture")
    manifest = tmp_path / "models.lock.json"
    manifest.write_text(json.dumps(lock))
    return [
        "doctor",
        "--asset-lock",
        str(manifest),
        "--model-directory",
        str(tmp_path),
        "--skip-hash",
    ]


def test_no_command_is_a_usage_error(capsys: object) -> None:
    """CLI help is written to stderr and has a predictable nonzero outcome."""
    del capsys
    assert main([]) == EXIT_USAGE


def test_doctor_reports_assets_without_deserializing_checkpoint(
    capsys: object, doctor_args: list[str]
) -> None:
    """Approved local assets create a machine-readable diagnostic record."""
    exit_code = main(doctor_args)

    captured = capsys.readouterr()  # type: ignore[attr-defined]
    payload = json.loads(captured.out)
    assert exit_code == EXIT_OK
    assert payload["assets"]["hashes_verified"] is False
    assert [asset["path"] for asset in payload["assets"]["files"]] == [
        "sam3.1_multiplex.pt",
        "merges.txt",
        "vocab.json",
        "LICENSE",
    ]
    assert captured.err == ""


def test_doctor_reports_asset_error_with_contract_exit_code(tmp_path: Path, capsys: object) -> None:
    """Missing input never yields partial JSON that could fool automation."""
    del capsys
    assert main(["doctor", "--asset-lock", str(tmp_path / "missing.json")]) == EXIT_ASSET


def test_require_cuda_uses_cuda_specific_exit_code_when_unavailable(
    monkeypatch: object, capsys: object, doctor_args: list[str]
) -> None:
    """GPU hosts can make CUDA visibility a strict startup prerequisite."""
    from sam3_api import cli

    monkeypatch.setattr(cli, "_cuda_diagnostics", lambda: {"available": False})  # type: ignore[attr-defined]
    exit_code = main([*doctor_args, "--require-cuda"])

    captured = capsys.readouterr()  # type: ignore[attr-defined]
    assert exit_code == EXIT_CUDA
    assert json.loads(captured.out)["status"] == "cuda_unavailable"
