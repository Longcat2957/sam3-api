"""Subprocess-free CLI tests for stable output and exit-code contracts."""

from __future__ import annotations

import json
from pathlib import Path

from sam3_api.cli import EXIT_ASSET, EXIT_CUDA, EXIT_OK, EXIT_USAGE, main


def test_no_command_is_a_usage_error(capsys: object) -> None:
    """CLI help is written to stderr and has a predictable nonzero outcome."""
    del capsys
    assert main([]) == EXIT_USAGE


def test_doctor_reports_assets_without_deserializing_checkpoint(capsys: object) -> None:
    """Approved local assets create a machine-readable diagnostic record."""
    project_root = Path(__file__).resolve().parents[2]

    exit_code = main(
        [
            "doctor",
            "--asset-lock",
            str(project_root / "models.lock.json"),
            "--model-directory",
            str(project_root / "huggingface_facebook_sam3"),
            "--skip-hash",
        ]
    )

    captured = capsys.readouterr()  # type: ignore[attr-defined]
    payload = json.loads(captured.out)
    assert exit_code == EXIT_OK
    assert payload["assets"]["hashes_verified"] is False
    assert [asset["path"] for asset in payload["assets"]["files"]] == [
        "sam3.pt",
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
    monkeypatch: object, capsys: object
) -> None:
    """GPU hosts can make CUDA visibility a strict startup prerequisite."""
    from sam3_api import cli

    monkeypatch.setattr(cli, "_cuda_diagnostics", lambda: {"available": False})  # type: ignore[attr-defined]
    project_root = Path(__file__).resolve().parents[2]
    exit_code = main(
        [
            "doctor",
            "--asset-lock",
            str(project_root / "models.lock.json"),
            "--model-directory",
            str(project_root / "huggingface_facebook_sam3"),
            "--skip-hash",
            "--require-cuda",
        ]
    )

    captured = capsys.readouterr()  # type: ignore[attr-defined]
    assert exit_code == EXIT_CUDA
    assert json.loads(captured.out)["status"] == "cuda_unavailable"
