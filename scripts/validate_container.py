#!/usr/bin/env python3
"""Statically validate the offline SAM 3 container packaging contract.

This check intentionally does not build an image or deserialize ``sam3.1_multiplex.pt``.
It makes the security-sensitive relationship between the model lock, Docker
allowlist, Docker ignore rules, and Compose hardening reviewable in CI.  Pass
``--verify-source-hashes`` before a release to stream-hash the local artifacts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

_HASH_CHUNK_BYTES = 1024 * 1024
_MODEL_DIRECTORY = "huggingface_facebook_sam3"
_NATIVE_RUNTIME_FILES = ("sam3.1_multiplex.pt", "merges.txt", "vocab.json", "LICENSE")
_TRANSFORMERS_ONLY_FILES = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "processor_config.json",
)


class ContainerContractError(ValueError):
    """Raised when a local container input violates its offline contract."""


def main(argv: Sequence[str] | None = None) -> int:
    """Validate static packaging, optional source sizes, and optional SHA-256 hashes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="repository root (default: directory above this script)",
    )
    parser.add_argument(
        "--check-source-assets",
        action="store_true",
        help="also check that local runtime assets exist with lock-pinned sizes",
    )
    parser.add_argument(
        "--verify-source-hashes",
        action="store_true",
        help="also stream SHA-256 every local runtime asset (includes sam3.1_multiplex.pt)",
    )
    arguments = parser.parse_args(argv)
    root = arguments.root.resolve()

    try:
        manifest = _read_manifest(root / "models.lock.json")
        runtime_entries = _validate_manifest(manifest)
        _validate_python_and_torch_lock(root)
        _validate_dockerfile(root / "Dockerfile")
        _validate_dockerignore(root / ".dockerignore")
        _validate_compose(root / "compose.yaml")
        if arguments.check_source_assets or arguments.verify_source_hashes:
            _validate_source_assets(
                root,
                runtime_entries,
                verify_hashes=arguments.verify_source_hashes,
            )
    except (ContainerContractError, OSError, json.JSONDecodeError) as error:
        print(f"container packaging contract: FAILED: {error}", file=sys.stderr)
        return 1

    source_check = " with source hashes" if arguments.verify_source_hashes else ""
    if arguments.check_source_assets and not arguments.verify_source_hashes:
        source_check = " with source sizes"
    print(f"container packaging contract: OK{source_check}")
    return 0


def _read_manifest(lock_path: Path) -> Mapping[str, object]:
    """Read the only model-artifact authority used by Docker and the service."""
    document = json.loads(lock_path.read_text(encoding="utf-8"))
    if not isinstance(document, Mapping):
        raise ContainerContractError("models.lock.json root must be an object")
    return document


def _validate_manifest(manifest: Mapping[str, object]) -> dict[str, Mapping[str, object]]:
    """Require an exact native allowlist and provenance-only excluded files."""
    raw_runtime_files = manifest.get("runtime_files")
    if not isinstance(raw_runtime_files, list):
        raise ContainerContractError("models.lock.json runtime_files must be an array")

    runtime_entries = _entries_by_path(raw_runtime_files, field="runtime_files")
    if tuple(runtime_entries) != _NATIVE_RUNTIME_FILES:
        expected = ", ".join(_NATIVE_RUNTIME_FILES)
        actual = ", ".join(runtime_entries)
        raise ContainerContractError(f"runtime_files must be exactly [{expected}], got [{actual}]")

    raw_excluded_files = manifest.get("excluded_source_files")
    if not isinstance(raw_excluded_files, list):
        raise ContainerContractError("models.lock.json excluded_source_files must be an array")
    excluded_entries = _entries_by_path(raw_excluded_files, field="excluded_source_files")
    required_excluded = _TRANSFORMERS_ONLY_FILES
    missing = [name for name in required_excluded if name not in excluded_entries]
    if missing:
        raise ContainerContractError(
            "excluded_source_files must retain provenance for: " + ", ".join(missing)
        )
    return runtime_entries


def _validate_python_and_torch_lock(root: Path) -> None:
    """Confirm the Docker environment and lock retain the approved CUDA baseline."""
    python_version = (root / ".python-version").read_text(encoding="utf-8").strip()
    if python_version != "3.12.13":
        raise ContainerContractError(f".python-version must be 3.12.13, got {python_version!r}")

    pyproject = (root / "pyproject.toml").read_text(encoding="utf-8")
    _require_fragments(
        pyproject,
        (
            'requires-python = ">=3.12,<3.13"',
            '"torch==2.10.0"',
            '"torchvision==0.25.0"',
            'torch = { index = "pytorch-cu128" }',
            'torchvision = { index = "pytorch-cu128" }',
            'url = "https://download.pytorch.org/whl/cu128"',
        ),
        label="pyproject.toml",
    )

    lockfile = (root / "uv.lock").read_text(encoding="utf-8")
    _require_fragments(
        lockfile,
        (
            'requires-python = "==3.12.*"',
            'version = "2.10.0+cu128"',
            'version = "0.25.0+cu128"',
            'source = { registry = "https://download.pytorch.org/whl/cu128" }',
        ),
        label="uv.lock",
    )


def _entries_by_path(
    entries: list[object],
    *,
    field: str,
) -> dict[str, Mapping[str, object]]:
    """Return lock entries in document order after enforcing safe metadata fields."""
    parsed: dict[str, Mapping[str, object]] = {}
    for index, raw_entry in enumerate(entries):
        if not isinstance(raw_entry, Mapping):
            raise ContainerContractError(f"{field}[{index}] must be an object")
        path = raw_entry.get("path")
        byte_count = raw_entry.get("bytes")
        digest = raw_entry.get("sha256")
        if not isinstance(path, str) or Path(path).name != path:
            raise ContainerContractError(f"{field}[{index}].path must be a file name")
        if not isinstance(byte_count, int) or byte_count < 0:
            raise ContainerContractError(f"{field}[{index}].bytes must be a non-negative integer")
        if not isinstance(digest, str) or len(digest) != 64:
            raise ContainerContractError(f"{field}[{index}].sha256 must be a SHA-256 digest")
        if path in parsed:
            raise ContainerContractError(f"{field} has duplicate entry: {path}")
        parsed[path] = raw_entry
    return parsed


def _validate_dockerfile(dockerfile_path: Path) -> None:
    """Check that Docker copies only native assets and preserves runtime hardening."""
    dockerfile = dockerfile_path.read_text(encoding="utf-8")
    required_fragments = (
        "ARG PYTHON_VERSION=3.12.13",
        "ARG CUDA_RUNTIME_IMAGE=nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04@sha256:",
        "ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.11.29@sha256:",
        "uv sync --locked --no-dev --no-install-project",
        "uv sync --locked --no-dev --no-editable",
        'uv python install "${PYTHON_VERSION}"',
        "uv pip check --python /app/.venv/bin/python",
        "sam3_api.labeling.cli",
        "ffmpeg",
        "SAM3_MODEL_DIRECTORY=/app/models",
        "USER sam3:sam3",
        '"--workers", "1"',
        "python -m sam3_api.cli doctor",
        "--from=asset-verifier",
    )
    _require_fragments(dockerfile, required_fragments, label="Dockerfile")
    if "SAM3_WORKSPACE" in dockerfile:
        raise ContainerContractError("Inference must not depend on a dataset workspace")
    if "model.safetensors" in dockerfile:
        raise ContainerContractError("Dockerfile must not copy or reference model.safetensors")

    model_copy_lines = [
        line.strip() for line in dockerfile.splitlines() if "huggingface_facebook_sam3/" in line
    ]
    expected_copies = {
        f"COPY --chmod=0444 {_MODEL_DIRECTORY}/{name}" for name in _NATIVE_RUNTIME_FILES
    }
    actual_copies = {
        line.rsplit(" /opt/sam3-assets/model/", maxsplit=1)[0] for line in model_copy_lines
    }
    if actual_copies != expected_copies:
        raise ContainerContractError(
            "Dockerfile must have only explicit native-model COPY lines; got: "
            + ", ".join(model_copy_lines)
        )


def _validate_dockerignore(dockerignore_path: Path) -> None:
    """Check deny-by-default model context rules and the native allowlist."""
    dockerignore = dockerignore_path.read_text(encoding="utf-8")
    required_fragments = (
        "data/",
        "sam3-output/",
        f"{_MODEL_DIRECTORY}/*",
        f"{_MODEL_DIRECTORY}/model.safetensors",
        *(f"!{_MODEL_DIRECTORY}/{name}" for name in _NATIVE_RUNTIME_FILES),
    )
    _require_fragments(dockerignore, required_fragments, label=".dockerignore")


def _validate_compose(compose_path: Path) -> None:
    """Check the example keeps GPU ownership, restart, and scratch controls visible."""
    compose = compose_path.read_text(encoding="utf-8")
    required_fragments = (
        "127.0.0.1:8000:8000",
        "gpus:",
        "driver: nvidia",
        "count: 1",
        "capabilities: [gpu]",
        "restart: unless-stopped",
        "read_only: true",
        "/tmp/sam3-api",
        "no-new-privileges:true",
        "cap_drop:",
        "- ALL",
        "/health/live",
    )
    _require_fragments(compose, required_fragments, label="compose.yaml")
    if "SAM3_DATA_DIR" in compose or "target: /data" in compose:
        raise ContainerContractError("Compose must start without a dataset mount")


def _require_fragments(document: str, fragments: Sequence[str], *, label: str) -> None:
    """Raise a concise error when an expected static security control is absent."""
    missing = [fragment for fragment in fragments if fragment not in document]
    if missing:
        raise ContainerContractError(f"{label} is missing: {', '.join(missing)}")


def _validate_source_assets(
    root: Path,
    entries: Mapping[str, Mapping[str, object]],
    *,
    verify_hashes: bool,
) -> None:
    """Check local file sizes and optionally stream their lock-pinned SHA-256 digests."""
    model_directory = root / _MODEL_DIRECTORY
    for name in _NATIVE_RUNTIME_FILES:
        entry = entries[name]
        asset_path = model_directory / name
        expected_size = entry["bytes"]
        expected_digest = entry["sha256"]
        if not asset_path.is_file():
            raise ContainerContractError(f"missing local model asset: {asset_path}")
        actual_size = asset_path.stat().st_size
        if actual_size != expected_size:
            raise ContainerContractError(
                f"size mismatch for {name}: expected {expected_size}, got {actual_size}"
            )
        if verify_hashes:
            actual_digest = _sha256_file(asset_path)
            if actual_digest != expected_digest:
                raise ContainerContractError(f"SHA-256 mismatch for {name}")


def _sha256_file(path: Path) -> str:
    """Stream a file without deserializing its checkpoint tensors into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(_HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
