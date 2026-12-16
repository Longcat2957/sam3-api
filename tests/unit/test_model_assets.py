"""Unit coverage for the offline model-asset integrity contract."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from sam3_api.model.assets import ModelAssetError, ModelAssetManifest


def _project_root() -> Path:
    """Return the repository root without depending on the current directory."""
    return Path(__file__).resolve().parents[2]


def _write_manifest(
    directory: Path,
    *,
    relative_path: str = "tokenizer.bin",
    content: bytes = b"native-sam3-assets",
) -> Path:
    """Create a minimal valid lock and its corresponding small test file."""
    asset_path = directory / relative_path
    asset_path.parent.mkdir(parents=True, exist_ok=True)
    asset_path.write_bytes(content)
    manifest = {
        "schema_version": 1,
        "model_source": {"local_directory": "model"},
        "runtime_files": [
            {
                "path": relative_path,
                "bytes": len(content),
                "sha256": hashlib.sha256(content).hexdigest(),
                "purpose": "small test asset",
            }
        ],
    }
    lock_path = directory.parent / "models.lock.json"
    lock_path.write_text(json.dumps(manifest), encoding="utf-8")
    return lock_path


def test_manifest_stream_validates_size_hash_and_requested_file(tmp_path: Path) -> None:
    """A complete requested-file check returns only safe, validated paths."""
    model_directory = tmp_path / "model"
    lock_path = _write_manifest(model_directory)

    manifest = ModelAssetManifest.load(lock_path)
    validated = manifest.validate_directory(model_directory, required_paths=["tokenizer.bin"])

    assert validated.path_for("tokenizer.bin") == model_directory / "tokenizer.bin"
    assert validated.files[0].specification.byte_count == len(b"native-sam3-assets")


def test_manifest_rejects_changed_content_after_its_size_check(tmp_path: Path) -> None:
    """Equal-size content changes cannot bypass SHA-256 verification."""
    model_directory = tmp_path / "model"
    lock_path = _write_manifest(model_directory, content=b"original")
    (model_directory / "tokenizer.bin").write_bytes(b"modified")

    with pytest.raises(ModelAssetError, match="SHA-256 mismatch"):
        ModelAssetManifest.load(lock_path).validate_directory(model_directory)


def test_manifest_rejects_an_unlisted_requested_file(tmp_path: Path) -> None:
    """Callers cannot silently validate a fallback absent from the lock contract."""
    model_directory = tmp_path / "model"
    lock_path = _write_manifest(model_directory)

    with pytest.raises(ModelAssetError, match="not listed"):
        ModelAssetManifest.load(lock_path).validate_directory(
            model_directory, required_paths=["unlisted.pt"]
        )


def test_manifest_rejects_escaping_relative_paths(tmp_path: Path) -> None:
    """The lock parser blocks parent traversal before any model path is opened."""
    lock_path = tmp_path / "models.lock.json"
    lock_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "model_source": {"local_directory": "model"},
                "runtime_files": [
                    {
                        "path": "../sam3.1_multiplex.pt",
                        "bytes": 1,
                        "sha256": "0" * 64,
                        "purpose": "invalid path fixture",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ModelAssetError, match="stay below"):
        ModelAssetManifest.load(lock_path)


def test_manifest_rejects_a_symlink_that_escapes_model_directory(tmp_path: Path) -> None:
    """A valid-looking link cannot make an approved asset resolve elsewhere."""
    model_directory = tmp_path / "model"
    content = b"same bytes, unsafe location"
    lock_path = _write_manifest(model_directory, content=content)
    external_file = tmp_path / "outside.bin"
    external_file.write_bytes(content)
    local_file = model_directory / "tokenizer.bin"
    local_file.unlink()
    local_file.symlink_to(external_file)

    with pytest.raises(ModelAssetError, match="outside the model directory"):
        ModelAssetManifest.load(lock_path).validate_directory(model_directory)


def test_real_lock_can_check_checkpoint_metadata_without_deserializing_it() -> None:
    """The 3.50 GB checkpoint is only stat'ed here, never read or torch-loaded."""
    project_root = _project_root()
    model_directory = project_root / "huggingface_facebook_sam3"
    if not (model_directory / "sam3.1_multiplex.pt").is_file():
        pytest.skip("local SAM 3 assets are not present in this source checkout")

    manifest = ModelAssetManifest.load(project_root / "models.lock.json")
    validated = manifest.validate_directory(
        model_directory,
        required_paths=["sam3.1_multiplex.pt"],
        verify_hashes=False,
    )

    assert validated.path_for("sam3.1_multiplex.pt").stat().st_size == 3_502_755_717


def test_real_lock_hashes_small_local_tokenizer_assets() -> None:
    """The committed lock validates the tokenizer assets used at runtime."""
    project_root = _project_root()
    model_directory = project_root / "huggingface_facebook_sam3"
    if not model_directory.is_dir():
        pytest.skip("local SAM 3 assets are not present in this source checkout")

    manifest = ModelAssetManifest.load(project_root / "models.lock.json")
    validated = manifest.validate_directory(
        model_directory,
        required_paths=["merges.txt", "vocab.json", "LICENSE"],
    )

    assert [file.path.name for file in validated.files] == [
        "merges.txt",
        "vocab.json",
        "LICENSE",
    ]


def test_legacy_checkpoint_is_only_selected_explicitly() -> None:
    """The 3.0 and 3.1 runtime profiles require separate pinned checkpoints."""
    path = _project_root() / "models.lock.json"
    current = ModelAssetManifest.load(path).runtime_files
    legacy = ModelAssetManifest.load(path, checkpoint_filename="sam3.pt").runtime_files
    assert current[0].relative_path.name == "sam3.1_multiplex.pt"
    assert legacy[0].relative_path.name == "sam3.pt"
    assert legacy[0].sha256 != current[0].sha256
    assert legacy[1:] == current[1:]
    with pytest.raises(ModelAssetError, match="not listed"):
        ModelAssetManifest.load(path, checkpoint_filename="sam3-other.pt")
