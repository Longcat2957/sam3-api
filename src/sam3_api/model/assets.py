"""Offline validation of the exact model assets shipped with the service.

The service intentionally does not ask Hugging Face (or any other remote
registry) for a checkpoint at runtime.  ``models.lock.json`` is therefore an
input contract, not merely build metadata: this module validates its listed
files by path, byte count, and SHA-256 before a model builder consumes them.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Self

from sam3_api.constants import DEFAULT_CHECKPOINT_FILENAME, LEGACY_CHECKPOINT_FILENAME

_LOCK_SCHEMA_VERSION = 1
_SHA256_PATTERN = re.compile(r"[0-9a-fA-F]{64}\Z")
_HASH_CHUNK_BYTES = 1024 * 1024


class ModelAssetError(ValueError):
    """Raised when a local asset manifest or its model directory is invalid."""


@dataclass(frozen=True, slots=True)
class ModelAsset:
    """One runtime file whose content is pinned by ``models.lock.json``.

    Attributes:
        relative_path: POSIX-relative path below the configured model directory.
        byte_count: Exact required file size.
        sha256: Lowercase SHA-256 digest of the complete file content.
        purpose: Human-readable reason the runtime needs the file.
    """

    relative_path: PurePosixPath
    byte_count: int
    sha256: str
    purpose: str


@dataclass(frozen=True, slots=True)
class ValidatedModelAsset:
    """A manifest entry paired with the safe, locally resolved file path."""

    specification: ModelAsset
    path: Path


@dataclass(frozen=True, slots=True)
class ValidatedModelAssets:
    """Validated local runtime files returned without loading checkpoint tensors.

    The checkpoint is only ever streamed for hashing; this object never calls
    ``torch.load``.  Builders can use :meth:`path_for` to obtain an already
    validated file path.
    """

    model_directory: Path
    manifest_path: Path
    files: tuple[ValidatedModelAsset, ...]

    def path_for(self, relative_path: str | PurePosixPath) -> Path:
        """Return the validated path for a manifest-relative file name.

        Raises:
            ModelAssetError: If the caller asks for a file that was not part of
                this validation result.
        """
        requested = _parse_relative_path(relative_path)
        for file in self.files:
            if file.specification.relative_path == requested:
                return file.path
        raise ModelAssetError(f"asset was not validated: {requested.as_posix()}")


@dataclass(frozen=True, slots=True)
class ModelAssetManifest:
    """Parsed and schema-checked version of the repository asset lock file.

    Only one native checkpoint is required. The legacy digest is used only
    when the caller explicitly selects the original SAM 3 graph.
    """

    lock_path: Path
    model_directory_name: PurePosixPath
    runtime_files: tuple[ModelAsset, ...]

    @classmethod
    def load(cls, lock_path: Path, *, checkpoint_filename: str | None = None) -> Self:
        """Read and validate a version-1 ``models.lock.json`` file.

        Args:
            lock_path: Explicit path to the lock file copied with the service.
            checkpoint_filename: Select the corresponding pinned native checkpoint.

        Raises:
            ModelAssetError: If the file cannot be read or violates the narrow
                manifest schema required by this runtime.
        """
        resolved_lock_path = lock_path.resolve()
        try:
            raw_document = json.loads(resolved_lock_path.read_text(encoding="utf-8"))
        except OSError as error:
            raise ModelAssetError(f"cannot read model asset lock: {resolved_lock_path}") from error
        except json.JSONDecodeError as error:
            message = f"invalid JSON in model asset lock: {resolved_lock_path}"
            raise ModelAssetError(message) from error

        document = _require_mapping(raw_document, "root")
        schema_version = document.get("schema_version")
        if type(schema_version) is not int or schema_version != _LOCK_SCHEMA_VERSION:
            raise ModelAssetError(
                f"unsupported models.lock.json schema_version: {schema_version!r}; "
                f"expected {_LOCK_SCHEMA_VERSION}"
            )

        source = _require_mapping(document.get("model_source"), "model_source")
        directory_name = _parse_relative_path(
            _require_string(source.get("local_directory"), "model_source.local_directory")
        )

        raw_runtime_files = document.get("runtime_files")
        if not isinstance(raw_runtime_files, list) or not raw_runtime_files:
            raise ModelAssetError("runtime_files must be a non-empty JSON array")
        if checkpoint_filename == LEGACY_CHECKPOINT_FILENAME:
            legacy = _require_mapping(document.get("legacy_checkpoint"), "legacy_checkpoint")
            raw_runtime_files = [
                legacy
                if _require_mapping(item, "runtime file").get("path") == DEFAULT_CHECKPOINT_FILENAME
                else item
                for item in raw_runtime_files
            ]

        parsed_files: list[ModelAsset] = []
        known_paths: set[PurePosixPath] = set()
        for index, raw_file in enumerate(raw_runtime_files):
            file_mapping = _require_mapping(raw_file, f"runtime_files[{index}]")
            relative_path = _parse_relative_path(
                _require_string(file_mapping.get("path"), f"runtime_files[{index}].path")
            )
            if relative_path in known_paths:
                raise ModelAssetError(
                    f"runtime_files contains duplicate path: {relative_path.as_posix()}"
                )
            known_paths.add(relative_path)

            byte_count = file_mapping.get("bytes")
            if type(byte_count) is not int or byte_count < 0:
                raise ModelAssetError(
                    f"runtime_files[{index}].bytes must be a non-negative integer"
                )

            digest = _require_string(file_mapping.get("sha256"), f"runtime_files[{index}].sha256")
            if _SHA256_PATTERN.fullmatch(digest) is None:
                raise ModelAssetError(
                    f"runtime_files[{index}].sha256 must be a 64-digit hex digest"
                )

            purpose = _require_string(
                file_mapping.get("purpose"), f"runtime_files[{index}].purpose"
            )
            parsed_files.append(
                ModelAsset(
                    relative_path=relative_path,
                    byte_count=byte_count,
                    sha256=digest.lower(),
                    purpose=purpose,
                )
            )

        if (
            checkpoint_filename is not None
            and PurePosixPath(checkpoint_filename) not in known_paths
        ):
            raise ModelAssetError(
                f"checkpoint is not listed in models.lock.json: {checkpoint_filename}"
            )
        return cls(
            lock_path=resolved_lock_path,
            model_directory_name=directory_name,
            runtime_files=tuple(parsed_files),
        )

    def validate_directory(
        self,
        model_directory: Path,
        *,
        required_paths: Iterable[str | PurePosixPath] | None = None,
        verify_hashes: bool = True,
    ) -> ValidatedModelAssets:
        """Validate required local files without deserializing the checkpoint.

        Args:
            model_directory: Directory that contains the lock-listed assets.
            required_paths: Optional subset of lock-relative paths.  ``None``
                validates every runtime file, which is the production-safe mode.
            verify_hashes: Stream SHA-256 verification after the byte-count
                check.  Set this to ``False`` only for a narrow metadata probe
                such as a non-loading readiness diagnostic.

        Returns:
            Safe resolved paths for all successfully validated requested files.

        Raises:
            ModelAssetError: If a file is missing, escapes the model directory,
                has unexpected metadata/content, or is not listed in the lock.
        """
        root = model_directory.resolve()
        if not root.is_dir():
            raise ModelAssetError(f"model directory does not exist or is not a directory: {root}")

        requested_files = self._select_files(required_paths)
        validated_files: list[ValidatedModelAsset] = []
        for specification in requested_files:
            candidate = root.joinpath(*specification.relative_path.parts)
            try:
                resolved_candidate = candidate.resolve(strict=True)
            except OSError as error:
                raise ModelAssetError(
                    f"required model asset is missing: {specification.relative_path.as_posix()}"
                ) from error

            if not _is_within(resolved_candidate, root):
                raise ModelAssetError(
                    "model asset resolves outside the model directory: "
                    f"{specification.relative_path.as_posix()}"
                )
            if not resolved_candidate.is_file():
                raise ModelAssetError(
                    "required model asset is not a regular file: "
                    f"{specification.relative_path.as_posix()}"
                )

            try:
                actual_size = resolved_candidate.stat().st_size
            except OSError as error:
                raise ModelAssetError(
                    f"cannot inspect model asset: {specification.relative_path.as_posix()}"
                ) from error
            if actual_size != specification.byte_count:
                raise ModelAssetError(
                    f"model asset size mismatch for {specification.relative_path.as_posix()}: "
                    f"expected {specification.byte_count}, got {actual_size}"
                )

            if verify_hashes:
                actual_digest = _sha256_file(resolved_candidate)
                if actual_digest != specification.sha256:
                    raise ModelAssetError(
                        f"model asset SHA-256 mismatch for {specification.relative_path.as_posix()}"
                    )
            validated_files.append(ValidatedModelAsset(specification, resolved_candidate))

        return ValidatedModelAssets(
            model_directory=root,
            manifest_path=self.lock_path,
            files=tuple(validated_files),
        )

    def _select_files(
        self, required_paths: Iterable[str | PurePosixPath] | None
    ) -> tuple[ModelAsset, ...]:
        """Return a deduplicated manifest-preserving selection of runtime files."""
        if required_paths is None:
            return self.runtime_files

        by_path = {asset.relative_path: asset for asset in self.runtime_files}
        requested: list[ModelAsset] = []
        seen: set[PurePosixPath] = set()
        for raw_path in required_paths:
            relative_path = _parse_relative_path(raw_path)
            if relative_path in seen:
                continue
            seen.add(relative_path)
            try:
                requested.append(by_path[relative_path])
            except KeyError as error:
                raise ModelAssetError(
                    f"requested asset is not listed in models.lock.json: {relative_path.as_posix()}"
                ) from error
        return tuple(requested)


def load_model_asset_manifest(lock_path: Path) -> ModelAssetManifest:
    """Load the explicit offline asset contract from ``models.lock.json``."""
    return ModelAssetManifest.load(lock_path)


def _require_mapping(value: Any, field_name: str) -> Mapping[str, Any]:
    """Require a JSON object with string keys and preserve its values as ``Any``."""
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise ModelAssetError(f"{field_name} must be a JSON object")
    return value


def _require_string(value: Any, field_name: str) -> str:
    """Require a non-empty JSON string field."""
    if not isinstance(value, str) or not value:
        raise ModelAssetError(f"{field_name} must be a non-empty string")
    return value


def _parse_relative_path(raw_path: str | PurePosixPath) -> PurePosixPath:
    """Parse a portable, non-escaping manifest-relative path."""
    raw_value = raw_path.as_posix() if isinstance(raw_path, PurePosixPath) else raw_path
    if not isinstance(raw_value, str) or not raw_value:
        raise ModelAssetError("asset path must be a non-empty POSIX-relative string")
    if "\\" in raw_value:
        raise ModelAssetError(f"asset path must use POSIX separators: {raw_value!r}")

    parsed = PurePosixPath(raw_value)
    if (
        parsed.is_absolute()
        or parsed == PurePosixPath(".")
        or ".." in parsed.parts
        or parsed.as_posix() != raw_value
    ):
        raise ModelAssetError(f"asset path must stay below the model directory: {raw_value!r}")
    return parsed


def _is_within(candidate: Path, root: Path) -> bool:
    """Return whether a fully resolved candidate remains below a resolved root."""
    try:
        candidate.relative_to(root)
    except ValueError:
        return False
    return True


def _sha256_file(path: Path) -> str:
    """Stream a file into SHA-256 without deserializing it into model objects."""
    digest = hashlib.sha256()
    try:
        with path.open("rb") as asset_file:
            while chunk := asset_file.read(_HASH_CHUNK_BYTES):
                digest.update(chunk)
    except OSError as error:
        raise ModelAssetError(f"cannot hash model asset: {path}") from error
    return digest.hexdigest()
