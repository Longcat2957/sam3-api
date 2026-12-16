"""Safe, explicit native SAM 3 and SAM 3.1 loading and compatibility checks.

The provided SAM 3 checkpoint is a flat tensor mapping with top-level
``detector.`` and ``tracker.`` prefixes.  This module never downloads or
converts a model.  It makes the prefix split and every permitted compatibility
exception visible so a partial/incorrect architecture cannot silently start a
GPU service.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn

type NativeStateDict = dict[str, Tensor]
"""A native SAM 3 checkpoint after its safe tensor-only deserialization."""


class CheckpointLoadError(RuntimeError):
    """Raised when a local native checkpoint cannot satisfy the model contract."""


@dataclass(frozen=True, slots=True)
class NativeCheckpointPartitions:
    """Detector and tracker tensors separated without modifying tensor values."""

    detector: NativeStateDict
    tracker: NativeStateDict

    @property
    def tensor_count(self) -> int:
        """Return the number of tensors in the original flat native state."""
        return len(self.detector) + len(self.tracker)

    @property
    def counts(self) -> CheckpointPartitionCounts:
        """Return lightweight partition metadata without retaining tensors."""
        return CheckpointPartitionCounts(
            detector_tensor_count=len(self.detector),
            tracker_tensor_count=len(self.tracker),
        )


@dataclass(frozen=True, slots=True)
class CheckpointPartitionCounts:
    """Small provenance record retained after checkpoint tensors are released.

    A full :class:`NativeCheckpointPartitions` owns every CPU tensor from the
    multi-gigabyte checkpoint.  Long-lived model services retain this count-only
    record instead, so `/v1/runtime` can describe what was loaded without
    keeping a second copy of the weight file resident in host memory.
    """

    detector_tensor_count: int
    tracker_tensor_count: int

    @property
    def tensor_count(self) -> int:
        """Return the total number of source checkpoint tensors."""
        return self.detector_tensor_count + self.tracker_tensor_count


@dataclass(frozen=True, slots=True)
class StateDictLoadReport:
    """Auditable result of one exact module state-dict load."""

    module_name: str
    loaded_tensor_count: int
    permitted_extra_keys: tuple[str, ...]


def read_native_checkpoint(path: Path) -> NativeStateDict:
    """Read a local checkpoint with PyTorch's tensor-only deserializer.

    ``weights_only=True`` deliberately rejects arbitrary pickled objects.  The
    official SAM 3 file is a direct flat mapping rather than a training wrapper;
    accepting a nested ``model`` key here would hide a changed artifact format.
    """
    try:
        raw_state = torch.load(path, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, ValueError) as error:
        raise CheckpointLoadError(f"cannot read native SAM 3 checkpoint: {path}") from error
    if not isinstance(raw_state, Mapping):
        raise CheckpointLoadError("native SAM 3 checkpoint must be a flat mapping")

    result: NativeStateDict = {}
    for key, value in raw_state.items():
        if not isinstance(key, str) or not isinstance(value, Tensor):
            raise CheckpointLoadError(
                "native SAM 3 checkpoint must map string state keys to tensors only"
            )
        result[key] = value
    if not result:
        raise CheckpointLoadError("native SAM 3 checkpoint contains no tensors")
    return result


def partition_native_checkpoint(state: Mapping[str, Tensor]) -> NativeCheckpointPartitions:
    """Split the flat native state into prefix-stripped detector/tracker mappings."""
    detector = _strip_required_prefix(state, "detector.")
    tracker = _strip_required_prefix(state, "tracker.")
    unrecognized = set(state) - {
        *(f"detector.{key}" for key in detector),
        *(f"tracker.{key}" for key in tracker),
    }
    if unrecognized:
        preview = ", ".join(sorted(unrecognized)[:4])
        raise CheckpointLoadError(f"native checkpoint has unsupported state prefixes: {preview}")
    if not detector or not tracker:
        raise CheckpointLoadError(
            "native checkpoint must contain both detector and tracker tensors"
        )
    return NativeCheckpointPartitions(detector=detector, tracker=tracker)


def split_multiplex_tracker(
    tracker: Mapping[str, Tensor],
) -> tuple[NativeStateDict, NativeStateDict]:
    """Map SAM 3.1's interactive weights separately from its propagation decoder.

    The similarly named `model.sam_mask_decoder` has 16 object slots and
    must stay in the temporal graph. Never share those weights with clicks.
    """
    interactive: NativeStateDict = {}
    propagation: NativeStateDict = {}
    for key, value in tracker.items():
        if key.startswith(
            ("model.interactive_sam_prompt_encoder.", "model.interactive_sam_mask_decoder.")
        ):
            interactive[key.removeprefix("model.interactive_")] = value
        elif key.startswith("model."):
            propagation[key.removeprefix("model.")] = value
        else:
            raise CheckpointLoadError(f"unexpected SAM 3.1 tracker key: {key}")
    if len(interactive) != 148 or len(propagation) != 309:
        raise CheckpointLoadError("SAM 3.1 requires 148 interactive and 309 propagation tensors")
    return interactive, propagation


def load_exact_module_state(
    module: nn.Module,
    state: Mapping[str, Tensor],
    *,
    module_name: str,
    permitted_extra_keys: Sequence[str] = (),
) -> StateDictLoadReport:
    """Load a state mapping only after exact key and tensor-shape validation.

    Args:
        module: Reconstructed module whose attribute names define the checkpoint
            compatibility contract.
        state: Prefix-stripped checkpoint tensor mapping for this module.
        module_name: Safe diagnostic label (never user input).
        permitted_extra_keys: Explicit upstream tensors intentionally not built
            by this execution profile.  They are rejected unless listed exactly.

    Returns:
        A report suitable for `/v1/runtime` diagnostics or startup logs.
    """
    expected = module.state_dict()
    expected_keys = set(expected)
    provided_keys = set(state)
    permitted = set(permitted_extra_keys)
    missing = expected_keys - provided_keys
    unexpected = provided_keys - expected_keys
    unsupported_unexpected = unexpected - permitted
    invalid_permitted = permitted - unexpected
    if invalid_permitted:
        keys = ", ".join(sorted(invalid_permitted)[:4])
        raise CheckpointLoadError(
            f"{module_name}: permitted extra state keys are no longer present: {keys}"
        )
    if missing or unsupported_unexpected:
        details = _format_key_difference(missing, unsupported_unexpected)
        raise CheckpointLoadError(f"{module_name}: incompatible native state dict ({details})")
    for key in expected_keys:
        source = state[key]
        destination = expected[key]
        if source.shape != destination.shape:
            raise CheckpointLoadError(
                f"{module_name}: shape mismatch for {key}: expected {tuple(destination.shape)}, "
                f"got {tuple(source.shape)}"
            )
        if source.dtype != destination.dtype:
            raise CheckpointLoadError(
                f"{module_name}: dtype mismatch for {key}: expected {destination.dtype}, "
                f"got {source.dtype}"
            )
    exact_state = {key: state[key] for key in expected}
    try:
        module.load_state_dict(exact_state, strict=True)
    except RuntimeError as error:
        raise CheckpointLoadError(f"{module_name}: PyTorch rejected validated state") from error
    return StateDictLoadReport(
        module_name=module_name,
        loaded_tensor_count=len(exact_state),
        permitted_extra_keys=tuple(sorted(permitted)),
    )


def _strip_required_prefix(state: Mapping[str, Tensor], prefix: str) -> NativeStateDict:
    """Return all state entries starting with ``prefix``, with it removed."""
    return {
        key.removeprefix(prefix): value for key, value in state.items() if key.startswith(prefix)
    }


def _format_key_difference(missing: set[str], unexpected: set[str]) -> str:
    """Produce a concise state-dict error without dumping thousands of keys."""
    fragments: list[str] = []
    if missing:
        fragments.append(f"missing={len(missing)} [{', '.join(sorted(missing)[:3])}]")
    if unexpected:
        fragments.append(f"unexpected={len(unexpected)} [{', '.join(sorted(unexpected)[:3])}]")
    return "; ".join(fragments)
