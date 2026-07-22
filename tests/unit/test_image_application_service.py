"""CPU-only application service tests around a small cached-predictor double."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from io import BytesIO
from typing import TypeVar

import pytest
import torch
from PIL import Image

from sam3_api.application.image_service import (
    GpuOperationExecutor,
    ImageApplicationService,
    ImagePromptInput,
    PreviousMaskInput,
)
from sam3_api.errors import ErrorCode, Sam3ApiError
from sam3_api.media.images import ImageGeometry, PreparedImage
from sam3_api.model.image import ImageBackboneOutput
from sam3_api.model.image_predictor import CachedImageState, ImageGroundingResult
from sam3_api.model.interactive_image_predictor import (
    CachedInteractiveImageState,
    InteractiveImageResult,
    NumericTensorInput,
)
from sam3_api.runtime.config import RuntimeConfig
from sam3_api.runtime.gpu import GpuRecoveryController
from sam3_api.runtime.metrics import MetricsRegistry
from sam3_api.runtime.state import RuntimeState
from sam3_api.serialization.rle import decode_binary_mask

ResultValue = TypeVar("ResultValue")


class _FakeCuda:
    """GPU facade that always leaves ample room for a small fake request."""

    def mem_get_info(self, device: object = None) -> tuple[int, int]:
        """Return deterministic free and total memory counters."""
        del device
        return 10_000_000_000, 12_000_000_000

    def memory_allocated(self, device: object = None) -> int:
        """Return a harmless fake allocator counter."""
        del device
        return 1

    def memory_reserved(self, device: object = None) -> int:
        """Return a harmless fake allocator counter."""
        del device
        return 1

    def empty_cache(self) -> None:
        """Model a successful allocator cache release."""

    def synchronize(self, device: object = None) -> None:
        """Model a successful CUDA probe synchronization."""
        del device


class _FakePredictor:
    """Record normalized prompts while returning one fixed original-space mask."""

    def __init__(self) -> None:
        """Initialize test observations and optional CUDA failure mode."""
        self.set_image_calls = 0
        self.predict_calls = 0
        self.positive_boxes: torch.Tensor | None = None
        self.negative_boxes: torch.Tensor | None = None
        self.raise_oom = False

    def set_image(self, image: Image.Image) -> CachedImageState:
        """Create a minimal cache that retains only this image's geometry."""
        self.set_image_calls += 1
        geometry = ImageGeometry(
            original_width=image.width,
            original_height=image.height,
            model_size=2,
        )
        prepared = PreparedImage(
            image=image,
            tensor=torch.zeros((1, 3, 2, 2)),
            geometry=geometry,
        )
        backbone_out: ImageBackboneOutput = {
            "vision_features": torch.zeros((1, 1, 1)),
            "vision_pos_enc": [],
            "backbone_fpn": [],
            "sam2_backbone_out": None,
        }
        return CachedImageState(
            prepared=prepared,
            backbone_out=backbone_out,
            device=torch.device("cpu"),
        )

    def predict(
        self,
        state: CachedImageState,
        *,
        text: str | None,
        positive_boxes: torch.Tensor | None = None,
        negative_boxes: torch.Tensor | None = None,
        confidence_threshold: float | None = None,
    ) -> ImageGroundingResult:
        """Return one score/box/mask or simulate a recoverable CUDA OOM."""
        del text, confidence_threshold
        self.predict_calls += 1
        self.positive_boxes = positive_boxes
        self.negative_boxes = negative_boxes
        if self.raise_oom:
            raise RuntimeError("CUDA out of memory")
        height, width = state.geometry.original_height, state.geometry.original_width
        return ImageGroundingResult(
            scores=torch.tensor([0.75]),
            boxes_xyxy=torch.tensor([[1.0, 1.0, float(width - 1), float(height - 1)]]),
            mask_logits=torch.ones((1, height, width)),
            masks=torch.ones((1, height, width), dtype=torch.bool),
            raw_outputs={},
        )


class _BlockingPredictor(_FakePredictor):
    """Fake grounding predictor whose forward pass can be held by a test thread."""

    def __init__(self) -> None:
        """Create explicit start/release markers around the inherited fake output."""
        super().__init__()
        self.predict_started = threading.Event()
        self.allow_predict_return = threading.Event()
        self.cache_remained_intact = threading.Event()

    def predict(
        self,
        state: CachedImageState,
        *,
        text: str | None,
        positive_boxes: torch.Tensor | None = None,
        negative_boxes: torch.Tensor | None = None,
        confidence_threshold: float | None = None,
    ) -> ImageGroundingResult:
        """Wait until cleanup is attempted, then prove the cache still exists."""
        self.predict_started.set()
        if not self.allow_predict_return.wait(timeout=2):
            raise TimeoutError("test did not release the blocked image prediction")
        assert "vision_features" in state.backbone_out
        self.cache_remained_intact.set()
        return super().predict(
            state,
            text=text,
            positive_boxes=positive_boxes,
            negative_boxes=negative_boxes,
            confidence_threshold=confidence_threshold,
        )


class _GateExecutor:
    """Delay one queued operation before it obtains a GPU execution slot."""

    def __init__(self) -> None:
        """Keep ordinary setup calls unblocked until a concurrency test arms the gate."""
        self._armed = False
        self.entered = threading.Event()
        self.release = threading.Event()

    def arm(self) -> None:
        """Make the next and later executor calls wait until ``release`` is set."""
        self._armed = True
        self.entered.clear()
        self.release.clear()

    def run(self, operation: Callable[[], ResultValue]) -> ResultValue:
        """Expose a deterministic queued interval without taking a session lock."""
        if self._armed:
            self.entered.set()
            if not self.release.wait(timeout=2):
                raise TimeoutError("test did not release the queued GPU operation")
        return operation()


class _MutableClock:
    """Small monotonic-clock double used to force session TTL expiry."""

    def __init__(self) -> None:
        """Start at a stable timestamp shared by session-store operations."""
        self.now = 0.0

    def __call__(self) -> float:
        """Return the current test-controlled monotonic timestamp."""
        return self.now


class _FakeInteractivePredictor:
    """Static-SAM double retaining deterministic low-resolution candidates."""

    def __init__(self, grounding_predictor: _FakePredictor) -> None:
        """Share the ordinary image cache so one session needs one encode operation."""
        self._grounding_predictor = grounding_predictor
        self.set_image_calls = 0
        self.predict_calls = 0
        self.last_point_coords: NumericTensorInput | None = None
        self.last_point_labels: NumericTensorInput | None = None
        self.last_boxes_xyxy: NumericTensorInput | None = None
        self.last_previous_mask_logits: NumericTensorInput | None = None

    def set_image(self, image: Image.Image) -> CachedInteractiveImageState:
        """Build a compatible cache around the ordinary fake image state."""
        self.set_image_calls += 1
        image_state = self._grounding_predictor.set_image(image)
        return CachedInteractiveImageState(
            image_state=image_state,
            image_embeddings=torch.zeros((1, 256, 1, 1)),
            high_res_features=(
                torch.zeros((1, 32, 4, 4)),
                torch.zeros((1, 64, 2, 2)),
            ),
            device=torch.device("cpu"),
        )

    def predict(
        self,
        state: CachedInteractiveImageState,
        *,
        point_coords: NumericTensorInput | None = None,
        point_labels: NumericTensorInput | None = None,
        boxes_xyxy: NumericTensorInput | None = None,
        previous_mask_logits: NumericTensorInput | None = None,
        multimask_output: bool = True,
    ) -> InteractiveImageResult:
        """Return one or two source-size masks and keep public input observations."""
        del multimask_output
        self.predict_calls += 1
        self.last_point_coords = point_coords
        self.last_point_labels = point_labels
        self.last_boxes_xyxy = boxes_xyxy
        self.last_previous_mask_logits = previous_mask_logits
        height, width = state.geometry.original_height, state.geometry.original_width
        masks = torch.zeros((1, 2, height, width), dtype=torch.bool)
        masks[0, 0, 1 : height - 1, 1 : width - 1] = True
        masks[0, 1, 0:1, 0:1] = True
        return InteractiveImageResult(
            masks=masks,
            mask_logits=masks.float(),
            low_res_mask_logits=torch.tensor(
                [[[[1.0, -1.0], [-1.0, 1.0]], [[2.0, -2.0], [-2.0, 2.0]]]]
            ),
            iou_predictions=torch.tensor([[0.8, 0.2]]),
            object_score_logits=torch.ones((1, 1)),
            mask_tokens=torch.zeros((1, 2, 256)),
            best_returned_candidate_indices=torch.tensor([0]),
        )


def _png_bytes(width: int = 8, height: int = 4) -> bytes:
    """Encode a tiny RGB PNG entirely in memory for upload-boundary tests."""
    buffer = BytesIO()
    Image.new("RGB", (width, height), color="white").save(buffer, format="PNG")
    return buffer.getvalue()


def _service(
    predictor: _FakePredictor | None = None,
    *,
    interactive_predictor: _FakeInteractivePredictor | None = None,
    metrics: MetricsRegistry | None = None,
    executor: GpuOperationExecutor | None = None,
    session_clock: Callable[[], float] | None = None,
) -> tuple[ImageApplicationService, _FakePredictor]:
    """Create a ready controller and service with no actual CUDA requirement."""
    actual_predictor = _FakePredictor() if predictor is None else predictor
    state = RuntimeState()
    state.mark_ready()
    controller = GpuRecoveryController(state, cuda=_FakeCuda(), probe=lambda: None)
    config = RuntimeConfig(
        max_queue_depth=1,
        max_image_sessions=2,
        session_ttl_seconds=60,
        max_upload_bytes=1_000_000,
        max_image_pixels=1_000_000,
    )
    return (
        ImageApplicationService(
            actual_predictor,
            config,
            controller,
            interactive_predictor=interactive_predictor,
            metrics=metrics,
            executor=executor,
            session_clock=time.monotonic if session_clock is None else session_clock,
        ),
        actual_predictor,
    )


def test_one_off_segment_converts_pixel_boxes_and_returns_coco_rle() -> None:
    """The HTTP-independent operation uses original xyxy input and JSON-safe masks."""
    service, predictor = _service()

    result = service.segment(
        _png_bytes(),
        ImagePromptInput(text="target", positive_boxes_xyxy=((1.0, 1.0, 7.0, 3.0),)),
    )

    assert predictor.set_image_calls == 1
    assert predictor.predict_calls == 1
    assert predictor.positive_boxes is not None
    torch.testing.assert_close(
        predictor.positive_boxes,
        torch.tensor([[0.5, 0.5, 0.75, 0.5]]),
    )
    assert result.width == 8
    assert result.height == 4
    assert result.candidates[0].box_xyxy == (1.0, 1.0, 7.0, 3.0)
    assert decode_binary_mask(result.candidates[0].mask).all()


def test_image_session_reuses_cached_embedding_and_deletes_numeric_state() -> None:
    """Prompt iteration does not re-encode a session image and cleanup removes it."""
    service, predictor = _service()

    session = service.create_session(_png_bytes())
    result = service.predict_session(session.session_id, ImagePromptInput(text="target"))

    assert session.session_id > 0
    assert session.width == 8
    assert predictor.set_image_calls == 1
    assert predictor.predict_calls == 1
    assert result.candidates[0].score == pytest.approx(0.75)
    deleted = service.delete_session(session.session_id)
    assert deleted.session_id == session.session_id
    assert deleted.width == session.width
    assert deleted.height == session.height
    assert service.active_session_count == 0
    with pytest.raises(Sam3ApiError) as not_found:
        service.get_session(session.session_id)
    assert not_found.value.code is ErrorCode.SESSION_NOT_FOUND


def test_service_rejects_invalid_public_prompt_before_predictor_forward() -> None:
    """Out-of-bounds boxes and absent prompt intent cannot allocate detector work."""
    service, predictor = _service()

    with pytest.raises(Sam3ApiError) as absent_prompt:
        service.segment(_png_bytes(), ImagePromptInput(text=None))
    assert absent_prompt.value.code is ErrorCode.INVALID_REQUEST
    with pytest.raises(Sam3ApiError) as bad_box:
        service.segment(
            _png_bytes(),
            ImagePromptInput(text="target", positive_boxes_xyxy=((0.0, 0.0, 9.0, 3.0),)),
        )
    assert bad_box.value.code is ErrorCode.INVALID_REQUEST
    assert predictor.predict_calls == 0


def test_recoverable_oom_discards_cached_sessions_and_returns_retryable_error() -> None:
    """No image embedding survives a recovery path that needs to free VRAM."""
    predictor = _FakePredictor()
    service, _ = _service(predictor)
    session = service.create_session(_png_bytes())
    predictor.raise_oom = True

    with pytest.raises(Sam3ApiError) as recovered:
        service.predict_session(session.session_id, ImagePromptInput(text="target"))

    assert recovered.value.code is ErrorCode.GPU_RECOVERING
    assert recovered.value.retryable
    assert service.active_session_count == 0


def test_inflight_session_prediction_keeps_cached_state_until_delete_completes() -> None:
    """Deletion waits for an active forward pass instead of clearing its cache early."""
    predictor = _BlockingPredictor()
    service, _ = _service(predictor)
    session = service.create_session(_png_bytes())
    prediction_errors: list[BaseException] = []
    delete_errors: list[BaseException] = []
    delete_finished = threading.Event()

    def predict() -> None:
        """Run the session request whose fake forward pass blocks."""
        try:
            _ = service.predict_session(session.session_id, ImagePromptInput(text="target"))
        except BaseException as error:
            prediction_errors.append(error)

    def delete() -> None:
        """Attempt cleanup while the forward pass holds the session-local lock."""
        try:
            _ = service.delete_session(session.session_id)
        except BaseException as error:
            delete_errors.append(error)
        finally:
            delete_finished.set()

    prediction_thread = threading.Thread(target=predict)
    deletion_thread = threading.Thread(target=delete)
    prediction_thread.start()
    assert predictor.predict_started.wait(timeout=1)
    deletion_thread.start()
    try:
        assert not delete_finished.wait(timeout=0.1)
    finally:
        predictor.allow_predict_return.set()
    prediction_thread.join(timeout=2)
    deletion_thread.join(timeout=2)

    assert not prediction_thread.is_alive()
    assert not deletion_thread.is_alive()
    assert predictor.cache_remained_intact.is_set()
    assert not prediction_errors
    assert not delete_errors
    assert service.active_session_count == 0


@pytest.mark.parametrize("cleanup_kind", ("delete", "ttl", "oom"))
def test_queued_session_prediction_rejects_after_cleanup_without_using_cleared_cache(
    cleanup_kind: str,
) -> None:
    """Queued work observes a closed session after delete, TTL, or OOM cleanup.

    The cleanup must complete while the request waits for the executor.  That
    proves the session lock is not held while acquiring the shared GPU queue.
    """
    executor = _GateExecutor()
    clock = _MutableClock()
    service, predictor = _service(executor=executor, session_clock=clock)
    session = service.create_session(_png_bytes())
    prediction_errors: list[BaseException] = []
    cleanup_errors: list[BaseException] = []
    cleanup_finished = threading.Event()

    def predict() -> None:
        """Queue one cached-session request behind the deterministic executor gate."""
        try:
            _ = service.predict_session(session.session_id, ImagePromptInput(text="target"))
        except BaseException as error:
            prediction_errors.append(error)

    def cleanup() -> None:
        """Exercise one detached-session cleanup source while prediction is queued."""
        try:
            if cleanup_kind == "delete":
                _ = service.delete_session(session.session_id)
            elif cleanup_kind == "ttl":
                clock.now = 60.0
                assert service.reap_expired() == 1
            else:
                # This is the exact close-all callback invoked by CUDA OOM
                # recovery, isolated here from an unrelated model failure.
                service._release_after_cuda_failure()
        except BaseException as error:
            cleanup_errors.append(error)
        finally:
            cleanup_finished.set()

    prediction_thread = threading.Thread(target=predict)
    cleanup_thread = threading.Thread(target=cleanup)
    executor.arm()
    prediction_thread.start()
    assert executor.entered.wait(timeout=1)
    cleanup_thread.start()
    cleanup_completed_before_gpu_release = cleanup_finished.wait(timeout=1)
    executor.release.set()
    prediction_thread.join(timeout=2)
    cleanup_thread.join(timeout=2)

    assert cleanup_completed_before_gpu_release
    assert not prediction_thread.is_alive()
    assert not cleanup_thread.is_alive()
    assert not cleanup_errors
    assert len(prediction_errors) == 1
    assert isinstance(prediction_errors[0], Sam3ApiError)
    assert prediction_errors[0].code is ErrorCode.SESSION_NOT_FOUND
    assert predictor.predict_calls == 0
    assert service.active_session_count == 0


def test_interactive_session_reuses_one_backbone_cache_and_retains_candidate_logits() -> None:
    """Point refinement uses the static head and exposes bounded session-local IDs."""
    grounding_predictor = _FakePredictor()
    interactive_predictor = _FakeInteractivePredictor(grounding_predictor)
    service, _ = _service(
        grounding_predictor,
        interactive_predictor=interactive_predictor,
    )

    session = service.create_session(_png_bytes())
    first = service.predict_session(
        session.session_id,
        ImagePromptInput(text=None, points_xy_label=((2.0, 2.0, 1),)),
    )
    second = service.predict_session(
        session.session_id,
        ImagePromptInput(
            text=None,
            points_xy_label=((3.0, 2.0, 0),),
            previous_mask=PreviousMaskInput(candidate_id=first.candidates[0].candidate_id),
            multimask_output=False,
        ),
    )

    assert session.session_id > 0
    assert grounding_predictor.set_image_calls == 1
    assert grounding_predictor.predict_calls == 0
    assert interactive_predictor.set_image_calls == 1
    assert interactive_predictor.predict_calls == 2
    assert [candidate.candidate_id for candidate in first.candidates] == ["1", "2"]
    assert isinstance(interactive_predictor.last_previous_mask_logits, torch.Tensor)
    assert interactive_predictor.last_previous_mask_logits.shape == (2, 2)
    assert [candidate.candidate_id for candidate in second.candidates] == ["3", "4"]


def test_interactive_prompt_rejects_text_mixing_without_silently_ignoring_intent() -> None:
    """Text detector prompts cannot be merged into the static SAM prompt head."""
    grounding_predictor = _FakePredictor()
    interactive_predictor = _FakeInteractivePredictor(grounding_predictor)
    service, _ = _service(
        grounding_predictor,
        interactive_predictor=interactive_predictor,
    )

    with pytest.raises(Sam3ApiError) as error:
        service.segment(
            _png_bytes(),
            ImagePromptInput(text="cat", points_xy_label=((2.0, 2.0, 1),)),
        )

    assert error.value.code is ErrorCode.INVALID_REQUEST
    assert interactive_predictor.set_image_calls == 0


def test_explicit_interactive_mode_disambiguates_a_stateless_positive_box() -> None:
    """A caller can select static-SAM box semantics without fabricating a click."""
    grounding_predictor = _FakePredictor()
    interactive_predictor = _FakeInteractivePredictor(grounding_predictor)
    service, _ = _service(
        grounding_predictor,
        interactive_predictor=interactive_predictor,
    )

    result = service.segment(
        _png_bytes(),
        ImagePromptInput(
            text=None,
            force_interactive=True,
            positive_boxes_xyxy=((1.0, 1.0, 7.0, 3.0),),
        ),
    )

    assert grounding_predictor.predict_calls == 0
    assert interactive_predictor.predict_calls == 1
    assert interactive_predictor.last_boxes_xyxy == (1.0, 1.0, 7.0, 3.0)
    assert [candidate.candidate_id for candidate in result.candidates] == [None, None]


def test_image_service_publishes_bounded_request_session_queue_and_gpu_metrics() -> None:
    """Application operations update the registry without exposing prompt/session labels."""
    registry = MetricsRegistry()
    service, _ = _service(metrics=registry)

    session = service.create_session(_png_bytes())
    _ = service.predict_session(session.session_id, ImagePromptInput(text="target"))
    _ = service.delete_session(session.session_id)

    metrics = registry.render_prometheus().decode("utf-8")
    assert 'sam3_api_requests_total{domain="image",outcome="success"} 3' in metrics
    assert 'sam3_api_sessions_active{domain="image"} 0' in metrics
    assert "sam3_api_gpu_queue_depth 0" in metrics
    assert "sam3_api_gpu_memory_allocated_bytes 1" in metrics
    assert "sam3_api_gpu_memory_reserved_bytes 1" in metrics
    assert "sam3_api_gpu_memory_free_bytes 10000000000" in metrics


def test_image_service_records_oom_and_recovery_metrics() -> None:
    """A recoverable OOM increments fault counters and closes all cached sessions."""
    registry = MetricsRegistry()
    predictor = _FakePredictor()
    service, _ = _service(predictor, metrics=registry)
    session = service.create_session(_png_bytes())
    predictor.raise_oom = True

    with pytest.raises(Sam3ApiError):
        service.predict_session(session.session_id, ImagePromptInput(text="target"))

    metrics = registry.render_prometheus().decode("utf-8")
    assert "sam3_api_cuda_ooms_total 1" in metrics
    assert "sam3_api_cuda_recoveries_total 1" in metrics
    assert "sam3_api_cuda_fatal_errors_total 0" in metrics
    assert 'sam3_api_requests_total{domain="image",outcome="gpu_recovering"} 1' in metrics
