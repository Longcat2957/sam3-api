"""Lazy production lifecycle for one local CUDA-owned SAM 3 worker.

The module deliberately imports neither PyTorch nor native model code at
module-import time.  ``sam3_api.main`` can therefore expose liveness/OpenAPI
immediately, while FastAPI's lifespan loads the local checkpoint only when an
ASGI worker actually starts.
"""

from __future__ import annotations

import asyncio
import gc
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast

from fastapi import FastAPI

from sam3_api.api.contracts import ImagePromptRequest, ImageSegmentationResult, ImageSessionResponse
from sam3_api.errors import ErrorCode, Sam3ApiError
from sam3_api.runtime.config import RuntimeConfig, ServiceMode
from sam3_api.runtime.metrics import MetricsRegistry
from sam3_api.runtime.state import ReadinessState, RuntimeState

if TYPE_CHECKING:
    from sam3_api.api.contracts import (
        VideoPromptRequest,
        VideoPromptResponse,
        VideoPropagationRequest,
        VideoSessionResponse,
    )
    from sam3_api.api.videos import VideoPropagationEventStream
    from sam3_api.application.image_api_adapter import ImageApiAdapter
    from sam3_api.application.image_service import ImageApplicationService
    from sam3_api.application.video_service import VideoApiAdapter, VideoApplicationService
    from sam3_api.media.video import VideoDecoder
    from sam3_api.model.builders import BuiltImageModel
    from sam3_api.model.config import NativeModelLoadConfig
    from sam3_api.model.video_model import BuiltVideoTrackerModel


@dataclass(slots=True)
class NativeRuntimeLifecycle:
    """Own lazy model load, warm-up/readiness, and shutdown for one process."""

    config: RuntimeConfig
    runtime_state: RuntimeState = field(default_factory=RuntimeState)
    metrics: MetricsRegistry = field(default_factory=MetricsRegistry)
    _image_service: ImageApplicationService | None = field(default=None, init=False)
    _image_api_adapter: ImageApiAdapter | None = field(default=None, init=False)
    _video_service: VideoApplicationService | None = field(default=None, init=False)
    _video_api_adapter: VideoApiAdapter | None = field(default=None, init=False)
    _built_model: BuiltImageModel | None = field(default=None, init=False)
    _built_video_model: BuiltVideoTrackerModel | None = field(default=None, init=False)
    _started: bool = field(default=False, init=False)
    _shutdown_requested: threading.Event = field(default_factory=threading.Event, init=False)

    @property
    def image_api_adapter(self) -> ImageApiAdapter | None:
        """Return the adapter only after local checkpoint load and warm-up finish."""
        return self._image_api_adapter

    @property
    def video_api_adapter(self) -> VideoApiAdapter | None:
        """Return the adapter only after local checkpoint load and warm-up finish."""
        return self._video_api_adapter

    def start(self) -> None:
        """Build local assets, load CUDA weights, warm up, then open readiness."""
        if self._started:
            return
        # A process may receive a shutdown signal immediately after its ASGI
        # lifespan opens but before this background worker begins.  In that
        # case avoid starting a costly CUDA build whose result cannot serve a
        # request, and never publish a ready state during shutdown.
        if self._shutdown_requested.is_set():
            return

        try:
            if self.config.service_mode is ServiceMode.IMAGE:
                self._start_image_service()
            elif self.config.service_mode is ServiceMode.VIDEO:
                self._start_video_service()
            elif self.config.service_mode is ServiceMode.ALL:
                self._start_all_services()
            else:
                raise RuntimeError(f"unsupported SAM3 service mode: {self.config.service_mode!r}")
        except BaseException as error:
            if self._shutdown_requested.is_set():
                self.runtime_state.begin_draining("worker shutdown")
            else:
                self.runtime_state.mark_failed(f"model startup failed ({type(error).__name__})")
            self._release_loaded_state()
            raise

        if self._shutdown_requested.is_set():
            # PyTorch checkpoint loading is not safely force-cancellable.  A
            # shutdown request therefore lets the current native operation
            # finish, then drops its private state before it can become ready.
            self._release_loaded_state()
            return

        self._started = True
        self.runtime_state.mark_ready()

    def _start_image_service(self) -> None:
        """Build one image-only graph and expose its adapter after warm-up succeeds."""
        # These heavyweight imports happen only inside the ASGI lifespan.
        from sam3_api.application.image_api_adapter import ImageApiAdapter
        from sam3_api.application.image_service import ImageApplicationService
        from sam3_api.model.builders import build_native_image_model
        from sam3_api.model.image_predictor import Sam3ImagePredictor
        from sam3_api.model.interactive_image_predictor import Sam3InteractiveImagePredictor
        from sam3_api.runtime.gpu import GpuRecoveryController

        built_model = build_native_image_model(self._native_load_config())
        # Use the canonical post-``model.to`` device object for both predictors.
        # ``torch.device('cuda')`` and ``cuda:0`` describe the same hardware but
        # do not compare equal in every PyTorch boundary.
        model_device = built_model.model.device
        service = ImageApplicationService(
            Sam3ImagePredictor(built_model.model, device=model_device),
            self.config,
            GpuRecoveryController(self.runtime_state, device=model_device),
            interactive_predictor=Sam3InteractiveImagePredictor(
                built_model.model,
                device=model_device,
            ),
            metrics=self.metrics,
        )
        # Retain the constructed objects before warm-up, so a partial startup
        # failure still releases their cache/model references in the outer handler.
        self._built_model = built_model
        self._image_service = service
        service.warm_up()
        self._image_api_adapter = ImageApiAdapter(service)

    def _start_video_service(self) -> None:
        """Build one native video graph and expose its adapter after warm-up succeeds."""
        from sam3_api.application.video_service import (
            VideoApiAdapter,
            VideoApplicationService,
            VideoTracker,
        )
        from sam3_api.model.video_model import build_native_video_tracker_model
        from sam3_api.model.video_predictor import NativeVideoTrackerPredictor
        from sam3_api.runtime.gpu import GpuRecoveryController

        built_model = build_native_video_tracker_model(self._native_load_config())
        model_device = built_model.model.device
        tracker = NativeVideoTrackerPredictor(built_model.model)
        service = VideoApplicationService(
            cast(VideoTracker, tracker),
            self._video_decoder(),
            self.config,
            GpuRecoveryController(self.runtime_state, device=model_device),
            warm_up_operation=tracker.warm_up,
            metrics=self.metrics,
        )
        self._built_video_model = built_model
        self._video_service = service
        service.warm_up()
        self._video_api_adapter = VideoApiAdapter(service)

    def _start_all_services(self) -> None:
        """Build one video-capable graph shared by image and video services.

        The video graph contains the detector, the 148-key static SAM head, and
        temporal ``no_mem_embed``.  Reusing those exact modules avoids loading a
        second detector merely to serve image requests in an ``all`` worker.
        """
        from sam3_api.application.image_api_adapter import ImageApiAdapter
        from sam3_api.application.image_service import (
            ImageApplicationService,
            SerializedGpuExecutor,
        )
        from sam3_api.application.video_service import (
            VideoApiAdapter,
            VideoApplicationService,
            VideoTracker,
        )
        from sam3_api.model.image_predictor import Sam3ImagePredictor
        from sam3_api.model.interactive_image_predictor import Sam3InteractiveImagePredictor
        from sam3_api.model.video_model import build_native_video_tracker_model
        from sam3_api.model.video_predictor import NativeVideoTrackerPredictor
        from sam3_api.runtime.gpu import GpuRecoveryController

        built_model = build_native_video_tracker_model(self._native_load_config())
        model = built_model.model
        model_device = model.device
        gpu_recovery = GpuRecoveryController(self.runtime_state, device=model_device)
        executor = SerializedGpuExecutor(
            self.config.max_queue_depth,
            on_depth_changed=self.metrics.set_queue_depth,
        )
        image_service: ImageApplicationService
        video_service: VideoApplicationService | None = None

        def close_video_sessions() -> None:
            """Discard sibling video state before an image-side CUDA recovery probe."""
            if video_service is not None:
                video_service.close()

        image_service = ImageApplicationService(
            Sam3ImagePredictor(model.detector, device=model_device),
            self.config,
            gpu_recovery,
            interactive_predictor=Sam3InteractiveImagePredictor(
                model.detector,
                static_sam=model.static_sam,
                no_memory_embedding=model.temporal_core.no_mem_embed,
                device=model_device,
            ),
            metrics=self.metrics,
            executor=executor,
            recovery_cleanup=close_video_sessions,
        )
        tracker = NativeVideoTrackerPredictor(model)

        def close_image_sessions() -> None:
            """Discard sibling image state before a video-side CUDA recovery probe."""
            image_service.close()

        video_service = VideoApplicationService(
            cast(VideoTracker, tracker),
            self._video_decoder(),
            self.config,
            gpu_recovery,
            executor=executor,
            recovery_cleanup=close_image_sessions,
            warm_up_operation=tracker.warm_up,
            metrics=self.metrics,
        )
        # Keep both services private until both warm-ups have succeeded.  Their
        # adapters stay unavailable, so no request can observe half-ready state.
        self._built_video_model = built_model
        self._image_service = image_service
        self._video_service = video_service
        image_service.warm_up()
        video_service.warm_up()
        self._image_api_adapter = ImageApiAdapter(image_service)
        self._video_api_adapter = VideoApiAdapter(video_service)

    def _native_load_config(self) -> NativeModelLoadConfig:
        """Build the one fixed local CUDA model configuration for this worker."""
        from sam3_api.model.config import NativeModelLoadConfig

        return NativeModelLoadConfig(
            model_directory=self.config.model_directory,
            checkpoint_filename=self.config.checkpoint_filename,
            device="cuda",
            enable_instance_interactivity=True,
        )

    def _video_decoder(self) -> VideoDecoder:
        """Create a staged decoder whose early limits mirror the service config."""
        from sam3_api.media.video import VideoDecoder, VideoLimits

        configured_limits = VideoLimits(
            max_upload_bytes=self.config.max_upload_bytes,
            max_frame_count=self.config.max_video_frames,
        )
        return VideoDecoder(limits=configured_limits)

    def close(self) -> None:
        """Drain readiness and release session/model references during graceful shutdown."""
        self.request_shutdown()
        self._release_loaded_state()
        self._started = False

    def request_shutdown(self) -> None:
        """Stop admissions and prevent an in-flight loader from publishing readiness.

        The event is intentionally cooperative: native checkpoint/CUDA calls
        cannot be force-cancelled without risking concurrent allocator/model
        teardown.  The ASGI lifespan sets it first, awaits the loader, and
        only then calls :meth:`close`.
        """
        self._shutdown_requested.set()
        if self.runtime_state.readiness in {
            ReadinessState.STARTING,
            ReadinessState.READY,
        }:
            self.runtime_state.begin_draining("worker shutdown")

    def _release_loaded_state(self) -> None:
        """Release application caches, then model references and allocator blocks best-effort."""
        if self._video_service is not None:
            self._video_service.close()
        if self._image_service is not None:
            self._image_service.close()
        self._image_api_adapter = None
        self._image_service = None
        self._video_api_adapter = None
        self._video_service = None
        self._built_model = None
        self._built_video_model = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


class NativeImageApiServiceProxy:
    """Route-facing proxy that refuses requests until the lifecycle has an adapter."""

    def __init__(self, lifecycle: NativeRuntimeLifecycle) -> None:
        """Retain the shared lifecycle without importing model modules."""
        self._lifecycle = lifecycle

    @property
    def max_upload_bytes(self) -> int:
        """Expose a safe stream-read limit even while the model is still starting."""
        return self._lifecycle.config.max_upload_bytes

    def segment(self, image_bytes: bytes, request: ImagePromptRequest) -> ImageSegmentationResult:
        """Delegate one stateless request to a ready model adapter."""
        return self._adapter().segment(image_bytes, request)

    def create_session(self, image_bytes: bytes) -> ImageSessionResponse:
        """Delegate session creation to a ready model adapter."""
        return self._adapter().create_session(image_bytes)

    def predict_session(
        self,
        session_id: int,
        request: ImagePromptRequest,
    ) -> ImageSegmentationResult:
        """Delegate prompt refinement to a ready model adapter."""
        return self._adapter().predict_session(session_id, request)

    def get_session(self, session_id: int) -> ImageSessionResponse:
        """Delegate session lookup to a ready model adapter."""
        return self._adapter().get_session(session_id)

    def delete_session(self, session_id: int) -> None:
        """Delegate eager session release to a ready model adapter."""
        self._adapter().delete_session(session_id)

    def _adapter(self) -> ImageApiAdapter:
        """Return a ready adapter or a retryable service-unavailable error."""
        adapter = self._lifecycle.image_api_adapter
        if adapter is None:
            raise Sam3ApiError(
                code=ErrorCode.MODEL_UNAVAILABLE,
                message="SAM 3 model is not ready to accept image requests",
                retryable=True,
                retry_after_seconds=1,
            )
        return adapter


class NativeVideoApiServiceProxy:
    """Route-facing proxy that refuses video requests until the lifecycle is ready.

    The proxy depends only on the lightweight public video protocol.  Native
    decoder/tracker imports remain inside :meth:`NativeRuntimeLifecycle.start`,
    so merely importing the ASGI application cannot initialize CUDA.
    """

    def __init__(self, lifecycle: NativeRuntimeLifecycle) -> None:
        """Retain the shared lifecycle without importing model modules."""
        self._lifecycle = lifecycle

    @property
    def max_upload_bytes(self) -> int:
        """Expose the configured stream-read limit while the model starts."""
        return self._lifecycle.config.max_upload_bytes

    def create_session(self, video_bytes: bytes, filename: str | None) -> VideoSessionResponse:
        """Delegate one uploaded video to the ready application service."""
        return self._adapter().create_session(video_bytes, filename)

    def get_session(self, session_id: int) -> VideoSessionResponse:
        """Delegate one numeric video-session lookup."""
        return self._adapter().get_session(session_id)

    def add_prompt(self, session_id: int, request: VideoPromptRequest) -> VideoPromptResponse:
        """Delegate one source-frame prompt request."""
        return self._adapter().add_prompt(session_id, request)

    def propagate(
        self,
        session_id: int,
        request: VideoPropagationRequest,
    ) -> VideoPropagationEventStream:
        """Delegate one ordered propagation stream without buffering it here."""
        return self._adapter().propagate(session_id, request)

    def cancel_propagation(self, session_id: int) -> None:
        """Delegate cancellation of a currently active propagation."""
        self._adapter().cancel_propagation(session_id)

    def delete_object(self, session_id: int, object_id: int) -> None:
        """Delegate release of one tracked object."""
        self._adapter().delete_object(session_id, object_id)

    def reset_session(self, session_id: int) -> VideoSessionResponse:
        """Delegate reset while preserving the decoded source input."""
        return self._adapter().reset_session(session_id)

    def delete_session(self, session_id: int) -> None:
        """Delegate eager video-session resource release."""
        self._adapter().delete_session(session_id)

    def _adapter(self) -> VideoApiAdapter:
        """Return the ready video adapter or a retryable unavailable error."""
        adapter = self._lifecycle.video_api_adapter
        if adapter is None:
            raise Sam3ApiError(
                code=ErrorCode.MODEL_UNAVAILABLE,
                message="SAM 3 model is not ready to accept video requests",
                retryable=True,
                retry_after_seconds=1,
            )
        return adapter


@asynccontextmanager
async def native_lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Open ASGI traffic first, then load CUDA state in a controlled background task.

    This makes ``/health/live`` available as soon as the worker process owns
    its listening socket.  ``RuntimeState`` remains ``STARTING`` (and
    ``/health/ready`` remains 503) until :meth:`NativeRuntimeLifecycle.start`
    has loaded the local checkpoint and completed warm-up.
    """
    lifecycle = application.state.runtime_lifecycle
    if not isinstance(lifecycle, NativeRuntimeLifecycle):
        raise RuntimeError("production lifespan requires NativeRuntimeLifecycle")
    startup_task = asyncio.create_task(
        _run_native_startup(lifecycle),
        name="sam3-native-startup",
    )
    # Retaining the task makes its lifecycle observable to embedding hosts and
    # guarantees it remains referenced until shutdown consumes its result.
    application.state.native_startup_task = startup_task
    try:
        yield
    finally:
        lifecycle.request_shutdown()
        try:
            await _await_background_startup(startup_task)
        finally:
            lifecycle.close()


async def _run_native_startup(lifecycle: NativeRuntimeLifecycle) -> None:
    """Run synchronous native initialization without blocking ASGI health routes."""
    try:
        await asyncio.to_thread(lifecycle.start)
    except Exception:
        # ``NativeRuntimeLifecycle.start`` has already recorded a terminal
        # startup failure in RuntimeState.  Keeping the worker alive preserves
        # liveness and exposes the failure through readiness rather than
        # producing an unobserved background-task exception.
        return


async def _await_background_startup(startup_task: asyncio.Task[None]) -> None:
    """Wait for native loading before teardown, even if lifespan is cancelled.

    Cancelling ``asyncio.to_thread`` does not stop its underlying PyTorch
    operation.  Shielding and awaiting the task prevents ``close`` from
    concurrently releasing model/CUDA state underneath that operation.
    """
    cancellation: asyncio.CancelledError | None = None
    while not startup_task.done():
        try:
            await asyncio.shield(startup_task)
        except asyncio.CancelledError as error:
            cancellation = error

    # The startup wrapper consumes ordinary initialization failures.  Calling
    # result() records completion before the application drops its last task
    # reference; the cancellation branch is retained for defensive hosts.
    if startup_task.cancelled():
        if cancellation is None:
            return
    else:
        startup_task.result()

    if cancellation is not None:
        raise cancellation
