"""Local CLI entry point sharing the service's configuration and asset contract.

The image and video commands deliberately read local files and call the same
native lifecycle/adapters that back the ASGI worker. They never start an HTTP
client or download a model. This makes CLI output useful for pytest fixtures
and offline GPU diagnostics while keeping prompt conversion, input limits,
CUDA recovery, and result serialization in one application path.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
from collections.abc import Callable, Iterable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, Protocol

from pydantic import ValidationError

from sam3_api.api.contracts import (
    CocoCompressedRleRequest,
    ImagePointRequest,
    ImagePromptRequest,
    ImageSegmentationResult,
    PixelBoxRequest,
    PreviousMaskRequest,
    VideoPointRequest,
    VideoPromptRequest,
    VideoPromptResponse,
    VideoPropagationFrameEvent,
    VideoPropagationRequest,
    VideoSessionResponse,
)
from sam3_api.constants import PACKAGE_NAME, PACKAGE_VERSION, UPSTREAM_SAM3_REVISION
from sam3_api.errors import Sam3ApiError
from sam3_api.model.assets import ModelAssetError, ModelAssetManifest
from sam3_api.runtime.config import ConfigurationError, RuntimeConfig, ServiceMode

EXIT_OK = 0
EXIT_USAGE = 2
EXIT_ASSET = 3
EXIT_CUDA = 4
EXIT_INFERENCE = 5


class _CliInputError(ValueError):
    """Raised for a local CLI input that cannot form a safe service request."""


class _ImageAdapter(Protocol):
    """Narrow shared application boundary needed by local image commands."""

    def segment(self, image_bytes: bytes, request: ImagePromptRequest) -> ImageSegmentationResult:
        """Return one application-owned segmentation result for local source bytes."""


class _ImageLifecycle(Protocol):
    """Minimal lifecycle surface kept injectable for GPU-free CLI tests."""

    @property
    def image_api_adapter(self) -> _ImageAdapter | None:
        """Return the adapter after native model startup and warm-up."""

    def start(self) -> None:
        """Load local assets/model and warm the shared image application service."""

    def close(self) -> None:
        """Release the application's model/session resources."""


class _VideoAdapter(Protocol):
    """Narrow shared video boundary used by the local tracking command."""

    def create_session(self, video_bytes: bytes, filename: str | None) -> VideoSessionResponse:
        """Create one numeric video session from local source bytes."""

    def add_prompt(
        self,
        session_id: int,
        request: VideoPromptRequest,
    ) -> VideoPromptResponse:
        """Add one frame-local object prompt to a created session."""

    def propagate(
        self,
        session_id: int,
        request: VideoPropagationRequest,
    ) -> Iterable[VideoPropagationFrameEvent]:
        """Yield ordered frame events suitable for direct NDJSON output."""

    def delete_session(self, session_id: int) -> None:
        """Release a locally created numeric video session eagerly."""


class _VideoLifecycle(Protocol):
    """Minimal video lifecycle surface kept injectable for GPU-free CLI tests."""

    @property
    def video_api_adapter(self) -> _VideoAdapter | None:
        """Return the video adapter after native model startup and warm-up."""

    def start(self) -> None:
        """Load local assets/model and warm the shared video application service."""

    def close(self) -> None:
        """Release the application's model/session resources."""


class _NativeLifecycle(_ImageLifecycle, _VideoLifecycle, Protocol):
    """Combined native lifecycle used by the image and video local commands."""


type _LifecycleFactory = Callable[[RuntimeConfig], _NativeLifecycle]
type _PixelBox = tuple[float, float, float, float]


def build_parser() -> argparse.ArgumentParser:
    """Build the stable top-level command parser used by module and console entrypoints."""
    parser = argparse.ArgumentParser(prog="sam3-api", description="SAM 3 GPU API service CLI")
    parser.add_argument("--version", action="version", version=f"{PACKAGE_NAME} {PACKAGE_VERSION}")
    subcommands = parser.add_subparsers(dest="command", metavar="COMMAND")

    doctor = subcommands.add_parser(
        "doctor", help="inspect local assets, PyTorch/CUDA visibility, and configuration"
    )
    doctor.add_argument(
        "--asset-lock",
        type=Path,
        default=Path("models.lock.json"),
        help="path to the committed local asset manifest (default: models.lock.json)",
    )
    doctor.add_argument(
        "--model-directory",
        type=Path,
        default=None,
        help="override the local approved model asset directory",
    )
    doctor.add_argument(
        "--skip-hash",
        action="store_true",
        help="stat required assets without streaming their SHA-256 hashes",
    )
    doctor.add_argument(
        "--require-cuda",
        action="store_true",
        help="return exit code 4 when CUDA is unavailable",
    )

    serve = subcommands.add_parser("serve", help="start the FastAPI ASGI service")
    serve.add_argument("--host", default="0.0.0.0", help="ASGI bind host")
    serve.add_argument("--port", type=_positive_port, default=8000, help="ASGI bind port")
    serve.add_argument("--log-level", default="info", help="Uvicorn log level")

    image = subcommands.add_parser(
        "image",
        help="run one local image request through the native application lifecycle",
    )
    image_subcommands = image.add_subparsers(dest="image_command", metavar="IMAGE_COMMAND")

    segment = image_subcommands.add_parser(
        "segment",
        help="segment a local image with text and/or positive/negative detector boxes",
    )
    _add_image_source_argument(segment)
    segment.add_argument(
        "--text",
        default=None,
        help="natural-language concept prompt; required unless a detector box is supplied",
    )
    segment.add_argument(
        "--positive-box",
        action="append",
        type=_parse_xyxy,
        default=None,
        metavar="X0,Y0,X1,Y1",
        help="repeatable positive original-image xyxy detector box",
    )
    segment.add_argument(
        "--negative-box",
        action="append",
        type=_parse_xyxy,
        default=None,
        metavar="X0,Y0,X1,Y1",
        help="repeatable negative original-image xyxy detector box",
    )
    segment.add_argument(
        "--threshold",
        type=_confidence_threshold,
        default=None,
        metavar="0..1",
        help="optional inclusive candidate confidence threshold",
    )

    interactive = image_subcommands.add_parser(
        "interactive",
        help="refine a local image with foreground/background point prompts",
    )
    _add_image_source_argument(interactive)
    interactive.add_argument(
        "--foreground-point",
        "--fg",
        dest="points",
        action=_AppendLabeledPoint,
        default=(),
        metavar="X,Y",
        help="repeatable foreground point in original-image pixels",
    )
    interactive.add_argument(
        "--background-point",
        "--bg",
        dest="points",
        action=_AppendLabeledPoint,
        default=(),
        metavar="X,Y",
        help="repeatable background point in original-image pixels",
    )
    interactive.add_argument(
        "--positive-box",
        type=_parse_xyxy,
        default=None,
        metavar="X0,Y0,X1,Y1",
        help="optional single positive original-image xyxy box",
    )
    interactive.add_argument(
        "--previous-rle",
        type=Path,
        default=None,
        metavar="PATH",
        help="local JSON file containing compressed COCO RLE {size, counts}",
    )
    interactive.add_argument(
        "--multimask",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="return multiple ambiguity candidates (use --no-multimask for one)",
    )
    interactive.add_argument(
        "--threshold",
        type=_confidence_threshold,
        default=None,
        metavar="0..1",
        help="optional inclusive static-SAM candidate confidence threshold",
    )

    video = subcommands.add_parser(
        "video",
        help="run one local video tracking request through the native application lifecycle",
    )
    video_subcommands = video.add_subparsers(dest="video_command", metavar="VIDEO_COMMAND")
    track = video_subcommands.add_parser(
        "track",
        help="prompt one local video frame and stream propagated frames as NDJSON",
    )
    _add_video_source_argument(track)
    track.add_argument(
        "--frame",
        type=_nonnegative_int,
        required=True,
        metavar="INDEX",
        help="zero-indexed source frame receiving the initial prompt",
    )
    track.add_argument(
        "--text",
        default=None,
        help="natural-language object prompt; required unless geometry is supplied",
    )
    track.add_argument(
        "--positive-box",
        action="append",
        type=_parse_xyxy,
        default=None,
        metavar="X0,Y0,X1,Y1",
        help="repeatable positive original-frame xyxy box",
    )
    track.add_argument(
        "--negative-box",
        action="append",
        type=_parse_xyxy,
        default=None,
        metavar="X0,Y0,X1,Y1",
        help="repeatable negative original-frame xyxy box",
    )
    track.add_argument(
        "--foreground-point",
        "--fg",
        dest="points",
        action=_AppendLabeledPoint,
        default=(),
        metavar="X,Y",
        help="repeatable foreground point in original-frame pixels",
    )
    track.add_argument(
        "--background-point",
        "--bg",
        dest="points",
        action=_AppendLabeledPoint,
        default=(),
        metavar="X,Y",
        help="repeatable background point in original-frame pixels",
    )
    track.add_argument(
        "--direction",
        choices=("forward", "backward", "both"),
        required=True,
        help="propagation direction from the prompted frame",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run one CLI command and return a stable process exit code.

    Standard output is reserved for exactly one JSON object from ``doctor`` or
    a successful image command, or JSON Lines frame events from video tracking.
    Diagnostics use stderr so shell automation and pytest subprocess tests can
    consume machine-readable output without log filtering.
    """
    parser = build_parser()
    namespace = parser.parse_args(argv)
    if namespace.command is None:
        parser.print_help(sys.stderr)
        return EXIT_USAGE
    if namespace.command == "doctor":
        return _run_doctor(namespace)
    if namespace.command == "serve":
        return _run_serve(namespace)
    if namespace.command == "image":
        if namespace.image_command == "segment":
            return _run_image_segment(namespace)
        if namespace.image_command == "interactive":
            return _run_image_interactive(namespace)
        _write_error("image requires IMAGE_COMMAND: segment or interactive")
        return EXIT_USAGE
    if namespace.command == "video":
        if namespace.video_command == "track":
            return _run_video_track(namespace)
        _write_error("video requires VIDEO_COMMAND: track")
        return EXIT_USAGE
    parser.error(f"unsupported command: {namespace.command}")
    return EXIT_USAGE


def _run_doctor(namespace: argparse.Namespace) -> int:
    """Emit a local-only diagnostic report without loading model tensors."""
    try:
        config = RuntimeConfig.from_environ()
    except ConfigurationError as error:
        _write_error(str(error))
        return EXIT_USAGE
    model_directory = (
        config.model_directory if namespace.model_directory is None else namespace.model_directory
    )
    try:
        manifest = ModelAssetManifest.load(
            namespace.asset_lock, checkpoint_filename=config.checkpoint_filename
        )
        validated = manifest.validate_directory(
            model_directory,
            verify_hashes=not namespace.skip_hash,
        )
    except ModelAssetError as error:
        _write_error(str(error))
        return EXIT_ASSET

    cuda = _cuda_diagnostics()
    report: dict[str, Any] = {
        "status": "ok" if cuda["available"] or not namespace.require_cuda else "cuda_unavailable",
        "package": {"name": PACKAGE_NAME, "version": PACKAGE_VERSION},
        "code_revision": UPSTREAM_SAM3_REVISION,
        "python": platform.python_version(),
        "service_mode": config.service_mode.value,
        "assets": {
            "directory": str(validated.model_directory),
            "manifest": str(validated.manifest_path),
            "hashes_verified": not namespace.skip_hash,
            "files": [
                {
                    "path": item.specification.relative_path.as_posix(),
                    "bytes": item.specification.byte_count,
                    "sha256": item.specification.sha256,
                }
                for item in validated.files
            ],
        },
        "cuda": cuda,
    }
    print(json.dumps(report, sort_keys=True, separators=(",", ":")))
    return EXIT_CUDA if namespace.require_cuda and not cuda["available"] else EXIT_OK


def _cuda_diagnostics() -> dict[str, Any]:
    """Return a no-allocation CUDA report, resilient to CPU-only test environments."""
    try:
        import torch

        available = torch.cuda.is_available()
        report: dict[str, Any] = {
            "available": available,
            "torch_version": torch.__version__,
            "runtime_version": torch.version.cuda,
        }
        if available:
            properties = torch.cuda.get_device_properties(0)
            report.update(
                {
                    "device": properties.name,
                    "compute_capability": [properties.major, properties.minor],
                    "total_memory_bytes": properties.total_memory,
                }
            )
        return report
    except Exception as error:
        return {"available": False, "error": type(error).__name__}


def _run_serve(namespace: argparse.Namespace) -> int:
    """Start Uvicorn through the canonical ASGI module without HTTP self-calls."""
    import uvicorn

    uvicorn.run(
        "sam3_api.main:app",
        host=namespace.host,
        port=namespace.port,
        log_level=namespace.log_level,
        workers=1,
    )
    return EXIT_OK


def _add_image_source_argument(parser: argparse.ArgumentParser) -> None:
    """Add the common local-only source argument to one image subcommand."""
    parser.add_argument(
        "source",
        type=Path,
        metavar="SOURCE",
        help="local source image path; URLs and HTTP clients are intentionally unsupported",
    )


def _add_video_source_argument(parser: argparse.ArgumentParser) -> None:
    """Add the common local-only source argument to one video subcommand."""
    parser.add_argument(
        "source",
        type=Path,
        metavar="SOURCE",
        help="local source video path; URLs and HTTP clients are intentionally unsupported",
    )


class _AppendLabeledPoint(argparse.Action):
    """Append a point while preserving foreground/background flag ordering."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: str | Sequence[Any] | None,
        option_string: str | None = None,
    ) -> None:
        """Decode a point coordinate and derive its label from the selected option."""
        del parser
        if option_string in {"--foreground-point", "--fg"}:
            label = 1
        elif option_string in {"--background-point", "--bg"}:
            label = 0
        else:
            raise argparse.ArgumentError(self, "point option must select foreground or background")
        if not isinstance(values, str):
            raise argparse.ArgumentError(self, "point coordinates must be X,Y")
        point = _parse_xy(values)
        existing = getattr(namespace, self.dest, ())
        if not isinstance(existing, tuple):
            raise argparse.ArgumentError(self, "internal point parser state is invalid")
        setattr(namespace, self.dest, (*existing, (point[0], point[1], label)))


def _parse_xy(raw_value: str) -> tuple[float, float]:
    """Parse two finite comma-separated original-image pixel coordinates."""
    values = _parse_finite_csv(raw_value, expected_count=2, label="X,Y")
    return values[0], values[1]


def _parse_xyxy(raw_value: str) -> _PixelBox:
    """Parse one finite, ordered comma-separated original-image xyxy box."""
    values = _parse_finite_csv(raw_value, expected_count=4, label="X0,Y0,X1,Y1")
    x0, y0, x1, y1 = values
    if x1 <= x0 or y1 <= y0:
        raise argparse.ArgumentTypeError("xyxy coordinates must satisfy X1 > X0 and Y1 > Y0")
    return x0, y0, x1, y1


def _parse_finite_csv(raw_value: str, *, expected_count: int, label: str) -> tuple[float, ...]:
    """Parse a fixed-size finite numeric CLI tuple without accepting hidden whitespace syntax."""
    components = raw_value.split(",")
    if len(components) != expected_count or any(not component for component in components):
        raise argparse.ArgumentTypeError(f"expected {label}")
    try:
        values = tuple(float(component) for component in components)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"expected numeric {label}") from error
    if not all(math.isfinite(value) for value in values):
        raise argparse.ArgumentTypeError(f"{label} values must be finite")
    return values


def _confidence_threshold(raw_value: str) -> float:
    """Parse the public inclusive confidence range used by image application requests."""
    try:
        value = float(raw_value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("threshold must be a number in [0, 1]") from error
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError("threshold must be in [0, 1]")
    return value


def _nonnegative_int(raw_value: str) -> int:
    """Parse one nonnegative zero-indexed frame value for a public video prompt."""
    try:
        value = int(raw_value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("frame must be a nonnegative integer") from error
    if value < 0:
        raise argparse.ArgumentTypeError("frame must be a nonnegative integer")
    return value


def _run_image_segment(namespace: argparse.Namespace) -> int:
    """Run a one-shot local detector request through the shared native lifecycle."""
    try:
        request = ImagePromptRequest(
            text=namespace.text,
            positive_boxes=tuple(
                PixelBoxRequest(xyxy=box) for box in (namespace.positive_box or ())
            ),
            negative_boxes=tuple(
                PixelBoxRequest(xyxy=box) for box in (namespace.negative_box or ())
            ),
            confidence_threshold=namespace.threshold,
        )
    except ValidationError as error:
        return _write_usage_error(_format_validation_error(error))
    return _run_local_image_request(namespace.source, request)


def _run_image_interactive(namespace: argparse.Namespace) -> int:
    """Run one local static-SAM refinement request through the shared lifecycle."""
    points = namespace.points
    if (
        not isinstance(points, tuple)
        or (not points and namespace.positive_box is None and namespace.previous_rle is None)
    ):
        return _write_usage_error(
            "image interactive requires a point, --positive-box, or --previous-rle"
        )
    try:
        previous_mask = _read_previous_rle(namespace.previous_rle)
        request = ImagePromptRequest(
            mode="interactive",
            points=tuple(
                ImagePointRequest(x=point[0], y=point[1], label=point[2]) for point in points
            ),
            positive_boxes=(
                (PixelBoxRequest(xyxy=namespace.positive_box),)
                if namespace.positive_box is not None
                else ()
            ),
            previous_mask=previous_mask,
            multimask_output=namespace.multimask,
            confidence_threshold=namespace.threshold,
        )
    except _CliInputError as error:
        return _write_usage_error(str(error))
    except ValidationError as error:
        return _write_usage_error(_format_validation_error(error))
    return _run_local_image_request(namespace.source, request)


def _run_video_track(namespace: argparse.Namespace) -> int:
    """Track one prompted local video and stream application-owned frames as NDJSON."""
    try:
        config = replace(RuntimeConfig.from_environ(), service_mode=ServiceMode.VIDEO)
    except ConfigurationError as error:
        return _write_usage_error(str(error))

    points = namespace.points
    if not isinstance(points, tuple):
        return _write_usage_error("internal video point parser state is invalid")
    try:
        prompt = VideoPromptRequest(
            frame_index=namespace.frame,
            text=namespace.text,
            positive_boxes=tuple(
                PixelBoxRequest(xyxy=box) for box in (namespace.positive_box or ())
            ),
            negative_boxes=tuple(
                PixelBoxRequest(xyxy=box) for box in (namespace.negative_box or ())
            ),
            points=tuple(
                VideoPointRequest(x=point[0], y=point[1], label=point[2]) for point in points
            ),
        )
        propagation = VideoPropagationRequest(direction=namespace.direction)
    except ValidationError as error:
        return _write_usage_error(_format_validation_error(error, subject="video"))

    try:
        video_bytes = _read_local_file(
            namespace.source,
            maximum_bytes=config.max_upload_bytes,
            kind="source video",
        )
    except _CliInputError as error:
        return _write_usage_error(str(error))

    cuda = _cuda_diagnostics()
    if not cuda.get("available", False):
        detail = cuda.get("error")
        message = "CUDA is unavailable; video commands require a CUDA-visible GPU"
        if isinstance(detail, str):
            message = f"{message} ({detail})"
        _write_error(message)
        return EXIT_CUDA

    try:
        _execute_video_track(
            config,
            video_bytes,
            namespace.source.name,
            prompt,
            propagation,
            lifecycle_factory=_create_native_lifecycle,
        )
    except ModelAssetError as error:
        _write_error(str(error))
        return EXIT_ASSET
    except Sam3ApiError as error:
        _write_error(f"{error.code.value}: {error.message}")
        return EXIT_INFERENCE
    except Exception as error:
        if _looks_like_cuda_startup_error(error):
            _write_error(f"CUDA startup failed: {error}")
            return EXIT_CUDA
        _write_error(f"video tracking failed ({type(error).__name__}): {error}")
        return EXIT_INFERENCE
    return EXIT_OK


def _read_previous_rle(source: Path | None) -> PreviousMaskRequest | None:
    """Read one local compressed-RLE JSON object for a static-SAM prior mask."""
    if source is None:
        return None
    raw_bytes = _read_local_file(source, maximum_bytes=64 * 1024 * 1024, kind="previous RLE JSON")
    try:
        raw_json = json.loads(raw_bytes.decode("utf-8"))
    except UnicodeDecodeError as error:
        raise _CliInputError("previous RLE JSON must be UTF-8") from error
    except json.JSONDecodeError as error:
        raise _CliInputError("previous RLE JSON is not valid JSON") from error
    try:
        if isinstance(raw_json, dict) and "rle" in raw_json:
            return PreviousMaskRequest.model_validate(raw_json)
        rle = CocoCompressedRleRequest.model_validate(raw_json)
        return PreviousMaskRequest(rle=rle)
    except ValidationError as error:
        raise _CliInputError(_format_validation_error(error)) from error


def _run_local_image_request(source: Path, request: ImagePromptRequest) -> int:
    """Validate local runtime prerequisites, execute one adapter request, and emit JSON."""
    try:
        config = RuntimeConfig.from_environ()
    except ConfigurationError as error:
        return _write_usage_error(str(error))

    try:
        image_bytes = _read_local_file(
            source,
            maximum_bytes=config.max_upload_bytes,
            kind="source image",
        )
    except _CliInputError as error:
        return _write_usage_error(str(error))

    cuda = _cuda_diagnostics()
    if not cuda.get("available", False):
        detail = cuda.get("error")
        message = "CUDA is unavailable; image commands require a CUDA-visible GPU"
        if isinstance(detail, str):
            message = f"{message} ({detail})"
        _write_error(message)
        return EXIT_CUDA

    try:
        result = _execute_image_request(
            config,
            image_bytes,
            request,
            lifecycle_factory=_create_native_lifecycle,
        )
    except ModelAssetError as error:
        _write_error(str(error))
        return EXIT_ASSET
    except Sam3ApiError as error:
        _write_error(f"{error.code.value}: {error.message}")
        return EXIT_INFERENCE
    except Exception as error:
        if _looks_like_cuda_startup_error(error):
            _write_error(f"CUDA startup failed: {error}")
            return EXIT_CUDA
        _write_error(f"image inference failed ({type(error).__name__}): {error}")
        return EXIT_INFERENCE

    _write_json(result.model_dump(mode="json", exclude_none=True))
    return EXIT_OK


def _read_local_file(source: Path, *, maximum_bytes: int, kind: str) -> bytes:
    """Read a bounded regular local file without treating URLs as remote inputs."""
    if maximum_bytes <= 0:
        raise RuntimeError("configured local input byte limit must be positive")
    try:
        resolved = source.resolve(strict=True)
    except OSError as error:
        raise _CliInputError(f"{kind} does not exist: {source}") from error
    if not resolved.is_file():
        raise _CliInputError(f"{kind} must be a local regular file: {source}")
    try:
        byte_count = resolved.stat().st_size
    except OSError as error:
        raise _CliInputError(f"cannot stat {kind}: {source}") from error
    if byte_count <= 0:
        raise _CliInputError(f"{kind} is empty: {source}")
    if byte_count > maximum_bytes:
        raise _CliInputError(
            f"{kind} exceeds local byte limit ({byte_count} > {maximum_bytes}): {source}"
        )
    try:
        payload = resolved.read_bytes()
    except OSError as error:
        raise _CliInputError(f"cannot read {kind}: {source}") from error
    if len(payload) > maximum_bytes:
        raise _CliInputError(f"{kind} exceeds local byte limit after read: {source}")
    return payload


def _create_native_lifecycle(config: RuntimeConfig) -> _NativeLifecycle:
    """Construct the production lifecycle lazily so CLI import itself stays model-free."""
    from sam3_api.application.native_lifecycle import NativeRuntimeLifecycle

    return NativeRuntimeLifecycle(config)


def _execute_image_request(
    config: RuntimeConfig,
    image_bytes: bytes,
    request: ImagePromptRequest,
    *,
    lifecycle_factory: _LifecycleFactory,
) -> ImageSegmentationResult:
    """Start/close one shared lifecycle around a test-injectable local image request."""
    lifecycle = lifecycle_factory(config)
    try:
        lifecycle.start()
        adapter = lifecycle.image_api_adapter
        if adapter is None:
            raise RuntimeError("native image lifecycle started without an image API adapter")
        return adapter.segment(image_bytes, request)
    finally:
        lifecycle.close()


def _execute_video_track(
    config: RuntimeConfig,
    video_bytes: bytes,
    filename: str,
    prompt: VideoPromptRequest,
    propagation: VideoPropagationRequest,
    *,
    lifecycle_factory: _LifecycleFactory,
) -> None:
    """Own one local video session from creation through streamed cleanup.

    The streaming iterator is explicitly closed before deleting its session so
    an interrupted terminal pipe cannot leave the service's one-propagation
    reservation active. The lifecycle is always closed after session cleanup,
    matching the command's intentionally one-shot process-local ownership.
    """
    lifecycle = lifecycle_factory(config)
    adapter: _VideoAdapter | None = None
    session_id: int | None = None
    events: Iterable[VideoPropagationFrameEvent] | None = None
    operation_error: BaseException | None = None
    try:
        lifecycle.start()
        adapter = lifecycle.video_api_adapter
        if adapter is None:
            raise RuntimeError("native video lifecycle started without a video API adapter")
        session = adapter.create_session(video_bytes, filename)
        session_id = session.session_id
        _ = adapter.add_prompt(session_id, prompt)
        events = adapter.propagate(session_id, propagation)
        for event in events:
            _write_ndjson_event(event)
    except BaseException as error:
        operation_error = error
        raise
    finally:
        cleanup_error = _cleanup_video_track(
            lifecycle,
            adapter,
            session_id,
            events,
        )
        if operation_error is None and cleanup_error is not None:
            raise cleanup_error


def _cleanup_video_track(
    lifecycle: _VideoLifecycle,
    adapter: _VideoAdapter | None,
    session_id: int | None,
    events: Iterable[VideoPropagationFrameEvent] | None,
) -> BaseException | None:
    """Close a partially consumed stream, delete its session, then close the lifecycle."""
    cleanup_error: BaseException | None = None
    if events is not None:
        try:
            _close_event_stream(events)
        except BaseException as error:
            cleanup_error = error
    if adapter is not None and session_id is not None:
        try:
            adapter.delete_session(session_id)
        except BaseException as error:
            if cleanup_error is None:
                cleanup_error = error
    try:
        lifecycle.close()
    except BaseException as error:
        if cleanup_error is None:
            cleanup_error = error
    return cleanup_error


def _close_event_stream(events: Iterable[VideoPropagationFrameEvent]) -> None:
    """Close a generator-style propagation source early when the local command exits."""
    close = getattr(events, "close", None)
    if callable(close):
        close()


def _looks_like_cuda_startup_error(error: Exception) -> bool:
    """Classify a startup failure without importing model-builder exception types at CLI import."""
    message = str(error).lower()
    return any(marker in message for marker in ("cuda", "cudnn", "nvidia driver", "gpu"))


def _format_validation_error(error: ValidationError, *, subject: str = "image") -> str:
    """Collapse Pydantic's multi-line representation into one stable CLI diagnostic."""
    details = error.errors(include_url=False)
    if not details:
        return f"invalid {subject} request"
    first = details[0]
    location = ".".join(str(part) for part in first["loc"])
    message = str(first["msg"])
    return f"invalid {subject} request at {location}: {message}"


def _write_usage_error(message: str) -> int:
    """Emit one input/configuration diagnostic and return the stable usage exit code."""
    _write_error(message)
    return EXIT_USAGE


def _write_json(payload: object) -> None:
    """Emit one strict machine-readable JSON value to standard output."""
    print(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False))


def _write_ndjson_event(event: VideoPropagationFrameEvent) -> None:
    """Emit one propagation frame as exactly one flushed JSON Lines record."""
    print(event.model_dump_json(), flush=True)


def _positive_port(raw_value: str) -> int:
    """Parse an allowed TCP port for the local ASGI convenience command."""
    try:
        port = int(raw_value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("port must be an integer") from error
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError("port must be in [1, 65535]")
    return port


def _write_error(message: str) -> None:
    """Write one safe diagnostic line to stderr without contaminating JSON stdout."""
    print(f"sam3-api: {message}", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
