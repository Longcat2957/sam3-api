"""No-model/no-GPU smoke tests for the package surface."""

from __future__ import annotations

import subprocess
import sys

from sam3_api import PACKAGE_VERSION
from sam3_api.constants import PACKAGE_NAME, UPSTREAM_SAM3_REVISION
from sam3_api.errors import ErrorCode, Sam3ApiError


def test_package_metadata_is_pinned_to_the_approved_reference() -> None:
    """Package metadata exposes the agreed distribution and upstream revision."""
    assert PACKAGE_NAME == "sam3-api"
    assert PACKAGE_VERSION == "0.1.0"
    assert UPSTREAM_SAM3_REVISION == "46957e47805eaa273f4aa7bbbd25a88bca9108ce"


def test_typed_service_error_preserves_a_client_safe_message() -> None:
    """Common errors remain regular Python exceptions before HTTP mapping exists."""
    error = Sam3ApiError(ErrorCode.GPU_RECOVERING, "GPU cleanup in progress", retryable=True)

    assert str(error) == "GPU cleanup in progress"
    assert error.retryable


def test_module_cli_prints_version_without_loading_model_or_cuda() -> None:
    """The CLI entry point is importable and has a stable non-GPU smoke path."""
    result = subprocess.run(
        [sys.executable, "-m", "sam3_api.cli", "--version"],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0
    assert result.stdout.strip() == "sam3-api 0.1.0"
