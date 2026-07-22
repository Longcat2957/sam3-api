"""Regression coverage for the Docker context and offline asset allowlist."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def test_static_container_packaging_contract() -> None:
    """The Dockerfiles and manifest agree without a multi-gigabyte image build."""
    project_root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [sys.executable, "scripts/validate_container.py", "--root", str(project_root)],
        cwd=project_root,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "container packaging contract: OK"
