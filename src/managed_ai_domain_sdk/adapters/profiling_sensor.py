"""Process adapter for an external profiling sensor-discovery CLI.

This is the only SDK module that starts a process. Contract and port modules never
import it; callers reach it through `managed_ai_domain_sdk.sensor_binding` (kept for
existing importers) or import it explicitly.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..types import DomainSdkError, require, strict_json_loads

CREATE_NO_WINDOW: int = (
    getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) if os.name == "nt" else 0
)

_OPERATION_RE = re.compile(r"^[a-z][a-z0-9-]{0,63}\Z")

# src/managed_ai_domain_sdk/adapters/profiling_sensor.py -> repository root
_DEFAULT_ANCHOR = Path(__file__).resolve().parents[3]


def locate_profiling_cli(anchor_dir: Path | None = None) -> Path | None:
    """Locate the sibling profiler CLI script via PROFILING_CLI or ancestor scan."""
    env_cli = os.environ.get("PROFILING_CLI")
    if env_cli:
        cand = Path(env_cli).expanduser()
        if cand.is_file():
            return cand
    base = (anchor_dir or _DEFAULT_ANCHOR).resolve()
    for ancestor in base.parents[:4]:
        cand = ancestor / "profiling" / "trunk" / "profiling.py"
        if cand.is_file():
            return cand
    return None


def invoke_profiling_sensor_discovery(
    operation: str,
    extra_args: Sequence[str] = (),
    *,
    profiling_cli: Path | None = None,
    allowed_operations: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Run sensor-discovery in-process by default, or delegate to an explicit `profiling_cli`."""
    require(
        isinstance(operation, str) and bool(_OPERATION_RE.match(operation)),
        f"unsupported sensor-discovery operation {operation!r}",
    )
    if allowed_operations is not None:
        require(
            operation in allowed_operations,
            f"unsupported sensor-discovery operation {operation!r}",
        )
    label = f"profiling sensor-discovery {operation}"
    if profiling_cli is None:
        from ..sensor_discovery import cli as sd_cli

        try:
            code, result = sd_cli.dispatch_operation(operation, list(extra_args))
        except (ValueError, KeyError, TypeError, OSError) as exc:
            raise DomainSdkError(f"{label}: in-process probe failed ({exc})") from exc
        require(code == 0, f"{label}: probe failed (exit {code})")
        require(isinstance(result, dict) and bool(result), f"{label}: empty probe output")
        if operation == "self-check":
            require(result.get("all_passed") is True, f"{label}: probe failed self-check")
        return result
    cli = profiling_cli
    require(
        cli.is_file(), f"{label}: profiling.py not found; set PROFILING_CLI"
    )
    try:
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-X",
                "utf8",
                str(cli),
                "sensor-discovery",
                operation,
                *extra_args,
            ],
            capture_output=True,
            check=False,
            creationflags=CREATE_NO_WINDOW,
        )
    except OSError as exc:
        raise DomainSdkError(f"{label}: could not run probe ({exc})") from exc
    require(
        proc.returncode == 0,
        f"{label}: probe failed (exit {proc.returncode}): "
        f"{proc.stderr.decode('utf-8', errors='replace').strip()}",
    )
    require(bool(proc.stdout.strip()), f"{label}: empty probe output")
    try:
        result = strict_json_loads(proc.stdout)
    except DomainSdkError as exc:
        raise DomainSdkError(f"{label}: invalid probe output ({exc})") from exc
    require(bool(result), f"{label}: empty probe output")
    if operation == "self-check":
        require(result.get("all_passed") is True, f"{label}: probe failed self-check")
    return result
