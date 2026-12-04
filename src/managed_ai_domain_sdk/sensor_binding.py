"""Canonical shared Recursive Sensor-Discovery Binding composing `profiling.py sensor-discovery`."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .types import (
    ALLOWED_MECHANISMS,
    CALIBRATED_SCOUT_TIER,
    CREATE_NO_WINDOW,
    DEFAULT_MAX_CHUNK_BYTES,
    MAX_LENS_DIMENSIONS,
    MAX_NYQUIST_Q,
    SENSOR_BINDING_SCHEMA,
    SENSOR_REGISTRY_FORMAT,
    CalibratedScoutSpec,
    DomainSdkError,
    require,
    seal_document,
    strict_json_loads,
)

REQUIRED_PROFILING_OPS: tuple[str, ...] = (
    "plan-delta",
    "nyquist-gate",
    "harvest-collisions",
    "register-sensor",
)

ACTION_COMPILE_TIER0 = "compile_to_tier0"
ACTION_RETAIN_Q4 = "retain_q4"
ACTION_CAP_Q3_OR_SPLIT = "cap_q3_or_split"
ACTION_PRUNE_NOISY_COLLINEAR = "prune_noisy_collinear"


def classify_nyquist_action(
    *,
    sigma_norm: float,
    kappa_w: float,
    max_abs_r: float = 0.0,
) -> str:
    """Corollary 8.1 + Stage-2 orthogonality channel lifecycle classifier."""
    require(sigma_norm >= 0.0, "sigma_norm must be >= 0")
    require(0.0 <= max_abs_r <= 1.0, "max_abs_r must be in [0, 1]")
    if sigma_norm > 0.25 or max_abs_r > 0.85:
        return ACTION_PRUNE_NOISY_COLLINEAR
    if sigma_norm <= 1e-12 and abs(kappa_w - 1.0) <= 1e-9:
        return ACTION_COMPILE_TIER0
    if sigma_norm <= 0.125:
        return ACTION_RETAIN_Q4
    return ACTION_CAP_Q3_OR_SPLIT


def _validate_channels(channels: list[Any]) -> tuple[int, int]:
    seen: set[str] = set()
    tier0_n = 0
    tier1_n = 0
    has_residual = False
    for ch in channels:
        require(isinstance(ch, Mapping), "channel entry must be an object")
        cid = ch.get("sensor_id")
        tier = ch.get("tier")
        require(isinstance(cid, str) and bool(cid.strip()), "channel requires non-empty sensor_id")
        assert isinstance(cid, str)
        require(cid not in seen, f"duplicate channel sensor_id {cid!r}")
        seen.add(cid)
        require(tier in ("tier0_deterministic", "tier1_transducer"), f"invalid tier {tier!r}")
        if tier == "tier0_deterministic":
            tier0_n += 1
        else:
            tier1_n += 1
            q_val = ch.get("q_levels")
            require(
                isinstance(q_val, int) and 2 <= q_val <= MAX_NYQUIST_Q,
                f"channel {cid!r} violates Corollary 8.1 Nyquist q <= {MAX_NYQUIST_Q}",
            )
            dims = ch.get("covered_dimensions") or []
            require(
                isinstance(dims, list) and len(dims) <= MAX_LENS_DIMENSIONS,
                f"channel {cid!r} bundles too many dimensions into one Tier-1 prompt",
            )
            if ch.get("open_residual") is True:
                has_residual = True

    require(
        has_residual,
        "channel bank must declare an open_residual (C_fidelity) channel for Stage-3 harvesting",
    )
    return tier0_n, tier1_n


def validate_sensor_binding(
    doc: Mapping[str, Any], *, translate_legacy: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None
) -> dict[str, Any]:
    """Validate a `domain-sdk-sensor-binding/1` contract across any Managed AI domain."""
    require(isinstance(doc, Mapping), "sensor binding must be a JSON object")
    fmt = doc.get("schema", doc.get("format"))
    require(fmt == SENSOR_BINDING_SCHEMA, f"expected schema {SENSOR_BINDING_SCHEMA!r}")

    domain_id = str(doc.get("domain_id", "")).strip()
    require(bool(domain_id), "domain_id must be non-empty")

    engine = doc.get("profiling_engine")
    require(isinstance(engine, Mapping), "profiling_engine must be a JSON object")
    assert isinstance(engine, Mapping)
    require(
        engine.get("command") == "sensor-discovery",
        "profiling_engine.command must be 'sensor-discovery'",
    )
    require(
        engine.get("registry_format") == SENSOR_REGISTRY_FORMAT,
        f"registry_format must be {SENSOR_REGISTRY_FORMAT!r}",
    )
    ops = engine.get("operations")
    require(isinstance(ops, list), "profiling_engine.operations must be a list")
    assert isinstance(ops, list)
    missing_ops = [op for op in REQUIRED_PROFILING_OPS if op not in ops]
    require(not missing_ops, f"missing required profiling sensor-discovery ops: {missing_ops}")

    chunking = doc.get("chunking")
    require(isinstance(chunking, Mapping), "chunking policy must be a JSON object")
    assert isinstance(chunking, Mapping)
    require(
        chunking.get("no_middle_truncation") is True,
        "No-Middle-Truncation Law requires no_middle_truncation=true",
    )
    max_chunk = chunking.get("max_chunk_bytes")
    overlap = chunking.get("overlap_bytes")
    require(
        isinstance(max_chunk, int) and 64 <= max_chunk <= DEFAULT_MAX_CHUNK_BYTES,
        f"max_chunk_bytes must be in [64, {DEFAULT_MAX_CHUNK_BYTES}]",
    )
    assert isinstance(max_chunk, int)
    require(
        isinstance(overlap, int) and 0 < overlap < max_chunk,
        "overlap_bytes must be in (0, max_chunk_bytes)",
    )

    policy = doc.get("transducer_policy")
    require(isinstance(policy, Mapping), "transducer_policy must be a JSON object")
    assert isinstance(policy, Mapping)
    scout_raw = policy.get("scout")
    require(
        isinstance(scout_raw, Mapping),
        "transducer_policy.scout must be an object with "
        "(scout_tier, model_id, effort, calibration_receipt_sha)",
    )
    assert isinstance(scout_raw, Mapping)
    scout = CalibratedScoutSpec(
        scout_tier=str(scout_raw.get("scout_tier", "")),
        model_id=str(scout_raw.get("model_id", "")),
        effort=str(scout_raw.get("effort", "")),
        calibration_receipt_sha=str(scout_raw.get("calibration_receipt_sha", "")),
    )
    scout.validate()
    require(
        policy.get("mechanism") in ALLOWED_MECHANISMS,
        "mechanism must be an allowed Mechanism A contract",
    )
    max_dims = policy.get("max_dimensions_per_prompt")
    require(
        isinstance(max_dims, int) and 1 <= max_dims <= MAX_LENS_DIMENSIONS,
        "monolithic checklist refused: max_dimensions_per_prompt "
        f"must be in [1, {MAX_LENS_DIMENSIONS}]",
    )
    batch = policy.get("batch_policy")
    if batch is None and translate_legacy is not None:
        batch = translate_legacy(policy)
    require(isinstance(batch, Mapping) and set(batch) == {"limit", "default_size"},
            "unbound sensor batch policy")
    limit, default = batch["limit"], batch["default_size"]
    require(type(limit) is int and type(default) is int and 1 <= default <= limit,
            "invalid normalized sensor batch policy")

    channels = doc.get("channels")
    require(isinstance(channels, list) and len(channels) > 0, "channels must be a non-empty list")
    assert isinstance(channels, list)
    tier0_n, tier1_n = _validate_channels(channels)
    return seal_document(
        {
            "channel_count": len(channels),
            "domain_id": domain_id,
            "has_open_residual": True,
            "schema": SENSOR_BINDING_SCHEMA,
            "scout": scout.to_dict(),
            "scout_tier": CALIBRATED_SCOUT_TIER,
            "tier0_count": tier0_n,
            "tier1_count": tier1_n,
            "valid": True,
        }
    )


def locate_profiling_cli(anchor_dir: Path | None = None) -> Path | None:
    """Locate sibling `profiling/trunk/profiling.py` via PROFILING_CLI or ancestor scan."""
    env_cli = os.environ.get("PROFILING_CLI")
    if env_cli:
        cand = Path(env_cli).expanduser()
        if cand.is_file():
            return cand
    base = (anchor_dir or Path(__file__).resolve().parents[2]).resolve()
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
) -> dict[str, Any]:
    """Delegate to `profiling.py sensor-discovery <op>` with CREATE_NO_WINDOW and strict JSON."""
    allowed = (*REQUIRED_PROFILING_OPS, "self-check")
    require(operation in allowed, f"unsupported sensor-discovery operation {operation!r}")
    label = f"profiling sensor-discovery {operation}"
    cli = profiling_cli or locate_profiling_cli()
    require(cli is not None and cli.is_file(), f"{label}: profiling.py not found; set PROFILING_CLI")
    assert cli is not None
    try:
        proc = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", str(cli), "sensor-discovery", operation, *extra_args],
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
