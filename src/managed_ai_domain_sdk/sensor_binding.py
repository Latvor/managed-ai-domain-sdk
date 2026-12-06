"""Domain-neutral sensor-binding structural validation and profiling adapter entry points.

Validation here is pure structural framing: it checks JSON envelope shapes, chunking bounds,
caller-supplied batch policies, and unique channel identifiers without encoding scout tiers,
model-family bans, Nyquist channel laws, or vertical transducer enums.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .types import (
    DEFAULT_MAX_CHUNK_BYTES,
    SENSOR_BINDING_SCHEMA,
    CalibratedScoutSpec,
    require,
    seal_document,
)

# Re-exported for importers that read these names from this module.
from .types import CREATE_NO_WINDOW as CREATE_NO_WINDOW
from .types import DomainSdkError as DomainSdkError
from .types import strict_json_loads as strict_json_loads


def _validate_channels(channels: list[Any]) -> dict[str, int]:
    seen: set[str] = set()
    tier_counts: dict[str, int] = {}
    for ch in channels:
        require(isinstance(ch, Mapping), "channel entry must be an object")
        cid = ch.get("sensor_id")
        tier = ch.get("tier")
        require(isinstance(cid, str) and bool(cid.strip()), "channel requires non-empty sensor_id")
        assert isinstance(cid, str)
        require(cid not in seen, f"duplicate channel sensor_id {cid!r}")
        seen.add(cid)
        require(isinstance(tier, str) and bool(tier.strip()), "channel requires non-empty tier")
        assert isinstance(tier, str)
        tier_key = tier.strip()
        tier_counts[tier_key] = tier_counts.get(tier_key, 0) + 1
    return dict(sorted(tier_counts.items()))


def validate_sensor_binding(
    doc: Mapping[str, Any],
    *,
    translate_legacy: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Validate a `domain-sdk-sensor-binding/1` structural framing contract."""
    require(isinstance(doc, Mapping), "sensor binding must be a JSON object")
    fmt = doc.get("schema", doc.get("format"))
    require(fmt == SENSOR_BINDING_SCHEMA, f"expected schema {SENSOR_BINDING_SCHEMA!r}")

    domain_id = str(doc.get("domain_id", "")).strip()
    require(bool(domain_id), "domain_id must be non-empty")

    engine = doc.get("profiling_engine")
    if engine is not None:
        require(isinstance(engine, Mapping), "profiling_engine must be a JSON object")
        assert isinstance(engine, Mapping)
        cmd = engine.get("command")
        require(isinstance(cmd, str) and bool(cmd.strip()), "profiling_engine.command must be non-empty")
        reg_fmt = engine.get("registry_format")
        if reg_fmt is not None:
            require(
                isinstance(reg_fmt, str) and bool(reg_fmt.strip()),
                "profiling_engine.registry_format must be a non-empty string",
            )
        ops = engine.get("operations")
        if ops is not None:
            require(isinstance(ops, list), "profiling_engine.operations must be a list")
            assert isinstance(ops, list)
            for op in ops:
                require(
                    isinstance(op, str) and bool(op.strip()),
                    "profiling_engine.operations entries must be non-empty strings",
                )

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
        type(max_chunk) is int and 64 <= max_chunk <= DEFAULT_MAX_CHUNK_BYTES,
        f"max_chunk_bytes must be in [64, {DEFAULT_MAX_CHUNK_BYTES}]",
    )
    assert isinstance(max_chunk, int)
    require(
        type(overlap) is int and 0 < overlap < max_chunk,
        "overlap_bytes must be in (0, max_chunk_bytes)",
    )

    scout_doc: dict[str, str] | None = None
    policy = doc.get("transducer_policy")
    if policy is not None:
        require(isinstance(policy, Mapping), "transducer_policy must be a JSON object")
        assert isinstance(policy, Mapping)
        scout_raw = policy.get("scout")
        if scout_raw is not None:
            require(isinstance(scout_raw, Mapping), "transducer_policy.scout must be an object")
            assert isinstance(scout_raw, Mapping)
            scout = CalibratedScoutSpec(
                scout_tier=str(scout_raw.get("scout_tier", "")),
                model_id=str(scout_raw.get("model_id", "")),
                effort=str(scout_raw.get("effort", "")),
                calibration_receipt_sha=str(scout_raw.get("calibration_receipt_sha", "")),
            )
            scout.validate()
            scout_doc = scout.to_dict()
        batch = policy.get("batch_policy")
        if batch is None and translate_legacy is not None:
            batch = translate_legacy(policy)
        require(
            isinstance(batch, Mapping) and set(batch) == {"limit", "default_size"},
            "unbound sensor batch policy",
        )
        limit, default = batch["limit"], batch["default_size"]
        require(
            type(limit) is int and type(default) is int and 1 <= default <= limit,
            "invalid normalized sensor batch policy",
        )

    channels = doc.get("channels")
    require(isinstance(channels, list) and len(channels) > 0, "channels must be a non-empty list")
    assert isinstance(channels, list)
    tier_counts = _validate_channels(channels)
    summary: dict[str, Any] = {
        "channel_count": len(channels),
        "channel_tiers": tier_counts,
        "domain_id": domain_id,
        "schema": SENSOR_BINDING_SCHEMA,
        "valid": True,
    }
    if scout_doc is not None:
        summary["scout"] = scout_doc
    return seal_document(summary)


def locate_profiling_cli(anchor_dir: Path | None = None) -> Path | None:
    """Locate sibling `profiling/trunk/profiling.py` via PROFILING_CLI or ancestor scan."""
    from . import adapters

    return adapters.profiling_sensor.locate_profiling_cli(anchor_dir)


def invoke_profiling_sensor_discovery(
    operation: str,
    extra_args: Sequence[str] = (),
    *,
    profiling_cli: Path | None = None,
    allowed_operations: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Delegate to `profiling.py sensor-discovery <op>` with CREATE_NO_WINDOW and strict JSON."""
    from . import adapters

    return adapters.profiling_sensor.invoke_profiling_sensor_discovery(
        operation,
        extra_args,
        profiling_cli=profiling_cli,
        allowed_operations=allowed_operations,
    )
