"""Pure-leaf immutable types, schema constants, and strict JSON/hashing primitives."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

LIFECYCLE_SCHEMA = "domain-sdk-lifecycle/1"
COVERAGE_SCHEMA = "domain-sdk-coverage/1"
ATTENTION_SCHEMA = "domain-sdk-attention/1"
GROWTH_BOUNDS_SCHEMA = "growth-bounds/1"
OPEN_UNKNOWN_SCHEMA = "open-unknown/1"
ECOSYSTEM_OWNERSHIP_SCHEMA = "ecosystem-ownership/1"
SENSOR_BINDING_SCHEMA = "domain-sdk-sensor-binding/1"
MANIFEST_AUDIT_SCHEMA = "domain-sdk-manifest-audit/1"
SELF_CHECK_SCHEMA = "domain-sdk-self-check/1"

DOMAIN_FORMAT = "managed-ai-domain/1"
CATALOGUE_FORMAT = "managed-ai-source-catalogue/1"
# Coordination-layer orientation wire schema IDs (also aliased under COORD_* for clarity;
# the node component uses the NODE_* wire IDs below).
CLUSTER_ORIENTATION_CUE_SCHEMA = "cluster-orientation-cue/1"
ORIENTATION_RECEIPT_SCHEMA = "orientation-receipt/1"
COORD_CLUSTER_ORIENTATION_CUE_SCHEMA = CLUSTER_ORIENTATION_CUE_SCHEMA
COORD_ORIENTATION_RECEIPT_SCHEMA = ORIENTATION_RECEIPT_SCHEMA
NODE_CLUSTER_ORIENTATION_CUE_SCHEMA = "node-cluster-orientation-cue/1"
NODE_ORIENTATION_RECEIPT_SCHEMA = "node-orientation-receipt/1"
SENSOR_REGISTRY_FORMAT = "sensor-registry/1"

DEFAULT_MAX_CHUNK_BYTES = 12288
DEFAULT_OVERLAP_BYTES = 1024
MAX_LENS_DIMENSIONS = 10
OWNERSHIP_ROLES: frozenset[str] = frozenset(
    {
        "horizontal_platform",
        "vertical_domain",
        "host_app",
        "tooling",
        "legacy_frozen",
        "external_mirror",
    }
)
_SCOPE_BOUNDARY_KEYS: frozenset[str] = frozenset(
    {
        "declared_summary",
        "domain_id",
        "forbidden_scope_tokens",
        "owns_clis",
        "owns_modalities",
        "owns_schemas",
        "role",
    }
)
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}\Z")

# Windows process-creation flag kept as a plain value for existing importers.
# This module never starts processes; process launch lives in
# `managed_ai_domain_sdk.adapters.profiling_sensor`.
CREATE_NO_WINDOW: int = 0x08000000 if sys.platform == "win32" else 0


class DomainSdkError(ValueError):
    """Raised when a domain contract, manifest pin, or invariant check fails."""


def require(condition: bool, message: str) -> None:
    """Assert an invariant unconditionally (never stripped under python -O)."""
    if not condition:
        raise DomainSdkError(message)


def qualify_probe_evidence(evidence: Mapping[str, Any]) -> dict[str, Any]:
    """Qualify an independently scoped observation reported by a sensor."""
    require(isinstance(evidence, Mapping), "probe_evidence must be an object")
    if not evidence:
        return {
            "coverage_pct": 0.0,
            "incomplete_reason": "missing_probe_evidence",
            "status": "missing",
        }

    attribution = ("sensor_id", "sensor_layer", "predicate_owner", "scope_ref")
    for field in attribution:
        value = evidence.get(field)
        require(isinstance(value, str) and bool(value.strip()), f"probe_evidence requires {field}")

    status = evidence.get("status")
    require(status in ("succeeded", "failed", "not_run"), "invalid probe_evidence status")
    eligible = evidence.get("eligible")
    inspected = evidence.get("inspected")
    not_applicable = evidence.get("not_applicable", 0)
    for count in (eligible, inspected, not_applicable):
        require(type(count) is int and count >= 0, "probe counts must be non-negative integers")
    require(inspected <= eligible, "probe inspected count exceeds eligible count")
    require(status != "not_run" or inspected == 0, "an unrun probe cannot inspect subjects")

    evidence_ref = evidence.get("evidence_ref")
    violations = evidence.get("violation_count")
    if status == "succeeded":
        require(
            isinstance(evidence_ref, str) and bool(evidence_ref.strip()),
            "successful probe requires an evidence_ref",
        )
        require(type(violations) is int and violations >= 0, "invalid probe violation_count")
        require(inspected > 0 or violations == 0, "violations require inspected subjects")
    else:
        require(violations is None, "failed or unrun probe cannot report a violation_count")

    report = {
        **{field: evidence[field] for field in attribution},
        "coverage_pct": 100.0 * inspected / eligible if status == "succeeded" and eligible else 0.0,
        "coverage_unknown": eligible - inspected if status == "succeeded" else eligible,
        "eligible": eligible,
        "evidence_ref": evidence_ref,
        "inspected": inspected,
        "not_applicable": not_applicable,
        "status": status,
        "violation_count": violations if inspected else None,
    }
    if status != "succeeded":
        report["incomplete_reason"] = "probe_failed" if status == "failed" else "probe_not_run"
    elif eligible == 0:
        report["incomplete_reason"] = "no_probe_subjects"
    elif inspected != eligible:
        report["incomplete_reason"] = "incomplete_probe_coverage"
    elif violations:
        report["incomplete_reason"] = "probe_violations"
    return report


def sha256_bytes(data: bytes) -> str:
    """Lowercase hex SHA-256 digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    """Lowercase hex SHA-256 digest of UTF-8 encoded text."""
    return sha256_bytes(text.encode("utf-8"))


def _unique_object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise DomainSdkError(f"duplicate JSON key: {key!r}")
        out[key] = value
    return out


def _reject_non_finite(token: str) -> Any:
    raise DomainSdkError(f"non-finite JSON constant not allowed: {token!r}")


def _parse_finite_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise DomainSdkError(f"non-finite JSON number not allowed: {token!r}")
    return value


# Deepest array/object nesting strict_json_loads accepts on every interpreter, whatever its
# recursion settings. A top-level container is depth 1; a scalar root is depth 0.
_MAX_JSON_NESTING = 256
_JSON_CONTAINERS = (dict, list)


def _json_nesting_exceeds(value: Any, limit: int) -> bool:
    """True when decoded arrays/objects nest deeper than ``limit``, walked level by level."""
    level: list[Any] = [value] if isinstance(value, _JSON_CONTAINERS) else []
    depth = 0
    while level:
        depth += 1
        if depth > limit:
            return True
        level = [
            child
            for item in level
            for child in (item.values() if isinstance(item, dict) else item)
            if isinstance(child, _JSON_CONTAINERS)
        ]
    return False


def strict_json_loads(
    raw: bytes | str,
    *,
    label: str = "JSON",
    require_object: bool = True,
) -> Any:
    """Decode strict UTF-8 JSON refusing duplicate keys, NaN/Infinity and deep nesting."""
    if isinstance(raw, bytes):
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise DomainSdkError(f"{label}: invalid UTF-8 ({exc})") from exc
    else:
        text = raw
    try:
        parsed: Any = json.loads(
            text,
            object_pairs_hook=_unique_object_pairs,
            parse_constant=_reject_non_finite,
            parse_float=_parse_finite_float,
        )
    except json.JSONDecodeError as exc:
        raise DomainSdkError(f"{label}: invalid JSON ({exc})") from exc
    except RecursionError as exc:
        raise DomainSdkError(f"{label}: JSON nesting too deep") from exc
    if _json_nesting_exceeds(parsed, _MAX_JSON_NESTING):
        raise DomainSdkError(f"{label}: JSON nesting too deep")
    if require_object and not isinstance(parsed, dict):
        raise DomainSdkError(f"{label}: expected a top-level JSON object")
    return parsed


def strict_json_dumps(doc: Mapping[str, Any], *, indent: int | None = 2) -> str:
    """Deterministic sorted-key JSON serialization disallowing NaN/Infinity."""
    return json.dumps(doc, sort_keys=True, indent=indent, allow_nan=False)


def canonical_json_bytes(doc: Any) -> bytes:
    """Sorted-key compact UTF-8 JSON used for content digests (NaN/Infinity refused)."""
    return json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def seal_document(doc: Mapping[str, Any]) -> dict[str, Any]:
    """Attach canonical content_sha256 over the sorted compact JSON representation."""
    payload = {k: v for k, v in doc.items() if k != "content_sha256"}
    canonical = canonical_json_bytes(payload)
    sealed = dict(payload)
    sealed["content_sha256"] = sha256_bytes(canonical)
    return sealed


@dataclass(frozen=True)
class CalibratedScoutSpec:
    """Domain-neutral structural descriptor for an observer/runner configuration.

    Carries caller-supplied runner metadata and an optional SHA-256 receipt pin without
    encoding model-family bans, effort enums, or hardcoded scout tiers in the horizontal SDK.
    """

    model_id: str
    effort: str = ""
    calibration_receipt_sha: str = ""
    scout_tier: str = ""

    def validate(self) -> None:
        require(
            isinstance(self.model_id, str) and bool(self.model_id.strip()),
            "model_id must be a non-empty string",
        )
        require(isinstance(self.effort, str), "effort must be a string")
        require(isinstance(self.scout_tier, str), "scout_tier must be a string")
        require(
            isinstance(self.calibration_receipt_sha, str),
            "calibration_receipt_sha must be a string",
        )
        if self.calibration_receipt_sha:
            require(
                bool(_SHA256_HEX_RE.match(self.calibration_receipt_sha)),
                "calibration_receipt_sha must be a 64-character lowercase hex digest when provided",
            )

    def to_dict(self) -> dict[str, str]:
        out: dict[str, str] = {"model_id": self.model_id.strip()}
        if self.effort.strip():
            out["effort"] = self.effort.strip().lower()
        if self.calibration_receipt_sha:
            out["calibration_receipt_sha"] = self.calibration_receipt_sha
        if self.scout_tier.strip():
            out["scout_tier"] = self.scout_tier.strip()
        return out


@dataclass(frozen=True)
class AttestationKey:
    """Content-addressed incremental attestation key for Tier 0/1/2 coverage."""

    anchor_id: str
    chunk_index: int
    chunk_blob_hash: str
    interface_slice_sha256: str
    sensor_version: str
    policy_context_sha: str

    def digest(self) -> str:
        raw = "|".join(
            (
                self.anchor_id,
                str(self.chunk_index),
                self.chunk_blob_hash,
                self.interface_slice_sha256,
                self.sensor_version,
                self.policy_context_sha,
            )
        ).encode("utf-8")
        return sha256_bytes(raw)

    def to_dict(self) -> dict[str, Any]:
        return {
            "anchor_id": self.anchor_id,
            "chunk_blob_hash": self.chunk_blob_hash,
            "chunk_index": self.chunk_index,
            "interface_slice_sha256": self.interface_slice_sha256,
            "key_sha256": self.digest(),
            "policy_context_sha": self.policy_context_sha,
            "sensor_version": self.sensor_version,
        }


@dataclass(frozen=True)
class CoverageMeters:
    """Universal 5-meter 'Ingestion Done' coverage snapshot."""

    anchors_pct: float
    static_flags_open: int
    stage5_hits: int
    attestations_fresh_pct: float
    escalations_open: int
    ingestion_done: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "anchors_pct": round(self.anchors_pct, 4),
            "attestations_fresh_pct": round(self.attestations_fresh_pct, 4),
            "escalations_open": self.escalations_open,
            "ingestion_done": self.ingestion_done,
            "stage5_hits": self.stage5_hits,
            "static_flags_open": self.static_flags_open,
        }


def validate_ownership_metadata(manifest_doc: Mapping[str, Any]) -> dict[str, Any]:
    """Validate optional `ownership_role` and `scope_boundary` fields on a domain manifest.

    Backward-compatible: returns ``declared=False, valid=True`` when both fields are omitted.
    Fails closed via ``DomainSdkError`` when malformed or unknown roles are supplied.
    """
    role_raw = manifest_doc.get("ownership_role")
    sb_raw = manifest_doc.get("scope_boundary")
    if role_raw is None and sb_raw is None:
        return {"declared": False, "ownership_role": None, "scope_boundary": None, "valid": True}

    resolved_role: str | None = None
    if role_raw is not None:
        require(
            isinstance(role_raw, str) and role_raw in OWNERSHIP_ROLES,
            f"ownership_role must be one of {sorted(OWNERSHIP_ROLES)}, got {role_raw!r}",
        )
        assert isinstance(role_raw, str)
        resolved_role = role_raw

    resolved_sb: dict[str, Any] | None = None
    if sb_raw is not None:
        require(isinstance(sb_raw, Mapping), "scope_boundary must be a JSON object")
        assert isinstance(sb_raw, Mapping)
        unknown = set(sb_raw.keys()) - _SCOPE_BOUNDARY_KEYS
        require(not unknown, f"unknown scope_boundary keys: {sorted(unknown)}")
        sb_role = sb_raw.get("role", resolved_role)
        require(
            isinstance(sb_role, str) and sb_role in OWNERSHIP_ROLES,
            f"scope_boundary.role must be one of {sorted(OWNERSHIP_ROLES)}",
        )
        assert isinstance(sb_role, str)
        if resolved_role is not None:
            require(
                sb_role == resolved_role,
                f"ownership_role ({resolved_role!r}) disagrees with scope_boundary.role "
                f"({sb_role!r})",
            )
        domain_raw = sb_raw.get("domain_id")
        if domain_raw is not None:
            require(isinstance(domain_raw, str) and bool(domain_raw.strip()), "invalid domain_id")
        summary_raw = sb_raw.get("declared_summary", "")
        require(isinstance(summary_raw, str), "declared_summary must be a string")
        normalized_lists: dict[str, list[str]] = {}
        for key in ("forbidden_scope_tokens", "owns_clis", "owns_modalities", "owns_schemas"):
            seq = sb_raw.get(key)
            if seq is None:
                normalized_lists[key] = []
                continue
            require(isinstance(seq, list), f"{key} must be a list of strings")
            assert isinstance(seq, list)
            clean_items: list[str] = []
            for item in seq:
                require(
                    isinstance(item, str) and bool(item.strip()),
                    f"{key} entries must be non-empty strings",
                )
                clean_items.append(item.strip())
            normalized_lists[key] = list(dict.fromkeys(clean_items))
        resolved_role = sb_role
        resolved_sb = {
            "declared_summary": summary_raw.strip(),
            "domain_id": domain_raw.strip() if isinstance(domain_raw, str) else None,
            "role": sb_role,
            **normalized_lists,
        }

    return {
        "declared": True,
        "ownership_role": resolved_role,
        "scope_boundary": resolved_sb,
        "valid": True,
    }
