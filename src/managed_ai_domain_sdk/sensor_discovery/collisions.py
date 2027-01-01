"""Stage-3 Fiber-Collision Harvester & Stage-5 Incremental Sensor Registry.

Implements:
1. Stage-3 Fiber-Collision Harvester:
   - Detects outcome-divergent fiber collisions where two units have near-identical
     sensor projections (||f(x) - f(y)|| <= delta_f) yet opposite ground-truth
     outcomes (outcome(x) != outcome(y)), exposing an unmodeled orthogonal signal.
   - Harvests C_fidelity suspicion residuals and unenumerated[] witness clusters.
2. Stage-5 Incremental Sensor Registry (f' = (f, g)):
   - Manages versioned Tier-0 deterministic sensors ($0 LLM cost) and Tier-1
     Nyquist-bounded semantic transducers.
   - Registers incremental sensors g into f' = (f, g) and emits O(delta)
     evaluation plans that execute ONLY the newly added sensor g while reusing
     100% of cached channel attestations for f.
   - Provides calibrated T2 score fusion and 4-way Tier-2 routing.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

HARVEST_FORMAT = "fiber-collision-harvest/1"
REGISTRY_FORMAT = "sensor-registry/1"
INCREMENTAL_PLAN_FORMAT = "incremental-sensor-plan/1"

PROHIBITED_SOLO_MODELS: frozenset[str] = frozenset(
    {
        "flash_lite",
        "flash-lite",
    }
)


@dataclass(frozen=True)
class EvaluatedUnit:
    """One unit evaluated under the current sensor suite f."""

    unit_id: str
    domain: str
    feature_vector: dict[str, float]
    outcome: int
    c_fidelity: float
    suspicion_score: float
    unenumerated: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> EvaluatedUnit:
        uid = str(raw["unit_id"])
        dom = str(raw.get("domain", "general"))
        fv_raw = raw.get("feature_vector")
        if not isinstance(fv_raw, Mapping) or not fv_raw:
            raise ValueError(f"{uid}: feature_vector must be a non-empty mapping")
        fv = {str(k): float(v) for k, v in fv_raw.items()}
        outcome = 1 if bool(raw["outcome"]) else 0
        cfid = float(raw.get("c_fidelity", 1.0))
        susp = float(raw.get("suspicion_score", 0.0))
        unenum = tuple(str(x).strip() for x in (raw.get("unenumerated") or []) if str(x).strip())
        return cls(
            unit_id=uid,
            domain=dom,
            feature_vector=fv,
            outcome=outcome,
            c_fidelity=cfid,
            suspicion_score=susp,
            unenumerated=unenum,
        )


def _feature_distance(
    a: Mapping[str, float],
    b: Mapping[str, float],
    *,
    metric: str = "linf",
) -> float:
    keys = sorted(set(a.keys()) | set(b.keys()))
    if not keys:
        return 0.0
    diffs = [abs(float(a.get(k, 0.0)) - float(b.get(k, 0.0))) for k in keys]
    if metric == "l2_rms":
        return math.sqrt(sum(d * d for d in diffs) / float(len(keys)))
    if metric == "l2":
        return math.sqrt(sum(d * d for d in diffs))
    if metric == "linf":
        return max(diffs)
    raise ValueError(f"unsupported distance metric {metric!r}; expected 'linf', 'l2', or 'l2_rms'")


def harvest_fiber_collisions(
    units: Sequence[EvaluatedUnit],
    *,
    delta_f: float = 0.15,
    distance_metric: str = "linf",
    c_fidelity_threshold: float = 0.50,
    same_domain_only: bool = True,
) -> dict[str, Any]:
    """Harvest outcome-divergent fiber collisions and C_fidelity unenumerated[] residuals."""
    if delta_f < 0.0 or not math.isfinite(delta_f):
        raise ValueError("delta_f must be finite and >= 0")

    ordered = sorted(units, key=lambda u: u.unit_id)
    collisions: list[dict[str, Any]] = []
    for i in range(len(ordered)):
        ux = ordered[i]
        for j in range(i + 1, len(ordered)):
            uy = ordered[j]
            if ux.outcome == uy.outcome:
                continue
            if same_domain_only and ux.domain != uy.domain:
                continue
            dist = _feature_distance(ux.feature_vector, uy.feature_vector, metric=distance_metric)
            if dist <= delta_f:
                defect_u, clean_u = (ux, uy) if ux.outcome == 1 else (uy, ux)
                collisions.append(
                    {
                        "clean_unit_id": clean_u.unit_id,
                        "defect_unit_id": defect_u.unit_id,
                        "distance": round(dist, 6),
                        "domain": defect_u.domain,
                        "metric": distance_metric,
                        "unenumerated_union": sorted(set(defect_u.unenumerated) | set(clean_u.unenumerated)),
                    }
                )
    collisions.sort(key=lambda c: (c["distance"], c["defect_unit_id"], c["clean_unit_id"]))

    residuals: list[dict[str, Any]] = []
    witness_counts: Counter[str] = Counter()
    witness_units: dict[str, list[str]] = {}
    for u in ordered:
        low_fid = u.c_fidelity < c_fidelity_threshold
        has_unenum = len(u.unenumerated) > 0
        if low_fid or has_unenum:
            residuals.append(
                {
                    "c_fidelity": round(u.c_fidelity, 4),
                    "domain": u.domain,
                    "low_fidelity": low_fid,
                    "outcome": u.outcome,
                    "suspicion_score": round(u.suspicion_score, 4),
                    "unenumerated": list(u.unenumerated),
                    "unit_id": u.unit_id,
                }
            )
            for tag in set(u.unenumerated):
                witness_counts[tag] += 1
                witness_units.setdefault(tag, []).append(u.unit_id)

    residuals.sort(key=lambda r: (r["c_fidelity"], -r["suspicion_score"], r["unit_id"]))
    clusters = [
        {
            "count": count,
            "recommended_tier": "tier0_deterministic" if count >= 2 else "tier1_transducer",
            "unit_ids": sorted(witness_units[tag]),
            "witness": tag,
        }
        for tag, count in sorted(witness_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    ]

    doc: dict[str, Any] = {
        "collisions": collisions,
        "format": HARVEST_FORMAT,
        "parameters": {
            "c_fidelity_threshold": c_fidelity_threshold,
            "delta_f": delta_f,
            "distance_metric": distance_metric,
            "same_domain_only": same_domain_only,
        },
        "residual_clusters": clusters,
        "residuals": residuals,
        "summary": {
            "collision_count": len(collisions),
            "residual_cluster_count": len(clusters),
            "residual_unit_count": len(residuals),
            "unit_count": len(ordered),
        },
    }
    canonical = json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    doc["content_sha256"] = hashlib.sha256(canonical).hexdigest()
    return doc


@dataclass(frozen=True)
class SensorSpec:
    """Declarative specification for one Tier-0 or Tier-1 sensor channel."""

    sensor_id: str
    version: str
    tier: str
    domains: tuple[str, ...]
    q_levels: int = 4
    model_floor: str | None = None
    max_batch_size: int | None = None
    origin_collision_ids: tuple[str, ...] = ()

    def validate(self) -> None:
        if not self.sensor_id.strip():
            raise ValueError("sensor_id must be non-empty")
        if not self.version.strip():
            raise ValueError("version must be non-empty")
        if self.tier not in ("tier0_deterministic", "tier1_transducer"):
            raise ValueError(f"unsupported tier {self.tier!r}")
        if not self.domains:
            raise ValueError("domains must be non-empty")
        if self.tier == "tier1_transducer":
            if self.q_levels < 2 or self.q_levels > 4:
                raise ValueError(f"tier1_transducer q_levels={self.q_levels} must be in [2, 4]")
            mf = (self.model_floor or "").strip().lower()
            if not mf or mf in PROHIBITED_SOLO_MODELS or "flash_lite" in mf or "flash-lite" in mf:
                raise ValueError(f"tier1_transducer requires model_floor >= 'flash', got {self.model_floor!r}")
            if "code" in {d.lower() for d in self.domains}:
                if self.max_batch_size is None or self.max_batch_size < 1 or self.max_batch_size > 5:
                    raise ValueError("tier1_transducer covering 'code' must set max_batch_size in [1, 5]")

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> SensorSpec:
        spec = cls(
            sensor_id=str(raw["sensor_id"]),
            version=str(raw["version"]),
            tier=str(raw["tier"]),
            domains=tuple(str(d).lower() for d in raw["domains"]),
            q_levels=int(raw.get("q_levels", 4)),
            model_floor=None if raw.get("model_floor") is None else str(raw["model_floor"]),
            max_batch_size=None if raw.get("max_batch_size") is None else int(raw["max_batch_size"]),
            origin_collision_ids=tuple(str(x) for x in (raw.get("origin_collision_ids") or [])),
        )
        spec.validate()
        return spec

    def to_dict(self) -> dict[str, Any]:
        return {
            "domains": list(self.domains),
            "max_batch_size": self.max_batch_size,
            "model_floor": self.model_floor,
            "origin_collision_ids": list(self.origin_collision_ids),
            "q_levels": self.q_levels,
            "sensor_id": self.sensor_id,
            "tier": self.tier,
            "version": self.version,
        }


@dataclass(frozen=True)
class SensorCatalog:
    """Immutable Stage-5 sensor catalog supporting incremental extension f' = (f, g)."""

    registry_version: int
    sensors: tuple[SensorSpec, ...]

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> SensorCatalog:
        if raw.get("format") != REGISTRY_FORMAT:
            raise ValueError(f"expected format {REGISTRY_FORMAT!r}")
        ver = int(raw["registry_version"])
        specs = tuple(SensorSpec.from_dict(s) for s in raw.get("sensors", []))
        ids = [s.sensor_id for s in specs]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate sensor_id in registry")
        return cls(registry_version=ver, sensors=specs)

    def register_incremental(self, new_sensor: SensorSpec) -> SensorCatalog:
        """Return extended registry f' = (f, g) with version bumped and all existing sensors preserved."""
        new_sensor.validate()
        if any(s.sensor_id == new_sensor.sensor_id for s in self.sensors):
            raise ValueError(f"sensor_id {new_sensor.sensor_id!r} already registered")
        return SensorCatalog(
            registry_version=self.registry_version + 1,
            sensors=self.sensors + (new_sensor,),
        )

    def to_dict(self) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "format": REGISTRY_FORMAT,
            "registry_version": self.registry_version,
            "sensor_count": len(self.sensors),
            "sensors": [s.to_dict() for s in self.sensors],
        }
        canonical = json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        doc["content_sha256"] = hashlib.sha256(canonical).hexdigest()
        return doc


SensorRegistry = SensorCatalog


BUILTIN_TIER0_SENSORS: tuple[SensorSpec, ...] = (
    SensorSpec(
        sensor_id="U3_cross_stack_schema_and_filter_conservation",
        version="1.0",
        tier="tier0_deterministic",
        domains=("code", "presentation", "products"),
        q_levels=2,
        model_floor=None,
        max_batch_size=None,
    ),
)


def default_builtin_registry() -> SensorRegistry:
    """Return the built-in Stage-5 Tier-0 sensor registry (``sensor-registry/1``)."""
    for spec in BUILTIN_TIER0_SENSORS:
        spec.validate()
    return SensorRegistry(registry_version=1, sensors=BUILTIN_TIER0_SENSORS)


def plan_incremental_extension(
    previous_registry: SensorRegistry,
    new_sensor: SensorSpec,
    target_ids: Sequence[str],
    cached_attestations: Mapping[tuple[str, str, str], Any],
) -> tuple[SensorRegistry, dict[str, Any]]:
    """Extend f -> f'=(f, g) and plan O(delta_g) execution with ZERO re-runs of cached f channels.

    `cached_attestations` keys are (target_id, sensor_id, sensor_version).
    """
    extended = previous_registry.register_incremental(new_sensor)
    reused_cached = 0
    to_execute: list[dict[str, str]] = []
    cached_re_runs = 0

    for tid in sorted(target_ids):
        for spec in extended.sensors:
            ckey = (tid, spec.sensor_id, spec.version)
            if ckey in cached_attestations:
                reused_cached += 1
            else:
                if spec.sensor_id != new_sensor.sensor_id:
                    cached_re_runs += 1
                to_execute.append(
                    {
                        "sensor_id": spec.sensor_id,
                        "sensor_version": spec.version,
                        "target_id": tid,
                        "tier": spec.tier,
                    }
                )

    total_slots = len(target_ids) * len(extended.sensors)
    plan: dict[str, Any] = {
        "cached_existing_reruns": cached_re_runs,
        "format": INCREMENTAL_PLAN_FORMAT,
        "new_sensor": new_sensor.to_dict(),
        "previous_registry_version": previous_registry.registry_version,
        "reused_cached_slots": reused_cached,
        "target_count": len(target_ids),
        "to_execute": to_execute,
        "to_execute_count": len(to_execute),
        "total_slots": total_slots,
        "updated_registry_version": extended.registry_version,
    }
    canonical = json.dumps(plan, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    plan["content_sha256"] = hashlib.sha256(canonical).hexdigest()
    return extended, plan


def fuse_incremental_scores(
    *,
    p_t1: float,
    p_g0: float = 0.0,
    p_g1: float = 0.0,
) -> float:
    """Calibrated T2 score fusion combining cached T1, Tier-0 g0, and incremental Tier-1 g1."""
    if p_g0 >= 0.85:
        return round(max(p_t1, p_g0, p_g1), 6)
    if p_g1 >= 0.70 and p_t1 < 0.50:
        return round(0.25 * p_t1 + 0.75 * p_g1, 6)
    return round(0.55 * p_t1 + 0.45 * p_g1, 6)


def route_attestation(
    *,
    suspicion_score: float,
    c_code: float,
    c_fidelity: float,
) -> str:
    """Calibrated 4-way disposition router for Tier-2 attestations."""
    if suspicion_score >= 0.50 or (c_code < 0.70 and c_fidelity < 0.50):
        return "escalate_frontier_and_consider_stage5_compilation"
    if suspicion_score < 0.35 and c_fidelity >= 0.75:
        return "skip_attested_clean"
    if c_code >= 0.70 and c_fidelity < 0.50:
        return "incremental_graph_ingestion"
    if c_code < 0.70 and c_fidelity >= 0.50:
        return "deep_focused_lens_probe"
    return "focused_lens_review"
