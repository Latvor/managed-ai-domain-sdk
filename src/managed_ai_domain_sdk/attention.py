"""Orthogonal (R_known, U_graph) queues, Jaccard symmetry, T->T conservation, and cost-flow."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .types import ATTENTION_SCHEMA, require, seal_document


@dataclass(frozen=True)
class AttentionCandidate:
    """Entity scored by hidden information potential i_pot and graph explicitness c_graph."""

    entity_id: str
    i_pot: float
    c_graph: float
    dominant_axis: str = "general"

    def validate(self) -> None:
        require(bool(self.entity_id.strip()), "entity_id must be non-empty")
        require(0.0 <= self.i_pot <= 1.0 and math.isfinite(self.i_pot), "i_pot must be in [0, 1]")
        require(
            0.0 <= self.c_graph <= 1.0 and math.isfinite(self.c_graph), "c_graph must be in [0, 1]"
        )


def build_attention_queues(candidates: Sequence[AttentionCandidate]) -> dict[str, Any]:
    """Emit separate Known-Graph Risk (R_known) and Graph-Underrepresentation (U_graph) queues."""
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for cand in candidates:
        cand.validate()
        require(cand.entity_id not in seen, f"duplicate candidate entity_id {cand.entity_id!r}")
        seen.add(cand.entity_id)
        r_known = cand.i_pot * cand.c_graph
        u_graph = cand.i_pot * (1.0 - cand.c_graph)
        rows.append(
            {
                "c_graph": round(cand.c_graph, 6),
                "dominant_axis": cand.dominant_axis,
                "entity_id": cand.entity_id,
                "i_pot": round(cand.i_pot, 6),
                "r_known": round(r_known, 6),
                "u_graph": round(u_graph, 6),
            }
        )

    known_queue = sorted(rows, key=lambda r: (-r["r_known"], r["entity_id"]))
    underrep_queue = sorted(rows, key=lambda r: (-r["u_graph"], r["entity_id"]))
    return seal_document(
        {
            "candidate_count": len(rows),
            "graph_underrepresentation_queue": underrep_queue,
            "known_graph_risk_queue": known_queue,
            "queues_strictly_separate": True,
            "schema": ATTENTION_SCHEMA,
        }
    )


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    union = a | b
    return (len(a & b) / len(union)) if union else 0.0


def audit_peer_symmetry(
    incidence: Mapping[str, Sequence[str]],
    *,
    jaccard_threshold: float = 0.50,
    min_column_density: float = 0.75,
    min_peer_group_size: int = 3,
) -> dict[str, Any]:
    """Jaccard-gated peer-group incidence matrix detecting sparse holes in dense columns.

    Works identically over Go handlers, SQL queries, web pages, user journeys, or prose sections.
    """
    require(0.0 < jaccard_threshold <= 1.0, "jaccard_threshold must be in (0, 1]")
    require(0.5 <= min_column_density <= 1.0, "min_column_density must be in [0.5, 1.0]")
    require(min_peer_group_size >= 2, "min_peer_group_size must be >= 2")

    entities = sorted(incidence.keys())
    trait_sets: dict[str, frozenset[str]] = {
        eid: frozenset(str(t).strip() for t in incidence[eid] if str(t).strip()) for eid in entities
    }

    adj: dict[str, set[str]] = {eid: set() for eid in entities}
    for i, ea in enumerate(entities):
        for eb in entities[i + 1 :]:
            if _jaccard(trait_sets[ea], trait_sets[eb]) >= jaccard_threshold:
                adj[ea].add(eb)
                adj[eb].add(ea)

    visited: set[str] = set()
    peer_groups: list[list[str]] = []
    for eid in entities:
        if eid in visited:
            continue
        stack = [eid]
        comp: list[str] = []
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            comp.append(cur)
            stack.extend(sorted(adj[cur] - visited))
        peer_groups.append(sorted(comp))

    holes: list[dict[str, Any]] = []
    group_summaries: list[dict[str, Any]] = []
    for g_idx, members in enumerate(peer_groups):
        if len(members) < min_peer_group_size:
            continue
        all_cols = sorted({t for m in members for t in trait_sets[m]})
        dense_cols: list[str] = []
        for col in all_cols:
            present = [m for m in members if col in trait_sets[m]]
            missing = [m for m in members if col not in trait_sets[m]]
            density = len(present) / len(members)
            if density >= min_column_density:
                dense_cols.append(col)
                for miss_id in missing:
                    holes.append(
                        {
                            "column": col,
                            "column_density": round(density, 4),
                            "entity_id": miss_id,
                            "peer_group_index": g_idx,
                            "peer_group_size": len(members),
                            "present_peers": present,
                        }
                    )
        group_summaries.append(
            {
                "dense_columns": dense_cols,
                "members": members,
                "peer_group_index": g_idx,
                "size": len(members),
            }
        )

    holes.sort(key=lambda h: (-h["column_density"], h["entity_id"], h["column"]))
    return seal_document(
        {
            "entity_count": len(entities),
            "hole_count": len(holes),
            "holes": holes,
            "parameters": {
                "jaccard_threshold": jaccard_threshold,
                "min_column_density": min_column_density,
                "min_peer_group_size": min_peer_group_size,
            },
            "peer_groups": group_summaries,
            "schema": ATTENTION_SCHEMA,
        }
    )


def audit_conservation(
    *,
    transformation_id: str,
    before_fields: Mapping[str, Any],
    after_fields: Mapping[str, Any],
    protected_keys: Sequence[str],
    allowed_mutations: Sequence[str] = (),
) -> dict[str, Any]:
    """Generic T -> T field/claim conservation auditor (code rotations and copy rewrites)."""
    require(bool(transformation_id.strip()), "transformation_id must be non-empty")
    allowed_set = set(allowed_mutations)
    violations: list[dict[str, Any]] = []

    for key in sorted(set(protected_keys)):
        if key in allowed_set:
            continue
        in_before = key in before_fields
        in_after = key in after_fields
        if in_before and not in_after:
            violations.append(
                {
                    "before": before_fields[key],
                    "after": None,
                    "field": key,
                    "kind": "dropped_protected_field",
                }
            )
        elif in_before and in_after and before_fields[key] != after_fields[key]:
            violations.append(
                {
                    "before": before_fields[key],
                    "after": after_fields[key],
                    "field": key,
                    "kind": "mutated_protected_field",
                }
            )

    return seal_document(
        {
            "allowed_mutations": sorted(allowed_set),
            "conserved": len(violations) == 0,
            "protected_key_count": len(set(protected_keys)),
            "schema": ATTENTION_SCHEMA,
            "transformation_id": transformation_id,
            "violation_count": len(violations),
            "violations": violations,
        }
    )


@dataclass(frozen=True)
class CostFlowStep:
    """One operational or user-journey step contributing to end-to-end compounding cost."""

    step_id: str
    daily_frequency: float
    unit_cost: float
    loop_multiplier: float = 1.0

    def validate(self) -> None:
        require(bool(self.step_id.strip()), "step_id must be non-empty")
        require(
            self.daily_frequency >= 0.0 and math.isfinite(self.daily_frequency),
            "daily_frequency must be >= 0",
        )
        require(self.unit_cost >= 0.0 and math.isfinite(self.unit_cost), "unit_cost must be >= 0")
        require(
            self.loop_multiplier > 0.0 and math.isfinite(self.loop_multiplier),
            "loop_multiplier must be > 0",
        )


def compute_compounding_cost(
    steps: Sequence[CostFlowStep],
    *,
    horizon_days: int = 30,
) -> dict[str, Any]:
    """Compute end-to-end + compounding cost-flow (f_daily * cost_step * loop_multiplier)."""
    require(len(steps) >= 1, "at least one CostFlowStep is required")
    require(horizon_days >= 1, "horizon_days must be >= 1")

    seen: set[str] = set()
    rows: list[dict[str, Any]] = []
    total_daily = 0.0
    end_to_end_once = 0.0

    for step in steps:
        step.validate()
        require(step.step_id not in seen, f"duplicate step_id {step.step_id!r}")
        seen.add(step.step_id)
        single = step.unit_cost * step.loop_multiplier
        daily = step.daily_frequency * single
        end_to_end_once += single
        total_daily += daily
        rows.append(
            {
                "daily_cost": round(daily, 6),
                "daily_frequency": step.daily_frequency,
                "horizon_cost": round(daily * horizon_days, 6),
                "loop_multiplier": step.loop_multiplier,
                "step_id": step.step_id,
                "unit_cost": step.unit_cost,
            }
        )

    for row in rows:
        share = (row["daily_cost"] / total_daily) if total_daily > 0.0 else 0.0
        row["daily_cost_share"] = round(share, 6)
    rows.sort(key=lambda r: (-r["daily_cost"], r["step_id"]))

    return seal_document(
        {
            "annual_compounding_cost": round(total_daily * 365.0, 6),
            "end_to_end_single_run_cost": round(end_to_end_once, 6),
            "horizon_compounding_cost": round(total_daily * horizon_days, 6),
            "horizon_days": horizon_days,
            "ranked_steps": rows,
            "schema": ATTENTION_SCHEMA,
            "top_leverage_step": rows[0]["step_id"],
            "total_daily_cost": round(total_daily, 6),
        }
    )
