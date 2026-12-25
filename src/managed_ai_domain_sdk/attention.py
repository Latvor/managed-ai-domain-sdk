"""Orthogonal (R_known, U_graph) queues, Jaccard symmetry, T->T conservation, and cost-flow."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from .growth_bounds import (
    CONTROL_MODE_FACTORS,
    ENFORCED_BOUND_FACTORS,
    GROWTH_CLASS_WEIGHTS,
    CapacityBounds,
    GrowthTrajectory,
    compute_growth_multiplier,
    cost_flow_growth_class,
)
from .inquiry_codec import _utc
from .inquiry_wire import (GraphRefV2, PrepareTurn, TurnAdmission, AnchorAck, AttentionEvent)
from .types import (
    ATTENTION_SCHEMA,
    COORD_CLUSTER_ORIENTATION_CUE_SCHEMA,
    COORD_ORIENTATION_RECEIPT_SCHEMA,
    GROWTH_BOUNDS_SCHEMA,
    require,
    seal_document,
    sha256_bytes,
    strict_json_loads,
)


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
    growth_class: str = "static_bounded"
    enforced_by: str = "compile_time_const"
    control_mode: str = "elastic_bandwidth"
    read_share: float = 0.5
    ceiling_violation: bool = False
    solver_contract_verified: bool = True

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
        require(
            self.growth_class in GROWTH_CLASS_WEIGHTS,
            f"growth_class {self.growth_class!r} is not supported",
        )
        require(
            self.enforced_by in ENFORCED_BOUND_FACTORS,
            f"enforced_by {self.enforced_by!r} is not supported",
        )
        require(
            self.control_mode in CONTROL_MODE_FACTORS,
            f"control_mode {self.control_mode!r} is not supported",
        )
        require(
            0.0 <= self.read_share <= 1.0 and math.isfinite(self.read_share),
            "read_share must be finite in [0, 1]",
        )

    @classmethod
    def from_growth_assessment(
        cls,
        *,
        step_id: str,
        daily_frequency: float,
        unit_cost: float,
        trajectory: GrowthTrajectory,
        bounds: CapacityBounds,
        ceiling_verdict: Mapping[str, Any],
        loop_multiplier: float = 1.0,
        control_mode: str = "elastic_bandwidth",
        read_share: float = 0.5,
    ) -> CostFlowStep:
        """Build a `CostFlowStep` deriving weight class and ceiling flags from sealed evidence."""
        require(
            isinstance(ceiling_verdict, Mapping)
            and ceiling_verdict.get("schema") == GROWTH_BOUNDS_SCHEMA
            and type(ceiling_verdict.get("ceiling_violation")) is bool,
            "ceiling_verdict must be a sealed growth-bounds/1 ceiling evaluation",
        )
        bounds.validate()
        solver_doc = ceiling_verdict.get("solver_contract")
        if ceiling_verdict.get("exception_claim") == "E4_no_outage_solver":
            solver_verified = bool(
                isinstance(solver_doc, Mapping) and solver_doc.get("compliant") is True
            )
        else:
            solver_verified = bool(ceiling_verdict.get("compliant") is True)
        step = cls(
            step_id=step_id,
            daily_frequency=daily_frequency,
            unit_cost=unit_cost,
            loop_multiplier=loop_multiplier,
            growth_class=cost_flow_growth_class(trajectory),
            enforced_by=bounds.enforced_by,
            control_mode=control_mode,
            read_share=read_share,
            ceiling_violation=bool(ceiling_verdict["ceiling_violation"]),
            solver_contract_verified=solver_verified,
        )
        step.validate()
        return step


def step_growth_multiplier(step: CostFlowStep) -> float:
    """Return deterministic `growth-bounds/1` weighting multiplier for a CostFlowStep."""
    step.validate()
    return compute_growth_multiplier(
        growth_class=step.growth_class,
        enforced_by=step.enforced_by,
        control_mode=step.control_mode,
        read_share=step.read_share,
        ceiling_violation=step.ceiling_violation,
        solver_contract_verified=step.solver_contract_verified,
    )


def compute_compounding_cost(
    steps: Sequence[CostFlowStep],
    *,
    horizon_days: int = 30,
    weight_by_growth: bool = False,
) -> dict[str, Any]:
    """Compute end-to-end + compounding cost-flow, optionally weighted by `growth-bounds/1`."""
    require(len(steps) >= 1, "at least one CostFlowStep is required")
    require(horizon_days >= 1, "horizon_days must be >= 1")

    seen: set[str] = set()
    rows: list[dict[str, Any]] = []
    total_daily = 0.0
    total_weighted_daily = 0.0
    end_to_end_once = 0.0

    for step in steps:
        step.validate()
        require(step.step_id not in seen, f"duplicate step_id {step.step_id!r}")
        seen.add(step.step_id)
        single = step.unit_cost * step.loop_multiplier
        daily = step.daily_frequency * single
        end_to_end_once += single
        total_daily += daily
        row: dict[str, Any] = {
            "daily_cost": round(daily, 6),
            "daily_frequency": step.daily_frequency,
            "horizon_cost": round(daily * horizon_days, 6),
            "loop_multiplier": step.loop_multiplier,
            "step_id": step.step_id,
            "unit_cost": step.unit_cost,
        }
        if weight_by_growth:
            g_mult = step_growth_multiplier(step)
            w_daily = daily * g_mult
            total_weighted_daily += w_daily
            row.update(
                {
                    "ceiling_violation": step.ceiling_violation,
                    "control_mode": step.control_mode,
                    "enforced_by": step.enforced_by,
                    "growth_class": step.growth_class,
                    "growth_multiplier": g_mult,
                    "growth_weighted_daily_cost": round(w_daily, 6),
                    "growth_weighted_horizon_cost": round(w_daily * horizon_days, 6),
                    "read_share": step.read_share,
                    "solver_contract_verified": step.solver_contract_verified,
                }
            )
        rows.append(row)

    for row in rows:
        share = (row["daily_cost"] / total_daily) if total_daily > 0.0 else 0.0
        row["daily_cost_share"] = round(share, 6)
        if weight_by_growth:
            w_share = (
                (row["growth_weighted_daily_cost"] / total_weighted_daily)
                if total_weighted_daily > 0.0
                else 0.0
            )
            row["growth_weighted_cost_share"] = round(w_share, 6)

    if weight_by_growth:
        rows.sort(key=lambda r: (-r["growth_weighted_daily_cost"], -r["daily_cost"], r["step_id"]))
    else:
        rows.sort(key=lambda r: (-r["daily_cost"], r["step_id"]))

    doc: dict[str, Any] = {
        "annual_compounding_cost": round(total_daily * 365.0, 6),
        "end_to_end_single_run_cost": round(end_to_end_once, 6),
        "horizon_compounding_cost": round(total_daily * horizon_days, 6),
        "horizon_days": horizon_days,
        "ranked_steps": rows,
        "schema": ATTENTION_SCHEMA,
        "top_leverage_step": rows[0]["step_id"],
        "total_daily_cost": round(total_daily, 6),
    }
    if weight_by_growth:
        doc.update(
            {
                "growth_bounds_schema": GROWTH_BOUNDS_SCHEMA,
                "growth_weighted_annual_cost": round(total_weighted_daily * 365.0, 6),
                "growth_weighted_daily_cost": round(total_weighted_daily, 6),
                "growth_weighted_horizon_cost": round(total_weighted_daily * horizon_days, 6),
                "top_growth_cliff_step": rows[0]["step_id"],
            }
        )
    return seal_document(doc)

@dataclass(frozen=True)
class VerifiedAnchorIssuance:
    """Current owner-resolved issuance and authenticated provider ACK."""
    prepared: PrepareTurn
    admission: TurnAdmission
    ack: AnchorAck
    group: str


@dataclass(frozen=True)
class VerifiedOrientation:
    """Native issuer supplies accepted cue/receipt bytes, never a legacy cast."""
    cue_ref: GraphRefV2
    receipt_ref: GraphRefV2
    issuer: str
    cue_bytes: bytes
    receipt_bytes: bytes
    accepted_cue_digest: str


@dataclass(frozen=True)
class AttentionConvention:
    ref: GraphRefV2
    allowed_roles: frozenset[str]
    priorities: frozenset[str] = frozenset({'P0', 'P1', 'P2', 'P3'})


def _utc_order_key(value: str) -> tuple[str, Decimal]:
    require(isinstance(value, str) and _utc(value), "expected UTC timestamp")
    # Compare fixed-width UTC seconds and exact fractions, even beyond microseconds.
    second, _, fraction = value.removesuffix("Z").partition(".")
    return second, Decimal("0." + fraction)


def check_attention_event(event: AttentionEvent, *, convention: AttentionConvention) -> None:
    require(event['convention_ref'] == convention.ref, 'wrong attention convention')
    require(event['priority'] in convention.priorities, 'unknown priority')
    require(set(event['protected_roles']) <= convention.allowed_roles, 'unknown protected role')
    require(len(set(event['protected_roles'])) == len(event['protected_roles']), 'duplicate role')
    wake = event['latest_safe_wake']
    if wake is not None:
        require(
            _utc_order_key(event['first_due_at']) <= _utc_order_key(wake),
            'wake precedes first due',
        )


def _check_orientation(prepared: PrepareTurn, ack: AnchorAck,
                       resolve_orientation: Callable[[GraphRefV2, GraphRefV2], VerifiedOrientation]) -> None:
    cue_ref = prepared['crossing_context_ref']
    receipt_ref = ack['orientation_receipt_ref']
    if cue_ref is None:
        require(receipt_ref is None, 'unexpected orientation receipt')
        return
    require(receipt_ref is not None, 'missing native orientation receipt')
    proof = resolve_orientation(cue_ref, receipt_ref)
    require(isinstance(proof, VerifiedOrientation) and bool(proof.issuer), 'unverified orientation')
    require(proof.cue_ref == cue_ref and proof.receipt_ref == receipt_ref, 'orientation pin mismatch')
    require(sha256_bytes(proof.cue_bytes) == cue_ref['body_digest'] and
            sha256_bytes(proof.receipt_bytes) == receipt_ref['body_digest'], 'orientation bytes mismatch')
    cue = strict_json_loads(proof.cue_bytes)
    receipt = strict_json_loads(proof.receipt_bytes)
    require(cue.get('schema') == COORD_CLUSTER_ORIENTATION_CUE_SCHEMA and
            receipt.get('schema') == COORD_ORIENTATION_RECEIPT_SCHEMA and
            receipt.get('cue_digest') == cue.get('cue_digest') == proof.accepted_cue_digest,
            'wrong native receipt or cue')
    required = {'schema', 'cue_digest', 'oriented_clusters', 'consulted_sources',
                'prior_defaults_overridden', 'seam_ownership'}
    optional = {'seam_precedence', 'consulted_source_pins'}
    require(required <= set(receipt) <= required | optional, 'not the native receipt')
    for key in ('oriented_clusters', 'consulted_sources', 'prior_defaults_overridden'):
        require(isinstance(receipt[key], list) and all(isinstance(x, str) for x in receipt[key]),
                'invalid native receipt field')
    precedence = receipt.get('seam_precedence', [])
    if 'seam_precedence' in receipt:
        require(isinstance(precedence, list) and bool(precedence) and
                all(isinstance(x, str) for x in precedence), 'invalid native receipt field')
    pins = receipt.get('consulted_source_pins', {})
    if 'consulted_source_pins' in receipt:
        require(isinstance(pins, dict) and bool(pins) and
                all(isinstance(k, str) and isinstance(v, dict) for k, v in pins.items()),
                'invalid native receipt field')
    entered = cue.get('entered_clusters')
    require(isinstance(entered, list) and bool(entered) and set(entered) <= set(receipt['oriented_clusters']),
            'crossed clusters omitted')
    consulted = set(receipt['consulted_sources'])

    def matches_source(source: Mapping[str, Any]) -> bool:
        # Only cue refs are raw. A second trim on a receipt ref could lose a leading space.
        ref = source['ref'].strip().replace('\\', '/')
        while ref.startswith('./'):
            ref = ref[2:]
        ref = ref.lower()
        if ref not in consulted:
            return False
        pin = pins.get(ref, {})
        return all(source.get(key) is None or pin.get(key) == source[key]
                   for key in ('sha256', 'bytes'))

    for cluster in entered:
        sources = cue['entry_sources'].get(cluster, [])
        require(not sources or any(matches_source(source) for source in sources),
                'declared entry source omitted')
    seam = cue.get('seam_contract')
    ownership = receipt['seam_ownership']
    require(isinstance(ownership, dict), 'invalid seam ownership')
    if seam is not None and seam.get('requires_seam_ownership'):
        require(all(isinstance(ownership.get(c), str) and ownership[c].strip()
                    for c in seam['participating_clusters']), 'seam owner missing')
    if seam is not None:
        require(seam.get('conflict_rule') == 'explicit_precedence_required',
                'unknown seam conflict_rule')
        participants = seam['participating_clusters']
        order = [c.strip() for c in precedence if c.strip()]
        require(len(order) == len(participants) and set(order) == set(participants),
                'seam precedence missing')


def check_recue(prepared: PrepareTurn, admission: TurnAdmission, ack: AnchorAck, *,
                resolve_issuance: Callable[[PrepareTurn, AnchorAck], VerifiedAnchorIssuance],
                resolve_orientation: Callable[[GraphRefV2, GraphRefV2], VerifiedOrientation]) -> None:
    proof = resolve_issuance(prepared, ack)
    require(isinstance(proof, VerifiedAnchorIssuance) and bool(proof.group), 'unverified anchor event')
    require(proof.prepared == prepared and proof.admission == admission and proof.ack == ack,
            'no current authenticated ACK for this group')
    require(admission['state'] == 'committed' and not admission['pending'], 'turn not admitted')
    for key in ('address', 'basis', 'fence'):
        require(prepared[key] == admission[key] == ack[key], f'anchor {key} mismatch')
    anchor = prepared['anchor']
    receipt = ack['receipt']
    require(anchor == admission['anchor'], 'admission anchor mismatch')
    for key in ('anchor_id', 'generation', 'context_digest', 'turn_id'):
        require(anchor[key] == receipt[key], f'ACK {key} mismatch')
    require(anchor['basis'] == prepared['basis'], 'anchor basis mismatch')
    require(prepared['fence']['anchor_id'] == anchor['anchor_id'] and
            prepared['fence']['generation'] == anchor['generation'], 'anchor fence mismatch')
    require(receipt['provider_call']['actor'] == prepared['address']['actor'], 'ACK actor mismatch')
    _check_orientation(prepared, ack, resolve_orientation)
