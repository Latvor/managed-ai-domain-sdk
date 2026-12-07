"""Universal 4-Stage Continuous Graph-Coupled Lifecycle, focused lenses, and A+B seam ownership."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from .inquiry_wire import Registration, RegisterAck, PerspectiveBasis, GraphRefV2
from .types import (
    LIFECYCLE_SCHEMA,
    MAX_LENS_DIMENSIONS,
    require,
    seal_document,
)

LIFECYCLE_STAGES: tuple[str, str, str, str] = (
    "ingest",
    "probe-and-enrich",
    "predict-and-recompose",
    "validate-and-settle",
)

DEFAULT_PHI_SPLIT_THRESHOLD = 0.35
DEFAULT_MAX_COMPOSED_ENTRY_BYTES = 48_000


@dataclass(frozen=True)
class FocusedLensSpec:
    """Single-dimension or tightly scoped lens (never a monolithic >10-axis checklist)."""

    lens_id: str
    stage: str
    dimensions: tuple[str, ...]
    owner_domain: str

    def validate(self) -> None:
        require(bool(self.lens_id.strip()), "lens_id must be non-empty")
        require(
            self.stage in LIFECYCLE_STAGES,
            f"lens {self.lens_id!r} stage {self.stage!r} must be one of {LIFECYCLE_STAGES}",
        )
        require(
            1 <= len(self.dimensions) <= MAX_LENS_DIMENSIONS,
            f"lens {self.lens_id!r} bundles {len(self.dimensions)} dimensions; "
            f"monolithic checklists (> {MAX_LENS_DIMENSIONS} axes) are prohibited",
        )
        require(
            len(set(self.dimensions)) == len(self.dimensions),
            f"lens {self.lens_id!r} has duplicate dimensions",
        )
        require(bool(self.owner_domain.strip()), f"lens {self.lens_id!r} requires owner_domain")


@dataclass(frozen=True)
class SeamOwnershipSpec:
    """Explicit A (+) B cross-domain seam contract with one supplying owner per variable."""

    decision_variable: str
    supplying_owner: str
    consuming_domains: tuple[str, ...]
    seam_contract: str

    def validate(self) -> None:
        require(bool(self.decision_variable.strip()), "decision_variable must be non-empty")
        require(bool(self.supplying_owner.strip()), "supplying_owner must be non-empty")
        require(bool(self.seam_contract.strip()), "seam_contract must be non-empty")
        require(
            len(self.consuming_domains) >= 1,
            f"seam {self.decision_variable!r} must declare at least one consuming domain",
        )
        require(
            self.supplying_owner not in self.consuming_domains,
            f"seam {self.decision_variable!r}: supplying_owner cannot also be a consumer of itself",
        )


def decide_compass_composition_mode(
    *,
    crossed_domains: Sequence[str],
    composed_entry_bytes: int,
    max_phi_g: float,
    max_composed_entry_bytes: int = DEFAULT_MAX_COMPOSED_ENTRY_BYTES,
    phi_split_threshold: float = DEFAULT_PHI_SPLIT_THRESHOLD,
) -> dict[str, Any]:
    """Select single-cluster, single-agent composed, or Compass branch-and-rejoin mode."""
    unique_domains = sorted({d.strip() for d in crossed_domains if d.strip()})
    require(composed_entry_bytes >= 0, "composed_entry_bytes must be >= 0")
    require(0.0 <= max_phi_g <= 1.0, "max_phi_g must be in [0.0, 1.0]")

    if len(unique_domains) <= 1:
        mode = "single_cluster_orientation" if unique_domains else "none_within_cluster"
        branch = False
        reason = "single domain scope; no cross-domain overlap"
    elif (
        composed_entry_bytes > max_composed_entry_bytes
        or max_phi_g >= phi_split_threshold
        or len(unique_domains) >= 3
    ):
        mode = "mode_2_compass_branch_and_rejoin"
        branch = True
        reason = (
            "overlap exceeds single-agent entry/phi budget or spans >= 3 domains; "
            "branch per domain and rejoin on seam contracts"
        )
    else:
        mode = "mode_1_single_agent_composed_orientation"
        branch = False
        reason = "bounded 2-domain overlap within entry byte and phi_g limits"

    return {
        "branch_and_rejoin": branch,
        "composed_entry_bytes": composed_entry_bytes,
        "composition_mode": mode,
        "crossed_domains": unique_domains,
        "max_phi_g": round(max_phi_g, 4),
        "reason": reason,
    }


def validate_lifecycle_plan(
    *,
    domain_id: str,
    stages: Sequence[str],
    lenses: Sequence[FocusedLensSpec],
    seams: Sequence[SeamOwnershipSpec] = (),
    crossed_domains: Sequence[str] = (),
    composed_entry_bytes: int = 0,
    max_phi_g: float = 0.0,
) -> dict[str, Any]:
    """Validate an end-to-end 4-stage lifecycle plan, focused lenses, and A (+) B seam ownership."""
    require(bool(domain_id.strip()), "domain_id must be non-empty")
    require(
        tuple(stages) == LIFECYCLE_STAGES,
        f"stages must follow exact 4-stage order {LIFECYCLE_STAGES}, got {tuple(stages)}",
    )
    require(len(lenses) >= 1, "lifecycle plan requires at least one focused lens")

    seen_lenses: set[str] = set()
    by_stage: dict[str, list[str]] = {st: [] for st in LIFECYCLE_STAGES}
    for lens in lenses:
        lens.validate()
        require(lens.lens_id not in seen_lenses, f"duplicate lens_id {lens.lens_id!r}")
        seen_lenses.add(lens.lens_id)
        by_stage[lens.stage].append(lens.lens_id)

    seen_vars: dict[str, str] = {}
    seam_rows: list[dict[str, Any]] = []
    for seam in seams:
        seam.validate()
        require(
            seam.decision_variable not in seen_vars,
            f"decision variable {seam.decision_variable!r} already owned by "
            f"{seen_vars.get(seam.decision_variable)!r}; A (+) B requires one supplying owner",
        )
        seen_vars[seam.decision_variable] = seam.supplying_owner
        seam_rows.append(
            {
                "consuming_domains": list(seam.consuming_domains),
                "decision_variable": seam.decision_variable,
                "seam_contract": seam.seam_contract,
                "supplying_owner": seam.supplying_owner,
            }
        )

    overlap_domains = list(crossed_domains) if crossed_domains else [domain_id]
    composition = decide_compass_composition_mode(
        crossed_domains=overlap_domains,
        composed_entry_bytes=composed_entry_bytes,
        max_phi_g=max_phi_g,
    )
    if len(composition["crossed_domains"]) > 1:
        require(
            len(seam_rows) >= 1,
            "multi-domain A (+) B overlap requires at least one explicit SeamOwnershipSpec",
        )
        crossed_set = set(composition["crossed_domains"])
        bound_to_crossed = any(
            seam.supplying_owner in crossed_set
            and bool(set(seam.consuming_domains) & crossed_set)
            for seam in seams
        )
        require(
            bound_to_crossed,
            "multi-domain A (+) B overlap requires at least one seam binding the crossed domains "
            f"{sorted(crossed_set)}",
        )

    return seal_document(
        {
            "composition": composition,
            "domain_id": domain_id,
            "lens_count": len(lenses),
            "lenses_by_stage": by_stage,
            "schema": LIFECYCLE_SCHEMA,
            "seams": seam_rows,
            "stages": list(LIFECYCLE_STAGES),
            "valid": True,
        }
    )

@dataclass(frozen=True)
class VerifiedCapabilityRecord:
    """Owner resolver's read of the exact registered binding under the current grant."""

    registration: Registration
    ack: RegisterAck
    basis: PerspectiveBasis
    issuer: str
    package_pins: tuple[GraphRefV2, ...]
    grant: GraphRefV2
    provider_control: GraphRefV2
    receipt_lookup: GraphRefV2


@dataclass(frozen=True)
class CapabilityBinding:
    """Local projection of a live owner binding; never a new registry."""

    record: VerifiedCapabilityRecord
    resolve_binding: Callable[[GraphRefV2, PerspectiveBasis], VerifiedCapabilityRecord]

    def reopen(self, basis: PerspectiveBasis) -> VerifiedCapabilityRecord:
        live = self.resolve_binding(self.record.ack['binding_ref'], basis)
        require(isinstance(live, VerifiedCapabilityRecord) and live == self.record,
                'registry binding changed or revoked')
        return live


def bind_capability(registration: Registration, ack: RegisterAck, *, basis: PerspectiveBasis,
                    resolve_binding: Callable[[GraphRefV2, PerspectiveBasis], VerifiedCapabilityRecord]) -> CapabilityBinding:
    """Resolve the current binding, not merely an ACK with the correct spelling."""
    record = resolve_binding(ack['binding_ref'], basis)
    require(isinstance(record, VerifiedCapabilityRecord), 'missing verified binding')
    require(record.registration == registration and record.ack == ack and record.basis == basis,
            'different registration or basis')
    require(ack['domain_id'] == registration['domain_id'] and
            ack['capability'] == registration['capability'], 'registration mismatch')
    require(bool(record.issuer) and bool(record.package_pins), 'missing issuer or package pins')
    return CapabilityBinding(record, resolve_binding)
