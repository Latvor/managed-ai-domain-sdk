"""Cross-domain `open-unknown/1` ambiguity frontier, pre-promotion gate, and extractor registry.

Domain-neutral contract for tracking open unknowns before promoting any candidate finding,
claim, or decision across arbitrary domains:

- Hard promotion blocker: `resolvable_in_repo` unknowns MUST be resolved (`resolved_confirmed`,
  `resolved_refuted`, or `resolved_reframed`) with verbatim evidence before promotion.
- Probe/test unknowns: `resolvable_by_probe_or_test` require a repro/test or explicit downgrade
  to `E2`/`E3`.
- Irreducible static boundaries: `irreducible_static_boundary` may remain open ONLY as an
  explicit `BOUNDED_UNCERTAINTY` attachment, automatically capping epistemic tier below `E1`.
- Open plugin registry: domain packages register their own vertical ambiguity extractors via
  `AmbiguityExtractor` / `AmbiguityExtractorRegistry` without baking domain-specific syntax
  parsers into this horizontal SDK.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Any, Protocol, runtime_checkable

from . import contracts, ports
from .inquiry_wire import GraphRefV2, PerspectiveBasis, EvidenceGrade
from .types import OPEN_UNKNOWN_SCHEMA, DomainSdkError, require, seal_document

BOUNDED_UNCERTAINTY_TAG = "BOUNDED_UNCERTAINTY"


class UnknownKind(StrEnum):
    """Canonical cross-domain taxonomy of open unknowns."""

    unresolved_caller_or_dispatch = "unresolved_caller_or_dispatch"
    external_config_or_env = "external_config_or_env"
    cross_repo_or_runtime_boundary = "cross_repo_or_runtime_boundary"
    data_scale_or_cardinality = "data_scale_or_cardinality"
    hidden_guard_or_middleware = "hidden_guard_or_middleware"
    unobserved_runtime_behavior = "unobserved_runtime_behavior"


class Resolvability(StrEnum):
    """Whether an open unknown can be closed statically, via probe/test, or stays bounded."""

    resolvable_in_repo = "resolvable_in_repo"
    resolvable_by_probe_or_test = "resolvable_by_probe_or_test"
    irreducible_static_boundary = "irreducible_static_boundary"


class UnknownStatus(StrEnum):
    """Resolution lifecycle state for an `OpenUnknown`."""

    open = "open"
    resolved_confirmed = "resolved_confirmed"
    resolved_refuted = "resolved_refuted"
    resolved_reframed = "resolved_reframed"
    bounded_uncertainty = "bounded_uncertainty"


class EpistemicTier(StrEnum):
    """Epistemic promotion tier (`E1` strongest, `E3` provisional)."""

    E1 = "E1"
    E2 = "E2"
    E3 = "E3"


class PromotionGateVerdict(StrEnum):
    """Pre-promotion gate decision."""

    PASS_E1 = "PASS_E1"
    PASS_BOUNDED_E2_E3 = "PASS_BOUNDED_E2_E3"
    BLOCK_UNRESOLVED_IN_REPO = "BLOCK_UNRESOLVED_IN_REPO"
    REFRAME_OR_REFUTE = "REFRAME_OR_REFUTE"


_RESOLVED_STATUSES: frozenset[UnknownStatus] = frozenset(
    {
        UnknownStatus.resolved_confirmed,
        UnknownStatus.resolved_refuted,
        UnknownStatus.resolved_reframed,
    }
)
_FLIPPING_STATUSES: frozenset[UnknownStatus] = frozenset(
    {UnknownStatus.resolved_refuted, UnknownStatus.resolved_reframed}
)
_OPEN_LIKE_STATUSES: frozenset[UnknownStatus] = frozenset(
    {UnknownStatus.open, UnknownStatus.bounded_uncertainty}
)
_TIER_RANK: dict[EpistemicTier, int] = {
    EpistemicTier.E1: 1,
    EpistemicTier.E2: 2,
    EpistemicTier.E3: 3,
}


def _coerce_enum[E: StrEnum](value: E | str, enum_cls: type[E], field_name: str) -> E:
    if isinstance(value, enum_cls):
        return value
    if not isinstance(value, str):
        raise DomainSdkError(f"{field_name} must be a {enum_cls.__name__} or string")
    try:
        return enum_cls(value.strip())
    except ValueError as exc:
        allowed = [item.value for item in enum_cls]
        raise DomainSdkError(
            f"invalid {field_name} {value!r}; expected one of {allowed}"
        ) from exc


def _strictest_tier(first: EpistemicTier, second: EpistemicTier) -> EpistemicTier:
    return first if _TIER_RANK[first] >= _TIER_RANK[second] else second


@dataclass(frozen=True)
class VerifiedLocalResolution:
    """Receiver's current read of the qualifying observation and decision use."""

    unknown_id: str
    candidate_id: str
    claim_id: str
    proposition: str
    criterion: str
    expected_basis: PerspectiveBasis
    actual_basis: PerspectiveBasis
    evidence_ref: GraphRefV2
    excerpt: str
    grade: EvidenceGrade
    decision_use: GraphRefV2
    receiver_receipt_ref: GraphRefV2
    status: UnknownStatus


@dataclass(frozen=True)
class QualifiedLocalResolution:
    """Reopenable receiver evidence, deliberately not part of the legacy wire shape."""

    record: VerifiedLocalResolution
    resolve: Callable[[GraphRefV2, PerspectiveBasis], VerifiedLocalResolution]

    def matches(self, unknown: OpenUnknown) -> bool:
        r = self.record
        try:
            live = self.resolve(r.receiver_receipt_ref, r.expected_basis)
        except (DomainSdkError, PermissionError, LookupError):
            return False
        return (isinstance(live, VerifiedLocalResolution) and live == r
                and r.actual_basis == r.expected_basis
                and r.unknown_id == unknown.unknown_id and r.proposition == unknown.question
                and r.status == unknown.status and r.excerpt == unknown.resolution_evidence
                and bool(r.claim_id and r.criterion and r.excerpt.strip())
                and r.grade != "PARTIAL_SLICE_INGESTED")


@dataclass(frozen=True)
class OpenUnknown:
    """Single tracked open unknown on a candidate finding's ambiguity frontier."""

    unknown_id: str
    kind: UnknownKind
    resolvability: Resolvability
    question: str
    anchor: str = ""
    domain: str = "generic"
    status: UnknownStatus = UnknownStatus.open
    resolution_evidence: str = ""
    resolution_anchor: str = ""
    flips_candidate: bool = False
    hop_index: int = 0
    bounded_uncertainty_note: str = ""
    max_tier_cap: EpistemicTier | None = None
    rule_id: str = ""
    line: int | None = None
    scope: str = "slice"
    _qualification: QualifiedLocalResolution | None = field(default=None, repr=False, compare=False)

    def qualified(self) -> bool:
        return self._qualification is not None and self._qualification.matches(self)

    def validate(self) -> None:
        require(bool(self.unknown_id.strip()), "unknown_id must be non-empty")
        _coerce_enum(self.kind, UnknownKind, "kind")
        _coerce_enum(self.resolvability, Resolvability, "resolvability")
        _coerce_enum(self.status, UnknownStatus, "status")
        require(bool(self.question.strip()), "question must be non-empty")
        require(bool(self.domain.strip()), "domain must be non-empty")
        require(self.hop_index >= 0, f"hop_index must be >= 0, got {self.hop_index}")
        if self.line is not None:
            require(self.line >= 1, f"line must be >= 1, got {self.line}")
        if self.status in _RESOLVED_STATUSES:
            require(
                bool(self.resolution_evidence.strip()),
                f"unknown {self.unknown_id!r} with status {self.status.value!r} requires "
                "non-empty verbatim resolution_evidence",
            )
        if self.status in _FLIPPING_STATUSES:
            require(
                self.flips_candidate,
                f"unknown {self.unknown_id!r} with status {self.status.value!r} must set "
                "flips_candidate=True",
            )
        if self.status == UnknownStatus.bounded_uncertainty:
            require(
                self.resolvability != Resolvability.resolvable_in_repo,
                f"unknown {self.unknown_id!r} is resolvable_in_repo and cannot remain as "
                "bounded_uncertainty",
            )
        if self.max_tier_cap is not None:
            _coerce_enum(self.max_tier_cap, EpistemicTier, "max_tier_cap")

    def effective_tier_cap(self) -> EpistemicTier | None:
        """Maximum epistemic tier permitted by this individual unknown."""
        if self.status in _FLIPPING_STATUSES or self.flips_candidate:
            return None
        if self.status == UnknownStatus.resolved_confirmed and self.qualified():
            return EpistemicTier.E1
        if self.resolvability == Resolvability.resolvable_in_repo:
            return None
        default_cap = (
            EpistemicTier.E3
            if self.kind == UnknownKind.unobserved_runtime_behavior
            else EpistemicTier.E2
        )
        if self.max_tier_cap is None:
            return default_cap
        return _strictest_tier(self.max_tier_cap, EpistemicTier.E2)

    def to_bounded_uncertainty_attachment(self) -> dict[str, Any]:
        """Serialize as an explicit `BOUNDED_UNCERTAINTY` attachment for E2/E3 promotion."""
        tier_cap = self.effective_tier_cap()
        require(
            tier_cap is not None and tier_cap != EpistemicTier.E1,
            f"unknown {self.unknown_id!r} is not eligible for BOUNDED_UNCERTAINTY attachment",
        )
        assert tier_cap is not None
        note = self.bounded_uncertainty_note.strip() or (
            "Requires repro/test or explicit E2/E3 downgrade before claiming E1."
            if self.resolvability == Resolvability.resolvable_by_probe_or_test
            else "Irreducible static boundary; epistemic tier capped below E1."
        )
        return {
            "anchor": self.anchor,
            "kind": self.kind.value,
            "note": note,
            "question": self.question,
            "resolvability": self.resolvability.value,
            "tag": BOUNDED_UNCERTAINTY_TAG,
            "tier_cap": tier_cap.value,
            "unknown_id": self.unknown_id,
        }

    def to_dict(self) -> dict[str, Any]:
        cap = (EpistemicTier.E1 if self.status == UnknownStatus.resolved_confirmed
               else self.effective_tier_cap())
        return {
            "anchor": self.anchor,
            "bounded_uncertainty_note": self.bounded_uncertainty_note,
            "domain": self.domain,
            "effective_tier_cap": cap.value if cap is not None else None,
            "flips_candidate": self.flips_candidate,
            "hop_index": self.hop_index,
            "kind": self.kind.value,
            "line": self.line,
            "max_tier_cap": self.max_tier_cap.value if self.max_tier_cap is not None else None,
            "question": self.question,
            "resolution_anchor": self.resolution_anchor,
            "resolution_evidence": self.resolution_evidence,
            "resolvability": self.resolvability.value,
            "rule_id": self.rule_id,
            "scope": self.scope,
            "status": self.status.value,
            "unknown_id": self.unknown_id,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> OpenUnknown:
        require(isinstance(raw, Mapping), "unknown entry must be a JSON object")
        raw_status = str(raw.get("status", UnknownStatus.open.value))
        status = _coerce_enum(raw_status, UnknownStatus, "status")
        raw_flips = raw.get("flips_candidate")
        flips = (
            bool(raw_flips)
            if raw_flips is not None
            else (status in _FLIPPING_STATUSES)
        )
        raw_cap = raw.get("max_tier_cap")
        tier_cap = _coerce_enum(str(raw_cap), EpistemicTier, "max_tier_cap") if raw_cap else None
        raw_line = raw.get("line")
        line_num = int(raw_line) if raw_line is not None else None
        unknown = cls(
            unknown_id=str(raw["unknown_id"]),
            kind=_coerce_enum(str(raw["kind"]), UnknownKind, "kind"),
            resolvability=_coerce_enum(
                str(raw["resolvability"]), Resolvability, "resolvability"
            ),
            question=str(raw["question"]),
            anchor=str(raw.get("anchor", "")),
            domain=str(raw.get("domain", "generic")),
            status=status,
            resolution_evidence=str(raw.get("resolution_evidence", "")),
            resolution_anchor=str(raw.get("resolution_anchor", "")),
            flips_candidate=flips,
            hop_index=int(raw.get("hop_index", 0)),
            bounded_uncertainty_note=str(raw.get("bounded_uncertainty_note", "")),
            max_tier_cap=tier_cap,
            rule_id=str(raw.get("rule_id", "")),
            line=line_num,
            scope=str(raw.get("scope", "slice")),
        )
        unknown.validate()
        return unknown


class AmbiguityFrontier:
    """Tracks open unknowns for a candidate finding and enforces pre-promotion gating."""

    def __init__(
        self,
        *,
        candidate_id: str = "candidate",
        domain: str = "generic",
        unknowns: Sequence[OpenUnknown] = (),
        basis: PerspectiveBasis | None = None,
    ) -> None:
        require(bool(candidate_id.strip()), "candidate_id must be non-empty")
        require(bool(domain.strip()), "domain must be non-empty")
        self.candidate_id = candidate_id.strip()
        self.domain = domain.strip()
        self.basis = basis
        self._unknowns: dict[str, OpenUnknown] = {}
        for item in unknowns:
            self.add(item)

    def add(self, unknown: OpenUnknown) -> OpenUnknown:
        """Validate and add a new `OpenUnknown` to the frontier."""
        unknown.validate()
        require(unknown._qualification is None, "attach proof through apply_qualified_return")
        require(
            unknown.unknown_id not in self._unknowns,
            f"duplicate unknown_id {unknown.unknown_id!r} on frontier {self.candidate_id!r}",
        )
        self._unknowns[unknown.unknown_id] = unknown
        return unknown

    def add_many(self, unknowns: Iterable[OpenUnknown]) -> tuple[OpenUnknown, ...]:
        return tuple(self.add(item) for item in unknowns)

    def get(self, unknown_id: str) -> OpenUnknown:
        if unknown_id not in self._unknowns:
            raise DomainSdkError(
                f"unknown_id {unknown_id!r} not found on frontier {self.candidate_id!r}"
            )
        return self._unknowns[unknown_id]

    def all_unknowns(self) -> tuple[OpenUnknown, ...]:
        return tuple(self._unknowns.values())

    def resolve(
        self,
        unknown_id: str,
        *,
        status: UnknownStatus | str,
        evidence: str,
        evidence_anchor: str = "",
        hop_index: int | None = None,
        flips_candidate: bool | None = None,
    ) -> OpenUnknown:
        """Resolve an open unknown with mandatory verbatim evidence."""
        current = self.get(unknown_id)
        resolved_status = _coerce_enum(status, UnknownStatus, "status")
        require(
            resolved_status in _RESOLVED_STATUSES,
            f"resolve() requires one of {[s.value for s in _RESOLVED_STATUSES]}, "
            f"got {resolved_status.value!r}",
        )
        require(
            bool(evidence.strip()),
            f"resolving {unknown_id!r} requires non-empty verbatim evidence",
        )
        resolved_flips = (
            True
            if resolved_status in _FLIPPING_STATUSES
            else bool(flips_candidate)
        )
        if resolved_status in _FLIPPING_STATUSES and flips_candidate is False:
            raise DomainSdkError(
                f"status {resolved_status.value!r} necessarily flips the candidate finding"
            )
        updated = replace(
            current,
            status=resolved_status,
            resolution_evidence=evidence.strip(),
            resolution_anchor=evidence_anchor.strip() or current.resolution_anchor,
            hop_index=current.hop_index if hop_index is None else hop_index,
            flips_candidate=resolved_flips,
            _qualification=None,
        )
        updated.validate()
        self._unknowns[unknown_id] = updated
        return updated

    def mark_bounded_uncertainty(
        self,
        unknown_id: str,
        *,
        note: str,
        max_tier_cap: EpistemicTier | str | None = None,
    ) -> OpenUnknown:
        """Explicitly attach a non-repo unknown as `BOUNDED_UNCERTAINTY` (caps tier < E1)."""
        current = self.get(unknown_id)
        require(
            current.resolvability != Resolvability.resolvable_in_repo,
            f"cannot mark resolvable_in_repo unknown {unknown_id!r} as bounded_uncertainty",
        )
        require(bool(note.strip()), "bounded_uncertainty note must be non-empty")
        cap = (
            _coerce_enum(max_tier_cap, EpistemicTier, "max_tier_cap")
            if max_tier_cap is not None
            else current.max_tier_cap
        )
        if cap == EpistemicTier.E1:
            raise DomainSdkError("bounded_uncertainty cannot allow epistemic tier E1")
        updated = replace(
            current,
            status=UnknownStatus.bounded_uncertainty,
            bounded_uncertainty_note=note.strip(),
            max_tier_cap=cap,
            _qualification=None,
        )
        updated.validate()
        self._unknowns[unknown_id] = updated
        return updated

    def open_blockers(self) -> tuple[OpenUnknown, ...]:
        """Open `resolvable_in_repo` unknowns that strictly block promotion."""
        return tuple(
            u
            for u in self._unknowns.values()
            if (u.status in _OPEN_LIKE_STATUSES or not u.qualified())
            and u.resolvability == Resolvability.resolvable_in_repo
        )

    def probe_unknowns(self) -> tuple[OpenUnknown, ...]:
        """Open or downgraded `resolvable_by_probe_or_test` unknowns."""
        return tuple(
            u
            for u in self._unknowns.values()
            if (u.status in _OPEN_LIKE_STATUSES or (u.status == UnknownStatus.resolved_confirmed and not u.qualified()))
            and u.resolvability == Resolvability.resolvable_by_probe_or_test
        )

    def irreducible_unknowns(self) -> tuple[OpenUnknown, ...]:
        """Open or explicitly attached `irreducible_static_boundary` unknowns."""
        return tuple(
            u
            for u in self._unknowns.values()
            if (u.status in _OPEN_LIKE_STATUSES or (u.status == UnknownStatus.resolved_confirmed and not u.qualified()))
            and u.resolvability == Resolvability.irreducible_static_boundary
        )

    def flipping_unknowns(self) -> tuple[OpenUnknown, ...]:
        """Resolved unknowns that refuted or reframed the candidate finding."""
        return tuple(
            u
            for u in self._unknowns.values()
            if u.status in _FLIPPING_STATUSES or u.flips_candidate
        )

    def premature_stop_hop(self) -> dict[str, Any]:
        """Diagnostics identifying hops where an unknown flipped the candidate finding."""
        flips = self.flipping_unknowns()
        if not flips:
            return {
                "detected": False,
                "flipping_unknown_count": 0,
                "flips": [],
                "max_flip_hop": None,
                "min_flip_hop": None,
            }
        hops = [u.hop_index for u in flips]
        return {
            "detected": True,
            "flipping_unknown_count": len(flips),
            "flips": [
                {
                    "diagnostic": (
                        f"Stopping before hop {u.hop_index} would have promoted a candidate "
                        f"later {u.status.value} by {u.unknown_id!r}."
                    ),
                    "hop_index": u.hop_index,
                    "kind": u.kind.value,
                    "question": u.question,
                    "resolution_anchor": u.resolution_anchor,
                    "resolution_evidence": u.resolution_evidence,
                    "resolvability": u.resolvability.value,
                    "status": u.status.value,
                    "unknown_id": u.unknown_id,
                }
                for u in flips
            ],
            "max_flip_hop": max(hops),
            "min_flip_hop": min(hops),
        }

    def max_allowed_epistemic_tier(self) -> EpistemicTier | None:
        """Maximum epistemic tier permitted by the current frontier (`None` when blocked)."""
        if self.flipping_unknowns() or self.open_blockers():
            return None
        cap = EpistemicTier.E1
        for u in (*self.probe_unknowns(), *self.irreducible_unknowns()):
            u_cap = u.effective_tier_cap()
            if u_cap is None:
                return None
            cap = _strictest_tier(cap, u_cap)
        return cap

    def evaluate_promotion_gate(
        self, *, requested_tier: EpistemicTier | str = EpistemicTier.E1
    ) -> dict[str, Any]:
        """Evaluate whether the candidate finding may be promoted and at what epistemic tier."""
        req_tier = _coerce_enum(requested_tier, EpistemicTier, "requested_tier")
        blockers = self.open_blockers()
        probes = self.probe_unknowns()
        irreducibles = self.irreducible_unknowns()
        flips = self.flipping_unknowns()
        max_tier = self.max_allowed_epistemic_tier()

        if flips:
            verdict = PromotionGateVerdict.REFRAME_OR_REFUTE
            allowed = False
            effective_tier: EpistemicTier | None = None
        elif blockers:
            verdict = PromotionGateVerdict.BLOCK_UNRESOLVED_IN_REPO
            allowed = False
            effective_tier = None
        elif probes or irreducibles:
            verdict = PromotionGateVerdict.PASS_BOUNDED_E2_E3
            allowed = True
            assert max_tier is not None
            effective_tier = _strictest_tier(req_tier, max_tier)
        else:
            verdict = PromotionGateVerdict.PASS_E1
            allowed = True
            effective_tier = req_tier

        attachments = [
            u.to_bounded_uncertainty_attachment() for u in (*irreducibles, *probes)
        ]
        counts = self._counts_dict(blockers, probes, irreducibles)
        return seal_document(
            {
                "allowed_to_promote": allowed,
                "bounded_uncertainty_attachments": attachments,
                "candidate_id": self.candidate_id,
                "counts": counts,
                "domain": self.domain,
                "e1_allowed": verdict == PromotionGateVerdict.PASS_E1,
                "effective_tier": effective_tier.value if effective_tier is not None else None,
                "irreducible_unknowns": [u.to_dict() for u in irreducibles],
                "max_allowed_epistemic_tier": max_tier.value if max_tier is not None else None,
                "open_blockers": [u.to_dict() for u in blockers],
                "premature_stop_hop": self.premature_stop_hop(),
                "probe_unknowns": [u.to_dict() for u in probes],
                "requested_tier": req_tier.value,
                "requires_repro_or_downgrade": bool(probes),
                "schema": OPEN_UNKNOWN_SCHEMA,
                "unknowns": [u.to_dict() for u in self._unknowns.values()],
                "verdict": verdict.value,
            }
        )

    def _counts_dict(
        self,
        blockers: tuple[OpenUnknown, ...],
        probes: tuple[OpenUnknown, ...],
        irreducibles: tuple[OpenUnknown, ...],
    ) -> dict[str, int]:
        vals = self._unknowns.values()
        return {
            "open_irreducible_static_boundary": len(irreducibles),
            "open_resolvable_by_probe_or_test": len(probes),
            "open_resolvable_in_repo": len(blockers),
            "open_total": len(blockers) + len(probes) + len(irreducibles),
            "resolved_confirmed": sum(
                1 for u in vals if u.status == UnknownStatus.resolved_confirmed
            ),
            "resolved_reframed": sum(
                1 for u in vals if u.status == UnknownStatus.resolved_reframed
            ),
            "resolved_refuted": sum(
                1 for u in vals if u.status == UnknownStatus.resolved_refuted
            ),
            "total": len(self._unknowns),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "domain": self.domain,
            "schema": OPEN_UNKNOWN_SCHEMA,
            "unknowns": [u.to_dict() for u in self._unknowns.values()],
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> AmbiguityFrontier:
        require(isinstance(raw, Mapping), "frontier input must be a JSON object")
        raw_schema = raw.get("schema")
        if raw_schema is not None:
            require(
                raw_schema == OPEN_UNKNOWN_SCHEMA,
                f"expected schema {OPEN_UNKNOWN_SCHEMA!r}, got {raw_schema!r}",
            )
        raw_unknowns = raw.get("unknowns", [])
        require(isinstance(raw_unknowns, list), "'unknowns' must be a list")
        assert isinstance(raw_unknowns, list)
        unknowns = [OpenUnknown.from_dict(item) for item in raw_unknowns]
        return cls(
            candidate_id=str(raw.get("candidate_id", "candidate")),
            domain=str(raw.get("domain", "generic")),
            unknowns=unknowns,
        )


def apply_qualified_return(frontier: AmbiguityFrontier, unknown_id: str, *,
                           acceptance: QualifiedLocalResolution) -> OpenUnknown:
    """Attach only the receiver-reopened proof on this candidate and proposition."""
    current = frontier.get(unknown_id)
    r = acceptance.record
    require(frontier.basis is not None and frontier.basis == r.expected_basis, "frontier basis mismatch")
    require(r.candidate_id == frontier.candidate_id and r.status in _RESOLVED_STATUSES,
            "qualified return candidate or status mismatch")
    require(current._qualification is None or current._qualification.record == r,
            "different prior resolution")
    if current.status in _RESOLVED_STATUSES:
        require(current.status == r.status and current.resolution_evidence == r.excerpt,
                "rehydration must match historical resolution")
    updated = replace(current, status=r.status, resolution_evidence=r.excerpt,
                      flips_candidate=r.status in _FLIPPING_STATUSES,
                      _qualification=acceptance)
    require(acceptance.matches(updated), "receiver did not qualify this resolution")
    updated.validate()
    frontier._unknowns[unknown_id] = updated
    return updated


@runtime_checkable
class AmbiguityExtractor(Protocol):
    """Open plugin protocol implemented by vertical domains to extract `OpenUnknown`s."""

    def extract(
        self,
        artifact: str,
        *,
        anchor_prefix: str = "",
        domain: str = "generic",
        context: Mapping[str, Any] | None = None,
    ) -> Sequence[OpenUnknown]: ...


class AmbiguityExtractorRegistry:
    """Deprecated view over `ports.registry.ProviderRegistry` for capability `ambiguity-extractor`.

    Kept so existing callers keep working. Extractors registered here are stored in the
    canonical registry under `(key, "ambiguity-extractor", "open-unknown/1", "1")`.
    """

    def __init__(self, registry: ports.ProviderRegistry | None = None) -> None:
        self._registry = registry if registry is not None else ports.ProviderRegistry()

    @property
    def provider_registry(self) -> ports.ProviderRegistry:
        return self._registry

    @staticmethod
    def _descriptor(key: str) -> contracts.ProviderDescriptor:
        return contracts.ProviderDescriptor(
            key, contracts.registration.AMBIGUITY_EXTRACTOR, OPEN_UNKNOWN_SCHEMA, "1"
        )

    def register(
        self,
        key: str,
        extractor: AmbiguityExtractor,
        *,
        overwrite: bool = False,
    ) -> None:
        norm = key.strip().lower()
        require(bool(norm), "extractor registration key must be non-empty")
        require(
            isinstance(extractor, AmbiguityExtractor),
            f"extractor for {norm!r} must implement AmbiguityExtractor.extract(...)",
        )
        if not overwrite:
            require(
                norm not in self.registered_keys(), f"extractor already registered for {norm!r}"
            )
        self._registry.register(self._descriptor(norm), extractor, overwrite=True)

    def get(self, key: str) -> AmbiguityExtractor:
        norm = key.strip().lower()
        entry = self._registry.find(norm, contracts.registration.AMBIGUITY_EXTRACTOR)
        if entry is None:
            raise DomainSdkError(
                f"no ambiguity extractor registered for {norm!r}; "
                f"available={list(self.registered_keys())}"
            )
        extractor: AmbiguityExtractor = entry.provider
        return extractor

    def registered_keys(self) -> tuple[str, ...]:
        return self._registry.provider_ids(contracts.registration.AMBIGUITY_EXTRACTOR)

    def extract_to_frontier(
        self,
        key: str,
        artifact: str,
        *,
        candidate_id: str = "candidate",
        anchor_prefix: str = "",
        domain: str = "generic",
        context: Mapping[str, Any] | None = None,
    ) -> AmbiguityFrontier:
        """Invoke a registered vertical extractor and wrap results in an `AmbiguityFrontier`."""
        extractor = self.get(key)
        unknowns = extractor.extract(
            artifact,
            anchor_prefix=anchor_prefix,
            domain=domain,
            context=context,
        )
        return AmbiguityFrontier(
            candidate_id=candidate_id,
            domain=domain,
            unknowns=tuple(unknowns),
        )


_DEFAULT_EXTRACTOR_REGISTRY = AmbiguityExtractorRegistry(ports.default_registry())


def register_ambiguity_extractor(
    key: str,
    extractor: AmbiguityExtractor,
    *,
    overwrite: bool = False,
) -> None:
    """Register a vertical-domain `AmbiguityExtractor` on the default process registry."""
    _DEFAULT_EXTRACTOR_REGISTRY.register(key, extractor, overwrite=overwrite)


def get_default_extractor_registry() -> AmbiguityExtractorRegistry:
    """Deprecated: return the process-wide view over `ports.registry.default_registry()`."""
    return _DEFAULT_EXTRACTOR_REGISTRY
