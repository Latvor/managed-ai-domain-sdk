"""`motif-accrual/1`: higher-order motif certificates and continuous data accrual.

Pure, I/O-free and domain-neutral. Role, relation, predicate, outcome and domain
identifiers are opaque data interpreted only by their registered owner.

A higher-order motif claims that a typed join of at least three roles and two linked
relations, rather than any scalar summary or lower-order marginal, decides a receiver
outcome. Two admissible histories with identical scalar summaries and lower-order
marginals but different joins, order, scope or authority must predict different
receiver outcomes, and one independently recoverable joint observation must separate
them. If every allowed observation coincides across the rival histories, no
deterministic decoder can tell them apart, so the only admissible verdict is
`UNKNOWN` together with a reopening condition. This module never issues a certificate
it cannot defend:

* `evaluate_certificate` returns `CERTIFIED` only for a reopened, multi-root,
  independently recoverable, rival-distinguishing observation whose return matches the
  claimed history. A return matching the rival is `CONTRADICTED`. Every other case is
  `UNKNOWN` with explicit reasons. Malformed input raises `DomainSdkError`.
* `qualify` judges every claimed domain on its own accrual ledger. A pooled score is
  reported for transparency but can never qualify a domain whose own slice fails or is
  inconclusive.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ..types import DomainSdkError, canonical_json_bytes, require, sha256_bytes
from .plan import ObservationPin, is_identifier

MOTIF_ACCRUAL_CONTRACT = "motif-accrual/1"

CERTIFIED = "CERTIFIED"
CONTRADICTED = "CONTRADICTED"
UNKNOWN = "UNKNOWN"
CERTIFICATE_STATUSES: tuple[str, ...] = (CERTIFIED, CONTRADICTED, UNKNOWN)

PASS = "PASS"
FAIL = "FAIL"
QUALIFICATION_STATUSES: tuple[str, ...] = (PASS, FAIL, UNKNOWN)

# What separates the two admissible histories.
DIFFERENCE_KINDS: tuple[str, ...] = ("join", "order", "scope", "authority")
# Which channel the distinguishing observation reads. Only a joint observation can
# separate histories whose scalar summaries and lower-order marginals are matched.
OBSERVATION_CHANNELS: tuple[str, ...] = ("scalar", "lower_order", "joint")
# Evidential rungs, weakest first.
STRENGTHS: tuple[str, ...] = ("structural", "predictive", "causal")

MIN_ROLES = 3
MIN_RELATIONS = 2
MIN_INDEPENDENT_ROOTS = 2

# Reason codes. Each one blocks a certificate.
REASON_SCALAR_ONLY = "scalar_only_observation"
REASON_LOWER_ORDER_ONLY = "lower_order_only_observation"
REASON_NOT_SCALAR_MATCHED = "rival_not_scalar_matched"
REASON_NO_RECEIVER_DIFFERENCE = "no_receiver_difference"
REASON_INDISTINGUISHABLE = "rival_indistinguishable"
REASON_RELATION_NOT_NECESSARY = "relation_not_necessary"
REASON_TOO_FEW_ROOTS = "insufficient_independent_roots"
REASON_NO_RECOVERY = "no_recovery_anchor"
REASON_NOT_INDEPENDENT_CUSTODY = "custodian_not_independent"
REASON_RECOVERY_REUSES_WITNESS = "recovery_reuses_witness"
REASON_NOT_RETURNED = "observation_not_returned"
REASON_OUT_OF_FAMILY = "returned_out_of_family"
# Informational: the certificate is issued at a weaker rung than claimed.
REASON_STRENGTH_RESTRICTED = "strength_restricted"

BLOCKING_REASONS: tuple[str, ...] = (
    REASON_SCALAR_ONLY,
    REASON_LOWER_ORDER_ONLY,
    REASON_NOT_SCALAR_MATCHED,
    REASON_NO_RECEIVER_DIFFERENCE,
    REASON_INDISTINGUISHABLE,
    REASON_RELATION_NOT_NECESSARY,
    REASON_TOO_FEW_ROOTS,
    REASON_NO_RECOVERY,
    REASON_NOT_INDEPENDENT_CUSTODY,
    REASON_RECOVERY_REUSES_WITNESS,
    REASON_NOT_RETURNED,
    REASON_OUT_OF_FAMILY,
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}\Z")
_EDITION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+/-]{0,127}\Z")


# ---------------------------------------------------------------------------
# helpers


def _digest(doc: Any) -> str:
    return sha256_bytes(canonical_json_bytes(doc))


def _require_digest(value: object, label: str) -> None:
    require(
        isinstance(value, str) and bool(_SHA256_RE.match(value)),
        f"{label} must be a lowercase sha256",
    )


def _require_identifier(value: object, label: str) -> None:
    require(is_identifier(value), f"{label} must be an identifier")


def _require_text(value: object, label: str) -> None:
    require(isinstance(value, str) and bool(value.strip()), f"{label} is required")


def _require_count(value: object, label: str) -> None:
    require(type(value) is int and value >= 0, f"{label} must be a non-negative integer")


def _require_bool(value: object, label: str) -> None:
    require(type(value) is bool, f"{label} must be a bool")


def _validate_pin(pin: object, label: str) -> None:
    if not isinstance(pin, ObservationPin):
        raise DomainSdkError(f"{label} must be an ObservationPin")
    pin.validate(label)


# ---------------------------------------------------------------------------
# certificate shapes


@dataclass(frozen=True)
class WitnessAnchor:
    """Exact source coordinate: a pinned record edition plus a typed selector within it."""

    pin: ObservationPin
    selector: str

    def validate(self, label: str = "witness") -> WitnessAnchor:
        _validate_pin(self.pin, f"{label} pin")
        _require_text(self.selector, f"{label} selector")
        return self

    def to_dict(self) -> dict[str, Any]:
        return {"pin": self.pin.to_dict(), "selector": self.selector}


@dataclass(frozen=True)
class MotifRelation:
    """One typed, directed relation between two roles of an occurrence."""

    relation_id: str
    predicate: str
    source_role: str
    target_role: str
    anchor: WitnessAnchor

    def validate(self) -> MotifRelation:
        _require_identifier(self.relation_id, "relation_id")
        require(
            isinstance(self.predicate, str) and bool(_EDITION_RE.match(self.predicate)),
            f"relation {self.relation_id!r} predicate must be an opaque edition identifier",
        )
        _require_identifier(self.source_role, f"relation {self.relation_id!r} source_role")
        _require_identifier(self.target_role, f"relation {self.relation_id!r} target_role")
        require(
            self.source_role != self.target_role,
            f"relation {self.relation_id!r} must link two distinct roles",
        )
        require(isinstance(self.anchor, WitnessAnchor), "relation anchor must be a WitnessAnchor")
        self.anchor.validate(f"relation {self.relation_id!r}")
        return self

    def signature(self) -> tuple[str, str, str, str]:
        return (self.relation_id, self.predicate, self.source_role, self.target_role)

    def to_dict(self) -> dict[str, Any]:
        return {
            "anchor": self.anchor.to_dict(),
            "predicate": self.predicate,
            "relation_id": self.relation_id,
            "source_role": self.source_role,
            "target_role": self.target_role,
        }


@dataclass(frozen=True)
class MotifOccurrence:
    """At least three roles and two linked typed relations mapped to exact coordinates
    within one receiver opportunity. Roles may be successive states of one entity."""

    opportunity_id: str
    independent_root: str
    roles: Mapping[str, WitnessAnchor]
    relations: tuple[MotifRelation, ...]

    def validate(self) -> MotifOccurrence:
        _require_text(self.opportunity_id, "occurrence opportunity_id")
        _require_text(self.independent_root, "occurrence independent_root")
        require(isinstance(self.roles, Mapping), "occurrence roles must be a mapping")
        require(
            len(self.roles) >= MIN_ROLES,
            f"a higher-order occurrence needs at least {MIN_ROLES} roles",
        )
        for role, anchor in self.roles.items():
            _require_identifier(role, "role")
            require(isinstance(anchor, WitnessAnchor), f"role {role!r} needs a WitnessAnchor")
            anchor.validate(f"role {role!r}")
        relations = tuple(self.relations)
        require(
            len(relations) >= MIN_RELATIONS,
            f"a higher-order occurrence needs at least {MIN_RELATIONS} relations",
        )
        seen: set[str] = set()
        for relation in relations:
            require(isinstance(relation, MotifRelation), "relations must be MotifRelation")
            relation.validate()
            require(relation.relation_id not in seen, f"duplicate relation {relation.relation_id!r}")
            seen.add(relation.relation_id)
            for role in (relation.source_role, relation.target_role):
                require(role in self.roles, f"relation {relation.relation_id!r} names undeclared role {role!r}")
        require(
            _connected(set(self.roles), relations),
            "relations must link every role into one connected structure",
        )
        return self

    def shape(self) -> tuple[tuple[str, ...], tuple[tuple[str, str, str, str], ...]]:
        """Role-preserving canonical shape: declared roles and relation signatures."""
        return (
            tuple(sorted(self.roles)),
            tuple(sorted(relation.signature() for relation in self.relations)),
        )

    def anchor_digests(self) -> frozenset[str]:
        anchors = [*self.roles.values(), *(relation.anchor for relation in self.relations)]
        return frozenset(anchor.pin.sha256 for anchor in anchors)

    def to_dict(self) -> dict[str, Any]:
        return {
            "independent_root": self.independent_root,
            "opportunity_id": self.opportunity_id,
            "relations": [
                relation.to_dict()
                for relation in sorted(self.relations, key=lambda r: r.relation_id)
            ],
            "roles": {role: self.roles[role].to_dict() for role in sorted(self.roles)},
        }


def _connected(roles: set[str], relations: Sequence[MotifRelation]) -> bool:
    if not roles:
        return False
    adjacency: dict[str, set[str]] = {role: set() for role in roles}
    for relation in relations:
        adjacency[relation.source_role].add(relation.target_role)
        adjacency[relation.target_role].add(relation.source_role)
    start = min(roles)
    stack, reached = [start], {start}
    while stack:
        for neighbour in adjacency[stack.pop()]:
            if neighbour not in reached:
                reached.add(neighbour)
                stack.append(neighbour)
    return reached == roles


@dataclass(frozen=True)
class DistinguishingObservationSpec:
    """The minimal observation separating the claimed history from one admissible rival.

    `matched_summary_digest_*` digest each history's scalar summaries and lower-order
    marginals; for a higher-order claim they must be equal. `expected_signature_*`
    digest what the observation returns under each history; equal signatures mean the
    rivals are indistinguishable. `ablated_outcomes` maps each required relation to the
    receiver outcome predicted with that relation removed; a removal that leaves the
    prediction unchanged shows the relation is not necessary. `recovery` pins the bytes
    from which an independent custodian can recover the returned observation.
    """

    observation_id: str
    rival_history: str
    differs_in: str
    channel: str
    required_relations: tuple[str, ...]
    matched_summary_digest_claimed: str
    matched_summary_digest_rival: str
    predicted_outcome_claimed: str
    predicted_outcome_rival: str
    expected_signature_claimed: str
    expected_signature_rival: str
    ablated_outcomes: Mapping[str, str]
    nominator_id: str
    custodian_id: str
    recovery: WitnessAnchor | None = None
    returned_signature: str | None = None
    blinded: bool = False
    future_return: bool = False
    contract: str = MOTIF_ACCRUAL_CONTRACT

    def validate(self) -> DistinguishingObservationSpec:
        require(self.contract == MOTIF_ACCRUAL_CONTRACT, "wrong distinguishing-observation contract")
        _require_identifier(self.observation_id, "observation_id")
        _require_text(self.rival_history, "rival_history")
        require(
            self.differs_in in DIFFERENCE_KINDS,
            f"differs_in must be one of {list(DIFFERENCE_KINDS)}",
        )
        require(
            self.channel in OBSERVATION_CHANNELS,
            f"channel must be one of {list(OBSERVATION_CHANNELS)}",
        )
        required = tuple(self.required_relations)
        require(len(required) >= 1, "required_relations must name the relations observed")
        require(len(set(required)) == len(required), "required_relations must be unique")
        for relation_id in required:
            _require_identifier(relation_id, "required relation")
        for label in (
            "matched_summary_digest_claimed",
            "matched_summary_digest_rival",
            "expected_signature_claimed",
            "expected_signature_rival",
        ):
            _require_digest(getattr(self, label), label)
        if self.returned_signature is not None:
            _require_digest(self.returned_signature, "returned_signature")
        _require_identifier(self.predicted_outcome_claimed, "predicted_outcome_claimed")
        _require_identifier(self.predicted_outcome_rival, "predicted_outcome_rival")
        require(isinstance(self.ablated_outcomes, Mapping), "ablated_outcomes must be a mapping")
        require(
            set(self.ablated_outcomes) == set(required),
            "ablated_outcomes must give exactly one ablation per required relation",
        )
        for relation_id, outcome in self.ablated_outcomes.items():
            _require_identifier(outcome, f"ablated outcome for {relation_id!r}")
        _require_text(self.nominator_id, "nominator_id")
        _require_text(self.custodian_id, "custodian_id")
        if self.recovery is not None:
            require(isinstance(self.recovery, WitnessAnchor), "recovery must be a WitnessAnchor")
            self.recovery.validate("recovery")
        _require_bool(self.blinded, "blinded")
        _require_bool(self.future_return, "future_return")
        return self

    def to_dict(self) -> dict[str, Any]:
        return {
            "ablated_outcomes": dict(sorted(self.ablated_outcomes.items())),
            "blinded": self.blinded,
            "channel": self.channel,
            "contract": self.contract,
            "custodian_id": self.custodian_id,
            "differs_in": self.differs_in,
            "expected_signature_claimed": self.expected_signature_claimed,
            "expected_signature_rival": self.expected_signature_rival,
            "future_return": self.future_return,
            "matched_summary_digest_claimed": self.matched_summary_digest_claimed,
            "matched_summary_digest_rival": self.matched_summary_digest_rival,
            "nominator_id": self.nominator_id,
            "observation_id": self.observation_id,
            "predicted_outcome_claimed": self.predicted_outcome_claimed,
            "predicted_outcome_rival": self.predicted_outcome_rival,
            "recovery": None if self.recovery is None else self.recovery.to_dict(),
            "required_relations": sorted(self.required_relations),
            "returned_signature": self.returned_signature,
            "rival_history": self.rival_history,
        }


@dataclass(frozen=True)
class HigherOrderMotifCertificate:
    """A claimed motif certificate. It is only a claim until `evaluate_certificate`
    returns `CERTIFIED`, and then only at the returned strength and regime."""

    domain_id: str
    family_id: str
    motif_edition: str
    regime: str
    occurrences: tuple[MotifOccurrence, ...]
    observation: DistinguishingObservationSpec
    claimed_strength: str
    breaking_twin: str
    reopen_trigger: str
    expiry: str
    intervention_ref: str = ""
    contract: str = MOTIF_ACCRUAL_CONTRACT

    def validate(self) -> HigherOrderMotifCertificate:
        require(self.contract == MOTIF_ACCRUAL_CONTRACT, "wrong motif certificate contract")
        _require_identifier(self.domain_id, "certificate domain_id")
        _require_identifier(self.family_id, "certificate family_id")
        require(
            isinstance(self.motif_edition, str) and bool(_EDITION_RE.match(self.motif_edition)),
            "certificate motif_edition must be an edition identifier",
        )
        _require_identifier(self.regime, "certificate regime")
        require(
            self.claimed_strength in STRENGTHS,
            f"claimed_strength must be one of {list(STRENGTHS)}",
        )
        _require_text(self.breaking_twin, "breaking_twin")
        _require_text(self.reopen_trigger, "reopen_trigger")
        _require_text(self.expiry, "expiry")
        require(isinstance(self.intervention_ref, str), "intervention_ref must be a string")
        occurrences = tuple(self.occurrences)
        require(len(occurrences) >= 1, "a certificate needs at least one occurrence")
        shape = None
        opportunities: set[str] = set()
        for occurrence in occurrences:
            require(isinstance(occurrence, MotifOccurrence), "occurrences must be MotifOccurrence")
            occurrence.validate()
            require(
                occurrence.opportunity_id not in opportunities,
                f"opportunity {occurrence.opportunity_id!r} is counted twice",
            )
            opportunities.add(occurrence.opportunity_id)
            if shape is None:
                shape = occurrence.shape()
            require(
                occurrence.shape() == shape,
                "every occurrence must instantiate the same role/relation shape",
            )
        require(
            isinstance(self.observation, DistinguishingObservationSpec),
            "observation must be a DistinguishingObservationSpec",
        )
        self.observation.validate()
        relation_ids = {relation.relation_id for relation in occurrences[0].relations}
        unknown = sorted(set(self.observation.required_relations) - relation_ids)
        require(not unknown, f"required_relations name relations outside the motif: {unknown}")
        return self

    def independent_roots(self) -> frozenset[str]:
        """Repeated pages, attempts, whitespace variants, or relabelled copies of the same
        witnessed anchor-digest set count once."""
        by_witness: dict[frozenset[str], set[str]] = {}
        for occurrence in self.occurrences:
            label = occurrence.independent_root.strip()
            by_witness.setdefault(occurrence.anchor_digests(), set()).add(label)
        return frozenset(min(labels) for labels in by_witness.values())

    def to_dict(self) -> dict[str, Any]:
        occurrences = sorted(
            (occurrence.to_dict() for occurrence in self.occurrences),
            key=_digest,
        )
        return {
            "breaking_twin": self.breaking_twin,
            "claimed_strength": self.claimed_strength,
            "contract": self.contract,
            "domain_id": self.domain_id,
            "expiry": self.expiry,
            "family_id": self.family_id,
            "intervention_ref": self.intervention_ref,
            "motif_edition": self.motif_edition,
            "observation": self.observation.to_dict(),
            "occurrences": occurrences,
            "regime": self.regime,
            "reopen_trigger": self.reopen_trigger,
        }

    def digest(self) -> str:
        """Order-independent: reordering occurrences cannot change the decision key."""
        return _digest(self.to_dict())


@dataclass(frozen=True)
class MotifCertificateVerdict:
    """Outcome of `evaluate_certificate`. `strength` is set only when `CERTIFIED`."""

    status: str
    certificate_digest: str
    domain_id: str
    family_id: str
    regime: str
    reasons: tuple[str, ...]
    reopen_condition: str
    strength: str | None = None
    contract: str = MOTIF_ACCRUAL_CONTRACT

    @property
    def determinate(self) -> bool:
        return self.status != UNKNOWN

    def to_dict(self) -> dict[str, Any]:
        return {
            "certificate_digest": self.certificate_digest,
            "contract": self.contract,
            "domain_id": self.domain_id,
            "family_id": self.family_id,
            "reasons": list(self.reasons),
            "regime": self.regime,
            "reopen_condition": self.reopen_condition,
            "status": self.status,
            "strength": self.strength,
        }

    def digest(self) -> str:
        return _digest(self.to_dict())


_REOPEN_HINTS: dict[str, str] = {
    REASON_SCALAR_ONLY: "acquire a joint observation of the required relations",
    REASON_LOWER_ORDER_ONLY: "acquire a joint observation of the required relations",
    REASON_NOT_SCALAR_MATCHED: "construct a rival history with matched scalar summaries and marginals",
    REASON_NO_RECEIVER_DIFFERENCE: "name a rival whose receiver outcome differs",
    REASON_INDISTINGUISHABLE: "acquire an independent discriminator that differs across the rivals",
    REASON_RELATION_NOT_NECESSARY: "narrow the motif to relations whose removal changes the prediction",
    REASON_TOO_FEW_ROOTS: "accrue an occurrence from another independent root",
    REASON_NO_RECOVERY: "pin the bytes from which the observation can be recovered",
    REASON_NOT_INDEPENDENT_CUSTODY: "route the truth channel through a custodian other than the nominator",
    REASON_RECOVERY_REUSES_WITNESS: "recover the observation from a source other than the nominating witness",
    REASON_NOT_RETURNED: "await the distinguishing observation's return",
    REASON_OUT_OF_FAMILY: "adjudicate the returned observation against a widened rival set",
}


def _supported_strength(certificate: HigherOrderMotifCertificate) -> str:
    observation = certificate.observation
    if not (observation.blinded and observation.future_return):
        return "structural"
    if certificate.intervention_ref.strip():
        return "causal"
    return "predictive"


def blocking_reasons(certificate: HigherOrderMotifCertificate) -> tuple[str, ...]:
    """Every reason the certificate cannot be issued, independent of the returned value."""
    certificate.validate()
    observation = certificate.observation
    reasons: list[str] = []
    if observation.channel == "scalar":
        reasons.append(REASON_SCALAR_ONLY)
    elif observation.channel == "lower_order":
        reasons.append(REASON_LOWER_ORDER_ONLY)
    if observation.matched_summary_digest_claimed != observation.matched_summary_digest_rival:
        reasons.append(REASON_NOT_SCALAR_MATCHED)
    if observation.predicted_outcome_claimed == observation.predicted_outcome_rival:
        reasons.append(REASON_NO_RECEIVER_DIFFERENCE)
    if observation.expected_signature_claimed == observation.expected_signature_rival:
        reasons.append(REASON_INDISTINGUISHABLE)
    if len(observation.required_relations) < MIN_RELATIONS or any(
        outcome == observation.predicted_outcome_claimed
        for outcome in observation.ablated_outcomes.values()
    ):
        reasons.append(REASON_RELATION_NOT_NECESSARY)
    if len(certificate.independent_roots()) < MIN_INDEPENDENT_ROOTS:
        reasons.append(REASON_TOO_FEW_ROOTS)
    if observation.recovery is None:
        reasons.append(REASON_NO_RECOVERY)
    else:
        witnessed = frozenset().union(
            *(occurrence.anchor_digests() for occurrence in certificate.occurrences)
        )
        if observation.recovery.pin.sha256 in witnessed:
            reasons.append(REASON_RECOVERY_REUSES_WITNESS)
    if observation.custodian_id.strip() == observation.nominator_id.strip():
        reasons.append(REASON_NOT_INDEPENDENT_CUSTODY)
    return tuple(reasons)


def evaluate_certificate(certificate: HigherOrderMotifCertificate) -> MotifCertificateVerdict:
    """Fail-closed decision. Malformed input raises; anything unproven is `UNKNOWN`."""
    reasons = list(blocking_reasons(certificate))
    observation = certificate.observation
    status = UNKNOWN
    strength: str | None = None
    if not reasons:
        returned = observation.returned_signature
        if returned is None:
            reasons.append(REASON_NOT_RETURNED)
        elif returned == observation.expected_signature_rival:
            status = CONTRADICTED
        elif returned == observation.expected_signature_claimed:
            status = CERTIFIED
            supported = _supported_strength(certificate)
            claimed = certificate.claimed_strength
            strength = STRENGTHS[min(STRENGTHS.index(claimed), STRENGTHS.index(supported))]
            if strength != claimed:
                reasons.append(REASON_STRENGTH_RESTRICTED)
        else:
            reasons.append(REASON_OUT_OF_FAMILY)
    if status == UNKNOWN:
        hints = sorted({_REOPEN_HINTS[reason] for reason in reasons})
        reopen = "; ".join([*hints, certificate.reopen_trigger.strip()])
    else:
        reopen = certificate.reopen_trigger.strip()
    return MotifCertificateVerdict(
        status=status,
        certificate_digest=certificate.digest(),
        domain_id=certificate.domain_id,
        family_id=certificate.family_id,
        regime=certificate.regime,
        reasons=tuple(reasons),
        reopen_condition=reopen,
        strength=strength,
    )


# ---------------------------------------------------------------------------
# continuous accrual


@dataclass(frozen=True)
class LongitudinalAccrualRecord:
    """One append-only calibration-ledger edition for (domain, family, regime, window).

    `roster_n` counts independent labelled opportunities N (one per independent root,
    never derived from alarms); `issued` D exact site+family calls; `wrong` W wrong calls
    including wrong sites; `unknown` abstentions (they count in N and as misses);
    `null_n` closed-world null opportunities and `null_false_calls` calls among them;
    `family_occurrences` T_f and `family_hits` H_f; `natural_sites` a blindly enumerated
    natural-site roster and `proposed_natural_sites` those in the frozen candidate roster.
    Editions chain by `sequence` and `predecessor_digest`; a late outcome appends a new
    edition to its original window. `pooled_from` marks a pooled summary, which can
    never be submitted for qualification.
    """

    domain_id: str
    family_id: str
    regime: str
    window: str
    generation: int
    sequence: int
    predecessor_digest: str | None
    ledger_cut: tuple[ObservationPin, ...]
    mature: bool
    roster_n: int
    independent_roots: int
    issued: int
    wrong: int
    unknown: int
    null_n: int
    null_false_calls: int
    family_occurrences: int
    family_hits: int
    natural_sites: int
    proposed_natural_sites: int
    pooled_from: tuple[str, ...] = ()
    correction_reason: str = ""
    contract: str = MOTIF_ACCRUAL_CONTRACT

    def validate(self) -> LongitudinalAccrualRecord:
        require(self.contract == MOTIF_ACCRUAL_CONTRACT, "wrong accrual record contract")
        _require_identifier(self.domain_id, "accrual domain_id")
        _require_identifier(self.family_id, "accrual family_id")
        _require_identifier(self.regime, "accrual regime")
        _require_identifier(self.window, "accrual window")
        require(type(self.generation) is int and self.generation >= 1, "generation must be >= 1")
        _require_count(self.sequence, "sequence")
        if self.sequence == 0:
            require(self.predecessor_digest is None, "the first edition has no predecessor")
        else:
            _require_digest(self.predecessor_digest, "predecessor_digest")
        require(len(self.ledger_cut) >= 1, "an accrual record must pin its ledger cut")
        for pin in self.ledger_cut:
            _validate_pin(pin, "ledger_cut")
        _require_bool(self.mature, "mature")
        for label in (
            "roster_n",
            "independent_roots",
            "issued",
            "wrong",
            "unknown",
            "null_n",
            "null_false_calls",
            "family_occurrences",
            "family_hits",
            "natural_sites",
            "proposed_natural_sites",
        ):
            _require_count(getattr(self, label), label)
        require(
            self.roster_n <= self.independent_roots,
            "roster_n counts one opportunity per independent root",
        )
        require(self.wrong <= self.issued, "wrong calls cannot exceed issued calls")
        require(self.issued + self.unknown <= self.roster_n, "issued + unknown cannot exceed roster_n")
        require(
            self.family_hits <= self.issued - self.wrong,
            "family hits must be correct issued calls",
        )
        require(self.family_hits <= self.family_occurrences, "family hits cannot exceed occurrences")
        require(self.null_false_calls <= self.null_n, "null false calls cannot exceed null_n")
        require(
            self.proposed_natural_sites <= self.natural_sites,
            "proposed natural sites cannot exceed the natural-site roster",
        )
        for source in self.pooled_from:
            _require_identifier(source, "pooled_from")
        require(isinstance(self.correction_reason, str), "correction_reason must be a string")
        return self

    @property
    def stream(self) -> tuple[str, str, str, str]:
        return (self.domain_id, self.family_id, self.regime, self.window)

    def to_dict(self) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "contract": self.contract,
            "domain_id": self.domain_id,
            "family_hits": self.family_hits,
            "family_id": self.family_id,
            "family_occurrences": self.family_occurrences,
            "generation": self.generation,
            "independent_roots": self.independent_roots,
            "issued": self.issued,
            "ledger_cut": [pin.to_dict() for pin in self.ledger_cut],
            "mature": self.mature,
            "natural_sites": self.natural_sites,
            "null_false_calls": self.null_false_calls,
            "null_n": self.null_n,
            "pooled_from": sorted(self.pooled_from),
            "predecessor_digest": self.predecessor_digest,
            "proposed_natural_sites": self.proposed_natural_sites,
            "regime": self.regime,
            "roster_n": self.roster_n,
            "sequence": self.sequence,
            "unknown": self.unknown,
            "window": self.window,
            "wrong": self.wrong,
        }
        if self.correction_reason.strip():
            doc["correction_reason"] = self.correction_reason.strip()
        return doc

    def digest(self) -> str:
        return _digest(self.to_dict())


def accrual_heads(
    records: Iterable[LongitudinalAccrualRecord],
) -> dict[tuple[str, str, str, str], LongitudinalAccrualRecord]:
    """Validate every append-only chain and return its head per stream.

    Each stream must run 0..n without gaps or forks, each edition must name its
    predecessor's digest, rosters and historical issued calls may grow but never shrink,
    maturity is monotonic, and downward restatement of `wrong`/`unknown` under an
    unchanged roster requires an explicit `correction_reason`.
    """
    streams: dict[tuple[str, str, str, str], list[LongitudinalAccrualRecord]] = {}
    for record in records:
        require(isinstance(record, LongitudinalAccrualRecord), "records must be LongitudinalAccrualRecord")
        record.validate()
        streams.setdefault(record.stream, []).append(record)
    heads: dict[tuple[str, str, str, str], LongitudinalAccrualRecord] = {}
    for stream, chain in streams.items():
        chain.sort(key=lambda r: r.sequence)
        for index, record in enumerate(chain):
            require(record.sequence == index, f"accrual stream {stream} has a gap or fork at {index}")
            if index:
                previous = chain[index - 1]
                require(
                    record.predecessor_digest == previous.digest(),
                    f"accrual stream {stream} edition {index} does not chain to its predecessor",
                )
                require(
                    record.roster_n >= previous.roster_n,
                    f"accrual stream {stream} roster shrank at edition {index}",
                )
                require(
                    record.null_n >= previous.null_n,
                    f"accrual stream {stream} null_n shrank at edition {index}",
                )
                require(
                    record.natural_sites >= previous.natural_sites,
                    f"accrual stream {stream} natural_sites shrank at edition {index}",
                )
                require(
                    record.issued >= previous.issued,
                    f"accrual stream {stream} issued calls shrank at edition {index}",
                )
                require(
                    not (previous.mature and not record.mature),
                    f"accrual stream {stream} reverted mature edition at {index}",
                )
                if record.roster_n == previous.roster_n and (
                    record.wrong < previous.wrong or record.unknown < previous.unknown
                ):
                    require(
                        bool(record.correction_reason.strip()),
                        f"accrual stream {stream} edition {index} restated wrong/unknown downward "
                        "under an unchanged roster without an explicit correction_reason",
                    )
                require(
                    record.generation == previous.generation,
                    f"accrual stream {stream} changed generation; open a new stream",
                )
        heads[stream] = chain[-1]
    return heads


def pool_records(
    records: Sequence[LongitudinalAccrualRecord], *, domain_id: str = "pooled"
) -> LongitudinalAccrualRecord:
    """Sum same-family, same-regime, same-window heads into a pooled summary.

    The result carries `pooled_from` and is refused by `qualify`.
    """
    require(len(records) >= 1, "nothing to pool")
    for record in records:
        record.validate()
        require(not record.pooled_from, "cannot pool an already pooled record")
    first = records[0]
    for record in records:
        require(
            (record.family_id, record.regime, record.window, record.generation)
            == (first.family_id, first.regime, first.window, first.generation),
            "pooled records must share family, regime, window and generation",
        )
    counts = {
        label: sum(getattr(record, label) for record in records)
        for label in (
            "roster_n",
            "independent_roots",
            "issued",
            "wrong",
            "unknown",
            "null_n",
            "null_false_calls",
            "family_occurrences",
            "family_hits",
            "natural_sites",
            "proposed_natural_sites",
        )
    }
    return LongitudinalAccrualRecord(
        domain_id=domain_id,
        family_id=first.family_id,
        regime=first.regime,
        window=first.window,
        generation=first.generation,
        sequence=0,
        predecessor_digest=None,
        ledger_cut=tuple(pin for record in records for pin in record.ledger_cut),
        mature=all(record.mature for record in records),
        pooled_from=tuple(sorted(record.domain_id for record in records)),
        **counts,
    ).validate()


# ---------------------------------------------------------------------------
# exact one-sided binomial bounds (Clopper-Pearson by bisection)


def _binomial_cdf(k: int, n: int, p: float) -> float:
    """P(X <= k) for X ~ Binomial(n, p)."""
    if k < 0:
        return 0.0
    if k >= n or p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    log_p, log_q = math.log(p), math.log1p(-p)
    base = math.lgamma(n + 1)
    total = 0.0
    for i in range(k + 1):
        total += math.exp(
            base - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * log_p + (n - i) * log_q
        )
    return min(1.0, total)


def binomial_upper_bound(k: int, n: int, alpha: float) -> float:
    """Exact one-sided (1 - alpha) upper confidence bound on a binomial proportion."""
    _require_count(k, "k")
    _require_count(n, "n")
    require(k <= n, "k cannot exceed n")
    require(0.0 < alpha < 1.0, "alpha must lie in (0, 1)")
    if n == 0 or k == n:
        return 1.0
    low, high = k / n, 1.0
    for _ in range(100):
        mid = (low + high) / 2.0
        if _binomial_cdf(k, n, mid) > alpha:
            low = mid
        else:
            high = mid
    return high


def binomial_lower_bound(k: int, n: int, alpha: float) -> float:
    """Exact one-sided (1 - alpha) lower confidence bound on a binomial proportion."""
    _require_count(k, "k")
    _require_count(n, "n")
    require(k <= n, "k cannot exceed n")
    require(0.0 < alpha < 1.0, "alpha must lie in (0, 1)")
    if n == 0 or k == 0:
        return 0.0
    low, high = 0.0, k / n
    for _ in range(100):
        mid = (low + high) / 2.0
        if 1.0 - _binomial_cdf(k - 1, n, mid) < alpha:
            low = mid
        else:
            high = mid
    return low


def generation_alpha(generation: int, family_alpha: float = 0.05) -> float:
    """alpha_g = family_alpha / [g (g + 1)]: lifetime familywise error <= family_alpha."""
    require(type(generation) is int and generation >= 1, "generation must be >= 1")
    require(0.0 < family_alpha < 1.0, "family_alpha must lie in (0, 1)")
    return family_alpha / (generation * (generation + 1))


# ---------------------------------------------------------------------------
# qualification gate


# (metric, numerator, denominator, direction, gate threshold attribute)
_METRICS: tuple[tuple[str, str, str, str, str], ...] = (
    ("wrong_per_opportunity", "wrong", "roster_n", "max", "max_wrong_per_opportunity"),
    ("wrong_per_call", "wrong", "issued", "max", "max_wrong_per_call"),
    ("null_false_call_rate", "null_false_calls", "null_n", "max", "max_null_false_call_rate"),
    ("decisions_per_opportunity", "issued", "roster_n", "min", "min_decisions_per_opportunity"),
    ("family_recall", "family_hits", "family_occurrences", "min", "min_family_recall"),
    ("proposal_recall", "proposed_natural_sites", "natural_sites", "min", "min_proposal_recall"),
)


@dataclass(frozen=True)
class MotifQualificationGate:
    """Per-domain qualification of one motif family in one named regime.

    Every claimed domain must pass every metric in every required window on its own
    ledger. Thresholds default to the study's prospective choices and are data.
    """

    family_id: str
    regime: str
    claimed_domains: tuple[str, ...]
    generation: int = 1
    required_windows: tuple[str, ...] = ("w1", "w2")
    family_alpha: float = 0.05
    extra_looks: int = 0
    max_wrong_per_opportunity: float = 0.05
    max_wrong_per_call: float = 0.05
    max_null_false_call_rate: float = 0.05
    min_decisions_per_opportunity: float = 0.08
    min_family_recall: float = 0.25
    min_proposal_recall: float = 0.80
    contract: str = MOTIF_ACCRUAL_CONTRACT

    def validate(self) -> MotifQualificationGate:
        require(self.contract == MOTIF_ACCRUAL_CONTRACT, "wrong qualification gate contract")
        _require_identifier(self.family_id, "gate family_id")
        _require_identifier(self.regime, "gate regime")
        domains = tuple(self.claimed_domains)
        require(len(domains) >= 1, "a gate must claim at least one domain")
        require(len(set(domains)) == len(domains), "claimed domains must be unique")
        for domain in domains:
            _require_identifier(domain, "claimed domain")
        windows = tuple(self.required_windows)
        require(len(windows) >= 1, "a gate needs at least one required window")
        require(len(set(windows)) == len(windows), "required windows must be unique")
        for window in windows:
            _require_identifier(window, "required window")
        generation_alpha(self.generation, self.family_alpha)
        _require_count(self.extra_looks, "extra_looks")
        for _, _, _, _, attribute in _METRICS:
            value = getattr(self, attribute)
            require(
                isinstance(value, float) and 0.0 < value < 1.0,
                f"{attribute} must be a float in (0, 1)",
            )
        return self

    @property
    def looks(self) -> int:
        """Bonferroni count K over every one-sided claim this gate makes."""
        return (
            len(_METRICS) * len(self.required_windows) * len(self.claimed_domains)
            + self.extra_looks
        )

    @property
    def alpha_cell(self) -> float:
        return generation_alpha(self.generation, self.family_alpha) / self.looks

    def to_dict(self) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "claimed_domains": sorted(self.claimed_domains),
            "contract": self.contract,
            "extra_looks": self.extra_looks,
            "family_alpha": self.family_alpha,
            "family_id": self.family_id,
            "generation": self.generation,
            "regime": self.regime,
            "required_windows": sorted(self.required_windows),
        }
        for _, _, _, _, attribute in _METRICS:
            doc[attribute] = getattr(self, attribute)
        return doc

    def digest(self) -> str:
        return _digest(self.to_dict())


def _metric_status(
    k: int, n: int, direction: str, threshold: float, alpha: float
) -> tuple[str, float, float]:
    lower = binomial_lower_bound(k, n, alpha)
    upper = binomial_upper_bound(k, n, alpha)
    if n == 0:
        return UNKNOWN, lower, upper
    if direction == "max":
        if upper <= threshold:
            return PASS, lower, upper
        if lower > threshold:
            return FAIL, lower, upper
    else:
        if lower >= threshold:
            return PASS, lower, upper
        if upper < threshold:
            return FAIL, lower, upper
    return UNKNOWN, lower, upper


def _combine(statuses: Iterable[str]) -> str:
    collected = list(statuses)
    if not collected:
        return UNKNOWN
    if FAIL in collected:
        return FAIL
    if all(status == PASS for status in collected):
        return PASS
    return UNKNOWN


def evaluate_slice(
    gate: MotifQualificationGate, record: LongitudinalAccrualRecord | None
) -> dict[str, Any]:
    """Judge one (domain, window) ledger head against every gate metric."""
    gate.validate()
    alpha = gate.alpha_cell
    if record is None:
        return {"metrics": {}, "reasons": ["missing_window"], "status": UNKNOWN}
    record.validate()
    metrics: dict[str, Any] = {}
    reasons: list[str] = []
    for name, numerator, denominator, direction, attribute in _METRICS:
        k, n = getattr(record, numerator), getattr(record, denominator)
        threshold = getattr(gate, attribute)
        status, lower, upper = _metric_status(k, n, direction, threshold, alpha)
        metrics[name] = {
            "denominator": n,
            "direction": direction,
            "lower_bound": lower,
            "numerator": k,
            "status": status,
            "threshold": threshold,
            "upper_bound": upper,
        }
        if status != PASS:
            reasons.append(f"{name}:{status}")
    status = _combine(entry["status"] for entry in metrics.values())
    if not record.mature:
        reasons.append("immature_window")
        if status == PASS:
            status = UNKNOWN
    return {
        "digest": record.digest(),
        "metrics": metrics,
        "reasons": reasons,
        "status": status,
    }


@dataclass(frozen=True)
class QualificationReport:
    gate_digest: str
    alpha_cell: float
    looks: int
    claim_status: str
    domain_status: Mapping[str, str]
    slices: Mapping[str, Mapping[str, Any]]
    qualified_domains: tuple[str, ...]
    pooled_status: str
    pooled_slices: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    pooled_can_qualify: bool = False
    contract: str = MOTIF_ACCRUAL_CONTRACT

    def to_dict(self) -> dict[str, Any]:
        return {
            "alpha_cell": self.alpha_cell,
            "claim_status": self.claim_status,
            "contract": self.contract,
            "domain_status": dict(sorted(self.domain_status.items())),
            "gate_digest": self.gate_digest,
            "looks": self.looks,
            "pooled_can_qualify": self.pooled_can_qualify,
            "pooled_slices": {key: dict(value) for key, value in sorted(self.pooled_slices.items())},
            "pooled_status": self.pooled_status,
            "qualified_domains": list(self.qualified_domains),
            "slices": {key: dict(value) for key, value in sorted(self.slices.items())},
        }

    def digest(self) -> str:
        return _digest(self.to_dict())


def qualify(
    gate: MotifQualificationGate, records: Iterable[LongitudinalAccrualRecord]
) -> QualificationReport:
    """Strict per-domain qualification. A pooled pass never qualifies any domain.

    Records for another family are refused; records for another regime are ignored
    (a pass in one regime cannot excuse another); pooled summaries are refused.
    """
    gate.validate()
    relevant: list[LongitudinalAccrualRecord] = []
    for record in records:
        require(isinstance(record, LongitudinalAccrualRecord), "records must be LongitudinalAccrualRecord")
        record.validate()
        require(
            not record.pooled_from,
            "a pooled summary cannot be submitted for per-domain qualification",
        )
        require(
            record.family_id == gate.family_id,
            f"record family {record.family_id!r} does not match gate family {gate.family_id!r}",
        )
        if record.regime == gate.regime and record.domain_id in gate.claimed_domains:
            relevant.append(record)
    heads = accrual_heads(relevant)
    for head in heads.values():
        require(
            head.generation == gate.generation,
            f"record generation {head.generation} does not match gate generation {gate.generation}",
        )
    by_slice = {(head.domain_id, head.window): head for head in heads.values()}

    slices: dict[str, Mapping[str, Any]] = {}
    domain_status: dict[str, str] = {}
    for domain in gate.claimed_domains:
        statuses = []
        for window in gate.required_windows:
            result = evaluate_slice(gate, by_slice.get((domain, window)))
            slices[f"{domain}/{window}"] = result
            statuses.append(result["status"])
        domain_status[domain] = _combine(statuses)

    pooled_slices: dict[str, Mapping[str, Any]] = {}
    pooled_statuses = []
    for window in gate.required_windows:
        window_heads = [by_slice[(d, window)] for d in gate.claimed_domains if (d, window) in by_slice]
        pooled = pool_records(window_heads) if window_heads else None
        result = evaluate_slice(gate, pooled)
        pooled_slices[window] = result
        pooled_statuses.append(result["status"])

    qualified = tuple(sorted(d for d, status in domain_status.items() if status == PASS))
    claim_status = _combine(domain_status[d] for d in gate.claimed_domains)
    return QualificationReport(
        gate_digest=gate.digest(),
        alpha_cell=gate.alpha_cell,
        looks=gate.looks,
        claim_status=claim_status,
        domain_status=domain_status,
        slices=slices,
        qualified_domains=qualified,
        pooled_status=_combine(pooled_statuses),
        pooled_slices=pooled_slices,
    )


__all__ = [
    "BLOCKING_REASONS",
    "CERTIFICATE_STATUSES",
    "CERTIFIED",
    "CONTRADICTED",
    "DIFFERENCE_KINDS",
    "FAIL",
    "MIN_INDEPENDENT_ROOTS",
    "MIN_RELATIONS",
    "MIN_ROLES",
    "MOTIF_ACCRUAL_CONTRACT",
    "OBSERVATION_CHANNELS",
    "PASS",
    "QUALIFICATION_STATUSES",
    "STRENGTHS",
    "UNKNOWN",
    "DistinguishingObservationSpec",
    "HigherOrderMotifCertificate",
    "LongitudinalAccrualRecord",
    "MotifCertificateVerdict",
    "MotifOccurrence",
    "MotifQualificationGate",
    "MotifRelation",
    "QualificationReport",
    "WitnessAnchor",
    "accrual_heads",
    "binomial_lower_bound",
    "binomial_upper_bound",
    "blocking_reasons",
    "evaluate_certificate",
    "evaluate_slice",
    "generation_alpha",
    "pool_records",
    "qualify",
]
