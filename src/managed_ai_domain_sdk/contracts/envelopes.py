"""SDK-owned envelopes passed through the four `domain-binding/1` ports.

intake  -> `ObservationEnvelope`
propose -> `contracts.plan.PlanProposal`
evidence -> `EvidenceVerdict`
publish -> `PublicationIntent` (the receiving platform performs the guarded commit)
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from ..types import DomainSdkError, canonical_json_bytes, require, sha256_bytes
from .plan import ObservationPin, is_identifier

OBSERVATION_ENVELOPE_CONTRACT = "observation-envelope/1"
EVIDENCE_VERDICT_CONTRACT = "evidence-verdict/1"
PUBLICATION_INTENT_CONTRACT = "publication-intent/1"

VERDICT_OUTCOMES: tuple[str, ...] = ("supports", "contradicts", "refines", "insufficient")

_SHA256_RE = re.compile(r"^[0-9a-f]{64}\Z")


def _require_digest(value: object, label: str) -> None:
    require(
        isinstance(value, str) and bool(_SHA256_RE.match(value)),
        f"{label} must be a lowercase sha256",
    )


def _digest(doc: Mapping[str, Any]) -> str:
    return sha256_bytes(canonical_json_bytes(doc))


@dataclass(frozen=True)
class ObservationEnvelope:
    """A pinned observation of a source cut. `complete=False` is a legitimate answer."""

    domain_id: str
    source_cut: str
    pins: tuple[ObservationPin, ...]
    payload_digest: str
    complete: bool = True
    incomplete_reason: str = ""
    contract: str = OBSERVATION_ENVELOPE_CONTRACT

    def validate(self) -> ObservationEnvelope:
        require(self.contract == OBSERVATION_ENVELOPE_CONTRACT, "wrong observation contract")
        require(is_identifier(self.domain_id), "observation domain_id must be an identifier")
        require(bool(self.source_cut.strip()), "observation source_cut is required")
        _require_digest(self.payload_digest, "observation payload_digest")
        for pin in self.pins:
            pin.validate()
        require(
            self.complete or bool(self.incomplete_reason.strip()),
            "an incomplete observation must state why",
        )
        return self

    def to_dict(self) -> dict[str, Any]:
        return {
            "complete": self.complete,
            "contract": self.contract,
            "domain_id": self.domain_id,
            "incomplete_reason": self.incomplete_reason,
            "payload_digest": self.payload_digest,
            "pins": [pin.to_dict() for pin in self.pins],
            "source_cut": self.source_cut,
        }

    def digest(self) -> str:
        return _digest(self.to_dict())


@dataclass(frozen=True)
class EvidenceVerdict:
    """A pure judgment of one step result against the proposal that requested it."""

    domain_id: str
    proposal_digest: str
    step_id: str
    predicate: str
    outcome: str
    evidence_refs: tuple[str, ...] = ()
    contract: str = EVIDENCE_VERDICT_CONTRACT

    def validate(self) -> EvidenceVerdict:
        require(self.contract == EVIDENCE_VERDICT_CONTRACT, "wrong verdict contract")
        require(is_identifier(self.domain_id), "verdict domain_id must be an identifier")
        _require_digest(self.proposal_digest, "verdict proposal_digest")
        require(is_identifier(self.step_id), "verdict step_id must be an identifier")
        require(bool(self.predicate.strip()), "verdict predicate is required")
        require(
            self.outcome in VERDICT_OUTCOMES,
            f"verdict outcome must be one of {list(VERDICT_OUTCOMES)}",
        )
        require(
            self.outcome == "insufficient" or bool(self.evidence_refs),
            "a decided verdict must cite evidence",
        )
        return self

    def to_dict(self) -> dict[str, Any]:
        return {
            "contract": self.contract,
            "domain_id": self.domain_id,
            "evidence_refs": list(self.evidence_refs),
            "outcome": self.outcome,
            "predicate": self.predicate,
            "proposal_digest": self.proposal_digest,
            "step_id": self.step_id,
        }

    def digest(self) -> str:
        return _digest(self.to_dict())


@dataclass(frozen=True)
class PublicationIntent:
    """What a vertical asks the platform to publish. The platform commits under its guard."""

    domain_id: str
    verdict_digest: str
    target: str
    payload_digest: str
    expected_version: int | None = None
    labels: Mapping[str, str] = field(default_factory=dict)
    contract: str = PUBLICATION_INTENT_CONTRACT

    def validate(self) -> PublicationIntent:
        require(self.contract == PUBLICATION_INTENT_CONTRACT, "wrong publication contract")
        require(is_identifier(self.domain_id), "publication domain_id must be an identifier")
        _require_digest(self.verdict_digest, "publication verdict_digest")
        _require_digest(self.payload_digest, "publication payload_digest")
        require(bool(self.target.strip()), "publication target is required")
        if self.expected_version is not None and (
            type(self.expected_version) is not int or self.expected_version < 0
        ):
            raise DomainSdkError("publication expected_version must be a non-negative integer")
        return self

    def to_dict(self) -> dict[str, Any]:
        return {
            "contract": self.contract,
            "domain_id": self.domain_id,
            "expected_version": self.expected_version,
            "labels": dict(sorted(self.labels.items())),
            "payload_digest": self.payload_digest,
            "target": self.target,
            "verdict_digest": self.verdict_digest,
        }

    def digest(self) -> str:
        return _digest(self.to_dict())
