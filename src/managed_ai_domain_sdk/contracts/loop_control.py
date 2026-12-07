"""Domain-agnostic loop-control shapes: control input, transition proposal, decision.

A domain inspects pinned state and an observation and returns a `TransitionProposal`:
`Proceed`, `Held`, `Retryable` or `Terminal`. The proposal can only narrow admission.
It cannot start work, change a budget, override a stop or commit terminal state; those
belong to the coordinating platform. `narrow_admission` states the ordering every
receiver applies:

1. The run's own stop takes precedence first (`stop` with reason `own-stop`).
2. Incomplete or unknown control input holds new effects (`hold` with `observation-incomplete`).
3. An inherited hold or stop holds dispatch (`hold` with `inherited-hold` / `inherited-stop`).
4. Budget, retry bound (`max_retries` when provided on `ControlInput`, narrowed by the proposal),
   and deadline come from the control input, never widened by the proposal.
5. A terminal proposal is only proposed; the receiver settles it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from ..types import DomainSdkError, require

CONTROL_INPUT_CONTRACT = "control-input/1"
TRANSITION_PROPOSAL_CONTRACT = "transition-proposal/1"
TRANSITION_DECISION_CONTRACT = "transition-decision/1"

INHERITED_CONTROL: tuple[str, ...] = ("none", "hold", "stop")
DECISION_OUTCOMES: tuple[str, ...] = ("proceed", "hold", "retry", "terminal-proposed", "stop")
# Fields a proposal may never carry: they would let a domain widen its own admission.
AUTHORITY_FIELDS: frozenset[str] = frozenset(
    {"start", "budget", "remaining_budget", "override_stop", "commit", "terminal_commit", "grant"}
)


@dataclass(frozen=True)
class EscapeRequest:
    """An authenticated request to leave a hold. Recorded with the decision; never widens it."""

    reason: str
    issuer: str
    scope: str
    expires_ms: int

    def validate(self) -> EscapeRequest:
        for name in ("reason", "issuer", "scope"):
            require(bool(getattr(self, name).strip()), f"escape request {name} is required")
        require(
            type(self.expires_ms) is int and self.expires_ms > 0, "escape request needs an expiry"
        )
        return self

    def to_dict(self) -> dict[str, Any]:
        return {
            "expires_ms": self.expires_ms,
            "issuer": self.issuer,
            "reason": self.reason,
            "scope": self.scope,
        }


@dataclass(frozen=True)
class ControlInput:
    observation_complete: bool
    allocation_class: str
    remaining_budget: int
    retry_count: int = 0
    inherited: str = "none"
    own_stop: bool = False
    deadline_ms: int | None = None
    escape_request: EscapeRequest | None = None
    max_retries: int | None = None
    contract: str = CONTROL_INPUT_CONTRACT

    def validate(self) -> ControlInput:
        require(self.contract == CONTROL_INPUT_CONTRACT, "wrong control input contract")
        require(
            isinstance(self.observation_complete, bool), "observation_complete must be a boolean"
        )
        require(bool(self.allocation_class.strip()), "allocation_class is required")
        require(type(self.remaining_budget) is int, "remaining_budget must be an integer")
        require(type(self.retry_count) is int and self.retry_count >= 0, "retry_count must be >= 0")
        require(
            self.max_retries is None or (type(self.max_retries) is int and self.max_retries >= 0),
            "max_retries must be a non-negative integer when provided",
        )
        require(
            self.inherited in INHERITED_CONTROL,
            f"inherited must be one of {list(INHERITED_CONTROL)}",
        )
        require(
            self.deadline_ms is None or type(self.deadline_ms) is int,
            "deadline_ms must be an integer",
        )
        if self.escape_request is not None:
            self.escape_request.validate()
        return self


@dataclass(frozen=True)
class Proceed:
    phase: str
    reason: str
    required_evidence: tuple[str, ...] = ()
    scoped_effects: tuple[str, ...] = ()
    kind: str = "proceed"


@dataclass(frozen=True)
class Held:
    reason: str
    kind: str = "held"


@dataclass(frozen=True)
class Retryable:
    bound: int
    reason: str
    kind: str = "retryable"


@dataclass(frozen=True)
class Terminal:
    evidence: tuple[str, ...]
    reason: str
    kind: str = "terminal"


TransitionProposal = Proceed | Held | Retryable | Terminal
_PROPOSAL_TYPES: dict[str, type[Proceed] | type[Held] | type[Retryable] | type[Terminal]] = {
    "proceed": Proceed,
    "held": Held,
    "retryable": Retryable,
    "terminal": Terminal,
}


def validate_proposal(proposal: TransitionProposal) -> TransitionProposal:
    require(
        isinstance(proposal, Proceed | Held | Retryable | Terminal), "unknown transition proposal"
    )
    require(bool(proposal.reason.strip()), "a transition proposal must state its reason")
    if isinstance(proposal, Proceed):
        require(bool(proposal.phase.strip()), "a proceed proposal names its phase")
    elif isinstance(proposal, Retryable):
        require(type(proposal.bound) is int and proposal.bound >= 1, "retry bound must be >= 1")
    elif isinstance(proposal, Terminal):
        require(bool(proposal.evidence), "a terminal proposal must cite evidence")
    return proposal


def proposal_to_dict(proposal: TransitionProposal) -> dict[str, Any]:
    validate_proposal(proposal)
    doc: dict[str, Any] = {"contract": TRANSITION_PROPOSAL_CONTRACT}
    for name in proposal.__dataclass_fields__:
        value = getattr(proposal, name)
        doc[name] = list(value) if isinstance(value, tuple) else value
    return doc


def proposal_from_dict(doc: Mapping[str, Any]) -> TransitionProposal:
    require(isinstance(doc, Mapping), "transition proposal must be an object")
    require(
        doc.get("contract") == TRANSITION_PROPOSAL_CONTRACT,
        f"transition proposal contract must be {TRANSITION_PROPOSAL_CONTRACT!r}",
    )
    authority = sorted(AUTHORITY_FIELDS & set(doc))
    require(not authority, f"a transition proposal cannot carry authority fields {authority}")
    kind = doc.get("kind")
    cls = _PROPOSAL_TYPES.get(kind) if isinstance(kind, str) else None
    if cls is None:
        raise DomainSdkError(f"unknown transition proposal kind {kind!r}")
    fields = set(cls.__dataclass_fields__)
    unknown = sorted(set(doc) - fields - {"contract"})
    require(not unknown, f"unknown transition proposal fields {unknown}")
    values: dict[str, Any] = {
        name: tuple(value) if isinstance(value, list) else value
        for name, value in doc.items()
        if name in fields
    }
    try:
        proposal = cls(**values)
    except TypeError as exc:
        raise DomainSdkError(f"malformed {kind} proposal ({exc})") from exc
    return validate_proposal(proposal)


@dataclass(frozen=True)
class TransitionDecision:
    outcome: str
    reason: str
    phase: str = ""
    required_evidence: tuple[str, ...] = ()
    scoped_effects: tuple[str, ...] = ()
    escape_request: EscapeRequest | None = None
    contract: str = TRANSITION_DECISION_CONTRACT

    def to_dict(self) -> dict[str, Any]:
        return {
            "contract": self.contract,
            "escape_request": None
            if self.escape_request is None
            else self.escape_request.to_dict(),
            "outcome": self.outcome,
            "phase": self.phase,
            "reason": self.reason,
            "required_evidence": list(self.required_evidence),
            "scoped_effects": list(self.scoped_effects),
        }


def narrow_admission(
    control: ControlInput, proposal: TransitionProposal, *, now_ms: int | None = None
) -> TransitionDecision:
    """Apply the receiver ordering. The result is never wider than the control input allows."""
    control.validate()
    validate_proposal(proposal)
    escape = control.escape_request

    def hold(reason: str) -> TransitionDecision:
        return TransitionDecision("hold", reason, escape_request=escape)

    if control.own_stop:
        return TransitionDecision("stop", "own-stop", escape_request=escape)
    if not control.observation_complete:
        return hold("observation-incomplete")
    if control.inherited != "none":
        return hold(f"inherited-{control.inherited}")
    if isinstance(proposal, Held):
        return hold(proposal.reason)
    if isinstance(proposal, Terminal):
        return TransitionDecision(
            "terminal-proposed",
            proposal.reason,
            required_evidence=proposal.evidence,
            escape_request=escape,
        )
    if control.remaining_budget <= 0:
        return hold("budget-exhausted")
    if control.deadline_ms is not None:
        if now_ms is None:
            return hold("deadline-clock-missing")
        if now_ms >= control.deadline_ms:
            return hold("deadline-passed")
    if isinstance(proposal, Retryable):
        effective_bound = (
            min(control.max_retries, proposal.bound)
            if control.max_retries is not None
            else proposal.bound
        )
        if control.retry_count >= effective_bound:
            return hold("retry-bound-exhausted")
        return TransitionDecision("retry", proposal.reason, escape_request=escape)
    return TransitionDecision(
        "proceed",
        proposal.reason,
        phase=proposal.phase,
        required_evidence=proposal.required_evidence,
        scoped_effects=proposal.scoped_effects,
        escape_request=escape,
    )
