"""`managed-ai-plan-ir/1`: the one canonical typed plan contract shared by all plan backends.

A vertical domain lowers an observation into a `PlanIR` and wraps it in a `PlanProposal`.
It never compiles. A platform selects exactly one registered backend through
`ports.plan_compiler.select_compiler` and that backend returns a `CompiledEnvelope`.
Every refusal uses one code from `REFUSAL_CODES`.

Operation names are namespaced (`<family>.<name>` or `<family>:<name>`). The SDK does
not define any operation family; backends declare the families they accept.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from ..types import DomainSdkError, canonical_json_bytes, sha256_bytes

PLAN_IR_EDITION = "managed-ai-plan-ir/1"
PLAN_PROPOSAL_CONTRACT = "plan-proposal/1"
PLAN_VERSION = 1

REFUSAL_CODES: tuple[str, ...] = (
    "version-or-scope",
    "node-budget",
    "identity-or-op",
    "unknown-input",
    "unknown-option",
    "idempotency",
    "adapter-edition",
    "replay-key",
    "step-cap",
    "mode-evidence",
    "batch-yield",
    "duplicate-claim",
    "guarded-state",
    "unsupported-operand",
    "mixed-backend",
)

STEP_EFFECTS: tuple[str, ...] = ("pure", "read", "local-write", "external", "yield")
UNGUARDED_EFFECTS: frozenset[str] = frozenset({"pure", "read"})
PLAN_MODES: tuple[str, ...] = ("single", "batch", "warm")
YIELD_AFTER: tuple[str, ...] = ("none", "decision")
MAX_ATTEMPTS = 8

_IDENTIFIER_RE = re.compile(r"^[a-z][a-z0-9_-]{0,63}\Z")
_OP_RE = re.compile(r"^(?P<family>[a-z][a-z0-9-]*[.:])[A-Za-z0-9][A-Za-z0-9._:/-]*\Z")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}\Z")
_BACKEND_ID_RE = re.compile(r"^[a-z][a-z0-9.-]*/[1-9][0-9]*\Z")
_EDITION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]{0,127}\Z")


class PlanRefused(DomainSdkError):
    """A plan was refused at `step` (a step id or `"plan"`) with one catalogued `code`."""

    def __init__(self, step: str, code: str, detail: str = "") -> None:
        if code not in REFUSAL_CODES:
            raise DomainSdkError(f"uncatalogued plan refusal code {code!r}")
        self.step = step
        self.code = code
        self.detail = detail
        super().__init__(f"{step}: {code}" + (f": {detail}" if detail else ""))

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code, "detail": self.detail, "step": self.step}


def _refuse_unless(condition: bool, step: str, code: str, detail: str) -> None:
    if not condition:
        raise PlanRefused(step, code, detail)


def is_identifier(value: object) -> bool:
    return isinstance(value, str) and bool(_IDENTIFIER_RE.match(value))


def operation_family(op: str) -> str:
    """Return the namespace prefix of an operation (`"graph.read"` -> `"graph."`)."""
    match = _OP_RE.match(op) if isinstance(op, str) else None
    if match is None:
        raise PlanRefused("plan", "identity-or-op", f"operation {op!r} is not namespaced")
    return match.group("family")


def parse_compiler_ref(ref: str) -> tuple[str, str]:
    """Split `<backend-id>/<major>@<edition>` into `(backend_id, edition)`."""
    if not isinstance(ref, str) or ref.count("@") != 1:
        raise DomainSdkError(f"compiler reference {ref!r} must be '<backend-id>/<major>@<edition>'")
    backend_id, edition = ref.split("@")
    if not _BACKEND_ID_RE.match(backend_id) or not _EDITION_RE.match(edition):
        raise DomainSdkError(f"compiler reference {ref!r} must be '<backend-id>/<major>@<edition>'")
    return backend_id, edition


def _canonical_options(options: Mapping[str, Any], step: str) -> dict[str, Any]:
    _refuse_unless(
        isinstance(options, Mapping), step, "unknown-option", "options must be an object"
    )

    def check(value: Any) -> None:
        if isinstance(value, Mapping):
            for key, item in value.items():
                _refuse_unless(
                    isinstance(key, str), step, "unknown-option", "option keys must be strings"
                )
                check(item)
        elif isinstance(value, list | tuple):
            for item in value:
                check(item)
        elif isinstance(value, float):
            _refuse_unless(math.isfinite(value), step, "unknown-option", "non-finite option value")
        else:
            _refuse_unless(
                value is None or isinstance(value, str | int | bool),
                step,
                "unknown-option",
                f"option value of type {type(value).__name__} is not canonical JSON",
            )

    check(options)
    return dict(options)


@dataclass(frozen=True)
class ObservationPin:
    """A pinned edition of an input the plan depends on (record, schema, environment or seed)."""

    namespace: str
    key: str
    version: int
    sha256: str

    def validate(self, step: str = "plan") -> None:
        _refuse_unless(
            isinstance(self.namespace, str)
            and bool(self.namespace.strip())
            and isinstance(self.key, str)
            and bool(self.key.strip()),
            step,
            "unknown-input",
            "observation pin requires namespace and key",
        )
        _refuse_unless(
            type(self.version) is int and self.version >= 0,
            step,
            "unknown-input",
            f"observation pin {self.key!r} requires a non-negative integer version",
        )
        _refuse_unless(
            isinstance(self.sha256, str) and bool(_SHA256_RE.match(self.sha256)),
            step,
            "unknown-input",
            f"observation pin {self.key!r} requires a lowercase sha256",
        )

    @property
    def ref(self) -> str:
        return f"{self.namespace}/{self.key}@{self.version}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "namespace": self.namespace,
            "sha256": self.sha256,
            "version": self.version,
        }

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> ObservationPin:
        return cls(str(doc["namespace"]), str(doc["key"]), doc["version"], str(doc["sha256"]))


@dataclass(frozen=True)
class PlanLimits:
    nodes: int
    steps: int
    attempts: int = 1
    deadline_ms: int = 0
    idle_ms: int = 0
    output_bytes: int = 0
    artifact_bytes: int = 0
    session_calls: int = 0

    def validate(self) -> None:
        for name in (
            "nodes",
            "steps",
            "attempts",
            "deadline_ms",
            "idle_ms",
            "output_bytes",
            "artifact_bytes",
            "session_calls",
        ):
            value = getattr(self, name)
            _refuse_unless(
                type(value) is int and value >= 0,
                "plan",
                "node-budget",
                f"limit {name} must be a non-negative integer",
            )
        _refuse_unless(
            self.nodes >= 1 and self.steps >= 1,
            "plan",
            "node-budget",
            "limits must allow at least one node and one step",
        )
        _refuse_unless(
            1 <= self.attempts <= MAX_ATTEMPTS,
            "plan",
            "node-budget",
            f"attempts must be in [1, {MAX_ATTEMPTS}]",
        )

    def to_dict(self) -> dict[str, int]:
        return {
            "artifact_bytes": self.artifact_bytes,
            "attempts": self.attempts,
            "deadline_ms": self.deadline_ms,
            "idle_ms": self.idle_ms,
            "nodes": self.nodes,
            "output_bytes": self.output_bytes,
            "session_calls": self.session_calls,
            "steps": self.steps,
        }

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> PlanLimits:
        return cls(**{key: doc[key] for key in cls.__dataclass_fields__ if key in doc})


@dataclass(frozen=True)
class PlanStepIR:
    id: str
    op: str
    effect: str
    inputs: tuple[str, ...] = ()
    options: Mapping[str, Any] = field(default_factory=dict)
    selector: str = ""
    result: str = ""
    yield_after: str = "none"

    @property
    def family(self) -> str:
        return operation_family(self.op)

    def to_dict(self) -> dict[str, Any]:
        return {
            "effect": self.effect,
            "id": self.id,
            "inputs": list(self.inputs),
            "op": self.op,
            "options": _canonical_options(self.options, self.id),
            "result": self.result,
            "selector": self.selector,
            "yield_after": self.yield_after,
        }

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> PlanStepIR:
        return cls(
            id=str(doc["id"]),
            op=str(doc["op"]),
            effect=str(doc["effect"]),
            inputs=tuple(str(item) for item in doc.get("inputs", ())),
            options=dict(doc.get("options", {})),
            selector=str(doc.get("selector", "")),
            result=str(doc.get("result", "")),
            yield_after=str(doc.get("yield_after", "none")),
        )


@dataclass(frozen=True)
class PlanIR:
    """Canonical plan. `replay_key` is derived; when supplied it must match the derivation."""

    domain_id: str
    scope: str
    registration_ref: str
    steps: tuple[PlanStepIR, ...]
    limits: PlanLimits
    inputs: tuple[ObservationPin, ...] = ()
    claim: tuple[tuple[str, str], ...] = ()
    returns: tuple[str, ...] = ()
    mode: str = "single"
    expected_state: str | None = None
    mode_evidence: ObservationPin | None = None
    plan_version: int = PLAN_VERSION
    replay_key: str | None = None

    def families(self) -> frozenset[str]:
        return frozenset(step.family for step in self.steps)

    def _body(self) -> dict[str, Any]:
        return {
            "claim": [list(item) for item in self.claim],
            "domain_id": self.domain_id,
            "edition": PLAN_IR_EDITION,
            "expected_state": self.expected_state,
            "inputs": [pin.to_dict() for pin in self.inputs],
            "limits": self.limits.to_dict(),
            "mode": self.mode,
            "mode_evidence": None if self.mode_evidence is None else self.mode_evidence.to_dict(),
            "plan_version": self.plan_version,
            "registration_ref": self.registration_ref,
            "returns": list(self.returns),
            "scope": self.scope,
            "steps": [step.to_dict() for step in self.steps],
        }

    def derived_replay_key(self) -> str:
        return sha256_bytes(canonical_json_bytes(self._body()))

    def to_dict(self) -> dict[str, Any]:
        return {**self._body(), "replay_key": self.derived_replay_key()}

    def plan_digest(self) -> str:
        """sha256 over the canonical IR including its replay key."""
        return sha256_bytes(canonical_json_bytes(self.to_dict()))

    def validate(self) -> PlanIR:
        _refuse_unless(
            self.plan_version == PLAN_VERSION,
            "plan",
            "version-or-scope",
            f"plan_version must be {PLAN_VERSION}",
        )
        _refuse_unless(
            is_identifier(self.domain_id) and is_identifier(self.scope),
            "plan",
            "version-or-scope",
            "domain_id and scope must be identifiers",
        )
        _refuse_unless(
            isinstance(self.registration_ref, str) and bool(self.registration_ref.strip()),
            "plan",
            "version-or-scope",
            "registration_ref is required",
        )
        _refuse_unless(
            self.mode in PLAN_MODES,
            "plan",
            "version-or-scope",
            f"mode must be one of {list(PLAN_MODES)}",
        )
        self.limits.validate()
        _refuse_unless(len(self.steps) >= 1, "plan", "node-budget", "plan has no steps")
        _refuse_unless(
            len(self.steps) <= self.limits.steps,
            "plan",
            "step-cap",
            f"{len(self.steps)} steps exceed the cap of {self.limits.steps}",
        )

        pin_refs: set[str] = set()
        for pin in self.inputs:
            pin.validate()
            _refuse_unless(
                pin.ref not in pin_refs, "plan", "unknown-input", f"duplicate input {pin.ref}"
            )
            pin_refs.add(pin.ref)
        nodes = len(self.steps) + len(self.inputs)
        _refuse_unless(
            nodes <= self.limits.nodes,
            "plan",
            "node-budget",
            f"{nodes} nodes exceed the budget of {self.limits.nodes}",
        )

        claims: set[tuple[str, str]] = set()
        for item in self.claim:
            _refuse_unless(
                isinstance(item, tuple)
                and len(item) == 2
                and all(isinstance(v, str) and v for v in item),
                "plan",
                "duplicate-claim",
                "claims are (resource_class, slot) pairs",
            )
            _refuse_unless(
                item not in claims, "plan", "duplicate-claim", f"duplicate claim {item!r}"
            )
            claims.add(item)

        if self.mode != "single":
            _refuse_unless(
                self.mode_evidence is not None,
                "plan",
                "mode-evidence",
                f"mode {self.mode!r} requires pinned mode evidence",
            )
            assert self.mode_evidence is not None
            self.mode_evidence.validate()

        seen: set[str] = set()
        for step in self.steps:
            _refuse_unless(
                is_identifier(step.id), step.id, "identity-or-op", "step id must be an identifier"
            )
            _refuse_unless(step.id not in seen, step.id, "identity-or-op", "duplicate step id")
            _refuse_unless(
                isinstance(step.op, str) and _OP_RE.match(step.op) is not None,
                step.id,
                "identity-or-op",
                f"operation {step.op!r} is not namespaced",
            )
            _refuse_unless(
                step.effect in STEP_EFFECTS,
                step.id,
                "identity-or-op",
                f"effect must be one of {list(STEP_EFFECTS)}",
            )
            _refuse_unless(
                step.yield_after in YIELD_AFTER,
                step.id,
                "identity-or-op",
                f"yield_after must be one of {list(YIELD_AFTER)}",
            )
            _refuse_unless(
                not (self.mode == "batch" and step.yield_after != "none"),
                step.id,
                "batch-yield",
                "a batch plan cannot yield for a decision",
            )
            for ref in step.inputs:
                _refuse_unless(
                    ref in seen or ref in pin_refs,
                    step.id,
                    "unknown-input",
                    f"input {ref!r} is neither a prior step nor a pinned input",
                )
            if step.effect not in UNGUARDED_EFFECTS:
                _refuse_unless(
                    bool(self.expected_state),
                    step.id,
                    "guarded-state",
                    f"effect {step.effect!r} requires expected_state",
                )
            _canonical_options(step.options, step.id)
            seen.add(step.id)

        for name in self.returns:
            _refuse_unless(name in seen, "plan", "unknown-input", f"return {name!r} is not a step")
        if self.replay_key is not None:
            _refuse_unless(
                self.replay_key == self.derived_replay_key(),
                "plan",
                "replay-key",
                "supplied replay_key differs from the canonical derivation",
            )
        return self

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> PlanIR:
        try:
            edition = doc.get("edition", PLAN_IR_EDITION)
            if edition != PLAN_IR_EDITION:
                raise PlanRefused(
                    "plan", "adapter-edition", f"unsupported plan edition {edition!r}"
                )
            evidence = doc.get("mode_evidence")
            return cls(
                domain_id=str(doc["domain_id"]),
                scope=str(doc["scope"]),
                registration_ref=str(doc["registration_ref"]),
                steps=tuple(PlanStepIR.from_dict(item) for item in doc["steps"]),
                limits=PlanLimits.from_dict(doc["limits"]),
                inputs=tuple(ObservationPin.from_dict(item) for item in doc.get("inputs", ())),
                claim=tuple((str(a), str(b)) for a, b in doc.get("claim", ())),
                returns=tuple(str(item) for item in doc.get("returns", ())),
                mode=str(doc.get("mode", "single")),
                expected_state=doc.get("expected_state"),
                mode_evidence=None if evidence is None else ObservationPin.from_dict(evidence),
                plan_version=doc.get("plan_version", PLAN_VERSION),
                replay_key=doc.get("replay_key"),
            )
        except PlanRefused:
            raise
        except (KeyError, TypeError, ValueError) as exc:
            raise PlanRefused(
                "plan", "version-or-scope", f"malformed plan document ({exc})"
            ) from exc


@dataclass(frozen=True)
class CompiledEnvelope:
    """What a backend returns: one pinned, backend-native admitted plan."""

    backend_id: str
    backend_manifest_digest: str
    plan_digest: str
    replay_key: str
    wire: bytes
    explanation: Mapping[str, Any] = field(default_factory=dict)

    def effect_key(self, step_id: str) -> str:
        return sha256_bytes(canonical_json_bytes([self.replay_key, step_id]))

    def explain(self) -> dict[str, Any]:
        """Uniform explanation: `{steps, yield, effect, return, bounds}` supplied by the backend."""
        return {
            key: self.explanation.get(key)
            for key in ("bounds", "effect", "return", "steps", "yield")
        }

    def validate(self, ir: PlanIR) -> CompiledEnvelope:
        if self.plan_digest != ir.plan_digest() or self.replay_key != ir.derived_replay_key():
            raise PlanRefused("plan", "replay-key", "envelope is not bound to this plan")
        if not _SHA256_RE.match(self.backend_manifest_digest):
            raise PlanRefused("plan", "adapter-edition", "backend manifest digest must be a sha256")
        if not isinstance(self.wire, bytes) or not self.wire:
            raise PlanRefused("plan", "adapter-edition", "envelope wire bytes are empty")
        return self


@dataclass(frozen=True)
class PlanProposal:
    """`plan-proposal/1`: a vertical's pure proposal. Compilation belongs to the platform."""

    domain_id: str
    compiler: str
    plan: PlanIR
    observation_digest: str
    reason: str = ""
    contract: str = PLAN_PROPOSAL_CONTRACT

    def validate(self) -> PlanProposal:
        if self.contract != PLAN_PROPOSAL_CONTRACT:
            raise DomainSdkError(f"proposal contract must be {PLAN_PROPOSAL_CONTRACT!r}")
        parse_compiler_ref(self.compiler)
        if not _SHA256_RE.match(self.observation_digest):
            raise DomainSdkError("proposal observation_digest must be a lowercase sha256")
        self.plan.validate()
        if self.plan.domain_id != self.domain_id:
            raise PlanRefused(
                "plan", "version-or-scope", "proposal and plan name different domains"
            )
        return self

    def to_dict(self) -> dict[str, Any]:
        return {
            "compiler": self.compiler,
            "contract": self.contract,
            "domain_id": self.domain_id,
            "observation_digest": self.observation_digest,
            "plan": self.plan.to_dict(),
            "plan_digest": self.plan.plan_digest(),
            "reason": self.reason,
        }

    def digest(self) -> str:
        return sha256_bytes(canonical_json_bytes(self.to_dict()))
