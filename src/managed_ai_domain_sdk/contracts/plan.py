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
from types import MappingProxyType
from typing import Any

from ..types import DomainSdkError, canonical_json_bytes, sha256_bytes

PLAN_IR_EDITION = "managed-ai-plan-ir/1"
PLAN_PROPOSAL_CONTRACT = "plan-proposal/1"
PLAN_VERSION = 1
MAX_OPTION_DEPTH = 32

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
        raise PlanRefused(
            "plan",
            "adapter-edition",
            f"compiler reference {ref!r} must be '<backend-id>/<major>@<edition>'",
        )
    backend_id, edition = ref.split("@")
    if not _BACKEND_ID_RE.match(backend_id) or not _EDITION_RE.match(edition):
        raise PlanRefused(
            "plan",
            "adapter-edition",
            f"compiler reference {ref!r} must be '<backend-id>/<major>@<edition>'",
        )
    return backend_id, edition


def _freeze_value(value: Any, *, depth: int = 0) -> Any:
    if depth > MAX_OPTION_DEPTH:
        return value
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze_value(v, depth=depth + 1) for k, v in value.items()})
    if isinstance(value, list | tuple):
        return tuple(_freeze_value(item, depth=depth + 1) for item in value)
    return value


def _normalize_number(value: int | float) -> int | float:
    if type(value) is float:
        if value == 0.0:
            return 0
        if value.is_integer():
            return int(value)
    return value


def _canonical_options(options: Mapping[str, Any], step: str) -> dict[str, Any]:
    _refuse_unless(
        isinstance(options, Mapping), step, "unknown-option", "options must be an object"
    )

    def normalize(value: Any, depth: int) -> Any:
        _refuse_unless(
            depth <= MAX_OPTION_DEPTH,
            step,
            "unknown-option",
            f"options nesting exceeds maximum depth {MAX_OPTION_DEPTH}",
        )
        if isinstance(value, Mapping):
            out: dict[str, Any] = {}
            for key, item in value.items():
                _refuse_unless(
                    isinstance(key, str), step, "unknown-option", "option keys must be strings"
                )
                out[key] = normalize(item, depth + 1)
            return out
        if isinstance(value, list | tuple):
            return [normalize(item, depth + 1) for item in value]
        if type(value) is float:
            _refuse_unless(math.isfinite(value), step, "unknown-option", "non-finite option value")
            return _normalize_number(value)
        _refuse_unless(
            value is None or type(value) in (str, int, bool),
            step,
            "unknown-option",
            f"option value of type {type(value).__name__} is not canonical JSON",
        )
        return value

    try:
        result = normalize(options, 0)
    except RecursionError as exc:
        raise PlanRefused(
            step, "unknown-option", f"options nesting exceeds maximum depth {MAX_OPTION_DEPTH}"
        ) from exc
    assert isinstance(result, dict)
    return result


_PIN_KEYS: frozenset[str] = frozenset({"namespace", "key", "version", "sha256"})
_LIMITS_KEYS: frozenset[str] = frozenset(
    {
        "nodes",
        "steps",
        "attempts",
        "deadline_ms",
        "idle_ms",
        "output_bytes",
        "artifact_bytes",
        "session_calls",
    }
)
_STEP_KEYS: frozenset[str] = frozenset(
    {"id", "op", "effect", "inputs", "options", "selector", "result", "yield_after"}
)
_PLAN_KEYS: frozenset[str] = frozenset(
    {
        "edition",
        "domain_id",
        "scope",
        "registration_ref",
        "steps",
        "limits",
        "inputs",
        "claim",
        "returns",
        "mode",
        "expected_state",
        "mode_evidence",
        "plan_version",
        "replay_key",
    }
)


def _require_mapping_keys(
    doc: Any, *, step: str, code: str, allowed: frozenset[str], required: frozenset[str], label: str
) -> Mapping[str, Any]:
    _refuse_unless(isinstance(doc, Mapping), step, code, f"{label} must be a JSON object")
    assert isinstance(doc, Mapping)
    unknown = sorted(set(doc) - allowed)
    _refuse_unless(not unknown, step, "unknown-option", f"{label} has unknown keys {unknown}")
    missing = sorted(required - set(doc))
    _refuse_unless(not missing, step, code, f"{label} is missing required keys {missing}")
    return doc


def _require_str(value: Any, *, step: str, code: str, label: str) -> str:
    _refuse_unless(isinstance(value, str), step, code, f"{label} must be a string")
    assert isinstance(value, str)
    return value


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
            "/" not in self.namespace and "@" not in self.namespace,
            step,
            "unknown-input",
            f"observation pin namespace {self.namespace!r} cannot contain '/' or '@'",
        )
        _refuse_unless(
            "@" not in self.key,
            step,
            "unknown-input",
            f"observation pin key {self.key!r} cannot contain '@'",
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
        obj = _require_mapping_keys(
            doc,
            step="plan",
            code="unknown-input",
            allowed=_PIN_KEYS,
            required=_PIN_KEYS,
            label="observation pin",
        )
        pin = cls(
            namespace=_require_str(
                obj["namespace"], step="plan", code="unknown-input", label="pin.namespace"
            ),
            key=_require_str(obj["key"], step="plan", code="unknown-input", label="pin.key"),
            version=obj["version"],
            sha256=_require_str(
                obj["sha256"], step="plan", code="unknown-input", label="pin.sha256"
            ),
        )
        pin.validate()
        return pin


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
        obj = _require_mapping_keys(
            doc,
            step="plan",
            code="node-budget",
            allowed=_LIMITS_KEYS,
            required=frozenset({"nodes", "steps"}),
            label="limits",
        )
        limits = cls(**{key: obj[key] for key in cls.__dataclass_fields__ if key in obj})
        limits.validate()
        return limits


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

    def __post_init__(self) -> None:
        if isinstance(self.options, Mapping):
            object.__setattr__(self, "options", _freeze_value(self.options))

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
        obj = _require_mapping_keys(
            doc,
            step="plan",
            code="identity-or-op",
            allowed=_STEP_KEYS,
            required=frozenset({"id", "op", "effect"}),
            label="step",
        )
        step_id = _require_str(obj["id"], step="plan", code="identity-or-op", label="step.id")
        op = _require_str(obj["op"], step=step_id, code="identity-or-op", label="step.op")
        effect = _require_str(
            obj["effect"], step=step_id, code="identity-or-op", label="step.effect"
        )
        raw_inputs = obj.get("inputs", ())
        _refuse_unless(
            isinstance(raw_inputs, list | tuple),
            step_id,
            "unknown-input",
            "step.inputs must be a list of strings",
        )
        assert isinstance(raw_inputs, list | tuple)
        inputs = tuple(
            _require_str(item, step=step_id, code="unknown-input", label="step.inputs[]")
            for item in raw_inputs
        )
        raw_options = obj.get("options", {})
        options = _canonical_options(raw_options, step_id)
        selector = _require_str(
            obj.get("selector", ""), step=step_id, code="unknown-option", label="step.selector"
        )
        result = _require_str(
            obj.get("result", ""), step=step_id, code="unknown-option", label="step.result"
        )
        yield_after = _require_str(
            obj.get("yield_after", "none"),
            step=step_id,
            code="identity-or-op",
            label="step.yield_after",
        )
        return cls(
            id=step_id,
            op=op,
            effect=effect,
            inputs=inputs,
            options=options,
            selector=selector,
            result=result,
            yield_after=yield_after,
        )


def _validate_plan_claims_and_mode(plan: PlanIR) -> None:
    """Claims are distinct (resource_class, slot) pairs; non-single modes carry a valid pin.

    A module function rather than a method, so a PlanIR subclass cannot replace these checks.
    """
    claims: set[tuple[str, str]] = set()
    for item in plan.claim:
        _refuse_unless(
            isinstance(item, tuple)
            and len(item) == 2
            and all(isinstance(v, str) and v for v in item),
            "plan",
            "duplicate-claim",
            "claims are (resource_class, slot) pairs",
        )
        _refuse_unless(item not in claims, "plan", "duplicate-claim", f"duplicate claim {item!r}")
        claims.add(item)

    if plan.mode != "single":
        _refuse_unless(
            plan.mode_evidence is not None,
            "plan",
            "mode-evidence",
            f"mode {plan.mode!r} requires pinned mode evidence",
        )
    if plan.mode_evidence is not None:
        _refuse_unless(
            isinstance(plan.mode_evidence, ObservationPin),
            "plan",
            "mode-evidence",
            "mode_evidence must be an ObservationPin",
        )
        plan.mode_evidence.validate()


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

    def _canonical_expected_state(self) -> str | None:
        if self.expected_state == "" and all(
            step.effect in UNGUARDED_EFFECTS for step in self.steps
        ):
            return None
        return self.expected_state

    def _body(self) -> dict[str, Any]:
        return {
            "claim": [list(item) for item in self.claim],
            "domain_id": self.domain_id,
            "edition": PLAN_IR_EDITION,
            "expected_state": self._canonical_expected_state(),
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
            type(self.plan_version) is int and self.plan_version == PLAN_VERSION,
            "plan",
            "version-or-scope",
            f"plan_version must be integer {PLAN_VERSION}",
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
        _refuse_unless(
            self.expected_state is None or isinstance(self.expected_state, str),
            "plan",
            "guarded-state",
            "expected_state must be a string or null",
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

        _validate_plan_claims_and_mode(self)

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
                not (
                    self.mode == "batch"
                    and (step.yield_after != "none" or step.effect == "yield")
                ),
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
                    isinstance(self.expected_state, str) and bool(self.expected_state.strip()),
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
                isinstance(self.replay_key, str) and self.replay_key == self.derived_replay_key(),
                "plan",
                "replay-key",
                "supplied replay_key differs from the canonical derivation",
            )
        return self

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> PlanIR:
        try:
            obj = _require_mapping_keys(
                doc,
                step="plan",
                code="version-or-scope",
                allowed=_PLAN_KEYS,
                required=frozenset({"domain_id", "scope", "registration_ref", "steps", "limits"}),
                label="plan",
            )
            edition = obj.get("edition", PLAN_IR_EDITION)
            if edition != PLAN_IR_EDITION:
                raise PlanRefused(
                    "plan", "adapter-edition", f"unsupported plan edition {edition!r}"
                )
            domain_id = _require_str(
                obj["domain_id"], step="plan", code="version-or-scope", label="domain_id"
            )
            scope = _require_str(
                obj["scope"], step="plan", code="version-or-scope", label="scope"
            )
            registration_ref = _require_str(
                obj["registration_ref"],
                step="plan",
                code="version-or-scope",
                label="registration_ref",
            )
            raw_steps = obj["steps"]
            _refuse_unless(
                isinstance(raw_steps, list | tuple),
                "plan",
                "node-budget",
                "steps must be a list",
            )
            assert isinstance(raw_steps, list | tuple)
            steps = tuple(PlanStepIR.from_dict(item) for item in raw_steps)
            limits = PlanLimits.from_dict(obj["limits"])
            raw_inputs = obj.get("inputs", ())
            _refuse_unless(
                isinstance(raw_inputs, list | tuple),
                "plan",
                "unknown-input",
                "inputs must be a list",
            )
            assert isinstance(raw_inputs, list | tuple)
            inputs = tuple(ObservationPin.from_dict(item) for item in raw_inputs)
            raw_claim = obj.get("claim", ())
            _refuse_unless(
                isinstance(raw_claim, list | tuple),
                "plan",
                "duplicate-claim",
                "claim must be a list of [resource_class, slot] pairs",
            )
            assert isinstance(raw_claim, list | tuple)
            claims: list[tuple[str, str]] = []
            for pair in raw_claim:
                _refuse_unless(
                    isinstance(pair, list | tuple)
                    and len(pair) == 2
                    and isinstance(pair[0], str)
                    and isinstance(pair[1], str),
                    "plan",
                    "duplicate-claim",
                    "claims must be 2-string [resource_class, slot] arrays",
                )
                assert isinstance(pair, list | tuple)
                claims.append((pair[0], pair[1]))
            raw_returns = obj.get("returns", ())
            _refuse_unless(
                isinstance(raw_returns, list | tuple),
                "plan",
                "unknown-input",
                "returns must be a list of strings",
            )
            assert isinstance(raw_returns, list | tuple)
            returns = tuple(
                _require_str(item, step="plan", code="unknown-input", label="returns[]")
                for item in raw_returns
            )
            mode = _require_str(
                obj.get("mode", "single"), step="plan", code="version-or-scope", label="mode"
            )
            expected_state = obj.get("expected_state")
            _refuse_unless(
                expected_state is None or isinstance(expected_state, str),
                "plan",
                "guarded-state",
                "expected_state must be a string or null",
            )
            evidence = obj.get("mode_evidence")
            mode_evidence = None if evidence is None else ObservationPin.from_dict(evidence)
            replay_key = obj.get("replay_key")
            _refuse_unless(
                replay_key is None or isinstance(replay_key, str),
                "plan",
                "replay-key",
                "replay_key must be a string or null",
            )
            return cls(
                domain_id=domain_id,
                scope=scope,
                registration_ref=registration_ref,
                steps=steps,
                limits=limits,
                inputs=inputs,
                claim=tuple(claims),
                returns=returns,
                mode=mode,
                expected_state=expected_state,
                mode_evidence=mode_evidence,
                plan_version=obj.get("plan_version", PLAN_VERSION),
                replay_key=replay_key,
            )
        except PlanRefused:
            raise
        except (AttributeError, KeyError, RecursionError, TypeError, ValueError) as exc:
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
    step_ids: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if isinstance(self.explanation, Mapping):
            object.__setattr__(self, "explanation", _freeze_value(self.explanation))

    def effect_key(self, step_id: str, *, ir: PlanIR | None = None) -> str:
        allowed: frozenset[str] | None = None
        if ir is not None:
            allowed = frozenset(step.id for step in ir.steps)
        elif self.step_ids is not None:
            allowed = frozenset(self.step_ids)
        if allowed is not None and step_id not in allowed:
            raise PlanRefused(
                "plan",
                "unknown-input",
                f"step_id {step_id!r} is not declared in plan steps",
            )
        return sha256_bytes(canonical_json_bytes([self.replay_key, step_id]))

    def explain(self) -> dict[str, Any]:
        """Uniform explanation: `{steps, yield, effect, return, bounds}` supplied by the backend."""
        return {
            key: self.explanation.get(key)
            for key in ("bounds", "effect", "return", "steps", "yield")
        }

    def validate(
        self,
        ir: PlanIR,
        *,
        backend_id: str | None = None,
        backend_manifest_digest: str | None = None,
    ) -> CompiledEnvelope:
        if self.plan_digest != ir.plan_digest() or self.replay_key != ir.derived_replay_key():
            raise PlanRefused("plan", "replay-key", "envelope is not bound to this plan")
        if not isinstance(self.backend_id, str) or not _BACKEND_ID_RE.match(self.backend_id):
            raise PlanRefused("plan", "adapter-edition", "envelope backend_id is invalid")
        if backend_id is not None and self.backend_id != backend_id:
            raise PlanRefused(
                "plan",
                "adapter-edition",
                f"envelope backend_id {self.backend_id!r} does not match selected {backend_id!r}",
            )
        if not isinstance(self.backend_manifest_digest, str) or not _SHA256_RE.match(
            self.backend_manifest_digest
        ):
            raise PlanRefused("plan", "adapter-edition", "backend manifest digest must be a sha256")
        if (
            backend_manifest_digest is not None
            and self.backend_manifest_digest != backend_manifest_digest
        ):
            raise PlanRefused(
                "plan",
                "adapter-edition",
                "envelope backend_manifest_digest does not match selected backend",
            )
        if self.step_ids is not None and set(self.step_ids) != {step.id for step in ir.steps}:
            raise PlanRefused("plan", "unknown-input", "envelope step_ids do not match plan steps")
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
            raise PlanRefused(
                "plan", "version-or-scope", f"proposal contract must be {PLAN_PROPOSAL_CONTRACT!r}"
            )
        parse_compiler_ref(self.compiler)
        if not isinstance(self.observation_digest, str) or not _SHA256_RE.match(
            self.observation_digest
        ):
            raise PlanRefused(
                "plan", "unknown-input", "proposal observation_digest must be a lowercase sha256"
            )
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
