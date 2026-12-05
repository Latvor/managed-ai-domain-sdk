"""`domain-handoff/1`: a committed edition crossing from one domain owner to another.

Three facts stay separate:

1. a producer's `PublicationIntent` (what it asks to publish),
2. the immutable edition the receiving platform committed for that intent
   (`CommittedEditionRef`), and
3. the consumer's own `ObservationEnvelope` of that edition.

A `CrossDomainHandoffEnvelope` carries one or more committed editions along one
receiver-owned route (`HandoffRoute`) to one consumer. The consumer never imports the
producer to deserialize private types; it receives edition references, re-reads the pinned
bytes through its own authorized receiver and forms its own observation, whose `domain_id`
names the consumer and whose pins carry the source identity.

Routes, accepted schema editions, required evidence grades, join roles and verified
adapters are data registered by their owners. This module holds no domain roster and no
pairwise translators, performs no I/O and names no vertical domain.

Fail-closed rules enforced here:

* an edition without a positive store version and a content digest is unpinned;
* a mutable head or cursor is never a committed edition;
* every handoff preserves exactly the causal ids of its source editions;
* an edition whose schema or evidence grade does not meet the route crosses only through
  an explicit adapter the route lists as verified, so an ungraded discovery receipt cannot
  pose as a graded finding;
* an identical redelivery is a replay; a different envelope for the same delivery
  identity is a conflict;
* a receiver binding an intent to its committed edition states the guard it committed
  under: the intent's integer `expected_version`, or the explicit create-only guard
  `CREATE_ONLY_GUARD` (`"Absent"`) for an intent with no expected version. A null
  expected version alone never stands for "create only".
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

from ..types import DomainSdkError, canonical_json_bytes, sha256_bytes
from .envelopes import ObservationEnvelope, PublicationIntent
from .plan import ObservationPin, is_identifier

HANDOFF_CONTRACT = "domain-handoff/1"
COMMITTED_EDITION_CONTRACT = "committed-edition-ref/1"
HANDOFF_ROUTE_CONTRACT = "handoff-route/1"
HANDOFF_ADAPTER_CONTRACT = "handoff-adapter/1"

# The explicit create-only commit guard: the receiver committed only because the target
# was absent. `CommittedEditionRef.from_intent` requires it for an intent whose
# `expected_version` is None.
CREATE_ONLY_GUARD: Literal["Absent"] = "Absent"

# Coarse, ordered evidence classes carried across a handoff (weakest first).
# `ungraded`: a locator or receipt (for example "this search returned that head").
# `graded`:   evidence judged by its owner against a declared predicate.
# `verified`: graded evidence independently re-checked at the committing owner's cut.
HANDOFF_EVIDENCE_GRADES: tuple[str, ...] = ("ungraded", "graded", "verified")

# Only immutable editions can cross. Heads, cursors and "latest" pointers cannot.
EDITION_MODES: tuple[str, ...] = ("immutable", "content-addressed")

HANDOFF_REFUSAL_CODES: tuple[str, ...] = (
    "contract",
    "unpinned-edition",
    "mutable-edition",
    "intent-mismatch",
    "causal-id",
    "authority",
    "route-mismatch",
    "duplicate-role",
    "join-incomplete",
    "schema-edition",
    "evidence-grade",
    "unverified-adapter",
    "payload-digest",
    "adapter-nondeterministic",
    "replay-conflict",
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}\Z")
_SCHEMA_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,127}\Z")
_MAX_TOKEN = 256


class HandoffRefused(DomainSdkError):
    """A handoff was refused at `subject` with one catalogued `code`."""

    def __init__(self, subject: str, code: str, detail: str = "") -> None:
        if code not in HANDOFF_REFUSAL_CODES:
            raise DomainSdkError(f"uncatalogued handoff refusal code {code!r}")
        self.subject = subject
        self.code = code
        self.detail = detail
        super().__init__(f"{subject}: {code}" + (f": {detail}" if detail else ""))

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code, "detail": self.detail, "subject": self.subject}


# ---------------------------------------------------------------------------
# primitives


def _refuse_unless(condition: bool, subject: str, code: str, detail: str) -> None:
    if not condition:
        raise HandoffRefused(subject, code, detail)


def _is_sha256(value: object) -> bool:
    return isinstance(value, str) and bool(_SHA256_RE.match(value))


def _is_token(value: object) -> bool:
    return (
        isinstance(value, str)
        and 0 < len(value) <= _MAX_TOKEN
        and value == value.strip()
        and value.isprintable()
    )


def _is_schema(value: object) -> bool:
    return isinstance(value, str) and bool(_SCHEMA_RE.match(value))


def _is_count(value: object, minimum: int) -> bool:
    return type(value) is int and value >= minimum


def grade_rank(grade: str) -> int:
    """Position of `grade` in `HANDOFF_EVIDENCE_GRADES` (weakest is 0)."""
    if grade not in HANDOFF_EVIDENCE_GRADES:
        raise HandoffRefused("grade", "evidence-grade", f"unknown evidence grade {grade!r}")
    return HANDOFF_EVIDENCE_GRADES.index(grade)


def handoff_hash(value: Any) -> str:
    """`H(x)`: lowercase SHA-256 of the SDK canonical JSON bytes of `x`."""
    try:
        return sha256_bytes(canonical_json_bytes(value))
    except (TypeError, ValueError) as exc:
        raise HandoffRefused("payload", "contract", f"value is not canonical JSON: {exc}") from exc


def _strict_keys(doc: Mapping[str, Any], expected: frozenset[str], subject: str) -> None:
    _refuse_unless(isinstance(doc, Mapping), subject, "contract", "wire value must be an object")
    keys = frozenset(doc)
    _refuse_unless(
        keys == expected,
        subject,
        "contract",
        f"unknown fields {sorted(keys - expected)} / missing fields {sorted(expected - keys)}",
    )


def _string_tuple(value: object, subject: str, label: str) -> tuple[str, ...]:
    if not isinstance(value, list | tuple) or not all(isinstance(item, str) for item in value):
        raise HandoffRefused(subject, "contract", f"{label} must be a list of strings")
    return tuple(str(item) for item in value)


def _pin_from_wire(doc: object, subject: str) -> ObservationPin:
    if not isinstance(doc, Mapping):
        raise HandoffRefused(subject, "unpinned-edition", "pin must be an object")
    _strict_keys(doc, frozenset({"namespace", "key", "version", "sha256"}), subject)
    return ObservationPin(doc["namespace"], doc["key"], doc["version"], doc["sha256"])


# ---------------------------------------------------------------------------
# committed editions


@dataclass(frozen=True)
class CommittedEditionRef:
    """An immutable edition a receiving authority committed for one `PublicationIntent`.

    `pin` is the stored record `(namespace, key, version, sha256)`; `sha256` hashes the
    stored bytes. `payload_digest` and `intent_digest` bind the edition to the intent it
    satisfies. `causal_id` is the stream root the edition belongs to. Knowing a digest or
    label confers no read or write authority.
    """

    authority: str
    pin: ObservationPin
    mode: str
    producer_domain_id: str
    target: str
    intent_digest: str
    payload_digest: str
    schema: str
    evidence_grade: str
    causal_id: str
    commit_receipt_digest: str
    revision: int | None = None
    contract: str = COMMITTED_EDITION_CONTRACT

    def validate(self, subject: str = "edition") -> CommittedEditionRef:
        _refuse_unless(
            self.contract == COMMITTED_EDITION_CONTRACT,
            subject,
            "contract",
            "wrong committed edition contract",
        )
        _refuse_unless(
            _is_token(self.authority),
            subject,
            "authority",
            "a committed edition names its committing authority",
        )
        pin = self.pin
        _refuse_unless(
            isinstance(pin, ObservationPin),
            subject,
            "unpinned-edition",
            "a committed edition requires a store pin",
        )
        _refuse_unless(
            isinstance(pin.namespace, str)
            and bool(pin.namespace.strip())
            and isinstance(pin.key, str)
            and bool(pin.key.strip()),
            subject,
            "unpinned-edition",
            "edition pin requires namespace and key",
        )
        _refuse_unless(
            _is_count(pin.version, 1),
            subject,
            "unpinned-edition",
            f"edition {pin.key!r} requires a positive integer store version",
        )
        _refuse_unless(
            _is_sha256(pin.sha256),
            subject,
            "unpinned-edition",
            f"edition {pin.key!r} requires the lowercase sha256 of its stored bytes",
        )
        _refuse_unless(
            self.revision is None or _is_count(self.revision, 0),
            subject,
            "unpinned-edition",
            "edition revision must be a non-negative integer when present",
        )
        _refuse_unless(
            self.mode in EDITION_MODES,
            subject,
            "mutable-edition",
            f"edition mode {self.mode!r} is not one of {list(EDITION_MODES)}; "
            "a mutable head or cursor cannot be handed off",
        )
        _refuse_unless(
            is_identifier(self.producer_domain_id),
            subject,
            "contract",
            "producer_domain_id must be an identifier",
        )
        _refuse_unless(
            isinstance(self.target, str) and bool(self.target.strip()),
            subject,
            "contract",
            "edition target is required",
        )
        for label in ("intent_digest", "payload_digest", "commit_receipt_digest"):
            _refuse_unless(
                _is_sha256(getattr(self, label)),
                subject,
                "contract",
                f"edition {label} must be a lowercase sha256",
            )
        _refuse_unless(
            _is_schema(self.schema),
            subject,
            "schema-edition",
            "edition schema must be a schema edition token",
        )
        _refuse_unless(
            self.evidence_grade in HANDOFF_EVIDENCE_GRADES,
            subject,
            "evidence-grade",
            f"edition evidence_grade must be one of {list(HANDOFF_EVIDENCE_GRADES)}",
        )
        _refuse_unless(
            _is_sha256(self.causal_id),
            subject,
            "causal-id",
            "a committed edition must carry its stream causal_id",
        )
        return self

    @property
    def edition_key(self) -> tuple[str, str, str, int]:
        """Identity of the edition without its content: `(authority, namespace, key, version)`."""
        return (self.authority, self.pin.namespace, self.pin.key, self.pin.version)

    def matches_intent(self, intent: PublicationIntent) -> bool:
        return (
            intent.domain_id == self.producer_domain_id
            and intent.target == self.target
            and intent.payload_digest == self.payload_digest
            and intent.digest() == self.intent_digest
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "authority": self.authority,
            "causal_id": self.causal_id,
            "commit_receipt_digest": self.commit_receipt_digest,
            "contract": self.contract,
            "evidence_grade": self.evidence_grade,
            "intent_digest": self.intent_digest,
            "mode": self.mode,
            "payload_digest": self.payload_digest,
            "pin": self.pin.to_dict(),
            "producer_domain_id": self.producer_domain_id,
            "revision": self.revision,
            "schema": self.schema,
            "target": self.target,
        }

    def digest(self) -> str:
        return handoff_hash(self.to_dict())

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> CommittedEditionRef:
        _strict_keys(doc, _EDITION_FIELDS, "edition")
        return cls(
            authority=doc["authority"],
            pin=_pin_from_wire(doc["pin"], "edition"),
            mode=doc["mode"],
            producer_domain_id=doc["producer_domain_id"],
            target=doc["target"],
            intent_digest=doc["intent_digest"],
            payload_digest=doc["payload_digest"],
            schema=doc["schema"],
            evidence_grade=doc["evidence_grade"],
            causal_id=doc["causal_id"],
            commit_receipt_digest=doc["commit_receipt_digest"],
            revision=doc["revision"],
            contract=doc["contract"],
        ).validate()

    @classmethod
    def from_intent(
        cls,
        intent: PublicationIntent,
        *,
        authority: str,
        pin: ObservationPin,
        mode: str,
        schema: str,
        evidence_grade: str,
        causal_id: str,
        commit_receipt_digest: str,
        commit_guard: int | Literal["Absent"],
        revision: int | None = None,
    ) -> CommittedEditionRef:
        """Bind a validated intent to the edition its receiver committed for it.

        `commit_guard` is the guard the receiver committed under and must agree with the
        intent: the intent's integer `expected_version`, or `CREATE_ONLY_GUARD` when the
        intent has no expected version. Any disagreement is refused as `intent-mismatch`.
        """
        try:
            intent.validate()
        except DomainSdkError as exc:
            raise HandoffRefused("edition", "intent-mismatch", str(exc)) from exc
        ref = cls(
            authority=authority,
            pin=pin,
            mode=mode,
            producer_domain_id=intent.domain_id,
            target=intent.target,
            intent_digest=intent.digest(),
            payload_digest=intent.payload_digest,
            schema=schema,
            evidence_grade=evidence_grade,
            causal_id=causal_id,
            commit_receipt_digest=commit_receipt_digest,
            revision=revision,
        ).validate()
        if intent.expected_version is None:
            _refuse_unless(
                isinstance(commit_guard, str) and commit_guard == CREATE_ONLY_GUARD,
                "edition",
                "intent-mismatch",
                "an intent without expected_version needs the explicit create-only guard "
                f"{CREATE_ONLY_GUARD!r}",
            )
        else:
            _refuse_unless(
                type(commit_guard) is int and commit_guard == intent.expected_version,
                "edition",
                "intent-mismatch",
                "commit_guard must equal the intent's guarded expected_version",
            )
            _refuse_unless(
                pin.version > intent.expected_version,
                "edition",
                "intent-mismatch",
                "the committed version must follow the intent's guarded expected_version",
            )
        return ref


_EDITION_FIELDS = frozenset(CommittedEditionRef.__dataclass_fields__)


# ---------------------------------------------------------------------------
# adapters


@dataclass(frozen=True)
class HandoffAdapterRef:
    """An installed, versioned adapter that maps one schema/grade into another.

    `manifest_digest` pins the installed adapter; `verification_digest` pins the receipt
    that verified its mapping (for a grade upgrade, the grading evidence). A route accepts
    an adapter only if it lists this exact ref as verified.
    """

    adapter_id: str
    edition: str
    manifest_digest: str
    from_schema: str
    to_schema: str
    from_grade: str
    to_grade: str
    verification_digest: str
    contract: str = HANDOFF_ADAPTER_CONTRACT

    def validate(self, subject: str = "adapter") -> HandoffAdapterRef:
        _refuse_unless(
            self.contract == HANDOFF_ADAPTER_CONTRACT, subject, "contract", "wrong adapter contract"
        )
        _refuse_unless(
            _is_token(self.adapter_id) and _is_token(self.edition),
            subject,
            "unverified-adapter",
            "adapter requires an adapter_id and edition",
        )
        _refuse_unless(
            _is_sha256(self.manifest_digest) and _is_sha256(self.verification_digest),
            subject,
            "unverified-adapter",
            "adapter requires manifest and verification digests",
        )
        _refuse_unless(
            _is_schema(self.from_schema) and _is_schema(self.to_schema),
            subject,
            "schema-edition",
            "adapter schemas must be schema edition tokens",
        )
        _refuse_unless(
            self.from_grade in HANDOFF_EVIDENCE_GRADES and self.to_grade in HANDOFF_EVIDENCE_GRADES,
            subject,
            "evidence-grade",
            f"adapter grades must be among {list(HANDOFF_EVIDENCE_GRADES)}",
        )
        return self

    def to_dict(self) -> dict[str, Any]:
        return {
            "adapter_id": self.adapter_id,
            "contract": self.contract,
            "edition": self.edition,
            "from_grade": self.from_grade,
            "from_schema": self.from_schema,
            "manifest_digest": self.manifest_digest,
            "to_grade": self.to_grade,
            "to_schema": self.to_schema,
            "verification_digest": self.verification_digest,
        }

    def digest(self) -> str:
        return handoff_hash(self.to_dict())

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> HandoffAdapterRef:
        _strict_keys(doc, _ADAPTER_FIELDS, "adapter")
        return cls(**{name: doc[name] for name in _ADAPTER_FIELDS}).validate()


_ADAPTER_FIELDS = frozenset(HandoffAdapterRef.__dataclass_fields__)


@runtime_checkable
class HandoffAdapterPort(Protocol):
    """A pure, deterministic mapping owned by the consumer (or a neutral owner).

    `adapt` receives the committed edition and the canonical payload the receiver re-read
    from that pinned edition. It must not perform I/O, mutate its input or depend on
    anything but its arguments. The receiver checks determinism and digests through
    `apply_handoff_adapter`.
    """

    @property
    def ref(self) -> HandoffAdapterRef: ...

    def adapt(self, edition: CommittedEditionRef, payload: Any) -> Any: ...


# ---------------------------------------------------------------------------
# routes


@dataclass(frozen=True)
class HandoffRouteInput:
    """One join role of a route: accepted schema editions, minimum grade, authorities."""

    role: str
    accepted_schemas: tuple[str, ...]
    required_grade: str
    authorities: tuple[str, ...]

    def validate(self, subject: str = "route") -> HandoffRouteInput:
        _refuse_unless(is_identifier(self.role), subject, "contract", "role must be an identifier")
        _refuse_unless(
            bool(self.accepted_schemas)
            and all(_is_schema(item) for item in self.accepted_schemas)
            and len(set(self.accepted_schemas)) == len(self.accepted_schemas),
            subject,
            "schema-edition",
            f"role {self.role!r} must accept a non-empty set of schema editions",
        )
        _refuse_unless(
            self.required_grade in HANDOFF_EVIDENCE_GRADES,
            subject,
            "evidence-grade",
            f"role {self.role!r} required_grade must be one of {list(HANDOFF_EVIDENCE_GRADES)}",
        )
        _refuse_unless(
            bool(self.authorities)
            and all(_is_token(item) for item in self.authorities)
            and len(set(self.authorities)) == len(self.authorities),
            subject,
            "authority",
            f"role {self.role!r} must name its accepted committing authorities",
        )
        return self

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted_schemas": sorted(self.accepted_schemas),
            "authorities": sorted(self.authorities),
            "required_grade": self.required_grade,
            "role": self.role,
        }


@dataclass(frozen=True)
class HandoffRoute:
    """A receiver-owned transition from committed editions into one consumer.

    A route is data: the consumer registers which schema editions and evidence grades each
    join role accepts, which committing authorities it trusts, the projection/grant edition
    and the consumer binding edition. `verified_adapters` lists the only adapters that may
    bridge a schema or grade gap on this route.
    """

    route_id: str
    consumer_domain_id: str
    inputs: tuple[HandoffRouteInput, ...]
    projection_digest: str
    receiver_binding: str
    verified_adapters: tuple[HandoffAdapterRef, ...] = ()
    contract: str = HANDOFF_ROUTE_CONTRACT

    def validate(self) -> HandoffRoute:
        subject = f"route:{self.route_id}"
        _refuse_unless(
            self.contract == HANDOFF_ROUTE_CONTRACT, subject, "contract", "wrong route contract"
        )
        _refuse_unless(
            is_identifier(self.route_id) and is_identifier(self.consumer_domain_id),
            subject,
            "route-mismatch",
            "route_id and consumer_domain_id must be identifiers",
        )
        _refuse_unless(bool(self.inputs), subject, "join-incomplete", "a route needs an input")
        roles = [item.validate(subject).role for item in self.inputs]
        _refuse_unless(
            len(set(roles)) == len(roles), subject, "duplicate-role", "route roles must be unique"
        )
        _refuse_unless(
            _is_sha256(self.projection_digest) and _is_sha256(self.receiver_binding),
            subject,
            "route-mismatch",
            "route requires projection and receiver binding digests",
        )
        digests = [adapter.validate(subject).digest() for adapter in self.verified_adapters]
        _refuse_unless(
            len(set(digests)) == len(digests),
            subject,
            "unverified-adapter",
            "verified adapters must be unique",
        )
        return self

    @property
    def roles(self) -> tuple[str, ...]:
        return tuple(sorted(item.role for item in self.inputs))

    def input_for(self, role: str) -> HandoffRouteInput:
        for item in self.inputs:
            if item.role == role:
                return item
        raise HandoffRefused(f"route:{self.route_id}", "route-mismatch", f"no role {role!r}")

    def is_verified_adapter(self, adapter: HandoffAdapterRef) -> bool:
        digest = adapter.digest()
        return any(known.digest() == digest for known in self.verified_adapters)

    def to_dict(self) -> dict[str, Any]:
        return {
            "consumer_domain_id": self.consumer_domain_id,
            "contract": self.contract,
            "inputs": [item.to_dict() for item in sorted(self.inputs, key=lambda i: i.role)],
            "projection_digest": self.projection_digest,
            "receiver_binding": self.receiver_binding,
            "route_id": self.route_id,
            "verified_adapters": sorted(
                (adapter.to_dict() for adapter in self.verified_adapters),
                key=handoff_hash,
            ),
        }

    def digest(self) -> str:
        return handoff_hash(self.to_dict())


# ---------------------------------------------------------------------------
# the handoff envelope


@dataclass(frozen=True)
class HandoffInput:
    """One committed edition bound to one join role, optionally through a verified adapter."""

    role: str
    edition: CommittedEditionRef
    adapter: HandoffAdapterRef | None = None

    def validate(self, subject: str = "handoff") -> HandoffInput:
        _refuse_unless(is_identifier(self.role), subject, "contract", "role must be an identifier")
        _refuse_unless(
            isinstance(self.edition, CommittedEditionRef),
            subject,
            "unpinned-edition",
            f"role {self.role!r} must carry a committed edition reference",
        )
        self.edition.validate(f"{subject}:{self.role}")
        if self.adapter is not None:
            _refuse_unless(
                isinstance(self.adapter, HandoffAdapterRef),
                subject,
                "unverified-adapter",
                f"role {self.role!r} adapter must be a HandoffAdapterRef",
            )
            self.adapter.validate(f"{subject}:{self.role}")
        return self

    def to_dict(self) -> dict[str, Any]:
        return {
            "adapter": None if self.adapter is None else self.adapter.to_dict(),
            "edition": self.edition.to_dict(),
            "role": self.role,
        }

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> HandoffInput:
        _strict_keys(doc, frozenset({"adapter", "edition", "role"}), "handoff")
        adapter = doc["adapter"]
        return cls(
            role=doc["role"],
            edition=CommittedEditionRef.from_dict(doc["edition"]),
            adapter=None if adapter is None else HandoffAdapterRef.from_dict(adapter),
        )


@dataclass(frozen=True)
class CrossDomainHandoffEnvelope:
    """`domain-handoff/1`: committed source editions delivered along one route.

    `inputs` has one entry per join role (several for a multi-parent join), sorted by role.
    `causal_ids` is exactly the sorted set of the inputs' causal ids: nothing dropped,
    nothing invented. `delivery_identity()` names the delivery for replay; `digest()`
    names its full content.
    """

    route_id: str
    consumer_domain_id: str
    tenant_scope: str
    workflow_instance: str
    inputs: tuple[HandoffInput, ...]
    causal_ids: tuple[str, ...]
    projection_digest: str
    receiver_binding: str
    contract: str = HANDOFF_CONTRACT

    def validate(self) -> CrossDomainHandoffEnvelope:
        subject = f"handoff:{self.route_id}"
        _refuse_unless(self.contract == HANDOFF_CONTRACT, subject, "contract", "wrong contract")
        _refuse_unless(
            is_identifier(self.route_id) and is_identifier(self.consumer_domain_id),
            subject,
            "route-mismatch",
            "route_id and consumer_domain_id must be identifiers",
        )
        _refuse_unless(
            _is_token(self.tenant_scope) and _is_token(self.workflow_instance),
            subject,
            "contract",
            "tenant_scope and workflow_instance are required",
        )
        _refuse_unless(
            _is_sha256(self.projection_digest) and _is_sha256(self.receiver_binding),
            subject,
            "route-mismatch",
            "handoff requires projection and receiver binding digests",
        )
        _refuse_unless(
            bool(self.inputs), subject, "join-incomplete", "a handoff carries at least one edition"
        )
        roles = [item.validate(subject).role for item in self.inputs]
        _refuse_unless(
            len(set(roles)) == len(roles),
            subject,
            "duplicate-role",
            "each join role carries exactly one edition",
        )
        _refuse_unless(
            roles == sorted(roles), subject, "contract", "handoff inputs must be sorted by role"
        )
        _refuse_unless(
            bool(self.causal_ids) and all(_is_sha256(item) for item in self.causal_ids),
            subject,
            "causal-id",
            "a handoff must carry the causal ids of its source editions",
        )
        expected = tuple(sorted({item.edition.causal_id for item in self.inputs}))
        _refuse_unless(
            tuple(self.causal_ids) == expected,
            subject,
            "causal-id",
            "causal_ids must equal the sorted set of source edition causal ids",
        )
        return self

    def edition_vector(self) -> list[list[Any]]:
        return [[item.role, *item.edition.edition_key] for item in self.inputs]

    def delivery_identity(self) -> str:
        """Replay identity: tenant, workflow instance, transition, edition vector, binding,
        projection. Content digests are excluded so changed bytes under the same edition
        surface as a conflict instead of a new delivery."""
        return handoff_hash(
            [
                HANDOFF_CONTRACT,
                "delivery",
                self.tenant_scope,
                self.workflow_instance,
                self.route_id,
                self.consumer_domain_id,
                self.edition_vector(),
                self.receiver_binding,
                self.projection_digest,
            ]
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "causal_ids": list(self.causal_ids),
            "consumer_domain_id": self.consumer_domain_id,
            "contract": self.contract,
            "inputs": [item.to_dict() for item in self.inputs],
            "projection_digest": self.projection_digest,
            "receiver_binding": self.receiver_binding,
            "route_id": self.route_id,
            "tenant_scope": self.tenant_scope,
            "workflow_instance": self.workflow_instance,
        }

    def digest(self) -> str:
        return handoff_hash(self.to_dict())

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> CrossDomainHandoffEnvelope:
        _strict_keys(doc, _ENVELOPE_FIELDS, "handoff")
        raw_inputs = doc["inputs"]
        _refuse_unless(
            isinstance(raw_inputs, list | tuple), "handoff", "contract", "inputs must be a list"
        )
        return cls(
            route_id=doc["route_id"],
            consumer_domain_id=doc["consumer_domain_id"],
            tenant_scope=doc["tenant_scope"],
            workflow_instance=doc["workflow_instance"],
            inputs=tuple(HandoffInput.from_dict(item) for item in raw_inputs),
            causal_ids=_string_tuple(doc["causal_ids"], "handoff", "causal_ids"),
            projection_digest=doc["projection_digest"],
            receiver_binding=doc["receiver_binding"],
            contract=doc["contract"],
        ).validate()

    @classmethod
    def build(
        cls,
        route: HandoffRoute,
        *,
        tenant_scope: str,
        workflow_instance: str,
        inputs: Iterable[HandoffInput],
    ) -> CrossDomainHandoffEnvelope:
        """Assemble an envelope for `route`, preserving causal ids, and validate it."""
        ordered = tuple(sorted(inputs, key=lambda item: str(item.role)))
        envelope = cls(
            route_id=route.route_id,
            consumer_domain_id=route.consumer_domain_id,
            tenant_scope=tenant_scope,
            workflow_instance=workflow_instance,
            inputs=ordered,
            causal_ids=tuple(
                sorted(
                    {
                        item.edition.causal_id
                        for item in ordered
                        if isinstance(item.edition, CommittedEditionRef)
                    }
                )
            ),
            projection_digest=route.projection_digest,
            receiver_binding=route.receiver_binding,
        )
        return validate_handoff(envelope, route)

    def to_observation(
        self,
        payload_digest: str,
        *,
        source_cut: str | None = None,
        complete: bool = True,
        incomplete_reason: str = "",
    ) -> ObservationEnvelope:
        """The consumer's own observation of this delivery.

        `domain_id` names the consumer; pins carry the source editions in role order.
        `payload_digest` is the digest of the bytes the consumer projected, which need not
        equal any producer payload digest.
        """
        self.validate()
        try:
            return ObservationEnvelope(
                domain_id=self.consumer_domain_id,
                source_cut=source_cut or f"{HANDOFF_CONTRACT}:{self.delivery_identity()}",
                pins=tuple(item.edition.pin for item in self.inputs),
                payload_digest=payload_digest,
                complete=complete,
                incomplete_reason=incomplete_reason,
            ).validate()
        except HandoffRefused:
            raise
        except DomainSdkError as exc:
            raise HandoffRefused(f"handoff:{self.route_id}", "contract", str(exc)) from exc


_ENVELOPE_FIELDS = frozenset(CrossDomainHandoffEnvelope.__dataclass_fields__)


# ---------------------------------------------------------------------------
# validation against a route


def missing_roles(route: HandoffRoute, inputs: Iterable[HandoffInput]) -> tuple[str, ...]:
    """Roles a join still waits for. A non-empty answer keeps the join open."""
    present = {item.role for item in inputs}
    return tuple(role for role in route.roles if role not in present)


def validate_handoff(
    envelope: CrossDomainHandoffEnvelope, route: HandoffRoute
) -> CrossDomainHandoffEnvelope:
    """Admit `envelope` on `route` or raise `HandoffRefused`. Pure and deterministic."""
    route.validate()
    envelope.validate()
    subject = f"handoff:{envelope.route_id}"
    _refuse_unless(
        envelope.route_id == route.route_id
        and envelope.consumer_domain_id == route.consumer_domain_id,
        subject,
        "route-mismatch",
        "envelope names a different route or consumer",
    )
    _refuse_unless(
        envelope.projection_digest == route.projection_digest
        and envelope.receiver_binding == route.receiver_binding,
        subject,
        "route-mismatch",
        "envelope projection or receiver binding differs from the route",
    )
    present = [item.role for item in envelope.inputs]
    missing = missing_roles(route, envelope.inputs)
    _refuse_unless(
        not missing, subject, "join-incomplete", f"join still waits for roles {list(missing)}"
    )
    extra = sorted(set(present) - set(route.roles))
    _refuse_unless(not extra, subject, "route-mismatch", f"roles {extra} are not on this route")

    for item in envelope.inputs:
        _check_input(item, route, f"{subject}:{item.role}")
    return envelope


def _check_input(item: HandoffInput, route: HandoffRoute, subject: str) -> None:
    accepted = route.input_for(item.role)
    edition = item.edition
    _refuse_unless(
        edition.authority in accepted.authorities,
        subject,
        "authority",
        f"authority {edition.authority!r} is not accepted for role {item.role!r}",
    )
    adapter = item.adapter
    if adapter is None:
        _refuse_unless(
            edition.schema in accepted.accepted_schemas,
            subject,
            "schema-edition",
            f"schema {edition.schema!r} is not accepted; an explicit verified adapter is required",
        )
        _refuse_unless(
            grade_rank(edition.evidence_grade) >= grade_rank(accepted.required_grade),
            subject,
            "evidence-grade",
            f"{edition.evidence_grade!r} evidence cannot satisfy a {accepted.required_grade!r} "
            "requirement without an explicit verified adapter",
        )
        return
    _refuse_unless(
        route.is_verified_adapter(adapter),
        subject,
        "unverified-adapter",
        f"adapter {adapter.adapter_id!r}@{adapter.edition!r} is not verified on this route",
    )
    _refuse_unless(
        adapter.from_schema == edition.schema and adapter.from_grade == edition.evidence_grade,
        subject,
        "unverified-adapter",
        "adapter does not apply to this edition's schema and grade",
    )
    _refuse_unless(
        adapter.to_schema in accepted.accepted_schemas,
        subject,
        "schema-edition",
        f"adapter output schema {adapter.to_schema!r} is not accepted",
    )
    _refuse_unless(
        grade_rank(adapter.to_grade) >= grade_rank(accepted.required_grade),
        subject,
        "evidence-grade",
        f"adapter output grade {adapter.to_grade!r} is below {accepted.required_grade!r}",
    )


def apply_handoff_adapter(
    adapter: HandoffAdapterPort, item: HandoffInput, payload: Any
) -> tuple[Any, str]:
    """Run a verified adapter over the canonical payload re-read from the pinned edition.

    Checks that the adapter is the one the handoff names, that `payload` hashes to the
    edition's committed payload digest, that the adapter neither mutates its input nor
    varies its output across calls, and returns `(adapted_payload, H(adapted_payload))`.
    """
    subject = f"adapter:{item.role}"
    item.validate(subject)
    _refuse_unless(
        isinstance(adapter, HandoffAdapterPort),
        subject,
        "unverified-adapter",
        "adapter does not implement HandoffAdapterPort",
    )
    _refuse_unless(
        item.adapter is not None and adapter.ref.digest() == item.adapter.digest(),
        subject,
        "unverified-adapter",
        "the running adapter is not the adapter this handoff names",
    )
    before = handoff_hash(payload)
    _refuse_unless(
        before == item.edition.payload_digest,
        subject,
        "payload-digest",
        "payload does not hash to the committed edition's payload digest",
    )
    first = adapter.adapt(item.edition, payload)
    second = adapter.adapt(item.edition, payload)
    _refuse_unless(
        handoff_hash(payload) == before,
        subject,
        "adapter-nondeterministic",
        "adapter mutated its input payload",
    )
    first_digest = handoff_hash(first)
    _refuse_unless(
        handoff_hash(second) == first_digest,
        subject,
        "adapter-nondeterministic",
        "adapter output differs across identical calls",
    )
    return first, first_digest


# ---------------------------------------------------------------------------
# fan-out and replay


def fan_out(
    edition: CommittedEditionRef,
    routes: Sequence[HandoffRoute],
    *,
    tenant_scope: str,
    workflow_instance: str,
    adapters: Mapping[str, HandoffAdapterRef] | None = None,
) -> dict[str, CrossDomainHandoffEnvelope | HandoffRefused]:
    """Deliver one committed edition to every single-role route independently.

    An incompatible route parks with its `HandoffRefused`; unrelated routes proceed.
    `adapters` optionally maps a route_id to the verified adapter used on that route.
    """
    edition.validate()
    route_ids = [route.route_id for route in routes]
    _refuse_unless(
        len(set(route_ids)) == len(route_ids),
        "fan-out",
        "route-mismatch",
        "fan-out route ids must be unique",
    )
    chosen = dict(adapters or {})
    unknown = sorted(set(chosen) - set(route_ids))
    _refuse_unless(
        not unknown, "fan-out", "route-mismatch", f"adapters name unknown routes {unknown}"
    )
    results: dict[str, CrossDomainHandoffEnvelope | HandoffRefused] = {}
    for route in sorted(routes, key=lambda r: r.route_id):
        try:
            route.validate()
            _refuse_unless(
                len(route.inputs) == 1,
                f"route:{route.route_id}",
                "join-incomplete",
                "fan-out delivers one edition; a join route waits for its other roles",
            )
            item = HandoffInput(route.inputs[0].role, edition, chosen.get(route.route_id))
            results[route.route_id] = CrossDomainHandoffEnvelope.build(
                route,
                tenant_scope=tenant_scope,
                workflow_instance=workflow_instance,
                inputs=(item,),
            )
        except HandoffRefused as refused:
            results[route.route_id] = refused
    return results


def reconcile_redelivery(
    recorded: CrossDomainHandoffEnvelope, incoming: CrossDomainHandoffEnvelope
) -> Literal["replay", "distinct"]:
    """Classify a delivery against an already-recorded one.

    Same delivery identity and digest: `"replay"` (return the original acknowledgement).
    Same identity, different content: `HandoffRefused("replay-conflict")`.
    Different identity: `"distinct"`.
    """
    recorded.validate()
    incoming.validate()
    if recorded.delivery_identity() != incoming.delivery_identity():
        return "distinct"
    _refuse_unless(
        recorded.digest() == incoming.digest(),
        f"handoff:{incoming.route_id}",
        "replay-conflict",
        "a different envelope was presented for an already-recorded delivery identity",
    )
    return "replay"


__all__ = [
    "COMMITTED_EDITION_CONTRACT",
    "CREATE_ONLY_GUARD",
    "EDITION_MODES",
    "HANDOFF_ADAPTER_CONTRACT",
    "HANDOFF_CONTRACT",
    "HANDOFF_EVIDENCE_GRADES",
    "HANDOFF_REFUSAL_CODES",
    "HANDOFF_ROUTE_CONTRACT",
    "CommittedEditionRef",
    "CrossDomainHandoffEnvelope",
    "HandoffAdapterPort",
    "HandoffAdapterRef",
    "HandoffInput",
    "HandoffRefused",
    "HandoffRoute",
    "HandoffRouteInput",
    "apply_handoff_adapter",
    "fan_out",
    "grade_rank",
    "handoff_hash",
    "missing_roles",
    "reconcile_redelivery",
    "validate_handoff",
]
