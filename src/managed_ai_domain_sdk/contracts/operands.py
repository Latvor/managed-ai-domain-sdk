"""`operand-projection/1`: the operands a domain projects from one pinned observation.

A domain answers `project_operands(pin)` with an `OperandManifest`. The manifest names the
exact source pin it read, the digests of the parameter and projection schemas it applied,
a selector naming which operand set it projected, and the operands themselves as a
canonical-JSON mapping.

An incomplete projection is a legitimate answer and must state why. It narrows the
receiver's `ControlInput` to `observation_complete=False`, so `narrow_admission` holds new
effects with `observation-incomplete`.

A manifest is data, never authority: it carries no grant, token, budget or commit right,
and a wire document naming one is refused.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Protocol, runtime_checkable

from ..types import DomainSdkError, canonical_json_bytes, require, sha256_bytes
from .loop_control import AUTHORITY_FIELDS, ControlInput
from .plan import ObservationPin

OPERAND_PROJECTION_CONTRACT = "operand-projection/1"

# Wire keys that would turn a manifest into a capability. Refused by name before the
# strict key check so the refusal says why.
NEVER_AUTHORITY_KEYS: frozenset[str] = AUTHORITY_FIELDS | frozenset(
    {"authority", "authorization", "credential", "grant", "token"}
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}\Z")
_SELECTOR_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,127}\Z")
_PIN_FIELDS = frozenset({"key", "namespace", "sha256", "version"})


def _require_digest(value: object, label: str) -> None:
    require(
        isinstance(value, str) and bool(_SHA256_RE.match(value)),
        f"{label} must be a lowercase sha256",
    )


def _require_canonical(value: Any, label: str) -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            require(isinstance(key, str), f"{label} keys must be strings")
            _require_canonical(item, f"{label}.{key}")
    elif isinstance(value, list | tuple):
        for index, item in enumerate(value):
            _require_canonical(item, f"{label}[{index}]")
    elif isinstance(value, float):
        require(math.isfinite(value), f"{label} must be a finite number")
    else:
        require(
            value is None or isinstance(value, str | int | bool),
            f"{label} of type {type(value).__name__} is not canonical JSON",
        )


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(item) for item in value]
    return value


@dataclass(frozen=True)
class OperandManifest:
    """The operands projected from one pinned source observation."""

    source: ObservationPin
    parameter_schema_digest: str
    projection_schema_digest: str
    selector: str
    operands: Mapping[str, Any] = field(default_factory=dict)
    complete: bool = True
    incomplete_reason: str = ""
    contract: str = OPERAND_PROJECTION_CONTRACT

    def validate(self) -> OperandManifest:
        require(self.contract == OPERAND_PROJECTION_CONTRACT, "wrong operand projection contract")
        require(isinstance(self.source, ObservationPin), "operand manifest source must be a pin")
        self.source.validate("operands")
        _require_digest(self.parameter_schema_digest, "operand parameter_schema_digest")
        _require_digest(self.projection_schema_digest, "operand projection_schema_digest")
        require(
            isinstance(self.selector, str) and bool(_SELECTOR_RE.match(self.selector)),
            "operand selector must be a non-empty token",
        )
        require(isinstance(self.operands, Mapping), "operands must be an object")
        _require_canonical(self.operands, "operands")
        require(isinstance(self.complete, bool), "operand complete must be a boolean")
        require(isinstance(self.incomplete_reason, str), "incomplete_reason must be a string")
        if self.complete:
            require(
                not self.incomplete_reason,
                "a complete operand manifest carries no incomplete_reason",
            )
        else:
            require(
                bool(self.incomplete_reason.strip()),
                "an incomplete operand manifest must state why",
            )
        return self

    def to_dict(self) -> dict[str, Any]:
        return {
            "complete": self.complete,
            "contract": self.contract,
            "incomplete_reason": self.incomplete_reason,
            "operands": _plain(self.operands),
            "parameter_schema_digest": self.parameter_schema_digest,
            "projection_schema_digest": self.projection_schema_digest,
            "selector": self.selector,
            "source": self.source.to_dict(),
        }

    def digest(self) -> str:
        return sha256_bytes(canonical_json_bytes(self.validate().to_dict()))

    def narrow_control(self, control: ControlInput) -> ControlInput:
        """Return `control` with `observation_complete` narrowed by this manifest.

        An incomplete manifest makes the control input incomplete; a complete one never
        widens an already-incomplete control input.
        """
        self.validate()
        control.validate()
        return replace(
            control, observation_complete=control.observation_complete and self.complete
        )

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> OperandManifest:
        require(isinstance(doc, Mapping), "operand manifest must be an object")
        named = sorted(NEVER_AUTHORITY_KEYS & set(doc))
        require(not named, f"an operand manifest is never authority; refused keys {named}")
        keys = set(doc)
        require(
            keys == _MANIFEST_FIELDS,
            f"operand manifest keys differ: missing {sorted(_MANIFEST_FIELDS - keys)}, "
            f"unknown {sorted(keys - _MANIFEST_FIELDS)}",
        )
        source = doc["source"]
        require(
            isinstance(source, Mapping) and set(source) == _PIN_FIELDS,
            f"operand source must carry exactly {sorted(_PIN_FIELDS)}",
        )
        return cls(
            source=ObservationPin(
                source["namespace"], source["key"], source["version"], source["sha256"]
            ),
            parameter_schema_digest=doc["parameter_schema_digest"],
            projection_schema_digest=doc["projection_schema_digest"],
            selector=doc["selector"],
            operands=doc["operands"],
            complete=doc["complete"],
            incomplete_reason=doc["incomplete_reason"],
            contract=doc["contract"],
        ).validate()


_MANIFEST_FIELDS = frozenset(OperandManifest.__dataclass_fields__)


@runtime_checkable
class OperandProjection(Protocol):
    """A domain's operand projection port: one pinned observation in, one manifest out."""

    def project_operands(self, pin: ObservationPin) -> OperandManifest: ...


def project_operands(projection: OperandProjection, pin: ObservationPin) -> OperandManifest:
    """Call `projection` and check that its manifest is valid and pins the requested source."""
    pin.validate("operands")
    manifest = projection.project_operands(pin)
    if not isinstance(manifest, OperandManifest):
        raise DomainSdkError("operand projection must return an OperandManifest")
    manifest.validate()
    require(
        manifest.source == pin,
        f"operand manifest pins {manifest.source.ref}, not the requested {pin.ref}",
    )
    return manifest


__all__ = [
    "NEVER_AUTHORITY_KEYS",
    "OPERAND_PROJECTION_CONTRACT",
    "OperandManifest",
    "OperandProjection",
    "project_operands",
]
