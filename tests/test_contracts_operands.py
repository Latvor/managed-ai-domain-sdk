"""`operand-projection/1`: operand manifests projected from one pinned observation.

Fixtures use synthetic namespaces and selectors only.
"""

from __future__ import annotations

import ast
import dataclasses
from pathlib import Path
from typing import Any

import pytest

import managed_ai_domain_sdk.contracts as contracts
from managed_ai_domain_sdk.contracts import (
    OPERAND_PROJECTION_CONTRACT,
    ControlInput,
    ObservationPin,
    OperandManifest,
    OperandProjection,
    Proceed,
    narrow_admission,
)
from managed_ai_domain_sdk.contracts.loop_control import AUTHORITY_FIELDS
from managed_ai_domain_sdk.contracts.operands import NEVER_AUTHORITY_KEYS, project_operands
from managed_ai_domain_sdk.types import DomainSdkError, canonical_json_bytes, sha256_bytes

REPO_ROOT = Path(__file__).resolve().parents[1]
OPERANDS_PATH = REPO_ROOT / "src" / "managed_ai_domain_sdk" / "contracts" / "operands.py"


def _pin(version: int = 4, seed: str = "1") -> ObservationPin:
    return ObservationPin("synthetic", "observation/alpha", version, seed * 64)


def _manifest(**changes: Any) -> OperandManifest:
    fields: dict[str, Any] = {
        "source": _pin(),
        "parameter_schema_digest": "2" * 64,
        "projection_schema_digest": "3" * 64,
        "selector": "alpha.operands/v1",
        "operands": {"count": 3, "ratio": 0.5, "names": ["a", "b"], "nested": {"ok": True}},
    }
    fields.update(changes)
    return OperandManifest(**fields)


def _control(**changes: Any) -> ControlInput:
    fields: dict[str, Any] = {
        "observation_complete": True,
        "allocation_class": "standard",
        "remaining_budget": 5,
    }
    fields.update(changes)
    return ControlInput(**fields)


class _Projection:
    def __init__(self, manifest: OperandManifest | None = None, *, wrong_source: bool = False):
        self.manifest = manifest
        self.wrong_source = wrong_source

    def project_operands(self, pin: ObservationPin) -> OperandManifest:
        if self.manifest is not None:
            return self.manifest
        source = _pin(version=pin.version + 1) if self.wrong_source else pin
        return _manifest(source=source)


# ---------------------------------------------------------------------------
# shape, registry and round trip


def test_contract_edition_and_registry() -> None:
    assert OPERAND_PROJECTION_CONTRACT == "operand-projection/1"
    assert contracts.CONTRACT_EDITIONS["operand-projection"] is OPERAND_PROJECTION_CONTRACT
    for name in ("OPERAND_PROJECTION_CONTRACT", "OperandManifest", "OperandProjection"):
        assert name in contracts.__all__
    manifest = _manifest().validate()
    assert manifest.contract == OPERAND_PROJECTION_CONTRACT
    assert manifest.complete is True and manifest.incomplete_reason == ""


def test_manifest_round_trips_and_digests_canonically() -> None:
    manifest = _manifest(operands={"b": [1, 2.5, None], "a": {"z": "y"}}).validate()
    doc = manifest.to_dict()
    assert sorted(doc) == [
        "complete",
        "contract",
        "incomplete_reason",
        "operands",
        "parameter_schema_digest",
        "projection_schema_digest",
        "selector",
        "source",
    ]
    assert doc["source"] == _pin().to_dict()
    again = OperandManifest.from_dict(doc)
    assert again == manifest
    assert again.to_dict() == doc
    assert manifest.digest() == sha256_bytes(canonical_json_bytes(doc))
    assert manifest.digest() == again.digest()
    assert _manifest(operands={"b": [1, 2.5, None]}).digest() != manifest.digest()
    tuple_form = _manifest(operands={"b": (1, 2.5, None), "a": {"z": "y"}})
    assert tuple_form.digest() == manifest.digest()


def test_incomplete_manifest_round_trips_with_its_reason() -> None:
    held = _manifest(complete=False, incomplete_reason="source cut still filling").validate()
    assert OperandManifest.from_dict(held.to_dict()) == held


# ---------------------------------------------------------------------------
# validation refusals


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"contract": "operand-projection/2"}, "contract"),
        ({"source": {"namespace": "synthetic"}}, "pin"),
        ({"source": ObservationPin("synthetic", "k", -1, "1" * 64)}, "version"),
        ({"source": ObservationPin("synthetic", "k", 1, "A" * 64)}, "sha256"),
        ({"source": ObservationPin("", "k", 1, "1" * 64)}, "namespace"),
        ({"parameter_schema_digest": "2" * 63}, "parameter_schema_digest"),
        ({"projection_schema_digest": "F" * 64}, "projection_schema_digest"),
        ({"selector": ""}, "selector"),
        ({"selector": "has space"}, "selector"),
        ({"selector": 7}, "selector"),
        ({"operands": ["not", "a", "mapping"]}, "operands must be an object"),
        ({"operands": {"x": float("nan")}}, "finite"),
        ({"operands": {"x": {1: "int key"}}}, "keys must be strings"),
        ({"operands": {"x": object()}}, "canonical JSON"),
        ({"complete": 1}, "boolean"),
        ({"complete": False}, "state why"),
        ({"complete": False, "incomplete_reason": "   "}, "state why"),
        ({"incomplete_reason": "spurious"}, "no incomplete_reason"),
    ],
)
def test_invalid_manifests_are_refused(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(DomainSdkError, match=message):
        _manifest(**changes).validate()


def test_from_dict_refuses_unknown_and_missing_keys() -> None:
    doc = _manifest().to_dict()
    with pytest.raises(DomainSdkError, match="unknown"):
        OperandManifest.from_dict({**doc, "extra": 1})
    missing = {k: v for k, v in doc.items() if k != "selector"}
    with pytest.raises(DomainSdkError, match="missing"):
        OperandManifest.from_dict(missing)
    with pytest.raises(DomainSdkError, match="source must carry exactly"):
        OperandManifest.from_dict({**doc, "source": {**doc["source"], "head": "latest"}})
    with pytest.raises(DomainSdkError, match="source"):
        OperandManifest.from_dict({**doc, "source": "synthetic/observation@4"})
    with pytest.raises(DomainSdkError, match="object"):
        OperandManifest.from_dict(["not", "an", "object"])  # type: ignore[arg-type]
    with pytest.raises(DomainSdkError, match="version"):
        OperandManifest.from_dict({**doc, "source": {**doc["source"], "version": "4"}})


@pytest.mark.parametrize("key", sorted(NEVER_AUTHORITY_KEYS))
def test_from_dict_refuses_authority_keys(key: str) -> None:
    doc = {**_manifest().to_dict(), key: "anything"}
    with pytest.raises(DomainSdkError, match="never authority"):
        OperandManifest.from_dict(doc)


def test_authority_key_set_covers_loop_control_authority_fields() -> None:
    assert AUTHORITY_FIELDS <= NEVER_AUTHORITY_KEYS
    assert {"authority", "grant", "token"} <= NEVER_AUTHORITY_KEYS
    assert not NEVER_AUTHORITY_KEYS & set(OperandManifest.__dataclass_fields__)


# ---------------------------------------------------------------------------
# projection port and admission


def test_projection_protocol_is_runtime_checkable_and_pins_its_source() -> None:
    projection = _Projection()
    assert isinstance(projection, OperandProjection)
    assert not isinstance(object(), OperandProjection)
    pin = _pin(version=9)
    manifest = project_operands(projection, pin)
    assert manifest.source == pin


def test_projection_returning_another_source_or_type_is_refused() -> None:
    with pytest.raises(DomainSdkError, match="not the requested"):
        project_operands(_Projection(wrong_source=True), _pin())
    bad = _Projection()
    bad.project_operands = lambda pin: {"not": "a manifest"}  # type: ignore[method-assign]
    with pytest.raises(DomainSdkError, match="must return an OperandManifest"):
        project_operands(bad, _pin())
    invalid = _Projection(_manifest(complete=False))
    with pytest.raises(DomainSdkError, match="state why"):
        project_operands(invalid, _pin())
    with pytest.raises(DomainSdkError, match="version"):
        project_operands(_Projection(), ObservationPin("synthetic", "k", -1, "1" * 64))


def test_incomplete_manifest_holds_admission() -> None:
    proposal = Proceed("apply", "operands ready")
    complete = _manifest().validate()
    proceed = narrow_admission(complete.narrow_control(_control()), proposal)
    assert proceed.outcome == "proceed"

    held_manifest = _manifest(complete=False, incomplete_reason="selector partially filled")
    control = held_manifest.narrow_control(_control())
    assert control.observation_complete is False
    decision = narrow_admission(control, proposal)
    assert decision.outcome == "hold"
    assert decision.reason == "observation-incomplete"


def test_complete_manifest_never_widens_an_incomplete_control_input() -> None:
    control = _manifest().narrow_control(_control(observation_complete=False))
    assert control.observation_complete is False
    assert narrow_admission(control, Proceed("apply", "x")).reason == "observation-incomplete"
    base = _control(remaining_budget=2, retry_count=1)
    narrowed = _manifest().narrow_control(base)
    assert dataclasses.replace(narrowed, observation_complete=True) == base


# ---------------------------------------------------------------------------
# module hygiene


def test_operands_module_is_small_pure_and_imports_only_allowed_siblings() -> None:
    text = OPERANDS_PATH.read_text(encoding="utf-8")
    assert len(text.splitlines()) < 300
    allowed_relative = {(2, "types"), (1, "plan"), (1, "loop_control")}
    stdlib = {"__future__", "math", "re", "collections", "dataclasses", "typing"}
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.ImportFrom):
            if node.level:
                assert (node.level, node.module) in allowed_relative, node.module
            else:
                assert (node.module or "").split(".")[0] in stdlib, node.module
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] in stdlib, alias.name
