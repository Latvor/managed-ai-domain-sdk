"""Native orientation receipts at the public re-cue and model-effect boundaries."""

from dataclasses import replace

import pytest
from test_inquiry import make_binding, turn_fixture
from test_inquiry_wire import fixture

from managed_ai_domain_sdk import DomainSdkError, check_recue, validate_model_effect
from managed_ai_domain_sdk.attention import VerifiedAnchorIssuance, VerifiedOrientation
from managed_ai_domain_sdk.inquiry import VerifiedModelCall
from managed_ai_domain_sdk.types import canonical_json_bytes, sha256_bytes

DIGEST = "d" * 64
PIN = {"sha256": "ab" * 32, "bytes": 42}


def _bodies(*, composed=False, pinned=False):
    cue = {
        "schema": "cluster-orientation-cue/1",
        "cue_digest": DIGEST,
        "entered_clusters": ["one"],
        "entry_sources": {"one": [{"ref": "entry"}]},
        "seam_contract": None,
    }
    receipt = {
        "schema": "orientation-receipt/1",
        "cue_digest": DIGEST,
        "oriented_clusters": ["one"],
        "consulted_sources": ["entry"],
        "prior_defaults_overridden": [],
        "seam_ownership": {},
    }
    if composed:
        cue["entered_clusters"].append("two")
        cue["entry_sources"]["two"] = [{"ref": "Two.md"}]
        cue["seam_contract"] = {
            "participating_clusters": ["one", "two"],
            "requires_seam_ownership": True,
            "conflict_rule": "explicit_precedence_required",
        }
        receipt["oriented_clusters"].append("two")
        receipt["consulted_sources"].append("two.md")
        receipt["seam_ownership"] = {"one": "api", "two": "ui"}
        receipt["seam_precedence"] = ["two", "one"]
    if pinned:
        ref = r".\Docs\Entry.md" if composed else "docs/entry.md"
        cue["entry_sources"]["one"] = [{"ref": ref, **PIN}]
        receipt["consulted_sources"][0] = "docs/entry.md"
        receipt["consulted_source_pins"] = {"docs/entry.md": PIN.copy()}
    return cue, receipt


def _crossing(cue, receipt, **proof_changes):
    prepared, admission, ack = turn_fixture()
    cue_bytes, receipt_bytes = canonical_json_bytes(cue), canonical_json_bytes(receipt)
    cue_ref, receipt_ref = fixture("GraphRefV2"), fixture("GraphRefV2")
    cue_ref["body_digest"] = sha256_bytes(cue_bytes)
    receipt_ref["body_digest"] = sha256_bytes(receipt_bytes)
    prepared["crossing_context_ref"] = cue_ref
    ack["orientation_receipt_ref"] = receipt_ref
    issued = VerifiedAnchorIssuance(prepared, admission, ack, "crossing")
    proof = VerifiedOrientation(cue_ref, receipt_ref, "native", cue_bytes, receipt_bytes, DIGEST)
    return {
        "prepared": prepared,
        "admission": admission,
        "ack": ack,
        "resolve_issuance": lambda p, a: issued,
        "resolve_orientation": lambda c, r: replace(proof, **proof_changes),
    }


@pytest.mark.parametrize("composed", [False, True])
@pytest.mark.parametrize("pinned", [False, True])
def test_native_receipt_with_independent_extensions(composed, pinned):
    check_recue(**_crossing(*_bodies(composed=composed, pinned=pinned)))


@pytest.mark.parametrize(
    "raw, normalized",
    [
        ("./Entry-One", "entry-one"),
        (r"docs\Entry.md", "docs/entry.md"),
        ("  ././Entry  ", "entry"),
        ("./ spaced.md", " spaced.md"),
    ],
)
def test_normalize_only_the_cue_ref(raw, normalized):
    cue, receipt = _bodies()
    cue["entry_sources"]["one"] = [{"ref": raw}]
    receipt["consulted_sources"] = [normalized]
    check_recue(**_crossing(cue, receipt))


@pytest.mark.parametrize("consulted", ["entry-elsewhere/notes", "./entry", "ENTRY"])
def test_consultation_must_match_exactly(consulted):
    cue, receipt = _bodies()
    receipt["consulted_sources"] = [consulted]
    with pytest.raises(DomainSdkError, match="declared entry source omitted"):
        check_recue(**_crossing(cue, receipt))


@pytest.mark.parametrize("metadata", [{"bytes": None}, {"extra": 1}, {"bytes": 41}])
def test_only_non_null_pin_constraints_apply(metadata):
    cue, receipt = _bodies(pinned=True)
    cue["entry_sources"]["one"][0].update(ref="./ spaced.md", bytes=None)
    receipt["consulted_sources"] = [" spaced.md"]
    receipt["consulted_source_pins"] = {" spaced.md": {"sha256": PIN["sha256"], **metadata}}
    check_recue(**_crossing(cue, receipt))


@pytest.mark.parametrize(
    "pins",
    [
        None,
        {"docs/entry.md": {**PIN, "sha256": "cd" * 32}},
        {"docs/entry.md": {**PIN, "bytes": 41}},
        {"docs/entry.md": {"sha256": PIN["sha256"]}},
        {"docs/entry.md": {"bytes": PIN["bytes"]}},
        {"other": PIN},
        {"./docs/entry.md": PIN},
    ],
)
def test_pin_must_match_the_consulted_ref(pins):
    cue, receipt = _bodies(pinned=True)
    if pins is None:
        del receipt["consulted_source_pins"]
    else:
        receipt["consulted_source_pins"] = pins
    with pytest.raises(DomainSdkError, match="declared entry source omitted"):
        check_recue(**_crossing(cue, receipt))


def test_each_cluster_needs_only_one_qualifying_alternative():
    cue, receipt = _bodies(pinned=True)
    cue["entry_sources"]["one"].append({"ref": "guide"})
    check_recue(**_crossing(cue, receipt))
    pins = receipt.pop("consulted_source_pins")
    with pytest.raises(DomainSdkError, match="declared entry source omitted"):
        check_recue(**_crossing(cue, receipt))
    receipt["consulted_sources"] = ["guide"]
    check_recue(**_crossing(cue, receipt))
    receipt["consulted_sources"].insert(0, "docs/entry.md")
    pins["docs/entry.md"]["bytes"] = 41
    receipt["consulted_source_pins"] = pins
    check_recue(**_crossing(cue, receipt))


def test_each_entered_cluster_requires_its_own_consultation():
    cue, receipt = _bodies(composed=True)
    receipt["consulted_sources"] = ["entry"]
    with pytest.raises(DomainSdkError, match="declared entry source omitted"):
        check_recue(**_crossing(cue, receipt))


def test_seam_precedence_trims_items_and_ignores_blanks():
    cue, receipt = _bodies(composed=True)
    receipt["seam_precedence"] = [" two ", " ", "one"]
    check_recue(**_crossing(cue, receipt))


@pytest.mark.parametrize(
    "order", [None, ["one"], ["one", "one"], ["one", "two", "two"], ["one", "three"]]
)
def test_precedence_must_cover_each_participant_once(order):
    cue, receipt = _bodies(composed=True)
    if order is None:
        del receipt["seam_precedence"]
    else:
        receipt["seam_precedence"] = order
    with pytest.raises(DomainSdkError, match="seam precedence missing"):
        check_recue(**_crossing(cue, receipt))


def test_unknown_seam_rule_is_refused_even_without_required_owners():
    cue, receipt = _bodies(composed=True)
    cue["seam_contract"].update(conflict_rule="unknown", requires_seam_ownership=False)
    with pytest.raises(DomainSdkError, match="unknown seam conflict_rule"):
        check_recue(**_crossing(cue, receipt))


@pytest.mark.parametrize(
    "change, reason",
    [
        ({"oriented_clusters": ["one"]}, "crossed clusters omitted"),
        ({"seam_ownership": []}, "invalid seam ownership"),
        ({"seam_ownership": {"one": "api"}}, "seam owner missing"),
        ({"seam_ownership": {"one": "api", "two": " "}}, "seam owner missing"),
    ],
)
def test_cluster_and_owner_checks_precede_seam_order(change, reason):
    cue, receipt = _bodies(composed=True)
    del receipt["seam_precedence"]
    receipt.update(change)
    with pytest.raises(DomainSdkError, match=reason):
        check_recue(**_crossing(cue, receipt))


@pytest.mark.parametrize("key", list(_bodies()[1]))
def test_each_base_key_is_required(key):
    cue, receipt = _bodies(composed=True, pinned=True)
    del receipt[key]
    reason = (
        "wrong native receipt or cue"
        if key in ("schema", "cue_digest")
        else "not the native receipt"
    )
    with pytest.raises(DomainSdkError, match=reason):
        check_recue(**_crossing(cue, receipt))


@pytest.mark.parametrize(
    "change, reason",
    [
        ({"foreign": True}, "not the native receipt"),
        ({"schema": "orientation-receipt/2"}, "wrong native receipt or cue"),
        ({"cue_digest": "e" * 64}, "wrong native receipt or cue"),
    ],
)
def test_foreign_receipt_fields_and_wrong_cue(change, reason):
    cue, receipt = _bodies()
    receipt.update(change)
    with pytest.raises(DomainSdkError, match=reason):
        check_recue(**_crossing(cue, receipt))


@pytest.mark.parametrize(
    "change",
    [
        {"seam_precedence": []},
        {"seam_precedence": None},
        {"seam_precedence": "one"},
        {"seam_precedence": ["one", 2]},
        {"consulted_source_pins": {}},
        {"consulted_source_pins": None},
        {"consulted_source_pins": ["entry"]},
        {"consulted_source_pins": {"entry": "bad"}},
    ],
)
def test_malformed_extensions(change):
    cue, receipt = _bodies()
    receipt.update(change)
    with pytest.raises(DomainSdkError, match="invalid native receipt field"):
        check_recue(**_crossing(cue, receipt))


@pytest.mark.parametrize("field", ["cue_bytes", "receipt_bytes"])
def test_substituted_bytes_fail_before_parsing(field):
    cue, receipt = _bodies(composed=True, pinned=True)
    with pytest.raises(DomainSdkError, match="orientation bytes mismatch"):
        check_recue(**_crossing(cue, receipt, **{field: b"{}"}))


def test_model_effect_checks_the_original_pinned_crossing():
    cue, receipt = _bodies(composed=True, pinned=True)

    def validate():
        crossing = _crossing(cue, receipt)
        prepared = crossing["prepared"]
        binding, _ = make_binding(prepared["basis"])
        effect = fixture("ToolEffect")
        effect.update(basis=prepared["basis"], fence=prepared["fence"])
        effect["native_call"]["tool_call_id"] = "effect-call"
        call = VerifiedModelCall(
            effect["native_call"],
            effect,
            prepared,
            crossing["ack"],
            binding.record.ack["binding_ref"],
        )
        validate_model_effect(
            effect, **crossing, verified_call=call, binding=binding, resolve_call=lambda c, b: call
        )

    validate()
    receipt["consulted_source_pins"]["docs/entry.md"]["bytes"] = 41
    with pytest.raises(DomainSdkError, match="declared entry source omitted"):
        validate()
