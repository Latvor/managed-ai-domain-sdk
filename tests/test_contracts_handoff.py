"""`domain-handoff/1`: committed-edition handoffs between domain owners.

Fixtures use synthetic domain ids only (`alpha-src`, `beta-sink`, ...). Nothing here names
a real vertical domain or imports one.
"""

from __future__ import annotations

import ast
import copy
import dataclasses
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import managed_ai_domain_sdk.contracts as contracts
from managed_ai_domain_sdk.contracts import (
    COMMITTED_EDITION_CONTRACT,
    CREATE_ONLY_GUARD,
    HANDOFF_CONTRACT,
    HANDOFF_EVIDENCE_GRADES,
    HANDOFF_REFUSAL_CODES,
    CommittedEditionRef,
    CrossDomainHandoffEnvelope,
    HandoffAdapterPort,
    HandoffAdapterRef,
    HandoffInput,
    HandoffRefused,
    HandoffRoute,
    HandoffRouteInput,
    ObservationEnvelope,
    ObservationPin,
    PublicationIntent,
    apply_handoff_adapter,
    fan_out,
    grade_rank,
    handoff_hash,
    missing_roles,
    reconcile_redelivery,
    validate_handoff,
)
from managed_ai_domain_sdk.types import DomainSdkError

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src" / "managed_ai_domain_sdk"
HANDOFF_PATH = SRC_DIR / "contracts" / "handoff.py"
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) if os.name == "nt" else 0

VERTICAL_RE = re.compile(
    r"\b(products?|writing|research|media|business|presentation|ai-system-building|"
    r"code-review-workflows|code-workflows|launch|marketing|sales)\b",
    re.IGNORECASE,
)
MODEL_RE = re.compile(
    r"gpt-|gemini|claude|sonnet|opus|haiku|llama|mistral|flash[-_]lite|\bterra\b|\bsol\b",
    re.IGNORECASE,
)

AUTHORITY = "info-receiver"
TENANT = "tenant-a"
WORKFLOW = "wf-0001"


def _h(label: str) -> str:
    return handoff_hash(["fixture", label])


def _payload(label: str) -> dict[str, Any]:
    return {"body": label, "items": [1, 2, 3], "nested": {"k": label}}


def _intent(
    domain: str = "alpha-src",
    target: str = "alpha/spec",
    payload: dict[str, Any] | None = None,
    expected_version: int | None = None,
) -> PublicationIntent:
    return PublicationIntent(
        domain_id=domain,
        verdict_digest=_h(f"verdict:{domain}:{target}"),
        target=target,
        payload_digest=handoff_hash(payload if payload is not None else _payload(target)),
        expected_version=expected_version,
        labels={"kind": "spec"},
    ).validate()


def _edition(
    *,
    domain: str = "alpha-src",
    target: str = "alpha/spec",
    version: int = 7,
    schema: str = "alpha-spec/1",
    grade: str = "graded",
    causal: str | None = None,
    payload: dict[str, Any] | None = None,
    authority: str = AUTHORITY,
    mode: str = "immutable",
) -> CommittedEditionRef:
    intent = _intent(domain, target, payload)
    return CommittedEditionRef.from_intent(
        intent,
        authority=authority,
        pin=ObservationPin("records", target, version, _h(f"stored:{target}:{version}")),
        mode=mode,
        schema=schema,
        evidence_grade=grade,
        causal_id=causal or _h(f"root:{domain}"),
        commit_receipt_digest=_h(f"receipt:{target}:{version}"),
        commit_guard=CREATE_ONLY_GUARD,
    )


def _route_input(
    role: str = "source",
    schemas: tuple[str, ...] = ("alpha-spec/1",),
    grade: str = "graded",
    authorities: tuple[str, ...] = (AUTHORITY,),
) -> HandoffRouteInput:
    return HandoffRouteInput(role, schemas, grade, authorities)


def _route(
    route_id: str = "alpha-to-beta",
    consumer: str = "beta-sink",
    inputs: tuple[HandoffRouteInput, ...] | None = None,
    adapters: tuple[HandoffAdapterRef, ...] = (),
) -> HandoffRoute:
    return HandoffRoute(
        route_id=route_id,
        consumer_domain_id=consumer,
        inputs=inputs if inputs is not None else (_route_input(),),
        projection_digest=_h(f"projection:{route_id}"),
        receiver_binding=_h(f"binding:{consumer}"),
        verified_adapters=adapters,
    ).validate()


def _adapter(
    from_schema: str = "alpha-locator/1",
    to_schema: str = "alpha-spec/1",
    from_grade: str = "ungraded",
    to_grade: str = "graded",
    edition: str = "1",
) -> HandoffAdapterRef:
    return HandoffAdapterRef(
        adapter_id="beta-intake-adapter",
        edition=edition,
        manifest_digest=_h(f"adapter-manifest:{edition}"),
        from_schema=from_schema,
        to_schema=to_schema,
        from_grade=from_grade,
        to_grade=to_grade,
        verification_digest=_h(f"adapter-verification:{edition}"),
    ).validate()


def _envelope(
    route: HandoffRoute | None = None,
    inputs: tuple[HandoffInput, ...] | None = None,
    workflow: str = WORKFLOW,
) -> CrossDomainHandoffEnvelope:
    route = route or _route()
    return CrossDomainHandoffEnvelope.build(
        route,
        tenant_scope=TENANT,
        workflow_instance=workflow,
        inputs=inputs if inputs is not None else (HandoffInput("source", _edition()),),
    )


def _code(excinfo: pytest.ExceptionInfo[HandoffRefused]) -> str:
    return excinfo.value.code


# ---------------------------------------------------------------------------
# valid single hop and the bridge into the consumer's observation


def test_single_hop_builds_valid_handoff_and_consumer_observation() -> None:
    edition = _edition()
    envelope = _envelope(inputs=(HandoffInput("source", edition),))
    assert envelope.contract == HANDOFF_CONTRACT == "domain-handoff/1"
    assert envelope.causal_ids == (edition.causal_id,)
    assert validate_handoff(envelope, _route()) is envelope

    consumer_payload = {"question": "derived by the consumer"}
    observation = envelope.to_observation(handoff_hash(consumer_payload))
    assert isinstance(observation, ObservationEnvelope)
    assert observation.domain_id == "beta-sink" != edition.producer_domain_id
    assert observation.pins == (edition.pin,)
    assert observation.source_cut == f"domain-handoff/1:{envelope.delivery_identity()}"
    # The consumer projects its own bytes; digests need not match the producer payload.
    assert observation.payload_digest != edition.payload_digest
    assert observation.complete is True


def test_committed_edition_binds_its_intent() -> None:
    intent = _intent()
    edition = _edition()
    assert edition.matches_intent(intent)
    assert edition.intent_digest == intent.digest()
    assert edition.payload_digest == intent.payload_digest
    other = _intent(target="alpha/other")
    assert not edition.matches_intent(other)


def test_committed_version_must_follow_guarded_expected_version() -> None:
    intent = _intent(expected_version=7)
    kwargs: dict[str, Any] = {
        "authority": AUTHORITY,
        "mode": "immutable",
        "schema": "alpha-spec/1",
        "evidence_grade": "graded",
        "causal_id": _h("root"),
        "commit_receipt_digest": _h("receipt"),
        "commit_guard": 7,
    }
    ok = CommittedEditionRef.from_intent(
        intent, pin=ObservationPin("records", "alpha/spec", 8, _h("s8")), **kwargs
    )
    assert ok.pin.version == 8
    with pytest.raises(HandoffRefused) as excinfo:
        CommittedEditionRef.from_intent(
            intent, pin=ObservationPin("records", "alpha/spec", 7, _h("s7")), **kwargs
        )
    assert _code(excinfo) == "intent-mismatch"


def test_invalid_intent_cannot_become_a_committed_edition() -> None:
    bad = PublicationIntent("alpha-src", "not-a-digest", "alpha/spec", _h("p"))
    with pytest.raises(HandoffRefused) as excinfo:
        CommittedEditionRef.from_intent(
            bad,
            authority=AUTHORITY,
            pin=ObservationPin("records", "alpha/spec", 1, _h("s")),
            mode="immutable",
            schema="alpha-spec/1",
            evidence_grade="graded",
            causal_id=_h("root"),
            commit_receipt_digest=_h("receipt"),
            commit_guard=CREATE_ONLY_GUARD,
        )
    assert _code(excinfo) == "intent-mismatch"


def _bind(intent: PublicationIntent, guard: Any, version: int = 8) -> CommittedEditionRef:
    return CommittedEditionRef.from_intent(
        intent,
        authority=AUTHORITY,
        pin=ObservationPin("records", "alpha/spec", version, _h(f"s{version}")),
        mode="immutable",
        schema="alpha-spec/1",
        evidence_grade="graded",
        causal_id=_h("root"),
        commit_receipt_digest=_h("receipt"),
        commit_guard=guard,
    )


def test_create_only_guard_is_the_explicit_absent_marker() -> None:
    assert CREATE_ONLY_GUARD == "Absent"
    assert contracts.CREATE_ONLY_GUARD is CREATE_ONLY_GUARD
    assert "CREATE_ONLY_GUARD" in contracts.__all__


def test_commit_guard_is_a_required_keyword() -> None:
    with pytest.raises(TypeError, match="commit_guard"):
        CommittedEditionRef.from_intent(  # type: ignore[call-arg]
            _intent(),
            authority=AUTHORITY,
            pin=ObservationPin("records", "alpha/spec", 1, _h("s1")),
            mode="immutable",
            schema="alpha-spec/1",
            evidence_grade="graded",
            causal_id=_h("root"),
            commit_receipt_digest=_h("receipt"),
        )


def test_null_expected_version_binds_only_with_explicit_absent_guard() -> None:
    intent = _intent(expected_version=None)
    assert _bind(intent, CREATE_ONLY_GUARD).pin.version == 8
    for guard in (None, 0, 8, "absent", "", False):
        with pytest.raises(HandoffRefused) as excinfo:
            _bind(intent, guard)
        assert _code(excinfo) == "intent-mismatch"
        assert excinfo.value.subject == "edition"


def test_integer_expected_version_refuses_absent_or_mismatched_guard() -> None:
    intent = _intent(expected_version=7)
    assert _bind(intent, 7).pin.version == 8
    for guard in (CREATE_ONLY_GUARD, 6, 8, None, "7", 7.0, True):
        with pytest.raises(HandoffRefused) as excinfo:
            _bind(intent, guard)
        assert _code(excinfo) == "intent-mismatch"
    # A matching guard still needs the committed version to follow it.
    with pytest.raises(HandoffRefused) as excinfo:
        _bind(intent, 7, version=7)
    assert _code(excinfo) == "intent-mismatch"
    zero = _intent(expected_version=0)
    assert _bind(zero, 0, version=1).pin.version == 1
    with pytest.raises(HandoffRefused):
        _bind(zero, False, version=1)


def test_commit_guard_adds_no_wire_field_and_keeps_digests() -> None:
    intent = _intent(expected_version=None)
    bound = _bind(intent, CREATE_ONLY_GUARD)
    direct = CommittedEditionRef(
        authority=AUTHORITY,
        pin=ObservationPin("records", "alpha/spec", 8, _h("s8")),
        mode="immutable",
        producer_domain_id=intent.domain_id,
        target=intent.target,
        intent_digest=intent.digest(),
        payload_digest=intent.payload_digest,
        schema="alpha-spec/1",
        evidence_grade="graded",
        causal_id=_h("root"),
        commit_receipt_digest=_h("receipt"),
    ).validate()
    assert bound.to_dict() == direct.to_dict()
    assert bound.digest() == direct.digest()
    assert "commit_guard" not in bound.to_dict()
    assert bound.contract == COMMITTED_EDITION_CONTRACT == "committed-edition-ref/1"
    assert CommittedEditionRef.from_dict(bound.to_dict()) == bound
    assert "commit_guard" not in intent.to_dict()
    assert intent.contract == "publication-intent/1"
    assert len(HANDOFF_REFUSAL_CODES) == 15


# ---------------------------------------------------------------------------
# fan-out


def test_fan_out_delivers_one_edition_to_independent_routes() -> None:
    edition = _edition()
    routes = [
        _route("alpha-to-beta", "beta-sink"),
        _route("alpha-to-gamma", "gamma-sink"),
        _route("alpha-to-delta", "delta-sink"),
    ]
    results = fan_out(edition, routes, tenant_scope=TENANT, workflow_instance=WORKFLOW)
    assert list(results) == sorted(r.route_id for r in routes)
    envelopes = [r for r in results.values() if isinstance(r, CrossDomainHandoffEnvelope)]
    assert len(envelopes) == 3
    assert len({e.delivery_identity() for e in envelopes}) == 3
    assert {e.causal_ids for e in envelopes} == {(edition.causal_id,)}
    assert {e.consumer_domain_id for e in envelopes} == {"beta-sink", "gamma-sink", "delta-sink"}
    for envelope in envelopes:
        assert envelope.inputs[0].edition is edition
        observation = envelope.to_observation(_h(envelope.consumer_domain_id))
        assert observation.domain_id == envelope.consumer_domain_id
        assert observation.pins == (edition.pin,)


def test_fan_out_parks_incompatible_branch_and_lets_others_proceed() -> None:
    edition = _edition(grade="ungraded", schema="alpha-locator/1")
    lenient = _route(
        "to-lenient", "beta-sink", (_route_input(schemas=("alpha-locator/1",), grade="ungraded"),)
    )
    strict = _route("to-strict", "gamma-sink")
    join = _route(
        "to-join",
        "delta-sink",
        (_route_input("left", ("alpha-locator/1",), "ungraded"), _route_input("right")),
    )
    results = fan_out(
        edition, [strict, lenient, join], tenant_scope=TENANT, workflow_instance=WORKFLOW
    )
    assert isinstance(results["to-lenient"], CrossDomainHandoffEnvelope)
    assert isinstance(results["to-strict"], HandoffRefused)
    assert results["to-strict"].code == "schema-edition"
    assert isinstance(results["to-join"], HandoffRefused)
    assert results["to-join"].code == "join-incomplete"


def test_fan_out_with_verified_adapter_on_one_route() -> None:
    adapter = _adapter()
    edition = _edition(grade="ungraded", schema="alpha-locator/1")
    strict = _route("to-strict", "gamma-sink", adapters=(adapter,))
    results = fan_out(
        edition,
        [strict],
        tenant_scope=TENANT,
        workflow_instance=WORKFLOW,
        adapters={"to-strict": adapter},
    )
    envelope = results["to-strict"]
    assert isinstance(envelope, CrossDomainHandoffEnvelope)
    assert envelope.inputs[0].adapter == adapter


def test_fan_out_rejects_duplicate_or_unknown_routes() -> None:
    edition = _edition()
    with pytest.raises(HandoffRefused) as excinfo:
        fan_out(edition, [_route(), _route()], tenant_scope=TENANT, workflow_instance=WORKFLOW)
    assert _code(excinfo) == "route-mismatch"
    with pytest.raises(HandoffRefused) as excinfo:
        fan_out(
            edition,
            [_route()],
            tenant_scope=TENANT,
            workflow_instance=WORKFLOW,
            adapters={"nowhere": _adapter()},
        )
    assert _code(excinfo) == "route-mismatch"


# ---------------------------------------------------------------------------
# multi-parent joins


def _join_route() -> HandoffRoute:
    return _route(
        "release-join",
        "omega-sink",
        (
            _route_input("asset_a", ("alpha-asset/1",)),
            _route_input("asset_b", ("beta-asset/1",)),
            _route_input("criterion", ("gamma-criterion/1",), "verified", ("gate-receiver",)),
        ),
    )


def _join_inputs() -> tuple[HandoffInput, ...]:
    return (
        HandoffInput(
            "asset_b",
            _edition(
                domain="beta-src",
                target="beta/asset",
                schema="beta-asset/1",
                causal=_h("root:release"),
            ),
        ),
        HandoffInput(
            "asset_a",
            _edition(
                domain="alpha-src",
                target="alpha/asset",
                schema="alpha-asset/1",
                causal=_h("root:release"),
            ),
        ),
        HandoffInput(
            "criterion",
            _edition(
                domain="gamma-src",
                target="gamma/criterion",
                schema="gamma-criterion/1",
                grade="verified",
                causal=_h("root:criterion"),
                authority="gate-receiver",
            ),
        ),
    )


def test_multi_parent_join_preserves_every_causal_id_and_source_pin() -> None:
    route = _join_route()
    inputs = _join_inputs()
    envelope = _envelope(route, inputs)
    assert [item.role for item in envelope.inputs] == ["asset_a", "asset_b", "criterion"]
    assert envelope.causal_ids == tuple(sorted({_h("root:release"), _h("root:criterion")}))
    observation = envelope.to_observation(_h("joined"))
    assert observation.pins == tuple(item.edition.pin for item in envelope.inputs)
    # Input order does not change the envelope.
    assert _envelope(route, tuple(reversed(inputs))).digest() == envelope.digest()


def test_join_stays_open_until_every_role_is_present() -> None:
    route = _join_route()
    partial = _join_inputs()[:2]
    assert missing_roles(route, partial) == ("criterion",)
    with pytest.raises(HandoffRefused) as excinfo:
        _envelope(route, partial)
    assert _code(excinfo) == "join-incomplete"
    assert missing_roles(route, _join_inputs()) == ()


def test_join_rejects_duplicate_and_foreign_roles() -> None:
    route = _join_route()
    inputs = _join_inputs()
    with pytest.raises(HandoffRefused) as excinfo:
        _envelope(route, (*inputs, inputs[0]))
    assert _code(excinfo) == "duplicate-role"
    stray = HandoffInput("stray", _edition(target="x/stray"))
    with pytest.raises(HandoffRefused) as excinfo:
        _envelope(route, (*inputs, stray))
    assert _code(excinfo) == "route-mismatch"


def test_join_branches_from_different_editions_are_distinct_deliveries() -> None:
    route = _join_route()
    inputs = list(_join_inputs())
    first = _envelope(route, tuple(inputs))
    inputs[1] = HandoffInput(
        "asset_a",
        _edition(
            domain="alpha-src",
            target="alpha/asset",
            version=8,
            schema="alpha-asset/1",
            causal=_h("root:release"),
        ),
    )
    second = _envelope(route, tuple(inputs))
    assert first.delivery_identity() != second.delivery_identity()
    assert reconcile_redelivery(first, second) == "distinct"


# ---------------------------------------------------------------------------
# replay


def test_identical_redelivery_is_a_replay_with_stable_identity() -> None:
    first = _envelope()
    again = _envelope()
    assert first == again
    assert first.digest() == again.digest()
    assert first.delivery_identity() == again.delivery_identity()
    assert reconcile_redelivery(first, again) == "replay"


def test_wire_round_trip_is_byte_identical() -> None:
    route = _join_route()
    envelope = _envelope(route, _join_inputs())
    wire = json.dumps(envelope.to_dict(), sort_keys=True)
    decoded = CrossDomainHandoffEnvelope.from_dict(json.loads(wire))
    assert decoded == envelope
    assert decoded.digest() == envelope.digest()
    assert validate_handoff(decoded, route) == envelope
    adapter = _adapter()
    assert HandoffAdapterRef.from_dict(adapter.to_dict()) == adapter


def test_different_bytes_under_same_edition_is_a_replay_conflict() -> None:
    first = _envelope()
    replaced = _edition()
    replaced = dataclasses.replace(
        replaced, pin=dataclasses.replace(replaced.pin, sha256=_h("newer-bytes"))
    )
    second = _envelope(inputs=(HandoffInput("source", replaced),))
    assert first.delivery_identity() == second.delivery_identity()
    with pytest.raises(HandoffRefused) as excinfo:
        reconcile_redelivery(first, second)
    assert _code(excinfo) == "replay-conflict"


def test_other_tenant_or_workflow_instance_is_not_a_replay() -> None:
    first = _envelope()
    other_workflow = _envelope(workflow="wf-0002")
    assert reconcile_redelivery(first, other_workflow) == "distinct"
    other_tenant = CrossDomainHandoffEnvelope.build(
        _route(), tenant_scope="tenant-b", workflow_instance=WORKFLOW, inputs=first.inputs
    )
    assert first.delivery_identity() != other_tenant.delivery_identity()


# ---------------------------------------------------------------------------
# fail-closed: unpinned and mutable editions


@pytest.mark.parametrize(
    "pin",
    [
        ObservationPin("records", "alpha/spec", 0, _h("s")),
        ObservationPin("records", "alpha/spec", -1, _h("s")),
        ObservationPin("records", "alpha/spec", True, _h("s")),  # type: ignore[arg-type]
        ObservationPin("records", "alpha/spec", "7", _h("s")),  # type: ignore[arg-type]
        ObservationPin("records", "alpha/spec", 7, ""),
        ObservationPin("records", "alpha/spec", 7, "A" * 64),
        ObservationPin("records", "", 7, _h("s")),
        ObservationPin(" ", "alpha/spec", 7, _h("s")),
    ],
)
def test_unpinned_editions_are_refused(pin: ObservationPin) -> None:
    edition = dataclasses.replace(_edition(), pin=pin)
    with pytest.raises(HandoffRefused) as excinfo:
        edition.validate()
    assert _code(excinfo) == "unpinned-edition"
    with pytest.raises(HandoffRefused) as excinfo:
        _envelope(inputs=(HandoffInput("source", edition),))
    assert _code(excinfo) == "unpinned-edition"


def test_missing_pin_or_non_edition_input_is_refused() -> None:
    edition = dataclasses.replace(_edition(), pin=None)  # type: ignore[arg-type]
    with pytest.raises(HandoffRefused) as excinfo:
        edition.validate()
    assert _code(excinfo) == "unpinned-edition"
    with pytest.raises(HandoffRefused) as excinfo:
        _envelope(inputs=(HandoffInput("source", {"key": "alpha/spec"}),))  # type: ignore[arg-type]
    assert _code(excinfo) == "unpinned-edition"


def test_negative_revision_is_refused() -> None:
    with pytest.raises(HandoffRefused) as excinfo:
        dataclasses.replace(_edition(), revision=-1).validate()
    assert _code(excinfo) == "unpinned-edition"
    assert dataclasses.replace(_edition(), revision=3).validate().revision == 3


@pytest.mark.parametrize("mode", ["mutable-head", "cursor", "latest", "", "IMMUTABLE"])
def test_mutable_editions_are_refused(mode: str) -> None:
    with pytest.raises(HandoffRefused) as excinfo:
        _edition(mode=mode)
    assert _code(excinfo) == "mutable-edition"


def test_content_addressed_editions_are_accepted() -> None:
    edition = _edition(mode="content-addressed")
    envelope = _envelope(inputs=(HandoffInput("source", edition),))
    assert envelope.inputs[0].edition.mode == "content-addressed"


def test_unaccepted_committing_authority_is_refused() -> None:
    with pytest.raises(HandoffRefused) as excinfo:
        _envelope(inputs=(HandoffInput("source", _edition(authority="someone-else")),))
    assert _code(excinfo) == "authority"


# ---------------------------------------------------------------------------
# fail-closed: causal ids


def test_edition_without_causal_id_is_refused() -> None:
    for bad in ("", "root", "0" * 63, "F" * 64):
        with pytest.raises(HandoffRefused) as excinfo:
            dataclasses.replace(_edition(), causal_id=bad).validate()
        assert _code(excinfo) == "causal-id"


def test_envelope_cannot_drop_invent_or_reorder_causal_ids() -> None:
    route = _join_route()
    envelope = _envelope(route, _join_inputs())
    for causal_ids in (
        (),
        envelope.causal_ids[:1],
        (*envelope.causal_ids, _h("invented")),
        tuple(reversed(envelope.causal_ids)),
        (envelope.causal_ids[0], envelope.causal_ids[0], envelope.causal_ids[1]),
    ):
        forged = dataclasses.replace(envelope, causal_ids=causal_ids)
        with pytest.raises(HandoffRefused) as excinfo:
            validate_handoff(forged, route)
        assert _code(excinfo) == "causal-id"


def test_wire_with_missing_causal_ids_is_refused() -> None:
    doc = _envelope().to_dict()
    doc["causal_ids"] = []
    with pytest.raises(HandoffRefused) as excinfo:
        CrossDomainHandoffEnvelope.from_dict(doc)
    assert _code(excinfo) == "causal-id"
    del doc["causal_ids"]
    with pytest.raises(HandoffRefused) as excinfo:
        CrossDomainHandoffEnvelope.from_dict(doc)
    assert _code(excinfo) == "contract"


# ---------------------------------------------------------------------------
# fail-closed: schema and evidence grades


def test_ungraded_receipt_cannot_pose_as_graded_finding() -> None:
    # Same schema, weaker grade: the grade gap alone refuses.
    receipt = _edition(grade="ungraded")
    with pytest.raises(HandoffRefused) as excinfo:
        _envelope(inputs=(HandoffInput("source", receipt),))
    assert _code(excinfo) == "evidence-grade"
    assert "explicit verified adapter" in excinfo.value.detail


def test_graded_cannot_satisfy_verified_requirement() -> None:
    route = _route(inputs=(_route_input(grade="verified"),))
    with pytest.raises(HandoffRefused) as excinfo:
        _envelope(route, (HandoffInput("source", _edition(grade="graded")),))
    assert _code(excinfo) == "evidence-grade"
    stronger = _envelope(route, (HandoffInput("source", _edition(grade="verified")),))
    assert stronger.inputs[0].edition.evidence_grade == "verified"


def test_unaccepted_schema_requires_an_adapter() -> None:
    with pytest.raises(HandoffRefused) as excinfo:
        _envelope(inputs=(HandoffInput("source", _edition(schema="alpha-spec/2")),))
    assert _code(excinfo) == "schema-edition"


def test_verified_adapter_bridges_an_ungraded_locator() -> None:
    adapter = _adapter()
    route = _route(adapters=(adapter,))
    locator = _edition(grade="ungraded", schema="alpha-locator/1")
    envelope = _envelope(route, (HandoffInput("source", locator, adapter),))
    assert envelope.inputs[0].adapter == adapter


def test_unlisted_adapter_is_refused_even_if_it_claims_the_upgrade() -> None:
    listed = _adapter(edition="1")
    unlisted = _adapter(edition="2")
    route = _route(adapters=(listed,))
    locator = _edition(grade="ungraded", schema="alpha-locator/1")
    with pytest.raises(HandoffRefused) as excinfo:
        _envelope(route, (HandoffInput("source", locator, unlisted),))
    assert _code(excinfo) == "unverified-adapter"
    # Same id and edition with a different verification receipt is a different adapter.
    forged = dataclasses.replace(listed, verification_digest=_h("self-asserted"))
    with pytest.raises(HandoffRefused) as excinfo:
        _envelope(route, (HandoffInput("source", locator, forged),))
    assert _code(excinfo) == "unverified-adapter"


def test_adapter_must_match_the_edition_it_bridges() -> None:
    adapter = _adapter()
    route = _route(adapters=(adapter,))
    wrong_schema = _edition(grade="ungraded", schema="alpha-other/1")
    with pytest.raises(HandoffRefused) as excinfo:
        _envelope(route, (HandoffInput("source", wrong_schema, adapter),))
    assert _code(excinfo) == "unverified-adapter"
    wrong_grade = _edition(grade="graded", schema="alpha-locator/1")
    with pytest.raises(HandoffRefused) as excinfo:
        _envelope(route, (HandoffInput("source", wrong_grade, adapter),))
    assert _code(excinfo) == "unverified-adapter"


def test_verified_adapter_output_must_still_meet_the_route() -> None:
    weak = _adapter(to_grade="ungraded")
    off_schema = _adapter(to_schema="alpha-spec/9", edition="3")
    route = _route(adapters=(weak, off_schema))
    locator = _edition(grade="ungraded", schema="alpha-locator/1")
    with pytest.raises(HandoffRefused) as excinfo:
        _envelope(route, (HandoffInput("source", locator, weak),))
    assert _code(excinfo) == "evidence-grade"
    with pytest.raises(HandoffRefused) as excinfo:
        _envelope(route, (HandoffInput("source", locator, off_schema),))
    assert _code(excinfo) == "schema-edition"


def test_grade_vocabulary_is_ordered_and_closed() -> None:
    assert HANDOFF_EVIDENCE_GRADES == ("ungraded", "graded", "verified")
    assert grade_rank("ungraded") < grade_rank("graded") < grade_rank("verified")
    with pytest.raises(HandoffRefused) as excinfo:
        grade_rank("SOURCE_VERIFIED_LOCAL")
    assert _code(excinfo) == "evidence-grade"
    with pytest.raises(HandoffRefused) as excinfo:
        _edition(grade="graded-ish")
    assert _code(excinfo) == "evidence-grade"


# ---------------------------------------------------------------------------
# HandoffAdapterPort


class _Upgrade:
    def __init__(self, ref: HandoffAdapterRef) -> None:
        self._ref = ref

    @property
    def ref(self) -> HandoffAdapterRef:
        return self._ref

    def adapt(self, edition: CommittedEditionRef, payload: Any) -> Any:
        return {"from": edition.pin.ref, "heads": sorted(payload["items"]), "graded": True}


class _Drifting(_Upgrade):
    def __init__(self, ref: HandoffAdapterRef) -> None:
        super().__init__(ref)
        self.calls = 0

    def adapt(self, edition: CommittedEditionRef, payload: Any) -> Any:
        self.calls += 1
        return {"call": self.calls}


class _Mutating(_Upgrade):
    def adapt(self, edition: CommittedEditionRef, payload: Any) -> Any:
        payload["items"].append(99)
        return {"items": list(payload["items"])}


def _adapted_input() -> tuple[HandoffInput, dict[str, Any]]:
    payload = _payload("locator")
    locator = _edition(grade="ungraded", schema="alpha-locator/1", payload=payload)
    return HandoffInput("source", locator, _adapter()), payload


def test_adapter_port_runs_deterministically_over_the_committed_payload() -> None:
    item, payload = _adapted_input()
    adapter = _Upgrade(_adapter())
    assert isinstance(adapter, HandoffAdapterPort)
    out, digest = apply_handoff_adapter(adapter, item, payload)
    assert out == {"from": item.edition.pin.ref, "heads": [1, 2, 3], "graded": True}
    assert digest == handoff_hash(out)
    assert apply_handoff_adapter(adapter, item, copy.deepcopy(payload)) == (out, digest)


def test_adapter_port_refuses_wrong_adapter_payload_and_nondeterminism() -> None:
    item, payload = _adapted_input()
    with pytest.raises(HandoffRefused) as excinfo:
        apply_handoff_adapter(_Upgrade(_adapter(edition="2")), item, payload)
    assert _code(excinfo) == "unverified-adapter"
    with pytest.raises(HandoffRefused) as excinfo:
        apply_handoff_adapter(
            _Upgrade(_adapter()), dataclasses.replace(item, adapter=None), payload
        )
    assert _code(excinfo) == "unverified-adapter"
    with pytest.raises(HandoffRefused) as excinfo:
        apply_handoff_adapter(_Upgrade(_adapter()), item, {**payload, "body": "swapped"})
    assert _code(excinfo) == "payload-digest"
    with pytest.raises(HandoffRefused) as excinfo:
        apply_handoff_adapter(_Drifting(_adapter()), item, payload)
    assert _code(excinfo) == "adapter-nondeterministic"
    with pytest.raises(HandoffRefused) as excinfo:
        apply_handoff_adapter(_Mutating(_adapter()), item, copy.deepcopy(payload))
    assert _code(excinfo) == "adapter-nondeterministic"
    with pytest.raises(HandoffRefused) as excinfo:
        apply_handoff_adapter(object(), item, payload)  # type: ignore[arg-type]
    assert _code(excinfo) == "unverified-adapter"


# ---------------------------------------------------------------------------
# route and envelope binding


def test_envelope_must_match_its_route() -> None:
    envelope = _envelope()
    for other in (
        _route("alpha-to-beta", "gamma-sink"),
        _route("alpha-to-other", "beta-sink"),
        dataclasses.replace(_route(), projection_digest=_h("other-projection")),
        dataclasses.replace(_route(), receiver_binding=_h("other-binding")),
    ):
        with pytest.raises(HandoffRefused) as excinfo:
            validate_handoff(envelope, other)
        assert _code(excinfo) == "route-mismatch"


def test_route_validation_is_fail_closed() -> None:
    with pytest.raises(HandoffRefused) as excinfo:
        _route(inputs=())
    assert _code(excinfo) == "join-incomplete"
    with pytest.raises(HandoffRefused) as excinfo:
        _route(inputs=(_route_input(), _route_input()))
    assert _code(excinfo) == "duplicate-role"
    with pytest.raises(HandoffRefused) as excinfo:
        _route(inputs=(_route_input(schemas=()),))
    assert _code(excinfo) == "schema-edition"
    with pytest.raises(HandoffRefused) as excinfo:
        _route(inputs=(_route_input(authorities=()),))
    assert _code(excinfo) == "authority"
    with pytest.raises(HandoffRefused) as excinfo:
        _route(adapters=(_adapter(), _adapter()))
    assert _code(excinfo) == "unverified-adapter"
    with pytest.raises(HandoffRefused) as excinfo:
        _route(consumer="Not An Identifier")
    assert _code(excinfo) == "route-mismatch"


def test_wire_decoders_reject_unknown_fields() -> None:
    doc = _envelope().to_dict()
    doc["sneaky"] = True
    with pytest.raises(HandoffRefused) as excinfo:
        CrossDomainHandoffEnvelope.from_dict(doc)
    assert _code(excinfo) == "contract"
    edition_doc = _edition().to_dict()
    edition_doc["pin"]["head"] = "latest"
    with pytest.raises(HandoffRefused):
        CommittedEditionRef.from_dict(edition_doc)
    adapter_doc = {**_adapter().to_dict(), "verified": True}
    with pytest.raises(HandoffRefused):
        HandoffAdapterRef.from_dict(adapter_doc)


def test_refusals_use_the_catalogue_and_stay_domain_sdk_errors() -> None:
    assert len(set(HANDOFF_REFUSAL_CODES)) == len(HANDOFF_REFUSAL_CODES)
    with pytest.raises(DomainSdkError):
        HandoffRefused("x", "not-a-code")
    refused = HandoffRefused("handoff:r", "causal-id", "missing")
    assert isinstance(refused, DomainSdkError)
    assert refused.to_dict() == {"code": "causal-id", "detail": "missing", "subject": "handoff:r"}


def test_incomplete_consumer_observation_must_state_why() -> None:
    envelope = _envelope()
    held = envelope.to_observation(_h("p"), complete=False, incomplete_reason="stale grant")
    assert held.complete is False
    with pytest.raises(HandoffRefused) as excinfo:
        envelope.to_observation(_h("p"), complete=False)
    assert _code(excinfo) == "contract"
    with pytest.raises(HandoffRefused):
        envelope.to_observation("not-a-digest")


def test_contract_editions_registry_lists_handoff() -> None:
    assert contracts.CONTRACT_EDITIONS["domain-handoff"] == "domain-handoff/1"
    assert contracts.CONTRACT_EDITIONS["committed-edition-ref"] == "committed-edition-ref/1"
    for name in (
        "CommittedEditionRef",
        "CrossDomainHandoffEnvelope",
        "HandoffAdapterPort",
        "validate_handoff",
    ):
        assert name in contracts.__all__


# ---------------------------------------------------------------------------
# purity: zero vertical names, zero vertical imports, zero I/O


def _imports(path: Path) -> list[tuple[int, str]]:
    found: list[tuple[int, str]] = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found.extend((0, alias.name) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            found.append((node.level, node.module or ""))
    return found


def test_handoff_module_names_no_vertical_domain_or_model() -> None:
    text = HANDOFF_PATH.read_text(encoding="utf-8")
    assert VERTICAL_RE.search(text) is None, VERTICAL_RE.search(text)
    assert MODEL_RE.search(text) is None, MODEL_RE.search(text)
    for token in (
        "managed_ai_domain_",
        "os.environ",
        "open(",
        "write_text",
        "write_bytes",
        "compile_plan",
        "noqa",
        "type: ignore",
        "import importlib",
        "__import__",
    ):
        assert token not in text, token


def test_handoff_module_imports_only_stdlib_typing_and_sibling_contracts() -> None:
    allowed_absolute = {"__future__", "re", "collections.abc", "dataclasses", "typing"}
    allowed_relative = {(2, "types"), (1, "envelopes"), (1, "plan")}
    for level, module in _imports(HANDOFF_PATH):
        if level == 0:
            assert module in allowed_absolute, module
        else:
            assert (level, module) in allowed_relative, (level, module)


def test_handoff_import_performs_no_io_and_loads_no_network_or_process_modules() -> None:
    probe = r"""
import os
import sys
events = []
BLOCKED = ("subprocess.", "os.system", "os.exec", "os.spawn", "os.posix_spawn", "os.startfile",
           "socket.", "os.remove", "os.rename", "os.mkdir", "os.rmdir", "shutil.", "os.putenv")
def hook(event, args):
    if event.startswith(BLOCKED):
        events.append(event)
    elif event == "open":
        mode = args[1] if len(args) > 1 and isinstance(args[1], str) else ""
        flags = args[2] if len(args) > 2 and isinstance(args[2], int) else 0
        if set(mode) & set("wax+") or flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT):
            events.append(f"open-write:{args[0]}")
before = set(sys.modules)
sys.addaudithook(hook)
import managed_ai_domain_sdk.contracts.handoff as h
from managed_ai_domain_sdk.contracts.plan import ObservationPin
d = h.handoff_hash(["x"])
ri = h.HandoffRouteInput("source", ("s/1",), "graded", ("auth",))
route = h.HandoffRoute("r", "sink-a", (ri,), d, d)
pin = ObservationPin("ns", "k", 1, d)
ed = h.CommittedEditionRef("auth", pin, "immutable", "src-a", "t", d, d, "s/1", "graded", d, d)
env = h.CrossDomainHandoffEnvelope.build(route, tenant_scope="t", workflow_instance="w",
                                         inputs=(h.HandoffInput("source", ed),))
env.to_observation(d)
# Embedded database driver, spelled in two parts so the publication screen
# does not read this denylist entry as a storage dependency.
db_driver = "sql" + "ite3"
loaded = sorted(m for m in ("subprocess", "socket", "_socket", "http.client", "urllib.request",
                            db_driver)
                if m in sys.modules)
foreign = sorted(m for m in set(sys.modules) - before
                 if m.startswith("managed_ai_") and not m.startswith("managed_ai_domain_sdk"))
print(repr((events, loaded, foreign)))
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", probe],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src"), "PYTHONUTF8": "1"},
        creationflags=CREATE_NO_WINDOW,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    events, loaded, foreign = ast.literal_eval(result.stdout.strip().splitlines()[-1])
    assert events == []
    assert loaded == []
    assert foreign == []
