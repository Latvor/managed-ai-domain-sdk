"""Tests for `contracts.motif_accrual` (`motif-accrual/1`).

Covers valid multi-hop certificates, fail-closed downgrade of rival-indistinguishable and
scalar-only claims to UNKNOWN, independence and necessity checks, strict per-domain
qualification (a pooled pass never qualifies a failing domain), append-only accrual
chains, exact binomial bounds, and module purity (no I/O, no vertical or model names).
"""

from __future__ import annotations

import ast
import hashlib
import math
import os
import re
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from managed_ai_domain_sdk.contracts import ObservationPin
from managed_ai_domain_sdk.contracts import motif_accrual as ma
from managed_ai_domain_sdk.contracts.motif_accrual import (
    CERTIFIED,
    CONTRADICTED,
    FAIL,
    MOTIF_ACCRUAL_CONTRACT,
    PASS,
    UNKNOWN,
    DistinguishingObservationSpec,
    HigherOrderMotifCertificate,
    LongitudinalAccrualRecord,
    MotifOccurrence,
    MotifQualificationGate,
    MotifRelation,
    WitnessAnchor,
    accrual_heads,
    binomial_lower_bound,
    binomial_upper_bound,
    evaluate_certificate,
    generation_alpha,
    pool_records,
    qualify,
)
from managed_ai_domain_sdk.types import DomainSdkError

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "src" / "managed_ai_domain_sdk" / "contracts" / "motif_accrual.py"
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) if os.name == "nt" else 0

VERTICAL_RE = re.compile(
    r"\b(products?|writing|research|media|business|presentation|ai-system-building|"
    r"code-review-workflows|code-workflows|manuscript|model3d)\b",
    re.IGNORECASE,
)
MODEL_RE = re.compile(
    r"gpt-|gemini|claude|sonnet|opus|haiku|llama|mistral|flash[-_]lite|\bterra\b|\bsol\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# fixtures


def _sha(seed: str) -> str:
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()


def _anchor(seed: str, selector: str = "span:1-4") -> WitnessAnchor:
    return WitnessAnchor(ObservationPin("synthetic", f"record/{seed}", 1, _sha(seed)), selector)


CHAIN_ROLES = ("r_entry", "r_attempt", "r_join", "r_terminal")
CHAIN_EDGES = (
    ("e1", "pred.issues/1", "r_entry", "r_attempt"),
    ("e2", "pred.joins/1", "r_attempt", "r_join"),
    ("e3", "pred.reaches/1", "r_join", "r_terminal"),
)


def _occurrence(
    opportunity: str,
    root: str,
    *,
    roles: tuple[str, ...] = CHAIN_ROLES,
    edges: tuple[tuple[str, str, str, str], ...] = CHAIN_EDGES,
) -> MotifOccurrence:
    return MotifOccurrence(
        opportunity_id=opportunity,
        independent_root=root,
        roles={role: _anchor(f"{opportunity}/{role}") for role in roles},
        relations=tuple(
            MotifRelation(rid, pred, src, dst, _anchor(f"{opportunity}/{rid}"))
            for rid, pred, src, dst in edges
        ),
    )


def _observation(**overrides: Any) -> DistinguishingObservationSpec:
    base: dict[str, Any] = {
        "observation_id": "obs-joint-1",
        "rival_history": "rival:dedup-before-second-effect",
        "differs_in": "join",
        "channel": "joint",
        "required_relations": ("e1", "e2", "e3"),
        "matched_summary_digest_claimed": _sha("matched-summary"),
        "matched_summary_digest_rival": _sha("matched-summary"),
        "predicted_outcome_claimed": "outcome_two_effects",
        "predicted_outcome_rival": "outcome_one_effect",
        "expected_signature_claimed": _sha("sig-claimed"),
        "expected_signature_rival": _sha("sig-rival"),
        "ablated_outcomes": {
            "e1": "outcome_one_effect",
            "e2": "outcome_one_effect",
            "e3": "outcome_one_effect",
        },
        "nominator_id": "nominator-lane-a",
        "custodian_id": "custodian-blind-7",
        "recovery": _anchor("independent-terminal-receipt", "ledger:effect-ids"),
        "returned_signature": _sha("sig-claimed"),
        "blinded": True,
        "future_return": True,
    }
    base.update(overrides)
    return DistinguishingObservationSpec(**base)


def _certificate(**overrides: Any) -> HigherOrderMotifCertificate:
    base: dict[str, Any] = {
        "domain_id": "domain-a",
        "family_id": "fam-retry-second-effect",
        "motif_edition": "fam-retry-second-effect.1",
        "regime": "iid-joint-10",
        "occurrences": (
            _occurrence("opp-1", "root-a"),
            _occurrence("opp-2", "root-a"),  # edited copy of one root counts once
            _occurrence("opp-3", "root-b"),
        ),
        "observation": _observation(),
        "claimed_strength": "predictive",
        "breaking_twin": "twin:dedup-lookup-enabled",
        "reopen_trigger": "next mature receiver window",
        "expiry": "2027-06-01",
    }
    base.update(overrides)
    return HigherOrderMotifCertificate(**base)


# ---------------------------------------------------------------------------
# certificates: valid multi-hop


def test_valid_multi_hop_certificate_is_certified() -> None:
    cert = _certificate().validate()
    assert len(cert.occurrences[0].roles) == 4 and len(cert.occurrences[0].relations) == 3
    assert cert.independent_roots() == frozenset({"root-a", "root-b"})
    verdict = evaluate_certificate(cert)
    assert verdict.status == CERTIFIED
    assert verdict.determinate
    assert verdict.strength == "predictive"
    assert verdict.reasons == ()
    assert verdict.contract == MOTIF_ACCRUAL_CONTRACT == "motif-accrual/1"
    assert verdict.certificate_digest == cert.digest()
    assert verdict.reopen_condition == "next mature receiver window"
    doc = verdict.to_dict()
    assert doc["status"] == CERTIFIED and len(verdict.digest()) == 64


def test_branching_join_motif_is_certified() -> None:
    fork = (
        ("e1", "pred.issues/1", "r_entry", "r_attempt"),
        ("e2", "pred.issues/1", "r_entry", "r_join"),
        ("e3", "pred.reaches/1", "r_attempt", "r_terminal"),
        ("e4", "pred.reaches/1", "r_join", "r_terminal"),
    )
    occurrences = (
        _occurrence("opp-1", "root-a", edges=fork),
        _occurrence("opp-2", "root-b", edges=fork),
    )
    obs = _observation(
        required_relations=("e3", "e4"),
        ablated_outcomes={"e3": "outcome_one_effect", "e4": "outcome_one_effect"},
    )
    verdict = evaluate_certificate(_certificate(occurrences=occurrences, observation=obs))
    assert verdict.status == CERTIFIED


def test_decision_is_invariant_under_occurrence_reorder() -> None:
    cert = _certificate()
    reordered = replace(cert, occurrences=tuple(reversed(cert.occurrences)))
    a, b = evaluate_certificate(cert), evaluate_certificate(reordered)
    assert a.to_dict() == b.to_dict()
    assert cert.digest() == reordered.digest()


def test_strength_is_restricted_to_strongest_identified_rung() -> None:
    causal_claim = evaluate_certificate(_certificate(claimed_strength="causal"))
    assert causal_claim.status == CERTIFIED
    assert causal_claim.strength == "predictive"
    assert ma.REASON_STRENGTH_RESTRICTED in causal_claim.reasons

    with_intervention = evaluate_certificate(
        _certificate(claimed_strength="causal", intervention_ref="canary:cluster-randomized-1")
    )
    assert with_intervention.strength == "causal" and with_intervention.reasons == ()

    unblinded = evaluate_certificate(_certificate(observation=_observation(blinded=False)))
    assert unblinded.strength == "structural"
    assert ma.REASON_STRENGTH_RESTRICTED in unblinded.reasons

    not_future = evaluate_certificate(
        _certificate(claimed_strength="causal", intervention_ref="x",
                     observation=_observation(future_return=False))
    )
    assert not_future.strength == "structural"


def test_return_matching_rival_is_contradicted() -> None:
    verdict = evaluate_certificate(
        _certificate(observation=_observation(returned_signature=_sha("sig-rival")))
    )
    assert verdict.status == CONTRADICTED
    assert verdict.strength is None


# ---------------------------------------------------------------------------
# certificates: rival-indistinguishable downgrade to UNKNOWN


def test_rival_indistinguishable_history_downgrades_to_unknown() -> None:
    same = _sha("identical-visible-bytes")
    obs = _observation(
        expected_signature_claimed=same,
        expected_signature_rival=same,
        returned_signature=same,  # the return "matches" — but matches both histories
    )
    verdict = evaluate_certificate(_certificate(observation=obs))
    assert verdict.status == UNKNOWN
    assert not verdict.determinate
    assert verdict.strength is None
    assert ma.REASON_INDISTINGUISHABLE in verdict.reasons
    assert "independent discriminator" in verdict.reopen_condition
    assert verdict.reopen_condition.endswith("next mature receiver window")


def test_opposite_truth_twins_receive_zero_determinate_verdicts() -> None:
    same = _sha("identical-visible-bytes")
    twin_a = _certificate(observation=_observation(
        expected_signature_claimed=same, expected_signature_rival=same, returned_signature=same,
    ))
    twin_b = _certificate(observation=_observation(
        predicted_outcome_claimed="outcome_one_effect",
        predicted_outcome_rival="outcome_two_effects",
        ablated_outcomes={"e1": "outcome_two_effects", "e2": "outcome_two_effects",
                          "e3": "outcome_two_effects"},
        expected_signature_claimed=same, expected_signature_rival=same, returned_signature=same,
    ))
    verdicts = [evaluate_certificate(t) for t in (twin_a, twin_b)]
    verdicts += [
        evaluate_certificate(replace(t, occurrences=tuple(reversed(t.occurrences))))
        for t in (twin_a, twin_b)
    ]
    assert [v.status for v in verdicts] == [UNKNOWN] * 4
    assert sum(v.determinate for v in verdicts) == 0


# ---------------------------------------------------------------------------
# certificates: scalar-only claims are refused


@pytest.mark.parametrize(
    ("channel", "reason"),
    [("scalar", ma.REASON_SCALAR_ONLY), ("lower_order", ma.REASON_LOWER_ORDER_ONLY)],
)
def test_scalar_or_lower_order_only_claim_is_refused(channel: str, reason: str) -> None:
    # Even when the return matches the claimed signature, a scalar channel cannot
    # separate histories whose scalar summaries are matched by construction.
    verdict = evaluate_certificate(_certificate(observation=_observation(channel=channel)))
    assert verdict.status == UNKNOWN
    assert reason in verdict.reasons
    assert verdict.strength is None
    assert "joint observation" in verdict.reopen_condition


def test_rival_that_is_not_scalar_matched_is_refused() -> None:
    obs = _observation(matched_summary_digest_rival=_sha("different-totals"))
    verdict = evaluate_certificate(_certificate(observation=obs))
    assert verdict.status == UNKNOWN
    assert ma.REASON_NOT_SCALAR_MATCHED in verdict.reasons


def test_rival_without_receiver_difference_is_refused() -> None:
    obs = _observation(predicted_outcome_rival="outcome_two_effects")
    verdict = evaluate_certificate(_certificate(observation=obs))
    assert verdict.status == UNKNOWN
    assert ma.REASON_NO_RECEIVER_DIFFERENCE in verdict.reasons


# ---------------------------------------------------------------------------
# certificates: independence, necessity, return


def test_custodian_must_differ_from_nominator() -> None:
    obs = _observation(custodian_id="nominator-lane-a")
    verdict = evaluate_certificate(_certificate(observation=obs))
    assert verdict.status == UNKNOWN
    assert ma.REASON_NOT_INDEPENDENT_CUSTODY in verdict.reasons


def test_missing_recovery_anchor_is_unknown() -> None:
    verdict = evaluate_certificate(_certificate(observation=_observation(recovery=None)))
    assert verdict.status == UNKNOWN
    assert ma.REASON_NO_RECOVERY in verdict.reasons


def test_recovery_that_rereads_a_nominating_witness_is_not_independent() -> None:
    obs = _observation(recovery=_anchor("opp-1/e3", "re-read"))
    verdict = evaluate_certificate(_certificate(observation=obs))
    assert verdict.status == UNKNOWN
    assert ma.REASON_RECOVERY_REUSES_WITNESS in verdict.reasons


def test_occurrences_from_one_root_count_once() -> None:
    occurrences = (_occurrence("opp-1", "root-a"), _occurrence("opp-2", "root-a"))
    verdict = evaluate_certificate(_certificate(occurrences=occurrences))
    assert verdict.status == UNKNOWN
    assert verdict.reasons == (ma.REASON_TOO_FEW_ROOTS,)


def test_relabelled_copy_of_one_witnessed_origin_counts_once() -> None:
    # A duplicate relabelled as a new root carries the same witnessed anchors. Counting it
    # as a second success would let recurrence alone promote an always-reuse rule.
    original = _occurrence("opp-1", "root-a")
    copy = replace(original, opportunity_id="opp-1-copy", independent_root="root-copy")
    duplicated = _certificate(occurrences=(original, copy))
    assert duplicated.independent_roots() == frozenset({"root-a"})
    verdict = evaluate_certificate(duplicated)
    assert verdict.status == UNKNOWN
    assert verdict.reasons == (ma.REASON_TOO_FEW_ROOTS,)

    distinct = _certificate(occurrences=(original, copy, _occurrence("opp-3", "root-b")))
    assert evaluate_certificate(distinct).status == CERTIFIED


def test_relation_whose_removal_keeps_the_prediction_is_not_necessary() -> None:
    obs = _observation(ablated_outcomes={
        "e1": "outcome_one_effect", "e2": "outcome_two_effects", "e3": "outcome_one_effect",
    })
    verdict = evaluate_certificate(_certificate(observation=obs))
    assert verdict.status == UNKNOWN
    assert ma.REASON_RELATION_NOT_NECESSARY in verdict.reasons


def test_single_relation_observation_is_not_higher_order() -> None:
    obs = _observation(required_relations=("e2",), ablated_outcomes={"e2": "outcome_one_effect"})
    verdict = evaluate_certificate(_certificate(observation=obs))
    assert verdict.status == UNKNOWN
    assert ma.REASON_RELATION_NOT_NECESSARY in verdict.reasons


def test_unreturned_or_out_of_family_observation_is_unknown() -> None:
    pending = evaluate_certificate(_certificate(observation=_observation(returned_signature=None)))
    assert pending.status == UNKNOWN
    assert pending.reasons == (ma.REASON_NOT_RETURNED,)
    stray = evaluate_certificate(
        _certificate(observation=_observation(returned_signature=_sha("third-history")))
    )
    assert stray.status == UNKNOWN
    assert stray.reasons == (ma.REASON_OUT_OF_FAMILY,)


def test_blocking_reasons_dominate_a_rival_matching_return() -> None:
    obs = _observation(channel="scalar", returned_signature=_sha("sig-rival"))
    verdict = evaluate_certificate(_certificate(observation=obs))
    assert verdict.status == UNKNOWN


# ---------------------------------------------------------------------------
# certificates: malformed input fails closed


def _two_role_occurrence() -> MotifOccurrence:
    return _occurrence(
        "opp-x", "root-x",
        roles=("r_entry", "r_attempt"),
        edges=(("e1", "p/1", "r_entry", "r_attempt"), ("e2", "p/1", "r_attempt", "r_entry")),
    )


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(lambda: _certificate(occurrences=(_two_role_occurrence(),)), id="two-roles"),
        pytest.param(
            lambda: _certificate(occurrences=(
                _occurrence("o", "r", edges=(("e1", "p/1", "r_entry", "r_attempt"),)),
            )),
            id="one-relation",
        ),
        pytest.param(
            lambda: _certificate(occurrences=(
                _occurrence("o", "r", edges=(
                    ("e1", "p/1", "r_entry", "r_attempt"),
                    ("e2", "p/1", "r_attempt", "r_entry"),
                )),
            )),
            id="unlinked-roles",
        ),
        pytest.param(
            lambda: _certificate(occurrences=(
                _occurrence("o", "r", edges=(*CHAIN_EDGES, ("e4", "p/1", "r_join", "r_ghost"))),
            )),
            id="undeclared-role",
        ),
        pytest.param(
            lambda: _certificate(occurrences=(
                _occurrence("opp-1", "root-a"),
                _occurrence("opp-2", "root-b", edges=(
                    ("e1", "pred.issues/1", "r_entry", "r_attempt"),
                    ("e2", "pred.other/1", "r_attempt", "r_join"),
                    ("e3", "pred.reaches/1", "r_join", "r_terminal"),
                )),
            )),
            id="shape-mismatch",
        ),
        pytest.param(
            lambda: _certificate(occurrences=(
                _occurrence("opp-1", "root-a"), _occurrence("opp-1", "root-b"),
            )),
            id="duplicate-opportunity",
        ),
        pytest.param(
            lambda: _certificate(observation=_observation(
                required_relations=("e1", "e9"),
                ablated_outcomes={"e1": "outcome_one_effect", "e9": "outcome_one_effect"},
            )),
            id="relation-outside-motif",
        ),
        pytest.param(
            lambda: _certificate(observation=_observation(ablated_outcomes={"e1": "x"})),
            id="missing-ablation",
        ),
        pytest.param(
            lambda: _certificate(observation=_observation(expected_signature_rival="nope")),
            id="bad-digest",
        ),
        pytest.param(
            lambda: _certificate(observation=_observation(channel="vibes")), id="bad-channel",
        ),
        pytest.param(
            lambda: _certificate(observation=_observation(differs_in="mood")), id="bad-difference",
        ),
        pytest.param(lambda: _certificate(claimed_strength="proven"), id="bad-strength"),
        pytest.param(lambda: _certificate(reopen_trigger="  "), id="no-reopen-trigger"),
        pytest.param(lambda: _certificate(breaking_twin=""), id="no-breaking-twin"),
        pytest.param(lambda: _certificate(domain_id="Domain A"), id="bad-domain-id"),
        pytest.param(lambda: _certificate(contract="motif-accrual/0"), id="wrong-contract"),
        pytest.param(
            lambda: _certificate(observation=_observation(
                recovery=WitnessAnchor(ObservationPin("s", "k", 1, "0" * 63), "x"),
            )),
            id="bad-recovery-pin",
        ),
    ],
)
def test_malformed_certificates_raise(build: Any) -> None:
    with pytest.raises(DomainSdkError):
        evaluate_certificate(build())


# ---------------------------------------------------------------------------
# accrual records and qualification


def _record(domain: str = "domain-a", window: str = "w1", **overrides: Any) -> LongitudinalAccrualRecord:
    base: dict[str, Any] = {
        "domain_id": domain,
        "family_id": "fam-retry-second-effect",
        "regime": "iid-joint-10",
        "window": window,
        "generation": 1,
        "sequence": 0,
        "predecessor_digest": None,
        "ledger_cut": (ObservationPin("synthetic", f"ledger/{domain}/{window}", 1, _sha(domain + window)),),
        "mature": True,
        "roster_n": 4000,
        "independent_roots": 4000,
        "issued": 1600,
        "wrong": 4,
        "unknown": 400,
        "null_n": 2000,
        "null_false_calls": 5,
        "family_occurrences": 1500,
        "family_hits": 1200,
        "natural_sites": 500,
        "proposed_natural_sites": 470,
    }
    base.update(overrides)
    return LongitudinalAccrualRecord(**base)


FAILING_SLICE = {
    "roster_n": 600,
    "independent_roots": 600,
    "issued": 240,
    "wrong": 40,
    "unknown": 60,
    "null_n": 300,
    "null_false_calls": 1,
    "family_occurrences": 200,
    "family_hits": 150,
    "natural_sites": 100,
    "proposed_natural_sites": 95,
}


def _gate(**overrides: Any) -> MotifQualificationGate:
    base: dict[str, Any] = {
        "family_id": "fam-retry-second-effect",
        "regime": "iid-joint-10",
        "claimed_domains": ("domain-a", "domain-b"),
    }
    base.update(overrides)
    return MotifQualificationGate(**base)


def test_every_domain_passing_its_own_slice_qualifies_the_claim() -> None:
    records = [_record(d, w) for d in ("domain-a", "domain-b") for w in ("w1", "w2")]
    report = qualify(_gate(), records)
    assert report.claim_status == PASS
    assert report.domain_status == {"domain-a": PASS, "domain-b": PASS}
    assert report.qualified_domains == ("domain-a", "domain-b")
    assert report.looks == 6 * 2 * 2
    assert math.isclose(report.alpha_cell, 0.05 / 2 / 24)
    assert report.to_dict()["claim_status"] == PASS and len(report.digest()) == 64


def test_pooled_pass_cannot_qualify_a_failing_domain() -> None:
    records = [_record("domain-a", w) for w in ("w1", "w2")]
    records += [_record("domain-b", w, **FAILING_SLICE) for w in ("w1", "w2")]
    report = qualify(_gate(), records)

    # The pooled ledger passes every bound ...
    assert report.pooled_status == PASS
    assert all(s["status"] == PASS for s in report.pooled_slices.values())
    # ... yet it qualifies nothing: domain-b fails on its own slice.
    assert report.pooled_can_qualify is False
    assert report.domain_status == {"domain-a": PASS, "domain-b": FAIL}
    assert report.slices["domain-b/w1"]["metrics"]["wrong_per_call"]["status"] == FAIL
    assert report.claim_status == FAIL
    assert report.qualified_domains == ("domain-a",)


def test_pooled_summary_is_refused_as_qualification_input() -> None:
    pooled = pool_records([_record("domain-a"), _record("domain-b", **FAILING_SLICE)])
    assert pooled.pooled_from == ("domain-a", "domain-b")
    with pytest.raises(DomainSdkError, match="pooled"):
        qualify(_gate(claimed_domains=("pooled",)), [pooled])
    with pytest.raises(DomainSdkError):
        pool_records([pooled])


def test_missing_or_immature_window_is_unknown_not_pass() -> None:
    only_w1 = qualify(_gate(claimed_domains=("domain-a",)), [_record("domain-a", "w1")])
    assert only_w1.domain_status["domain-a"] == UNKNOWN
    assert only_w1.slices["domain-a/w2"]["reasons"] == ["missing_window"]
    assert only_w1.claim_status == UNKNOWN and only_w1.qualified_domains == ()

    immature = qualify(
        _gate(claimed_domains=("domain-a",)),
        [_record("domain-a", "w1"), _record("domain-a", "w2", mature=False)],
    )
    assert immature.domain_status["domain-a"] == UNKNOWN
    assert "immature_window" in immature.slices["domain-a/w2"]["reasons"]


def test_underpowered_slice_is_unknown() -> None:
    tiny = {"roster_n": 40, "independent_roots": 40, "issued": 16, "wrong": 0, "unknown": 4,
            "null_n": 20, "null_false_calls": 0, "family_occurrences": 15, "family_hits": 12,
            "natural_sites": 5, "proposed_natural_sites": 5}
    report = qualify(
        _gate(claimed_domains=("domain-a",)),
        [_record("domain-a", w, **tiny) for w in ("w1", "w2")],
    )
    assert report.domain_status["domain-a"] == UNKNOWN
    assert report.slices["domain-a/w1"]["metrics"]["wrong_per_call"]["status"] == UNKNOWN


def test_always_abstaining_fails() -> None:
    silent = {"issued": 0, "wrong": 0, "unknown": 4000, "family_hits": 0}
    report = qualify(
        _gate(claimed_domains=("domain-a",)),
        [_record("domain-a", w, **silent) for w in ("w1", "w2")],
    )
    metrics = report.slices["domain-a/w1"]["metrics"]
    assert metrics["decisions_per_opportunity"]["status"] == FAIL
    assert metrics["wrong_per_call"]["status"] == UNKNOWN
    assert report.domain_status["domain-a"] == FAIL


@pytest.mark.parametrize(
    ("one_class", "metric"),
    [
        ({"family_occurrences": 0, "family_hits": 0}, "family_recall"),
        ({"null_n": 0, "null_false_calls": 0}, "null_false_call_rate"),
    ],
    ids=["negative-only", "positive-only"],
)
def test_one_class_natural_ledger_cannot_qualify(one_class: dict[str, int], metric: str) -> None:
    # On negative-only natural outcomes an always-reject rule ties on accuracy; on
    # positive-only outcomes no false-call rate is measured. Neither ledger can qualify.
    report = qualify(
        _gate(claimed_domains=("domain-a",)),
        [_record("domain-a", w, **one_class) for w in ("w1", "w2")],
    )
    metrics = report.slices["domain-a/w1"]["metrics"]
    assert metrics[metric]["status"] == UNKNOWN
    assert all(entry["status"] == PASS for name, entry in metrics.items() if name != metric)
    assert report.domain_status["domain-a"] == UNKNOWN
    assert report.qualified_domains == ()


def test_pass_in_another_regime_cannot_excuse_the_claimed_regime() -> None:
    records = [_record("domain-a", w, regime="correlated-block-10") for w in ("w1", "w2")]
    records += [_record("domain-a", w, regime="targeted-10", **FAILING_SLICE) for w in ("w1", "w2")]
    targeted = qualify(_gate(regime="targeted-10", claimed_domains=("domain-a",)), records)
    assert targeted.domain_status["domain-a"] == FAIL
    correlated = qualify(_gate(regime="correlated-block-10", claimed_domains=("domain-a",)), records)
    assert correlated.domain_status["domain-a"] == PASS
    nothing = qualify(_gate(regime="stale-edition", claimed_domains=("domain-a",)), records)
    assert nothing.domain_status["domain-a"] == UNKNOWN


def test_record_for_another_family_is_refused() -> None:
    with pytest.raises(DomainSdkError, match="family"):
        qualify(_gate(), [_record(family_id="fam-other")])


def test_accrual_chain_head_supersedes_earlier_edition() -> None:
    first = _record("domain-a", "w1", **FAILING_SLICE)
    late = _record("domain-a", "w1", sequence=1, predecessor_digest=first.digest())
    heads = accrual_heads([late, first])
    assert heads[late.stream] is late
    report = qualify(
        _gate(claimed_domains=("domain-a",)), [first, late, _record("domain-a", "w2")]
    )
    assert report.domain_status["domain-a"] == PASS


def test_broken_accrual_chains_raise() -> None:
    first = _record()
    with pytest.raises(DomainSdkError, match="chain"):
        accrual_heads([first, _record(sequence=1, predecessor_digest=_sha("elsewhere"))])
    with pytest.raises(DomainSdkError, match="gap or fork"):
        accrual_heads([first, _record(sequence=2, predecessor_digest=first.digest())])
    with pytest.raises(DomainSdkError, match="gap or fork"):
        accrual_heads([first, _record()])
    with pytest.raises(DomainSdkError, match="shrank"):
        accrual_heads([first, _record(sequence=1, predecessor_digest=first.digest(),
                                      roster_n=3999, unknown=399)])
    with pytest.raises(DomainSdkError, match="generation"):
        accrual_heads([first, _record(sequence=1, predecessor_digest=first.digest(), generation=2)])


@pytest.mark.parametrize(
    "overrides",
    [
        {"wrong": 1601},
        {"roster_n": 4001},
        {"unknown": 2401},
        {"family_hits": 1597},
        {"family_hits": 1501, "family_occurrences": 1500},
        {"null_false_calls": 2001},
        {"proposed_natural_sites": 501},
        {"issued": True},
        {"sequence": 1},
        {"predecessor_digest": _sha("x")},
        {"ledger_cut": ()},
        {"window": "W 1"},
        {"generation": 0},
        {"pooled_from": ("Bad Id",)},
    ],
)
def test_inconsistent_accrual_records_raise(overrides: dict[str, Any]) -> None:
    with pytest.raises(DomainSdkError):
        _record(**overrides).validate()


@pytest.mark.parametrize(
    "overrides",
    [
        {"claimed_domains": ()},
        {"claimed_domains": ("domain-a", "domain-a")},
        {"required_windows": ()},
        {"generation": 0},
        {"max_wrong_per_call": 1.5},
        {"min_family_recall": 0},
        {"extra_looks": -1},
    ],
)
def test_invalid_gates_raise(overrides: dict[str, Any]) -> None:
    with pytest.raises(DomainSdkError):
        qualify(_gate(**overrides), [])


# ---------------------------------------------------------------------------
# bounds


def test_zero_error_upper_bound_matches_closed_form_and_feasibility_rule() -> None:
    alpha = 0.001
    for d in (1, 10, 135, 500):
        assert math.isclose(binomial_upper_bound(0, d, alpha), 1 - alpha ** (1 / d), rel_tol=1e-9)
    need = math.ceil(math.log(alpha) / math.log(0.95))
    assert binomial_upper_bound(0, need, alpha) <= 0.05 < binomial_upper_bound(0, need - 1, alpha)


def test_binomial_bounds_bracket_the_estimate() -> None:
    for k, n in ((0, 0), (0, 7), (3, 7), (7, 7), (40, 240), (1600, 4000)):
        lo, hi = binomial_lower_bound(k, n, 0.01), binomial_upper_bound(k, n, 0.01)
        p = k / n if n else 0.0
        assert 0.0 <= lo <= p <= hi <= 1.0
    assert math.isclose(binomial_lower_bound(7, 7, 0.05), 0.05 ** (1 / 7), rel_tol=1e-9)
    with pytest.raises(DomainSdkError):
        binomial_upper_bound(5, 4, 0.05)


def test_generation_alpha_spends_a_convergent_budget() -> None:
    assert generation_alpha(1) == 0.025
    assert math.isclose(sum(generation_alpha(g) for g in range(1, 5000)), 0.05, rel_tol=1e-3)


# ---------------------------------------------------------------------------
# purity


ALLOWED_TOP_LEVEL = {"__future__", "collections", "dataclasses", "math", "re", "typing"}


def test_module_imports_only_pure_stdlib_and_sdk_contracts() -> None:
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] in ALLOWED_TOP_LEVEL, alias.name
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                assert (node.module or "").split(".")[0] in ALLOWED_TOP_LEVEL, node.module
            else:
                assert node.module in {"types", "plan"}, node.module
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in {"open", "exec", "eval", "__import__", "compile"}


def test_module_names_no_vertical_domain_model_or_io_token() -> None:
    text = MODULE_PATH.read_text(encoding="utf-8")
    assert VERTICAL_RE.search(text) is None
    assert MODEL_RE.search(text) is None
    for token in ("os.environ", "open(", "write_text", "write_bytes", "mkdir", "unlink",
                  "compile_plan", "type: ignore", "noqa", "subprocess", "socket", "urllib",
                  "pathlib", "import os", "import io"):
        assert token not in text, token


def test_module_import_and_evaluation_perform_no_io() -> None:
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
sys.addaudithook(hook)
import managed_ai_domain_sdk.contracts.motif_accrual as ma
before = set(sys.modules)
ma.binomial_upper_bound(3, 400, 0.01)
ma.generation_alpha(3)
loaded = sorted(m for m in ("subprocess", "socket", "_socket", "http.client", "urllib.request")
                if m in sys.modules)
print(repr((events, loaded, sorted(set(sys.modules) - before))))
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
    events, loaded, new_modules = ast.literal_eval(result.stdout.strip().splitlines()[-1])
    assert events == []
    assert loaded == []
    assert new_modules == []
