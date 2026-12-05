"""Tests for the domain-neutral ``self-improvement-router/1`` decision contract."""

from __future__ import annotations

import ast
import itertools
import json
import math
import random
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from managed_ai_domain_sdk.contracts import self_improvement as si
from managed_ai_domain_sdk.contracts.self_improvement import (
    ACQUIRE_VOI_SIGNAL,
    KEEP_INCUMBENT_WITH_REOPEN_TRIGGER,
    LOCAL_FIX,
    OPEN_DEDUPLICATED_STUDY,
    ROUTE_ACTIONS,
    LocalFix,
    ReopenTrigger,
    RouterInput,
    Signal,
    StudyCandidate,
    World,
    apply_signal_return,
    route,
    router_input_from_dict,
)
from managed_ai_domain_sdk.types import DomainSdkError

MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "managed_ai_domain_sdk"
    / "contracts"
    / "self_improvement.py"
)
TRIGGER = ReopenTrigger("receiver-owner", 2_000, "second independent adverse root")


# ---------------------------------------------------------------------------
# fixtures


def _fix(name: str = "enable", losses: dict[str, float] | None = None, **flags: Any) -> LocalFix:
    guards = {
        "known_precondition": True,
        "failing_receiver_oracle": True,
        "passing_near_miss": True,
        "reversible_bounded": True,
        "authorized": True,
    }
    guards.update(flags)
    cost = guards.pop("cost", 0.0)
    return LocalFix(name, losses or {"local": 0.0, "drift": 10.0}, cost, **guards)


def _receipt(price: float, *, unlocks: dict[str, tuple[str, ...]] | None = None) -> Signal:
    return Signal(
        "receipt",
        ("receipt",),
        {
            "local": {"L": 0.95, "D": 0.05, "?": 0.0},
            "drift": {"L": 0.05, "D": 0.95, "?": 0.0},
        },
        acquisition=price,
        verification=0.0,
        delay=0.0,
        opportunity=0.0,
        registered_cap=5.0,
        unlocks=unlocks or {},
    )


def _worked(price: float = 0.18, **changes: Any) -> RouterInput:
    """Line B's illustrative two-world check, in action units."""
    request = RouterInput(
        receiver="receiver-a",
        edition="edition-1",
        root_id="root-1",
        decided_at_ms=1_000,
        worlds=(World("local", 0.7), World("drift", 0.3)),
        incumbent_losses={"local": 2.0, "drift": 0.0},
        reopen=TRIGGER,
        remaining_budget=10.0,
        local_fixes=(_fix(),),
        signals=(_receipt(price),),
    )
    return replace(request, **changes)


NLS = ("N", "L", "S")
UNTREATED = {"N": 0.02, "L": 0.25, "S": 0.40}


def _three_class(
    posterior: tuple[float, float, float],
    *,
    witness: bool = True,
    horizon: int = 8,
    pass_probability: dict[str, float] | None = None,
    **changes: Any,
) -> RouterInput:
    """The frozen simulator's FIX/STUDY gains expressed as receiver-loss vectors."""
    incumbent = {h: 8 * UNTREATED[h] for h in NLS}
    repaired = dict(incumbent, L=8 * 0.04)
    fix = _fix(
        "known-local-remedy",
        repaired,
        cost=0.15,
        known_precondition=witness,
        failing_receiver_oracle=witness,
        passing_near_miss=witness,
    )
    study = StudyCandidate(
        family_key="family-7@edition-1",
        rival="unmodeled cross-root structural cause",
        predicted_opposite="effect vanishes when the port relation is broken",
        owner="receiver-owner",
        stop_condition="validator verdict or horizon end",
        reopen_condition="validator fails on a fresh edition",
        lead_roots=("root-1", "root-2"),
        horizon=horizon,
        cost=2.0,
        pass_probability=pass_probability or {"N": 0.01, "L": 0.01, "S": 0.95},
        per_change_loss_delta={"N": -0.8, "L": -0.8, "S": 8 * 0.28},
        authorized=True,
        capacity_remaining=1,
    )
    request = RouterInput(
        receiver="receiver-b",
        edition="edition-1",
        root_id="root-1",
        decided_at_ms=10,
        worlds=tuple(World(h, p) for h, p in zip(NLS, posterior, strict=True)),
        incumbent_losses=incumbent,
        reopen=TRIGGER,
        remaining_budget=1.0,
        local_fixes=(fix,),
        studies=(study,),
    )
    return replace(request, **changes)


def _option(decision: si.RouteDecision, prefix: str) -> si.OptionValue:
    return next(v for v in decision.options if v.option.startswith(prefix))


# ---------------------------------------------------------------------------
# preregistered worked decision


def test_worked_decision_buys_receipt_at_low_price() -> None:
    decision = route(_worked(0.18))
    assert decision.action == ACQUIRE_VOI_SIGNAL
    assert decision.reason == "positive_net_voi"
    assert decision.target == "receipt"
    assert decision.incumbent_expected_loss == 1.4
    assert decision.best_immediate_expected_loss == 1.4
    (signal,) = decision.signals
    assert signal.expected_terminal_loss == 0.22
    assert signal.gross_evsi == 1.18
    assert signal.net_value == 1.0
    assert decision.reopen is None and decision.residual is None


def test_worked_decision_strict_rule_holds_at_break_even_price() -> None:
    decision = route(_worked(1.18))
    assert decision.signals[0].net_value == 0.0
    assert decision.action == KEEP_INCUMBENT_WITH_REOPEN_TRIGGER
    assert decision.reason == "acquisition_fails_price"
    assert decision.reopen == TRIGGER


def test_worked_decision_reevaluates_on_actual_response() -> None:
    request = _worked(0.18)
    after_local = apply_signal_return(request, "receipt", "L")
    assert math.isclose(after_local.posterior()["local"], 0.665 / 0.68, rel_tol=0, abs_tol=1e-12)
    assert after_local.signals == ()
    assert math.isclose(after_local.remaining_budget, 9.82)
    fixed = route(after_local)
    assert (fixed.action, fixed.target) == (LOCAL_FIX, "enable")
    assert fixed.reason == "positive_net_fix_gain"

    held = route(apply_signal_return(request, "receipt", "D"))
    assert held.action == KEEP_INCUMBENT_WITH_REOPEN_TRIGGER
    assert held.reason == "uncertainty_cannot_change_action"


# ---------------------------------------------------------------------------
# expected-loss math


@pytest.mark.parametrize(
    "posterior",
    [(0.5, 0.3, 0.2), (0.1, 0.1, 0.8), (0.2, 0.7, 0.1), (1 / 3, 1 / 3, 1 / 3)],
)
def test_fix_and_study_gains_match_closed_forms(posterior: tuple[float, float, float]) -> None:
    p = dict(zip(NLS, posterior, strict=True))
    a = {"N": 0.01, "L": 0.01, "S": 0.95}
    decision = route(_three_class(posterior))
    fix_gain = 8 * 0.21 * p["L"] - 0.15
    k = 8
    study_gain = k * 8 * (0.28 * p["S"] * a["S"] - 0.10 * (p["L"] * a["L"] + p["N"] * a["N"])) - 2
    assert _option(decision, LOCAL_FIX).gain == pytest.approx(fix_gain, abs=1e-10)
    assert _option(decision, OPEN_DEDUPLICATED_STUDY).gain == pytest.approx(study_gain, abs=1e-10)
    gains = {"keep": 0.0, LOCAL_FIX: fix_gain, OPEN_DEDUPLICATED_STUDY: study_gain}
    best = max(gains.values())
    expected = next(name for name, gain in gains.items() if gain == best)
    actions = {"keep": KEEP_INCUMBENT_WITH_REOPEN_TRIGGER}
    assert decision.action == actions.get(expected, expected)


def test_study_opens_when_structural_world_dominates() -> None:
    decision = route(_three_class((0.1, 0.1, 0.8)))
    assert decision.action == OPEN_DEDUPLICATED_STUDY
    assert decision.target == "family-7@edition-1"
    assert decision.reason == "positive_net_study_return"


def test_horizon_scales_study_return_and_zero_horizon_blocks() -> None:
    short = route(_three_class((0.1, 0.1, 0.8), horizon=1))
    assert _option(short, OPEN_DEDUPLICATED_STUDY).gain == pytest.approx(
        8 * (0.28 * 0.8 * 0.95 - 0.10 * (0.1 * 0.01 + 0.1 * 0.01)) - 2, abs=1e-10
    )
    closed = route(_three_class((0.1, 0.1, 0.8), horizon=0))
    assert "no_remaining_horizon" in _option(closed, OPEN_DEDUPLICATED_STUDY).blockers


def test_gross_evsi_matches_normalized_line_b_formula_and_is_nonnegative() -> None:
    rng = random.Random(16)
    for _ in range(200):
        worlds = ("w0", "w1", "w2")
        raw = [rng.random() + 1e-3 for _ in worlds]
        posterior = [x / sum(raw) for x in raw]
        incumbent = {w: rng.uniform(0, 5) for w in worlds}
        fixes = tuple(
            _fix(f"f{i}", {w: rng.uniform(0, 5) for w in worlds}, cost=rng.uniform(0, 0.5))
            for i in range(2)
        )
        outcomes = ("a", "b", "?")
        likelihood = {}
        for w in worlds:
            row = [rng.random() for _ in outcomes]
            likelihood[w] = {y: v / sum(row) for y, v in zip(outcomes, row, strict=True)}
        signal = Signal("s", ("x",), likelihood, 0.01, 0.0, 0.0, 0.0, 1.0)
        request = RouterInput(
            "r", "e", "root", 0,
            tuple(World(w, p) for w, p in zip(worlds, posterior, strict=True)),
            incumbent, TRIGGER, 1.0, local_fixes=fixes, signals=(signal,),
        )
        decision = route(request)
        p = dict(zip(worlds, posterior, strict=True))
        options = [incumbent] + [{w: f.losses[w] + f.cost for w in worlds} for f in fixes]

        def risk(q: dict[str, float], options: list[Any] = options) -> float:
            return min(sum(q[w] * o[w] for w in worlds) for o in options)

        reference = risk(p)
        for y in outcomes:
            py = sum(p[w] * likelihood[w][y] for w in worlds)
            if py > 0:
                reference -= py * risk({w: p[w] * likelihood[w][y] / py for w in worlds})
        assert decision.signals[0].gross_evsi == pytest.approx(reference, abs=1e-9)
        assert decision.signals[0].gross_evsi >= 0.0


def _xor_request() -> RouterInput:
    worlds = tuple(World(f"x{x}z{z}", 0.25) for x, z in itertools.product((0, 1), repeat=2))

    def h(name: str) -> int:
        return int(name[1]) ^ int(name[3])

    def law(fn: Any) -> dict[str, dict[str, float]]:
        return {w.name: {str(fn(w.name)): 1.0, "?": 0.0} | {str(1 - fn(w.name)): 0.0} for w in worlds}

    x_law = law(lambda n: int(n[1]))
    z_law = law(lambda n: int(n[3]))
    joint = {
        w.name: {f"{a}{b}": float((a, b) == (int(w.name[1]), int(w.name[3])))
                 for a, b in itertools.product((0, 1), repeat=2)} | {"?": 0.0}
        for w in worlds
    }
    act_one = _fix("act-one", {w.name: float(h(w.name) != 1) for w in worlds})
    return RouterInput(
        "r", "e", "root", 0, worlds,
        {w.name: float(h(w.name) != 0) for w in worlds},
        TRIGGER, 1.0,
        local_fixes=(act_one,),
        signals=(
            Signal("X", ("X",), x_law, 0.05, 0.0, 0.0, 0.0, 1.0),
            Signal("Z", ("Z",), z_law, 0.05, 0.0, 0.0, 0.0, 1.0),
            Signal("XZ", ("X", "Z"), joint, 0.1, 0.0, 0.0, 0.0, 1.0),
        ),
    )


def test_xor_singletons_have_zero_gross_and_bundle_resolves() -> None:
    decision = route(_xor_request())
    by_name = {s.signal: s for s in decision.signals}
    assert by_name["X"].gross_evsi == 0.0 and by_name["Z"].gross_evsi == 0.0
    assert by_name["X"].net_value < 0 and by_name["Z"].net_value < 0
    assert by_name["XZ"].gross_evsi == 0.5
    assert by_name["XZ"].net_value == 0.4
    assert (decision.action, decision.target) == (ACQUIRE_VOI_SIGNAL, "XZ")


def test_uninformative_paid_read_has_negative_net_value() -> None:
    flat = {"local": {"L": 0.5, "D": 0.5, "?": 0.0}, "drift": {"L": 0.5, "D": 0.5, "?": 0.0}}
    noise = Signal("noise", ("noise",), flat, 0.05, 0.0, 0.0, 0.0, 1.0)
    decision = route(_worked(signals=(noise,)))
    assert decision.signals[0].gross_evsi == 0.0
    assert decision.signals[0].net_value == -0.05
    assert decision.action == KEEP_INCUMBENT_WITH_REOPEN_TRIGGER
    assert decision.reason == "uncertainty_cannot_change_action"


def test_missing_branch_lowers_value_of_a_receipt() -> None:
    lossy = Signal(
        "lossy",
        ("receipt",),
        {
            "local": {"L": 0.475, "D": 0.025, "?": 0.5},
            "drift": {"L": 0.025, "D": 0.475, "?": 0.5},
        },
        0.0, 0.0, 0.0, 0.0, 1.0,
    )
    decision = route(_worked(signals=(_receipt(0.0), lossy)))
    full, half = decision.signals
    assert half.gross_evsi == pytest.approx(full.gross_evsi / 2, abs=1e-10)


def test_all_price_components_are_charged() -> None:
    base = _receipt(0.0)
    signal = replace(base, acquisition=0.3, verification=0.2, delay=0.4, opportunity=0.28)
    decision = route(_worked(signals=(signal,)))
    assert decision.signals[0].total_cost == 1.18
    assert decision.signals[0].spend == 0.5
    assert decision.signals[0].net_value == 0.0
    assert decision.action == KEEP_INCUMBENT_WITH_REOPEN_TRIGGER


# ---------------------------------------------------------------------------
# tie rules, strictness and budget


def test_zero_gain_after_rounding_keeps_incumbent() -> None:
    fix = _fix("noise", {"local": 2.0 - 1e-12, "drift": 1e-12})
    decision = route(_worked(local_fixes=(fix,), signals=()))
    assert _option(decision, LOCAL_FIX).gain == 0.0
    assert decision.action == KEEP_INCUMBENT_WITH_REOPEN_TRIGGER


def test_ties_prefer_fix_over_study_and_declared_order() -> None:
    request = _three_class((0.2, 0.5, 0.3))
    fix_gain = 8 * 0.21 * 0.5 - 0.15
    study = replace(
        request.studies[0],
        horizon=1,
        cost=0.0,
        pass_probability={"N": 1.0, "L": 1.0, "S": 1.0},
        per_change_loss_delta={"N": fix_gain, "L": fix_gain, "S": fix_gain},
    )
    twin = replace(request.local_fixes[0], name="twin-remedy")
    decision = route(replace(request, studies=(study,), local_fixes=(request.local_fixes[0], twin)))
    gains = [v.gain for v in decision.options]
    assert gains[0] == gains[1] == gains[2]
    assert (decision.action, decision.target) == (LOCAL_FIX, "known-local-remedy")


def test_signal_ties_follow_declared_order() -> None:
    first = _receipt(0.18)
    second = replace(first, name="receipt-copy")
    decision = route(_worked(signals=(second, first)))
    assert decision.target == "receipt-copy"


def test_budget_and_registered_cap_bound_acquisition() -> None:
    over_budget = route(_worked(0.18, remaining_budget=0.1))
    assert not over_budget.signals[0].affordable
    assert over_budget.action == KEEP_INCUMBENT_WITH_REOPEN_TRIGGER
    assert over_budget.reason == "acquisition_fails_price"
    capped = route(_worked(signals=(replace(_receipt(0.18), registered_cap=0.1),)))
    assert capped.action == KEEP_INCUMBENT_WITH_REOPEN_TRIGGER
    with pytest.raises(DomainSdkError, match="registered cap"):
        apply_signal_return(_worked(0.18, remaining_budget=0.1), "receipt", "L")


def test_delay_and_opportunity_do_not_consume_budget() -> None:
    signal = replace(_receipt(0.0), delay=0.1, opportunity=0.08)
    decision = route(_worked(signals=(signal,), remaining_budget=0.0))
    assert decision.signals[0].affordable
    assert decision.action == ACQUIRE_VOI_SIGNAL


# ---------------------------------------------------------------------------
# guards: local fix, witness unlock, study dedup


@pytest.mark.parametrize(
    ("guard", "code"),
    [
        ("known_precondition", "missing_known_precondition"),
        ("failing_receiver_oracle", "missing_failing_receiver_oracle"),
        ("passing_near_miss", "missing_passing_near_miss"),
        ("reversible_bounded", "not_reversible_bounded"),
        ("authorized", "not_authorized"),
    ],
)
def test_each_local_fix_guard_fails_closed(guard: str, code: str) -> None:
    request = _worked(local_fixes=(_fix(**{guard: False}),), signals=(), worlds=(
        World("local", 0.99), World("drift", 0.01)))
    decision = route(request)
    option = _option(decision, LOCAL_FIX)
    assert option.gain is None and option.blockers == (code,)
    assert decision.action == KEEP_INCUMBENT_WITH_REOPEN_TRIGGER
    assert decision.reason == "no_safe_authorized_action"


def test_bought_witness_unlocks_fix_but_never_authority() -> None:
    gated = _fix(failing_receiver_oracle=False)
    request = _worked(
        local_fixes=(gated,), signals=(_receipt(0.18, unlocks={"L": ("enable",)}),)
    )
    decision = route(request)
    assert _option(decision, LOCAL_FIX).gain is None
    assert decision.signals[0].gross_evsi == 1.18
    assert decision.signals[0].expected_terminal_loss == 0.22
    assert decision.action == ACQUIRE_VOI_SIGNAL
    after = route(apply_signal_return(request, "receipt", "L"))
    assert after.action == LOCAL_FIX

    unauthorized = _fix(failing_receiver_oracle=False, authorized=False)
    locked = _worked(
        local_fixes=(unauthorized,), signals=(_receipt(0.18, unlocks={"L": ("enable",)}),)
    )
    locked_decision = route(locked)
    assert locked_decision.signals[0].gross_evsi == 0.0
    assert locked_decision.action == KEEP_INCUMBENT_WITH_REOPEN_TRIGGER
    still = route(apply_signal_return(locked, "receipt", "L"))
    assert _option(still, LOCAL_FIX).blockers == (
        "missing_failing_receiver_oracle",
        "not_authorized",
    )


@pytest.mark.parametrize(
    ("changes", "code"),
    [
        ({"pending_study_keys": frozenset({"family-7@edition-1"})}, "duplicate_pending"),
        ({"parked_negative_keys": frozenset({"family-7@edition-1"})}, "negative_disposition_parked"),
        ({"adopted_keys": frozenset({"family-7@edition-1"})}, "already_adopted"),
    ],
)
def test_study_is_deduplicated_and_negative_dispositions_persist(
    changes: dict[str, Any], code: str
) -> None:
    decision = route(_three_class((0.1, 0.1, 0.8), **changes))
    assert code in _option(decision, OPEN_DEDUPLICATED_STUDY).blockers
    assert decision.action != OPEN_DEDUPLICATED_STUDY
    if code == "duplicate_pending":
        assert decision.coalesced_into == ("family-7@edition-1",)
    else:
        assert decision.coalesced_into == ()


def test_repeated_occurrences_of_one_root_coalesce() -> None:
    request = _three_class((0.1, 0.1, 0.8))
    study = replace(request.studies[0], lead_roots=("root-1", "root-1", "root-1"))
    decision = route(replace(request, studies=(study,)))
    assert _option(decision, OPEN_DEDUPLICATED_STUDY).blockers == (
        "insufficient_independent_roots",
    )


def test_study_needs_capacity_authority_and_a_credible_alternative() -> None:
    request = _three_class((0.1, 0.1, 0.8))
    study = replace(request.studies[0], capacity_remaining=0, authorized=False)
    blocked = route(replace(request, studies=(study,)))
    assert _option(blocked, OPEN_DEDUPLICATED_STUDY).blockers == (
        "no_remaining_capacity",
        "not_authorized",
    )
    certain = route(_three_class((0.0, 0.0, 1.0)))
    assert "no_credible_alternative" in _option(certain, OPEN_DEDUPLICATED_STUDY).blockers


# ---------------------------------------------------------------------------
# keep: trigger, residual, containment, urgent path


def test_keep_carries_trigger_residual_containment_and_urgent_flag() -> None:
    decision = route(
        _worked(
            1.18,
            open_obligation="deliver repaired change to receiver",
            known_hazard=True,
            urgent_fix_pending=True,
        )
    )
    assert decision.action == KEEP_INCUMBENT_WITH_REOPEN_TRIGGER
    assert decision.reopen == TRIGGER
    assert decision.residual == "deliver repaired change to receiver"
    assert decision.containment_required and decision.urgent_path_first
    acquire = route(_worked(0.18, open_obligation="x", known_hazard=True))
    assert acquire.residual is None and acquire.reopen is None
    assert acquire.containment_required


def test_every_decision_uses_one_of_four_actions() -> None:
    cases = [_worked(0.18), _worked(1.18), _three_class((0.1, 0.1, 0.8)), _xor_request()]
    cases.append(_three_class((0.05, 0.9, 0.05)))
    assert {route(c).action for c in cases} == set(ROUTE_ACTIONS)


# ---------------------------------------------------------------------------
# fail-closed validation


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"worlds": (World("local", 0.7), World("drift", 0.2))}, "sum to 1"),
        ({"worlds": (World("local", 1.0), World("local", 0.0))}, "unique"),
        ({"worlds": ()}, "non-empty"),
        ({"worlds": (World("local", math.nan), World("drift", 0.3))}, "finite"),
        ({"incumbent_losses": {"local": 2.0}}, "missing"),
        ({"incumbent_losses": {"local": 2.0, "drift": 0.0, "other": 1.0}}, "extra"),
        ({"incumbent_losses": {"local": True, "drift": 0.0}}, "finite"),
        ({"incumbent_losses": {"local": math.inf, "drift": 0.0}}, "finite"),
        ({"reopen": ReopenTrigger("", 2_000, "event")}, "reopen owner"),
        ({"reopen": ReopenTrigger("owner", 2_000, " ")}, "reopen event"),
        ({"reopen": ReopenTrigger("owner", 1_000, "event")}, "expire after"),
        ({"remaining_budget": -1.0}, "remaining_budget"),
        ({"receiver": ""}, "receiver"),
        ({"contract": "self-improvement-router/2"}, "contract"),
        ({"known_hazard": 1}, "boolean"),
        ({"open_obligation": ""}, "open_obligation"),
        ({"pending_study_keys": {"x"}}, "frozenset"),
        ({"local_fixes": (_fix(), _fix())}, "local fix names"),
        ({"local_fixes": (_fix(cost=-0.1),)}, "cost"),
        ({"local_fixes": (_fix(authorized="yes"),)}, "boolean"),
        ({"signals": (_receipt(0.1), _receipt(0.2))}, "signal names"),
        ({"signals": (_receipt(-0.1),)}, "acquisition"),
        ({"signals": (_receipt(0.1, unlocks={"?": ("enable",)}),)}, "missing return"),
        ({"signals": (_receipt(0.1, unlocks={"L": ("ghost",)}),)}, "unknown fix"),
        ({"signals": (_receipt(0.1, unlocks={"Q": ("enable",)}),)}, "unknown outcome"),
    ],
)
def test_invalid_inputs_fail_closed(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(DomainSdkError, match=message):
        route(_worked(**changes))


@pytest.mark.parametrize(
    ("likelihood", "message"),
    [
        ({"local": {"L": 1.0}, "drift": {"L": 1.0}}, "missing/late/refused"),
        ({"local": {"L": 0.9, "?": 0.0}, "drift": {"L": 1.0, "?": 0.0}}, "sum to 1"),
        ({"local": {"L": 1.0, "?": 0.0}, "drift": {"D": 1.0, "?": 0.0}}, "alphabet"),
        ({"local": {"L": 1.0, "?": 0.0}}, "likelihood worlds differ"),
        ({"local": {"?": -0.5, "L": 1.5}, "drift": {"L": 1.0, "?": 0.0}}, ">= 0"),
    ],
)
def test_signal_return_law_fails_closed(likelihood: dict[str, Any], message: str) -> None:
    signal = replace(_receipt(0.1), likelihood=likelihood)
    with pytest.raises(DomainSdkError, match=message):
        route(_worked(signals=(signal,)))


def test_study_registration_fields_are_required() -> None:
    request = _three_class((0.1, 0.1, 0.8))
    for name in ("rival", "predicted_opposite", "owner", "stop_condition", "reopen_condition"):
        study = replace(request.studies[0], **{name: " "})
        with pytest.raises(DomainSdkError, match=name):
            route(replace(request, studies=(study,)))
    bad = replace(request.studies[0], pass_probability={"N": 0.1, "L": 0.1, "S": 1.2})
    with pytest.raises(DomainSdkError, match="<= 1"):
        route(replace(request, studies=(bad,)))
    with pytest.raises(DomainSdkError, match="study family keys"):
        route(replace(request, studies=(request.studies[0], request.studies[0])))


def test_impossible_or_unknown_returns_fail_closed() -> None:
    certain = Signal(
        "certain",
        ("certain",),
        {"local": {"L": 1.0, "?": 0.0}, "drift": {"L": 1.0, "?": 0.0}},
        0.0, 0.0, 0.0, 0.0, 1.0,
    )
    request = _worked(signals=(certain,))
    with pytest.raises(DomainSdkError, match="zero predictive probability"):
        apply_signal_return(request, "certain", "?")
    with pytest.raises(DomainSdkError, match="no outcome"):
        apply_signal_return(request, "certain", "D")
    with pytest.raises(DomainSdkError, match="unknown signal"):
        apply_signal_return(request, "absent", "L")


# ---------------------------------------------------------------------------
# determinism, wire form and purity


def test_wire_round_trip_is_exact_and_replays_identically() -> None:
    for request in (_worked(0.18), _three_class((0.1, 0.1, 0.8)), _xor_request()):
        doc = json.loads(json.dumps(request.to_dict()))
        parsed = router_input_from_dict(doc)
        assert parsed.digest() == request.digest()
        assert route(parsed) == route(request)
        first = json.dumps(route(request).to_dict(), sort_keys=True)
        assert first == json.dumps(route(parsed).to_dict(), sort_keys=True)


def test_wire_form_rejects_unknown_and_missing_fields() -> None:
    doc = _worked(0.18).to_dict()
    with pytest.raises(DomainSdkError, match="unknown fields"):
        router_input_from_dict({**doc, "budget_override": 99})
    without = {k: v for k, v in doc.items() if k != "reopen"}
    with pytest.raises(DomainSdkError, match="missing fields"):
        router_input_from_dict(without)
    fixes = [{**doc["local_fixes"][0], "force": True}]
    with pytest.raises(DomainSdkError, match="unknown fields"):
        router_input_from_dict({**doc, "local_fixes": fixes})
    with pytest.raises(DomainSdkError, match="must be an object"):
        router_input_from_dict([])  # type: ignore[arg-type]


def test_digest_changes_with_any_decision_relevant_field() -> None:
    base = _worked(0.18)
    assert base.digest() != _worked(0.19).digest()
    assert base.digest() != replace(base, edition="edition-2").digest()
    assert route(base).input_digest == base.digest()


def test_module_is_pure_and_domain_neutral() -> None:
    text = MODULE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(text)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            imported.add(node.module.split(".")[0])
    assert imported <= {"__future__", "math", "collections", "dataclasses", "typing"}
    vertical = re.compile(
        r"\b(products?|writing|research|media|business|presentation|ai-system-building|"
        r"code-review-workflows|code-workflows)\b",
        re.IGNORECASE,
    )
    assert vertical.search(text) is None
    for token in ("open(", "os.environ", "write_text", "write_bytes", "noqa", "type: ignore"):
        assert token not in text
