"""Tests for growth_bounds.py and growth-weighted compounding cost-flow in attention.py."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from managed_ai_domain_sdk import (
    CANDIDATE_STRUCTURE_NAMES,
    GROWTH_BOUNDS_SCHEMA,
    CapacityBounds,
    ControlModePolicy,
    CostFlowStep,
    DomainSdkError,
    GrowthTrajectory,
    NoOutageSolverContract,
    WorkloadProfile,
    compute_compounding_cost,
    compute_growth_multiplier,
    evaluate_complexity_ceiling,
    optimize_structure,
    step_growth_multiplier,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) if os.name == "nt" else 0


def test_growth_trajectories_and_time_to_cliff_across_all_five_classes() -> None:
    static = GrowthTrajectory("static_bounded", n0=16.0)
    assert static.n_at(100.0) == 16.0
    assert static.time_to_cliff(32.0) is None
    assert static.time_to_cliff(16.0) == 0.0

    linear = GrowthTrajectory("linear_append", n0=10.0, lam=5.0)
    assert linear.n_at(4.0) == 30.0
    assert linear.time_to_cliff(30.0) == pytest.approx(4.0)

    stable_q = GrowthTrajectory("equilibrium_queue", lam=50.0, mu=100.0)
    assert stable_q.n_at(1000.0) == pytest.approx(1.0)
    assert stable_q.time_to_cliff(10.0) is None

    blowup_q = GrowthTrajectory("equilibrium_queue", n0=10.0, lam=120.0, mu=100.0)
    assert blowup_q.n_at(3.0) == pytest.approx(70.0)
    assert blowup_q.time_to_cliff(70.0) == pytest.approx(3.0)

    critical_q = GrowthTrajectory("equilibrium_queue", n0=0.0, lam=16.0, mu=16.0)
    assert critical_q.n_at(4.0) == pytest.approx(8.0)
    assert critical_q.time_to_cliff(8.0) == pytest.approx(4.0)

    product = GrowthTrajectory(
        "relational_product", kappa=1.0, u0=10.0, lam_u=2.0, i0=5.0, lam_i=1.0
    )
    n_at_5 = product.n_at(5.0)
    assert n_at_5 == pytest.approx(200.0)
    assert product.time_to_cliff(200.0) == pytest.approx(5.0)

    comb = GrowthTrajectory("combinatorial", n0=1.0, branch_b=2.0, d0=2.0, lam_d=1.0)
    assert comb.n_at(3.0) == pytest.approx(32.0)
    assert comb.time_to_cliff(32.0) == pytest.approx(3.0)


@pytest.mark.parametrize(
    ("n", "read", "write", "memory", "drift", "display", "winner", "rule"),
    [
        (
            63,
            1,
            0.5,
            0.001,
            32.6664,
            88.632,
            "sorted_vec_binsearch_ologn",
            "persistent_index_with_m2_guard",
        ),
        (63, 1, 0.5, 0.001, 32.6668, 88.632, "flat_scan_on", "keep_linear"),
        (
            36,
            1 / 86400,
            0,
            0,
            0,
            0.0005,
            "sorted_vec_binsearch_ologn",
            "persistent_index_with_m2_guard",
        ),
        (63, 0, 0, 0, 0, 0, "btree_ordered_ologn", "persistent_index_with_m2_guard"),
    ],
)
def test_optimizer_ranks_before_rounding(
    n: int,
    read: float,
    write: float,
    memory: float,
    drift: float,
    display: float,
    winner: str,
    rule: str,
) -> None:
    for scale in (1, 10):
        result = optimize_structure(
            GrowthTrajectory("static_bounded", n0=n),
            CapacityBounds(n, n, n, n, "compile_time_const"),
            WorkloadProfile(
                read_rate_r=read * scale,
                write_rate_w=write * scale,
                alpha_mem=memory * scale,
                beta_drift=drift * scale,
                latency_budget_ns=1000,
                memory_budget_bytes=100_000,
                requires_range_or_order=True,
            ),
        )
        costs = {c["structure"]: c["objective_cost"] for c in result["candidates"]}
        assert result["feasible_count"] == 3
        assert all(cost == round(cost, 4) for cost in costs.values())
        if scale == 1:
            assert costs["flat_scan_on"] == costs["sorted_vec_binsearch_ologn"] == display
        assert result["optimal_structure"] == winner
        assert result["decision_rule"] == rule


def test_optimizer_o1_vs_ologn_tradeoff_and_small_const_linear_preference() -> None:
    # 1. Hard-bounded small const table (N=12 <= 32) prefers flat_scan_on + keep_linear
    small_const = optimize_structure(
        GrowthTrajectory("static_bounded", n0=12.0),
        CapacityBounds(12.0, 12.0, 12.0, 12.0, "compile_time_const"),
        WorkloadProfile(
            read_rate_r=10_000.0,
            write_rate_w=0.0,
            latency_budget_ns=500.0,
            memory_budget_bytes=8192,
            requires_range_or_order=False,
        ),
    )
    assert small_const["schema"] == GROWTH_BOUNDS_SCHEMA
    assert small_const["optimal_structure"] == "flat_scan_on"
    assert small_const["decision_rule"] == "keep_linear"
    assert tuple(c["structure"] for c in small_const["candidates"]) == CANDIDATE_STRUCTURE_NAMES

    # 2. Point lookup at medium N picks O(1) index; range/order query disqualifies O(1) -> O(log N)
    bounded_traj = GrowthTrajectory("linear_append", n0=500.0, lam=10.0)
    bounded_env = CapacityBounds(100.0, 50_000.0, 2_000.0, 10_000.0, "compaction_or_window")

    point_res = optimize_structure(
        bounded_traj,
        bounded_env,
        WorkloadProfile(
            read_rate_r=10_000.0,
            write_rate_w=200.0,
            latency_budget_ns=500.0,
            memory_budget_bytes=50_000_000,
            requires_range_or_order=False,
        ),
    )
    assert point_res["optimal_structure"] in ("hash_direct_o1", "materialized_cache_o1")
    assert point_res["decision_rule"] == "persistent_index_with_m2_guard"

    range_res = optimize_structure(
        bounded_traj,
        bounded_env,
        WorkloadProfile(
            read_rate_r=10_000.0,
            write_rate_w=200.0,
            latency_budget_ns=500.0,
            memory_budget_bytes=50_000_000,
            requires_range_or_order=True,
        ),
    )
    assert range_res["optimal_structure"] in ("sorted_vec_binsearch_ologn", "btree_ordered_ologn")
    by_name = {c["structure"]: c for c in range_res["candidates"]}
    assert by_name["hash_direct_o1"]["feasible"] is False
    assert "lacks_range_or_order" in by_name["hash_direct_o1"]["infeasible_reasons"]
    assert by_name["materialized_cache_o1"]["feasible"] is False


def test_optimizer_intra_call_ephemeral_and_unbounded_blowup_rules() -> None:
    ephem = optimize_structure(
        GrowthTrajectory("relational_product", kappa=1.0, u0=200.0, i0=200.0),
        CapacityBounds(1.0, None, 200.0, 2000.0, "none_assumed"),
        WorkloadProfile(
            read_rate_r=2000.0,
            write_rate_w=200.0,
            latency_budget_ns=5_000.0,
            memory_budget_bytes=64_000_000,
            mutation_surfaces_k=4,
            scope="intra_call",
        ),
    )
    assert ephem["decision_rule"] == "ephemeral_local_map"
    assert all(c["k_drift"] == 0.0 for c in ephem["candidates"])

    blowup = optimize_structure(
        GrowthTrajectory("linear_append", n0=10.0, lam=500.0),
        CapacityBounds(0.0, None, 200.0, 5_000.0, "none_assumed"),
        WorkloadProfile(
            read_rate_r=2000.0,
            write_rate_w=500.0,
            latency_budget_ns=5_000.0,
            memory_budget_bytes=64_000_000,
        ),
    )
    assert blowup["decision_rule"] == "enforce_bound_or_evict"
    assert blowup["time_to_cliff"] is not None


def test_complexity_ceiling_policy_and_three_layer_no_outage_solver_contract() -> None:
    bounded_small = CapacityBounds(1.0, 16.0, 8.0, 16.0, "compile_time_const")
    unbounded = CapacityBounds(1.0, None, 50.0, 500.0, "none_assumed")

    assert evaluate_complexity_ceiling(
        asymptotic_class="O(N)", hot_or_growing=True, bounds=unbounded
    )["compliant"] is True

    assert evaluate_complexity_ceiling(
        asymptotic_class="O(N log N)",
        hot_or_growing=True,
        bounds=unbounded,
        exception_claim="E1_info_theoretic_or_output_bound",
    )["compliant"] is True

    assert evaluate_complexity_ceiling(
        asymptotic_class="O(N^2)",
        hot_or_growing=True,
        bounds=bounded_small,
        exception_claim="E2_hard_bounded_small_n",
    )["compliant"] is True
    assert evaluate_complexity_ceiling(
        asymptotic_class="O(N^2)",
        hot_or_growing=True,
        bounds=unbounded,
        exception_claim="E2_hard_bounded_small_n",
    )["compliant"] is False

    assert evaluate_complexity_ceiling(
        asymptotic_class="O(N^2)",
        hot_or_growing=False,
        bounds=unbounded,
        exception_claim="E3_cold_offline_amortized",
    )["compliant"] is True
    assert evaluate_complexity_ceiling(
        asymptotic_class="O(N^2)",
        hot_or_growing=True,
        bounds=unbounded,
        exception_claim="E3_cold_offline_amortized",
    )["compliant"] is False

    # E4: Naive fail-closed cap without Layer 1 decomposition or Layer 2/3 contract is REJECTED
    naive_e4 = evaluate_complexity_ceiling(
        asymptotic_class="O(b^d)",
        hot_or_growing=True,
        bounds=unbounded,
        exception_claim="E4_no_outage_solver",
        solver_contract=NoOutageSolverContract(layer1_tractable_decomp_or_poly_fragment=False),
    )
    assert naive_e4["compliant"] is False
    assert naive_e4["ceiling_violation"] is True

    # E4: Layer 1 + Layer 2 anytime feasible fallback with <= 70% headroom alert is ACCEPTED
    anytime_e4 = evaluate_complexity_ceiling(
        asymptotic_class="O(b^d)",
        hot_or_growing=True,
        bounds=unbounded,
        exception_claim="E4_no_outage_solver",
        solver_contract=NoOutageSolverContract(
            layer1_tractable_decomp_or_poly_fragment=True,
            layer2_anytime_feasible_fallback=True,
            headroom_alert_threshold=0.70,
        ),
    )
    assert anytime_e4["compliant"] is True

    # E4: Headroom alert threshold > 0.70 is REJECTED
    late_alert_e4 = evaluate_complexity_ceiling(
        asymptotic_class="O(b^d)",
        hot_or_growing=True,
        bounds=unbounded,
        exception_claim="E4_no_outage_solver",
        solver_contract=NoOutageSolverContract(
            layer1_tractable_decomp_or_poly_fragment=True,
            layer2_anytime_feasible_fallback=True,
            headroom_alert_threshold=0.90,
        ),
    )
    assert late_alert_e4["compliant"] is False

    # E4: Layer 1 + Layer 3 security circuit breaker WITH P0 alerting is ACCEPTED
    sec_e4 = evaluate_complexity_ceiling(
        asymptotic_class="O(b^d)",
        hot_or_growing=True,
        bounds=unbounded,
        exception_claim="E4_no_outage_solver",
        solver_contract=NoOutageSolverContract(
            layer1_tractable_decomp_or_poly_fragment=True,
            layer3_security_invariant_circuit_breaker=True,
            p0_alert_on_valid_input_trip=True,
        ),
    )
    assert sec_e4["compliant"] is True


def test_growth_weighted_compounding_cost_and_backward_compatibility(tmp_path: Path) -> None:
    steps = [
        CostFlowStep(
            "bounded_const_scan",
            daily_frequency=100.0,
            unit_cost=1.0,
            growth_class="static_bounded",
            enforced_by="compile_time_const",
            control_mode="elastic_bandwidth",
            read_share=0.5,
        ),
        CostFlowStep(
            "unbounded_cache_scan",
            daily_frequency=100.0,
            unit_cost=1.0,
            growth_class="linear_append",
            enforced_by="none_assumed",
            control_mode="brittle_internal_hard_ceiling",
            read_share=0.9,
            ceiling_violation=True,
        ),
    ]

    # Legacy mode (weight_by_growth=False) keeps exact legacy keys and tie-breaking
    legacy_a = compute_compounding_cost(steps, horizon_days=30)
    legacy_b = compute_compounding_cost(
        [
            CostFlowStep("bounded_const_scan", daily_frequency=100.0, unit_cost=1.0),
            CostFlowStep("unbounded_cache_scan", daily_frequency=100.0, unit_cost=1.0),
        ],
        horizon_days=30,
    )
    assert legacy_a["content_sha256"] == legacy_b["content_sha256"]
    assert "growth_weighted_daily_cost" not in legacy_a

    # Growth-weighted mode elevates unbounded brittle cliff far above hard-bounded const scan
    weighted = compute_compounding_cost(steps, horizon_days=30, weight_by_growth=True)
    assert weighted["growth_bounds_schema"] == GROWTH_BOUNDS_SCHEMA
    assert weighted["top_growth_cliff_step"] == "unbounded_cache_scan"
    assert weighted["top_leverage_step"] == "unbounded_cache_scan"
    assert step_growth_multiplier(steps[1]) > step_growth_multiplier(steps[0]) * 20.0

    # Unverified E4 solver contract doubles weight vs verified
    m_ok = compute_growth_multiplier(
        growth_class="combinatorial",
        enforced_by="explicit_cap_or_limit",
        solver_contract_verified=True,
    )
    m_bad = compute_growth_multiplier(
        growth_class="combinatorial",
        enforced_by="explicit_cap_or_limit",
        solver_contract_verified=False,
    )
    assert m_bad == pytest.approx(m_ok * 2.0)

    # CLI compounding-cost supports weight_by_growth=true
    inp = tmp_path / "growth_cost.json"
    inp.write_text(
        json.dumps(
            {
                "horizon_days": 30,
                "weight_by_growth": True,
                "steps": [
                    {
                        "step_id": "safe_const",
                        "daily_frequency": 100.0,
                        "unit_cost": 1.0,
                        "growth_class": "static_bounded",
                        "enforced_by": "compile_time_const",
                    },
                    {
                        "step_id": "unbounded_append",
                        "daily_frequency": 100.0,
                        "unit_cost": 1.0,
                        "growth_class": "linear_append",
                        "enforced_by": "none_assumed",
                        "control_mode": "brittle_internal_hard_ceiling",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    proc = subprocess.run(
        [sys.executable, "-B", "-m", "managed_ai_domain_sdk", "compounding-cost", str(inp)],
        capture_output=True,
        text=True,
        check=False,
        env=env,
        creationflags=CREATE_NO_WINDOW,
    )
    assert proc.returncode == 0, proc.stderr
    cli_doc = json.loads(proc.stdout)
    assert cli_doc["top_growth_cliff_step"] == "unbounded_append"


def test_growth_bounds_validation_rejects_invalid_inputs() -> None:
    with pytest.raises(DomainSdkError, match="n_p99"):
        CapacityBounds(10.0, 20.0, 15.0, 12.0, "explicit_cap_or_limit").validate()
    with pytest.raises(DomainSdkError, match="watermark band"):
        ControlModePolicy(mode="elastic_bandwidth", w_low=0.9, w_high=0.5).validate()
    with pytest.raises(DomainSdkError, match="safety_boundary_reason"):
        ControlModePolicy(mode="hard_ceiling_safety_only", safety_boundary_reason=None).validate()
    with pytest.raises(DomainSdkError, match="read_share"):
        CostFlowStep("bad", daily_frequency=1.0, unit_cost=1.0, read_share=1.5).validate()
