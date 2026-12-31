"""Cross-domain `growth-bounds/1` capacity model, complexity optimizer, and control-mode policies.

Frames structure/complexity selection as a constrained cost-optimization problem over:
  S in {flat_scan_on, sorted_vec_binsearch_ologn, btree_ordered_ologn,
        hash_direct_o1, materialized_cache_o1}

  min_S  r * T_read(S, N) + w * T_write(S, N) + alpha * M(S, N) + beta * K_drift(S)

subject to tail-latency, memory, and query-capability SLAs over [n_min, n_max].
Encodes the Default Complexity Ceiling Policy (<= O(N), O(N log N) where info-theoretically
required), the 4 justified > O(N) exception classes (including the 3-layer No-Outage Solver
Contract for E4), and Flexible Bandwidth vs. Brittle Hard Ceilings control modes.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .types import GROWTH_BOUNDS_SCHEMA, require, seal_document

SMALL_BOUND_MAX_N: int = 32
SOLVER_HEADROOM_ALERT_THRESHOLD: float = 0.70

GROWTH_CLASS_WEIGHTS: dict[str, float] = {
    "static_bounded": 1.0,
    "equilibrium_queue": 1.25,
    "equilibrium_queue_blowup": 4.0,
    "linear_append": 2.5,
    "relational_product": 4.0,
    "combinatorial": 8.0,
}

ENFORCED_BOUND_FACTORS: dict[str, float] = {
    "compile_time_const": 0.5,
    "explicit_cap_or_limit": 1.0,
    "ttl_or_lru_eviction": 0.9,
    "compaction_or_window": 0.9,
    "pagination": 0.85,
    "none_assumed": 2.0,
}

CONTROL_MODE_FACTORS: dict[str, float] = {
    "elastic_bandwidth": 1.0,
    "hard_ceiling_safety_only": 1.0,
    "brittle_internal_hard_ceiling": 1.75,
}

GROWTH_CLASSES: tuple[str, ...] = (
    "static_bounded",
    "linear_append",
    "equilibrium_queue",
    "relational_product",
    "combinatorial",
)

ENFORCED_BY_VALUES: tuple[str, ...] = tuple(ENFORCED_BOUND_FACTORS.keys())
CONTROL_MODES: tuple[str, ...] = tuple(CONTROL_MODE_FACTORS.keys())

CANDIDATE_STRUCTURE_NAMES: tuple[str, ...] = (
    "flat_scan_on",
    "sorted_vec_binsearch_ologn",
    "btree_ordered_ologn",
    "hash_direct_o1",
    "materialized_cache_o1",
)

DECISION_RULES: tuple[str, ...] = (
    "keep_linear",
    "ephemeral_local_map",
    "persistent_index_with_m2_guard",
    "enforce_bound_or_evict",
    "infeasible_sla",
)

ASYMPTOTIC_CLASSES: tuple[str, ...] = (
    "O(1)",
    "O(log N)",
    "O(N)",
    "O(N log N)",
    "O(N^2)",
    "O(U*I)",
    "O(b^d)",
)

CEILING_EXCEPTIONS: tuple[str, ...] = (
    "none",
    "E1_info_theoretic_or_output_bound",
    "E2_hard_bounded_small_n",
    "E3_cold_offline_amortized",
    "E4_no_outage_solver",
)

WORKLOAD_SCOPES: tuple[str, ...] = ("intra_call", "persistent_cross_call")


@dataclass(frozen=True)
class CapacityBounds:
    """Envelope [n_min, n_max] and quantiles [n_p50, n_p99] with enforcement provenance."""

    n_min: float
    n_max: float | None
    n_p50: float
    n_p99: float
    enforced_by: str

    def validate(self) -> None:
        require(self.n_min >= 0.0 and math.isfinite(self.n_min), "n_min must be finite >= 0")
        require(
            math.isfinite(self.n_p50) and self.n_p50 >= self.n_min,
            "n_p50 must be finite and >= n_min",
        )
        require(
            math.isfinite(self.n_p99) and self.n_p99 >= self.n_p50,
            "n_p99 must be finite and >= n_p50",
        )
        if self.n_max is not None:
            require(
                math.isfinite(self.n_max) and self.n_max >= self.n_p99,
                "finite n_max must be >= n_p99",
            )
        require(
            self.enforced_by in ENFORCED_BOUND_FACTORS,
            f"enforced_by {self.enforced_by!r} must be one of {list(ENFORCED_BY_VALUES)}",
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "enforced_by": self.enforced_by,
            "n_max": self.n_max,
            "n_min": self.n_min,
            "n_p50": self.n_p50,
            "n_p99": self.n_p99,
        }


@dataclass(frozen=True)
class GrowthTrajectory:
    """Parametric growth trajectory N(t) and inverse time-to-cliff t* = N^{-1}(N*)."""

    growth_class: str
    n0: float = 0.0
    lam: float = 0.0
    mu: float = 0.0
    kappa: float = 1.0
    u0: float = 1.0
    lam_u: float = 0.0
    i0: float = 1.0
    lam_i: float = 0.0
    branch_b: float = 2.0
    d0: float = 1.0
    lam_d: float = 0.0

    def validate(self) -> None:
        require(
            self.growth_class in GROWTH_CLASSES,
            f"growth_class {self.growth_class!r} must be one of {list(GROWTH_CLASSES)}",
        )
        for name, val in (
            ("n0", self.n0),
            ("lam", self.lam),
            ("mu", self.mu),
            ("kappa", self.kappa),
            ("u0", self.u0),
            ("lam_u", self.lam_u),
            ("i0", self.i0),
            ("lam_i", self.lam_i),
            ("d0", self.d0),
            ("lam_d", self.lam_d),
        ):
            require(val >= 0.0 and math.isfinite(val), f"{name} must be finite >= 0")
        require(
            self.branch_b >= 1.0 and math.isfinite(self.branch_b),
            "branch_b must be finite >= 1",
        )

    def n_at(self, t: float) -> float:
        self.validate()
        t_pos = max(0.0, t)
        gc = self.growth_class
        if gc == "static_bounded":
            return self.n0
        if gc == "linear_append":
            return self.n0 + self.lam * t_pos
        if gc == "equilibrium_queue":
            if self.mu > 0.0 and self.lam < self.mu:
                rho = self.lam / self.mu
                steady = rho / (1.0 - rho)
                return max(steady, self.n0 - (self.mu - self.lam) * t_pos)
            if self.lam > self.mu:
                return self.n0 + (self.lam - self.mu) * t_pos
            return self.n0 + math.sqrt(self.lam * t_pos)
        if gc == "relational_product":
            return self.kappa * (self.u0 + self.lam_u * t_pos) * (self.i0 + self.lam_i * t_pos)
        if self.n0 == 0.0:
            return 0.0
        if self.branch_b == 1.0:
            return self.n0
        exp = self.d0 + self.lam_d * t_pos
        log_val = math.log(self.n0) + exp * math.log(self.branch_b)
        if log_val >= math.log(sys.float_info.max):
            return float("inf")
        return math.exp(log_val)

    def time_to_cliff(self, n_star: float) -> float | None:
        """Return inverse t* = N^{-1}(N*), or None when N(t) never reaches N*."""
        self.validate()
        if n_star <= 0.0:
            return 0.0
        gc = self.growth_class
        if gc == "static_bounded":
            return 0.0 if self.n0 >= n_star else None
        if gc == "linear_append":
            if self.n0 >= n_star:
                return 0.0
            return ((n_star - self.n0) / self.lam) if self.lam > 0.0 else None
        if gc == "equilibrium_queue":
            return self._queue_time_to_cliff(n_star)
        if gc == "relational_product":
            return self._product_time_to_cliff(n_star)
        return self._combinatorial_time_to_cliff(n_star)

    def _queue_time_to_cliff(self, n_star: float) -> float | None:
        if self.mu > 0.0 and self.lam < self.mu:
            rho = self.lam / self.mu
            steady = rho / (1.0 - rho)
            return 0.0 if max(self.n0, steady) >= n_star else None
        if self.n0 >= n_star:
            return 0.0
        if self.lam > self.mu:
            return (n_star - self.n0) / (self.lam - self.mu)
        return (((n_star - self.n0) ** 2) / self.lam) if self.lam > 0.0 else None

    def _product_time_to_cliff(self, n_star: float) -> float | None:
        if self.kappa * self.u0 * self.i0 >= n_star:
            return 0.0
        if self.kappa <= 0.0:
            return None
        a = self.lam_u * self.lam_i
        b = self.u0 * self.lam_i + self.i0 * self.lam_u
        c = self.u0 * self.i0 - (n_star / self.kappa)
        if a == 0.0:
            return (-c / b) if b > 0.0 else None
        disc = b * b - 4.0 * a * c
        return max(0.0, (-b + math.sqrt(disc)) / (2.0 * a)) if disc >= 0.0 else None

    def _combinatorial_time_to_cliff(self, n_star: float) -> float | None:
        if self.n0 <= 0.0:
            return None
        if self.branch_b <= 1.0:
            return 0.0 if self.n0 >= n_star else None
        if math.log(self.n0) + self.d0 * math.log(self.branch_b) >= math.log(n_star):
            return 0.0
        if self.lam_d <= 0.0:
            return None
        d_star = math.log(n_star / self.n0, self.branch_b)
        return max(0.0, (d_star - self.d0) / self.lam_d)

    def has_unbounded_growth(self) -> bool:
        gc = self.growth_class
        if gc == "linear_append":
            return self.lam > 0.0
        if gc == "equilibrium_queue":
            return self.lam >= self.mu and self.lam > 0.0
        if gc == "relational_product":
            return self.kappa > 0.0 and (
                (self.lam_u > 0.0 and (self.i0 > 0.0 or self.lam_i > 0.0))
                or (self.lam_i > 0.0 and (self.u0 > 0.0 or self.lam_u > 0.0))
            )
        if gc == "combinatorial":
            return self.n0 > 0.0 and self.branch_b > 1.0 and self.lam_d > 0.0
        return False


@dataclass(frozen=True)
class WorkloadProfile:
    """Read/write workload, SLA budgets, query capabilities, and M2 drift exposure."""

    read_rate_r: float
    write_rate_w: float
    latency_budget_ns: float
    memory_budget_bytes: int
    requires_range_or_order: bool = False
    mutation_surfaces_k: int = 1
    alpha_mem: float = 1e-3
    beta_drift: float = 500.0
    entry_bytes: int = 64
    scope: str = "persistent_cross_call"

    def validate(self) -> None:
        require(
            self.read_rate_r >= 0.0 and math.isfinite(self.read_rate_r),
            "read_rate_r must be finite >= 0",
        )
        require(
            self.write_rate_w >= 0.0 and math.isfinite(self.write_rate_w),
            "write_rate_w must be finite >= 0",
        )
        require(
            self.latency_budget_ns > 0.0 and math.isfinite(self.latency_budget_ns),
            "latency_budget_ns must be finite > 0",
        )
        require(self.memory_budget_bytes >= 1, "memory_budget_bytes must be >= 1")
        require(self.mutation_surfaces_k >= 0, "mutation_surfaces_k must be >= 0")
        require(self.alpha_mem >= 0.0 and math.isfinite(self.alpha_mem), "alpha_mem must be >= 0")
        require(
            self.beta_drift >= 0.0 and math.isfinite(self.beta_drift), "beta_drift must be >= 0"
        )
        require(self.entry_bytes >= 1, "entry_bytes must be >= 1")
        require(
            self.scope in WORKLOAD_SCOPES,
            f"scope {self.scope!r} must be one of {list(WORKLOAD_SCOPES)}",
        )


@dataclass(frozen=True)
class ControlModePolicy:
    """Flexible Bandwidth vs. Brittle Hard Ceilings control classification."""

    mode: str = "elastic_bandwidth"
    w_low: float | None = 0.60
    w_high: float | None = 0.85
    mechanism: str = "proportional_pacing_and_eviction"
    safety_boundary_reason: str | None = None

    def validate(self) -> None:
        require(
            self.mode in CONTROL_MODE_FACTORS,
            f"control_mode {self.mode!r} must be one of {list(CONTROL_MODES)}",
        )
        if self.mode == "elastic_bandwidth":
            require(
                self.w_low is not None
                and self.w_high is not None
                and math.isfinite(self.w_low)
                and math.isfinite(self.w_high)
                and 0.0 <= self.w_low < self.w_high,
                "elastic_bandwidth requires finite watermark band 0 <= w_low < w_high",
            )
        elif self.mode == "hard_ceiling_safety_only":
            require(
                bool((self.safety_boundary_reason or "").strip()),
                "hard_ceiling_safety_only requires an explicit safety_boundary_reason",
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "mechanism": self.mechanism,
            "mode": self.mode,
            "safety_boundary_reason": self.safety_boundary_reason,
            "w_high": self.w_high,
            "w_low": self.w_low,
        }


@dataclass(frozen=True)
class NoOutageSolverContract:
    """3-layer No-Outage Solver Contract required for E4 (> O(N) exact/CSP solvers).

    Layer 1: tractable fragment or structural decomposition (connected components / bounded
             treewidth / Horn or stratified Datalog) so routine traffic never hits the cliff.
    Layer 2: anytime feasible-fallback (O(N)/O(N log N) guaranteed-feasible warm-start, return
             best valid feasible solution on expiry) + headroom alert at <= 70% budget use.
    Layer 3: fail-closed circuit breaker ONLY for hard security/auth invariants where
             false-allow is catastrophic, with P0 alerting on any valid-input trip.
    """

    layer1_tractable_decomp_or_poly_fragment: bool
    layer2_anytime_feasible_fallback: bool = False
    headroom_alert_threshold: float = SOLVER_HEADROOM_ALERT_THRESHOLD
    layer3_security_invariant_circuit_breaker: bool = False
    p0_alert_on_valid_input_trip: bool = False

    def is_compliant(self) -> bool:
        if not self.layer1_tractable_decomp_or_poly_fragment:
            return False
        layer2_ok = (
            self.layer2_anytime_feasible_fallback
            and math.isfinite(self.headroom_alert_threshold)
            and 0.0 < self.headroom_alert_threshold <= SOLVER_HEADROOM_ALERT_THRESHOLD
        )
        layer3_ok = self.layer3_security_invariant_circuit_breaker and (
            self.p0_alert_on_valid_input_trip
        )
        return layer2_ok or layer3_ok

    def to_dict(self) -> dict[str, Any]:
        return {
            "compliant": self.is_compliant(),
            "headroom_alert_threshold": self.headroom_alert_threshold,
            "layer1_tractable_decomp_or_poly_fragment": (
                self.layer1_tractable_decomp_or_poly_fragment
            ),
            "layer2_anytime_feasible_fallback": self.layer2_anytime_feasible_fallback,
            "layer3_security_invariant_circuit_breaker": (
                self.layer3_security_invariant_circuit_breaker
            ),
            "p0_alert_on_valid_input_trip": self.p0_alert_on_valid_input_trip,
        }


@dataclass(frozen=True)
class StructureCostModel:
    """Latency (ns), memory (bytes), query capability, and M2 drift model for one candidate S."""

    name: str
    supports_range_order: bool
    read_ns_fn: Callable[[float], float]
    write_ns_fn: Callable[[float], float]
    mem_bytes_fn: Callable[[float, int], int]
    k_drift_factor: float


CANDIDATE_STRUCTURES: tuple[StructureCostModel, ...] = (
    StructureCostModel(
        name="flat_scan_on",
        supports_range_order=True,
        read_ns_fn=lambda n: 3.0 + 1.2 * n,
        write_ns_fn=lambda n: 12.0,
        mem_bytes_fn=lambda n, b: int(n * b),
        k_drift_factor=0.0,
    ),
    StructureCostModel(
        name="sorted_vec_binsearch_ologn",
        supports_range_order=True,
        read_ns_fn=lambda n: 8.0 + 6.5 * math.log2(max(2.0, n + 1.0)),
        write_ns_fn=lambda n: 15.0 + 0.8 * n,
        mem_bytes_fn=lambda n, b: int(n * b),
        k_drift_factor=0.15,
    ),
    StructureCostModel(
        name="btree_ordered_ologn",
        supports_range_order=True,
        read_ns_fn=lambda n: 14.0 + 11.0 * math.log2(max(2.0, n + 1.0)),
        write_ns_fn=lambda n: 25.0 + 14.0 * math.log2(max(2.0, n + 1.0)),
        mem_bytes_fn=lambda n, b: int(n * b * 1.45),
        k_drift_factor=0.35,
    ),
    StructureCostModel(
        name="hash_direct_o1",
        supports_range_order=False,
        read_ns_fn=lambda n: 28.0 + 0.0002 * n,
        write_ns_fn=lambda n: 55.0,
        mem_bytes_fn=lambda n, b: int(n * (b + 24) * 2.0),
        k_drift_factor=0.45,
    ),
    StructureCostModel(
        name="materialized_cache_o1",
        supports_range_order=False,
        read_ns_fn=lambda n: 22.0 + 0.0001 * n,
        write_ns_fn=lambda n: 180.0,
        mem_bytes_fn=lambda n, b: int(n * (b + 48) * 2.5),
        k_drift_factor=1.0,
    ),
)


def _structure_objective(
    model: StructureCostModel,
    n: float,
    workload: WorkloadProfile,
) -> float:
    k_drift = (
        0.0
        if workload.scope == "intra_call"
        else model.k_drift_factor * workload.mutation_surfaces_k
    )
    return (
        workload.read_rate_r * model.read_ns_fn(n)
        + workload.write_rate_w * model.write_ns_fn(n)
        + workload.alpha_mem * model.mem_bytes_fn(n, workload.entry_bytes)
        + workload.beta_drift * k_drift
    )


def _solve_crossover_n_star(workload: WorkloadProfile) -> float | None:
    flat_model = CANDIDATE_STRUCTURES[0]
    alt_model = (
        CANDIDATE_STRUCTURES[2] if workload.requires_range_or_order else CANDIDATE_STRUCTURES[3]
    )
    lo = 1.0
    hi = 2.0
    while hi < 1e12 and _structure_objective(flat_model, hi, workload) <= _structure_objective(
        alt_model, hi, workload
    ):
        hi *= 2.0
    if _structure_objective(flat_model, hi, workload) <= _structure_objective(
        alt_model, hi, workload
    ):
        return None
    if _structure_objective(flat_model, lo, workload) > _structure_objective(
        alt_model, lo, workload
    ):
        return 1.0
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if _structure_objective(flat_model, mid, workload) > _structure_objective(
            alt_model, mid, workload
        ):
            hi = mid
        else:
            lo = mid
    return round(hi, 3)


def default_absent_bounds() -> CapacityBounds:
    """Fail-closed default capacity envelope when a workload omits bounds metadata."""
    return CapacityBounds(n_min=0.0, n_max=None, n_p50=0.0, n_p99=0.0, enforced_by="none_assumed")


def is_effectively_unbounded(trajectory: GrowthTrajectory, bounds: CapacityBounds) -> bool:
    """Return True when capacity is unbounded or merely assumed (`none_assumed`) under growth."""
    trajectory.validate()
    bounds.validate()
    if bounds.n_max is None:
        return trajectory.has_unbounded_growth() or bounds.enforced_by == "none_assumed"
    return bounds.enforced_by == "none_assumed" and trajectory.has_unbounded_growth()


def cost_flow_growth_class(trajectory: GrowthTrajectory) -> str:
    """Map a `GrowthTrajectory` to its `GROWTH_CLASS_WEIGHTS` key, distinguishing queue blowup."""
    trajectory.validate()
    if trajectory.growth_class == "equilibrium_queue" and trajectory.has_unbounded_growth():
        return "equilibrium_queue_blowup"
    return trajectory.growth_class


def _decide_rule(
    trajectory: GrowthTrajectory,
    bounds: CapacityBounds,
    workload: WorkloadProfile,
    best_structure: str,
    n_star: float | None,
    *,
    feasible_count: int = 1,
) -> str:
    if feasible_count == 0:
        return "infeasible_sla"
    unbounded_blowup = is_effectively_unbounded(trajectory, bounds)
    if workload.scope == "intra_call":
        if (
            bounds.n_max is not None
            and bounds.enforced_by != "none_assumed"
            and n_star is not None
            and bounds.n_max < n_star
        ):
            return "keep_linear"
        return "ephemeral_local_map"
    if unbounded_blowup:
        return "enforce_bound_or_evict"
    if best_structure == "flat_scan_on":
        return "keep_linear"
    return "persistent_index_with_m2_guard"


def optimize_structure(
    trajectory: GrowthTrajectory,
    bounds: CapacityBounds,
    workload: WorkloadProfile,
    *,
    control_mode: ControlModePolicy | None = None,
) -> dict[str, Any]:
    """Solve constrained min_S J(S; N) over all 5 candidate structures with crossover N* and t*."""
    trajectory.validate()
    bounds.validate()
    workload.validate()
    ctrl = control_mode if control_mode is not None else ControlModePolicy()
    ctrl.validate()

    n_eval = bounds.n_p99
    n_sla = bounds.n_max if bounds.n_max is not None else max(bounds.n_p99 * 10.0, 1e6)
    candidates: list[dict[str, Any]] = []
    for model in CANDIDATE_STRUCTURES:
        t_read_sla = model.read_ns_fn(n_sla)
        mem_sla = model.mem_bytes_fn(n_sla, workload.entry_bytes)
        reasons: list[str] = []
        if workload.requires_range_or_order and not model.supports_range_order:
            reasons.append("lacks_range_or_order")
        if t_read_sla > workload.latency_budget_ns:
            reasons.append("exceeds_latency_sla")
        if mem_sla > workload.memory_budget_bytes:
            reasons.append("exceeds_memory_sla")
        k_drift = (
            0.0
            if workload.scope == "intra_call"
            else model.k_drift_factor * workload.mutation_surfaces_k
        )
        candidates.append(
            {
                "feasible": len(reasons) == 0,
                "infeasible_reasons": reasons,
                "k_drift": round(k_drift, 4),
                "mem_bytes_p99": model.mem_bytes_fn(n_eval, workload.entry_bytes),
                "objective_cost": _structure_objective(model, n_eval, workload),
                "read_ns_p99": round(model.read_ns_fn(n_eval), 3),
                "structure": model.name,
                "write_ns_p99": round(model.write_ns_fn(n_eval), 3),
            }
        )

    feasible = [c for c in candidates if c["feasible"]]
    capable = [c for c in candidates if "lacks_range_or_order" not in c["infeasible_reasons"]]
    pool = feasible if feasible else (capable if capable else candidates)
    best = min(pool, key=lambda c: (float(c["objective_cost"]), str(c["structure"])))
    # Round only for reporting so nearby costs do not become artificial ties.
    for candidate in candidates:
        candidate["objective_cost"] = round(candidate["objective_cost"], 4)
    n_star = _solve_crossover_n_star(workload)
    t_cliff = trajectory.time_to_cliff(n_star) if n_star is not None else None
    rule = _decide_rule(
        trajectory,
        bounds,
        workload,
        str(best["structure"]),
        n_star,
        feasible_count=len(feasible),
    )

    return seal_document(
        {
            "bounds": bounds.to_dict(),
            "candidates": candidates,
            "control_mode": ctrl.to_dict(),
            "cost_flow_growth_class": cost_flow_growth_class(trajectory),
            "crossover_n_star": n_star,
            "decision_rule": rule,
            "feasible_count": len(feasible),
            "growth_class": trajectory.growth_class,
            "optimal_structure": best["structure"],
            "schema": GROWTH_BOUNDS_SCHEMA,
            "time_to_cliff": round(t_cliff, 4) if t_cliff is not None else None,
        }
    )


def evaluate_complexity_ceiling(
    *,
    asymptotic_class: str,
    hot_or_growing: bool,
    bounds: CapacityBounds,
    exception_claim: str = "none",
    solver_contract: NoOutageSolverContract | None = None,
    e1_witness: str | None = None,
) -> dict[str, Any]:
    """Enforce Default Complexity Ceiling Policy (<= O(N)) with E1..E4 justified exceptions."""
    require(
        asymptotic_class in ASYMPTOTIC_CLASSES,
        f"asymptotic_class {asymptotic_class!r} must be one of {list(ASYMPTOTIC_CLASSES)}",
    )
    require(
        exception_claim in CEILING_EXCEPTIONS,
        f"exception_claim {exception_claim!r} must be one of {list(CEILING_EXCEPTIONS)}",
    )
    bounds.validate()

    compliant = False
    status = f"structural_optimization_target:{asymptotic_class}"
    if asymptotic_class in ("O(1)", "O(log N)", "O(N)"):
        compliant, status = True, "within_linear_ceiling"
    elif exception_claim == "E1_info_theoretic_or_output_bound":
        has_witness = isinstance(e1_witness, str) and bool(e1_witness.strip())
        if asymptotic_class == "O(N log N)" or has_witness:
            compliant, status = True, "allowed_E1_info_theoretic_or_output_bound"
        else:
            compliant, status = False, "rejected_E1_requires_witness_above_n_log_n"
    elif exception_claim == "E2_hard_bounded_small_n":
        compliant = (
            bounds.enforced_by != "none_assumed"
            and bounds.n_max is not None
            and bounds.n_max <= SMALL_BOUND_MAX_N
        )
        status = (
            "allowed_E2_hard_bounded_small_n" if compliant else "rejected_E2_missing_cap_le_32"
        )
    elif exception_claim == "E3_cold_offline_amortized":
        compliant = not hot_or_growing
        status = "allowed_E3_cold_offline" if compliant else "rejected_E3_hot_or_growing_path"
    elif exception_claim == "E4_no_outage_solver":
        compliant = solver_contract is not None and solver_contract.is_compliant()
        status = (
            "allowed_E4_no_outage_solver"
            if compliant
            else "rejected_E4_requires_three_layer_no_outage_contract"
        )

    return seal_document(
        {
            "asymptotic_class": asymptotic_class,
            "bounds": bounds.to_dict(),
            "ceiling_violation": not compliant,
            "compliant": compliant,
            "exception_claim": exception_claim,
            "hot_or_growing": hot_or_growing,
            "schema": GROWTH_BOUNDS_SCHEMA,
            "solver_contract": solver_contract.to_dict() if solver_contract is not None else None,
            "status": status,
        }
    )


def compute_growth_multiplier(
    *,
    growth_class: str = "static_bounded",
    enforced_by: str = "compile_time_const",
    control_mode: str = "elastic_bandwidth",
    read_share: float = 0.5,
    ceiling_violation: bool = False,
    solver_contract_verified: bool = True,
) -> float:
    """Compute compounding cost-flow weight multiplier from growth, bound, control, and R/W."""
    require(
        growth_class in GROWTH_CLASS_WEIGHTS,
        f"growth_class {growth_class!r} must be one of {sorted(GROWTH_CLASS_WEIGHTS)}",
    )
    require(
        enforced_by in ENFORCED_BOUND_FACTORS,
        f"enforced_by {enforced_by!r} must be one of {list(ENFORCED_BY_VALUES)}",
    )
    require(
        control_mode in CONTROL_MODE_FACTORS,
        f"control_mode {control_mode!r} must be one of {list(CONTROL_MODES)}",
    )
    require(
        0.0 <= read_share <= 1.0 and math.isfinite(read_share),
        "read_share must be finite in [0, 1]",
    )
    mult = (
        GROWTH_CLASS_WEIGHTS[growth_class]
        * ENFORCED_BOUND_FACTORS[enforced_by]
        * CONTROL_MODE_FACTORS[control_mode]
        * (0.5 + read_share)
        * (1.5 if ceiling_violation else 1.0)
        * (2.0 if not solver_contract_verified else 1.0)
    )
    return round(mult, 6)
