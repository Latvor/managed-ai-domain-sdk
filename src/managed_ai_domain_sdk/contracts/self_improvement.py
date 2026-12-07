"""Domain-neutral self-improvement router decision contract (``self-improvement-router/1``).

One eligible operation for a named receiver is routed to exactly one of four actions:

* ``local_fix`` - a known, witnessed, reversible, bounded and authorized repair whose
  expected loss reduction exceeds its cost.
* ``open_deduplicated_study`` - one registered, coalesced inquiry for a family whose
  credible alternatives demand different interventions, when its bounded expected return
  over the remaining horizon exceeds its cost.
* ``acquire_voi_signal`` - buy one missing observation (a singleton or a priced bundle)
  first, when its expected value of sample information exceeds its full price.
* ``keep_incumbent_with_reopen_trigger`` - keep or park with an owner, an expiry and an
  objective reopening event, persisting any open obligation as a residual.

All values are in receiver-loss units over a declared posterior ``p(w|D)`` of worlds:

    E[L(o)|D]  = sum_w p(w|D) * L_o(w)
    L_keep(w)  = incumbent loss in w
    L_fix(w)   = repaired loss in w + fix cost
    L_study(w) = L_keep(w) - K * a_w * d_w + study cost
                 (K = remaining horizon, a_w = P(validator passes | w),
                  d_w = per-change loss reduction once adopted in w; negative = harm)
    R(D)       = min over currently feasible options o of E[L(o)|D]
    gain(o)    = E[L_keep|D] - E[L(o)|D]
    EVSI(q)    = R(D) - sum_y min over options o feasible after y of
                        sum_w p(w|D) * P(y|w, q) * L_o(w)
    net(q)     = EVSI(q) - (acquisition + verification + delay + opportunity)

Decision rule (deterministic, FP64, every compared value rounded to ten decimals with
ties-to-even, strict positivity required):

1. Among signals whose budget spend (acquisition + verification) fits both the registered
   cap and the remaining budget, buy the one with the strictly highest positive net value;
   ties go to declared order. A purchase is re-evaluated on the actual response through
   ``apply_signal_return`` before any fix or study.
2. Otherwise choose the eligible fix or study with the strictly highest positive gain over
   the incumbent. Ties go to keep, then fix, then study, then declared order.
3. Otherwise keep the incumbent with its reopen trigger.

Evidence can be bought; authority cannot. A return may supply a missing fix witness but
never its authorization or reversibility. Every signal must price its missing, late or
refused branch as the ``"?"`` outcome. Urgent proven fixes travel a separate immediate
path and are never credited here; exploration has its own probability and budget and is
outside this rule. Nothing here performs I/O.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from ..types import DomainSdkError, canonical_json_bytes, require, sha256_bytes

SELF_IMPROVEMENT_ROUTER_CONTRACT = "self-improvement-router/1"
ROUTE_DECISION_CONTRACT = "self-improvement-route-decision/1"

LOCAL_FIX = "local_fix"
OPEN_DEDUPLICATED_STUDY = "open_deduplicated_study"
ACQUIRE_VOI_SIGNAL = "acquire_voi_signal"
KEEP_INCUMBENT_WITH_REOPEN_TRIGGER = "keep_incumbent_with_reopen_trigger"
ROUTE_ACTIONS: tuple[str, ...] = (
    LOCAL_FIX,
    OPEN_DEDUPLICATED_STUDY,
    ACQUIRE_VOI_SIGNAL,
    KEEP_INCUMBENT_WITH_REOPEN_TRIGGER,
)

MISSING_OUTCOME = "?"
DECISION_PLACES = 10
PROBABILITY_TOLERANCE = 1e-9

# Reason codes carried by a decision.
REASON_POSITIVE_NET_VOI = "positive_net_voi"
REASON_POSITIVE_FIX_GAIN = "positive_net_fix_gain"
REASON_POSITIVE_STUDY_RETURN = "positive_net_study_return"
REASON_ACQUISITION_FAILS_PRICE = "acquisition_fails_price"
REASON_NO_SAFE_AUTHORIZED_ACTION = "no_safe_authorized_action"
REASON_UNCERTAINTY_CANNOT_CHANGE_ACTION = "uncertainty_cannot_change_action"

# Ineligibility codes.
FIX_GUARDS: tuple[tuple[str, str], ...] = (
    ("known_precondition", "missing_known_precondition"),
    ("failing_receiver_oracle", "missing_failing_receiver_oracle"),
    ("passing_near_miss", "missing_passing_near_miss"),
    ("reversible_bounded", "not_reversible_bounded"),
    ("authorized", "not_authorized"),
)
WITNESS_GUARDS: frozenset[str] = frozenset(
    {"known_precondition", "failing_receiver_oracle", "passing_near_miss"}
)


# ---------------------------------------------------------------------------
# validation helpers


def _text(value: Any, name: str) -> str:
    require(isinstance(value, str) and bool(value.strip()), f"{name} must be a non-empty string")
    return str(value)


def _flag(value: Any, name: str) -> bool:
    require(isinstance(value, bool), f"{name} must be a boolean")
    return bool(value)


def _number(value: Any, name: str, *, minimum: float | None = None) -> float:
    require(
        type(value) in (int, float) and math.isfinite(value), f"{name} must be a finite number"
    )
    if minimum is not None:
        require(value >= minimum, f"{name} must be >= {minimum}")
    return float(value)


def _probability(value: Any, name: str) -> float:
    number = _number(value, name, minimum=0.0)
    require(number <= 1.0, f"{name} must be <= 1")
    return number


def _integer(value: Any, name: str, *, minimum: int) -> int:
    require(type(value) is int and value >= minimum, f"{name} must be an integer >= {minimum}")
    return int(value)


def _world_vector(values: Any, worlds: tuple[str, ...], name: str) -> dict[str, float]:
    require(isinstance(values, Mapping), f"{name} must map every world to a number")
    missing = sorted(set(worlds) - set(values))
    extra = sorted(set(values) - set(worlds))
    require(not missing and not extra, f"{name} worlds differ (missing {missing}, extra {extra})")
    return {w: _number(values[w], f"{name}[{w}]") for w in worlds}


def _sums_to_one(values: Iterable[float], name: str) -> None:
    total = math.fsum(values)
    require(abs(total - 1.0) <= PROBABILITY_TOLERANCE, f"{name} must sum to 1 (got {total!r})")


def _unique(names: Iterable[str], name: str) -> None:
    seen: list[str] = list(names)
    require(len(seen) == len(set(seen)), f"{name} must be unique")


def _key_set(value: Any, name: str) -> frozenset[str]:
    require(
        isinstance(value, frozenset | set | tuple | list), f"{name} must be a collection of keys"
    )
    return frozenset(_text(item, f"{name} entry") for item in value)


def _rounded(value: float) -> float:
    """Round for discrete comparison: ten decimals, ties-to-even, no negative zero."""
    return round(value, DECISION_PLACES) + 0.0


def _canonical_numbers(value: Any) -> Any:
    """Normalize numeric spelling for content digests: integral floats -> int, -0.0 -> 0."""
    if type(value) is float:
        if value == 0.0:
            return 0
        if value.is_integer():
            return int(value)
        return value
    if isinstance(value, dict):
        return {k: _canonical_numbers(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_canonical_numbers(item) for item in value]
    return value


# ---------------------------------------------------------------------------
# input shapes


@dataclass(frozen=True)
class World:
    """One plausible world and its current posterior probability ``p(w|D)``."""

    name: str
    probability: float

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "probability": self.probability}


@dataclass(frozen=True)
class LocalFix:
    """A bounded local repair with its per-world receiver loss after repair and its cost."""

    name: str
    losses: Mapping[str, float]
    cost: float
    known_precondition: bool
    failing_receiver_oracle: bool
    passing_near_miss: bool
    reversible_bounded: bool
    authorized: bool

    def blockers(self) -> tuple[str, ...]:
        return tuple(code for guard, code in FIX_GUARDS if not getattr(self, guard))

    def witness_gated(self) -> bool:
        """True when only bought evidence (never authority) is missing."""
        missing = {guard for guard, _ in FIX_GUARDS if not getattr(self, guard)}
        return bool(missing) and missing <= WITNESS_GUARDS

    def to_dict(self) -> dict[str, Any]:
        return {
            "authorized": self.authorized,
            "cost": self.cost,
            "failing_receiver_oracle": self.failing_receiver_oracle,
            "known_precondition": self.known_precondition,
            "losses": dict(sorted(self.losses.items())),
            "name": self.name,
            "passing_near_miss": self.passing_near_miss,
            "reversible_bounded": self.reversible_bounded,
        }


@dataclass(frozen=True)
class StudyCandidate:
    """One registered inquiry for a family, deduplicated by ``family_key``."""

    family_key: str
    rival: str
    predicted_opposite: str
    owner: str
    stop_condition: str
    reopen_condition: str
    lead_roots: tuple[str, ...]
    horizon: int
    cost: float
    pass_probability: Mapping[str, float]
    per_change_loss_delta: Mapping[str, float]
    authorized: bool
    capacity_remaining: int

    def distinct_roots(self) -> tuple[str, ...]:
        """Coalesce repeated occurrences of a root; keep first-seen order."""
        return tuple(dict.fromkeys(self.lead_roots))

    def to_dict(self) -> dict[str, Any]:
        return {
            "authorized": self.authorized,
            "capacity_remaining": self.capacity_remaining,
            "cost": self.cost,
            "family_key": self.family_key,
            "horizon": self.horizon,
            "lead_roots": list(self.lead_roots),
            "owner": self.owner,
            "pass_probability": dict(sorted(self.pass_probability.items())),
            "per_change_loss_delta": dict(sorted(self.per_change_loss_delta.items())),
            "predicted_opposite": self.predicted_opposite,
            "reopen_condition": self.reopen_condition,
            "rival": self.rival,
            "stop_condition": self.stop_condition,
        }


@dataclass(frozen=True)
class Signal:
    """A purchasable observation or linked bundle with its full return law and price.

    ``likelihood[w][y]`` is ``P(y | w, signal)``; every row shares one outcome alphabet
    that includes ``"?"`` for missing, late or refused returns. ``unlocks[y]`` names local
    fixes whose missing witness the return ``y`` would supply.
    """

    name: str
    members: tuple[str, ...]
    likelihood: Mapping[str, Mapping[str, float]]
    acquisition: float
    verification: float
    delay: float
    opportunity: float
    registered_cap: float
    unlocks: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def spend(self) -> float:
        """Budget-consuming part of the price."""
        return self.acquisition + self.verification

    @property
    def total_cost(self) -> float:
        return math.fsum((self.acquisition, self.verification, self.delay, self.opportunity))

    def outcomes(self) -> tuple[str, ...]:
        first = next(iter(self.likelihood.values()))
        return tuple(sorted(first))

    def to_dict(self) -> dict[str, Any]:
        return {
            "acquisition": self.acquisition,
            "delay": self.delay,
            "likelihood": {
                w: dict(sorted(row.items())) for w, row in sorted(self.likelihood.items())
            },
            "members": list(self.members),
            "name": self.name,
            "opportunity": self.opportunity,
            "registered_cap": self.registered_cap,
            "unlocks": {y: list(names) for y, names in sorted(self.unlocks.items())},
            "verification": self.verification,
        }


@dataclass(frozen=True)
class ReopenTrigger:
    """Owner, expiry and objective reopening event attached to a kept incumbent."""

    owner: str
    expires_at_ms: int
    event: str

    def to_dict(self) -> dict[str, Any]:
        return {"event": self.event, "expires_at_ms": self.expires_at_ms, "owner": self.owner}


@dataclass(frozen=True)
class RouterInput:
    """Everything the router may read for one eligible receiver operation."""

    receiver: str
    edition: str
    root_id: str
    decided_at_ms: int
    worlds: tuple[World, ...]
    incumbent_losses: Mapping[str, float]
    reopen: ReopenTrigger
    remaining_budget: float
    local_fixes: tuple[LocalFix, ...] = ()
    studies: tuple[StudyCandidate, ...] = ()
    signals: tuple[Signal, ...] = ()
    pending_study_keys: frozenset[str] = frozenset()
    parked_negative_keys: frozenset[str] = frozenset()
    adopted_keys: frozenset[str] = frozenset()
    open_obligation: str | None = None
    known_hazard: bool = False
    urgent_fix_pending: bool = False
    observed_members: frozenset[str] = frozenset()
    contract: str = SELF_IMPROVEMENT_ROUTER_CONTRACT

    def world_names(self) -> tuple[str, ...]:
        return tuple(w.name for w in self.worlds)

    def posterior(self) -> dict[str, float]:
        return {w.name: w.probability for w in self.worlds}

    def validate(self) -> RouterInput:
        require(
            self.contract == SELF_IMPROVEMENT_ROUTER_CONTRACT,
            f"router input contract must be {SELF_IMPROVEMENT_ROUTER_CONTRACT!r}",
        )
        for name in ("receiver", "edition", "root_id"):
            _text(getattr(self, name), name)
        _integer(self.decided_at_ms, "decided_at_ms", minimum=0)
        require(
            isinstance(self.worlds, tuple) and len(self.worlds) >= 1,
            "worlds must be a non-empty tuple",
        )
        for world in self.worlds:
            require(isinstance(world, World), "worlds must contain World entries")
            _text(world.name, "world name")
            _probability(world.probability, f"probability of world {world.name}")
        worlds = self.world_names()
        _unique(worlds, "world names")
        _sums_to_one((w.probability for w in self.worlds), "posterior")
        _world_vector(self.incumbent_losses, worlds, "incumbent_losses")

        require(isinstance(self.reopen, ReopenTrigger), "a reopen trigger is required")
        _text(self.reopen.owner, "reopen owner")
        _text(self.reopen.event, "reopen event")
        _integer(self.reopen.expires_at_ms, "reopen expires_at_ms", minimum=0)
        require(
            self.reopen.expires_at_ms > self.decided_at_ms,
            "reopen trigger must expire after the decision time",
        )
        _number(self.remaining_budget, "remaining_budget", minimum=0.0)
        for name in ("known_hazard", "urgent_fix_pending"):
            _flag(getattr(self, name), name)
        if self.open_obligation is not None:
            _text(self.open_obligation, "open_obligation")
        for name in (
            "pending_study_keys",
            "parked_negative_keys",
            "adopted_keys",
            "observed_members",
        ):
            require(isinstance(getattr(self, name), frozenset), f"{name} must be a frozenset")
            _key_set(getattr(self, name), name)

        require(isinstance(self.local_fixes, tuple), "local_fixes must be a tuple")
        for fix in self.local_fixes:
            require(isinstance(fix, LocalFix), "local_fixes must contain LocalFix entries")
            _text(fix.name, "local fix name")
            _world_vector(fix.losses, worlds, f"local fix {fix.name} losses")
            _number(fix.cost, f"local fix {fix.name} cost", minimum=0.0)
            for guard, _ in FIX_GUARDS:
                _flag(getattr(fix, guard), f"local fix {fix.name} {guard}")
        fix_names = tuple(fix.name for fix in self.local_fixes)
        _unique(fix_names, "local fix names")

        require(isinstance(self.studies, tuple), "studies must be a tuple")
        for study in self.studies:
            require(isinstance(study, StudyCandidate), "studies must contain StudyCandidate entries")
            for name in (
                "family_key",
                "rival",
                "predicted_opposite",
                "owner",
                "stop_condition",
                "reopen_condition",
            ):
                _text(getattr(study, name), f"study {name}")
            require(isinstance(study.lead_roots, tuple), "study lead_roots must be a tuple")
            for root in study.lead_roots:
                _text(root, "study lead root")
            _integer(study.horizon, "study horizon", minimum=0)
            _integer(study.capacity_remaining, "study capacity_remaining", minimum=0)
            _number(study.cost, f"study {study.family_key} cost", minimum=0.0)
            _flag(study.authorized, "study authorized")
            passes = _world_vector(
                study.pass_probability, worlds, f"study {study.family_key} pass_probability"
            )
            for w, value in passes.items():
                _probability(value, f"study {study.family_key} pass_probability[{w}]")
            _world_vector(
                study.per_change_loss_delta, worlds, f"study {study.family_key} loss delta"
            )
        _unique((s.family_key for s in self.studies), "study family keys")

        require(isinstance(self.signals, tuple), "signals must be a tuple")
        for signal in self.signals:
            _validate_signal(signal, worlds, frozenset(fix_names))
        _unique((s.name for s in self.signals), "signal names")
        return self

    def to_dict(self) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "adopted_keys": sorted(self.adopted_keys),
            "contract": self.contract,
            "decided_at_ms": self.decided_at_ms,
            "edition": self.edition,
            "incumbent_losses": dict(sorted(self.incumbent_losses.items())),
            "known_hazard": self.known_hazard,
            "local_fixes": [fix.to_dict() for fix in self.local_fixes],
            "open_obligation": self.open_obligation,
            "parked_negative_keys": sorted(self.parked_negative_keys),
            "pending_study_keys": sorted(self.pending_study_keys),
            "receiver": self.receiver,
            "remaining_budget": self.remaining_budget,
            "reopen": self.reopen.to_dict(),
            "root_id": self.root_id,
            "signals": [signal.to_dict() for signal in self.signals],
            "studies": [study.to_dict() for study in self.studies],
            "urgent_fix_pending": self.urgent_fix_pending,
            "worlds": [world.to_dict() for world in self.worlds],
        }
        if self.observed_members:
            doc["observed_members"] = sorted(self.observed_members)
        return doc

    def digest(self) -> str:
        return sha256_bytes(canonical_json_bytes(_canonical_numbers(self.validate().to_dict())))


def _validate_signal(signal: Any, worlds: tuple[str, ...], fixes: frozenset[str]) -> None:
    require(isinstance(signal, Signal), "signals must contain Signal entries")
    _text(signal.name, "signal name")
    require(
        isinstance(signal.members, tuple) and len(signal.members) >= 1,
        f"signal {signal.name} must name at least one member observation",
    )
    for member in signal.members:
        _text(member, f"signal {signal.name} member")
    _unique(signal.members, f"signal {signal.name} members")
    require(isinstance(signal.likelihood, Mapping), f"signal {signal.name} needs a likelihood")
    missing = sorted(set(worlds) - set(signal.likelihood))
    extra = sorted(set(signal.likelihood) - set(worlds))
    require(
        not missing and not extra,
        f"signal {signal.name} likelihood worlds differ (missing {missing}, extra {extra})",
    )
    alphabet: frozenset[str] | None = None
    for w in worlds:
        row = signal.likelihood[w]
        require(isinstance(row, Mapping) and bool(row), f"signal {signal.name} row {w} is empty")
        keys = frozenset(row)
        for outcome in keys:
            _text(outcome, f"signal {signal.name} outcome")
        if alphabet is None:
            alphabet = keys
        require(keys == alphabet, f"signal {signal.name} rows must share one outcome alphabet")
        for outcome, value in row.items():
            _probability(value, f"signal {signal.name} P({outcome}|{w})")
        _sums_to_one(row.values(), f"signal {signal.name} likelihood row {w}")
    require(alphabet is not None, f"signal {signal.name} likelihood is empty")
    require(
        MISSING_OUTCOME in alphabet,
        f"signal {signal.name} must price its missing/late/refused {MISSING_OUTCOME!r} branch",
    )
    for name in ("acquisition", "verification", "delay", "opportunity", "registered_cap"):
        _number(getattr(signal, name), f"signal {signal.name} {name}", minimum=0.0)
    require(isinstance(signal.unlocks, Mapping), f"signal {signal.name} unlocks must be a map")
    for outcome, names in signal.unlocks.items():
        require(outcome in alphabet, f"signal {signal.name} unlocks unknown outcome {outcome!r}")
        require(
            outcome != MISSING_OUTCOME,
            f"signal {signal.name}: a missing return cannot supply a witness",
        )
        require(isinstance(names, tuple), f"signal {signal.name} unlocks must list fix names")
        for fix_name in names:
            require(fix_name in fixes, f"signal {signal.name} unlocks unknown fix {fix_name!r}")


# ---------------------------------------------------------------------------
# decision shapes


@dataclass(frozen=True)
class OptionValue:
    """Rounded expected loss and gain over the incumbent, or why the option is ineligible."""

    option: str
    kind: str
    expected_loss: float
    gain: float | None
    blockers: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "blockers": list(self.blockers),
            "expected_loss": self.expected_loss,
            "gain": self.gain,
            "kind": self.kind,
            "option": self.option,
        }


@dataclass(frozen=True)
class SignalValue:
    """Rounded gross EVSI, full price, net value and affordability of one signal."""

    signal: str
    gross_evsi: float
    expected_terminal_loss: float
    total_cost: float
    spend: float
    net_value: float
    affordable: bool
    blocked_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "affordable": self.affordable,
            "expected_terminal_loss": self.expected_terminal_loss,
            "gross_evsi": self.gross_evsi,
            "net_value": self.net_value,
            "signal": self.signal,
            "spend": self.spend,
            "total_cost": self.total_cost,
        }
        if self.blocked_reason is not None:
            doc["blocked_reason"] = self.blocked_reason
        return doc


@dataclass(frozen=True)
class RouteDecision:
    action: str
    reason: str
    target: str | None
    receiver: str
    edition: str
    root_id: str
    incumbent_expected_loss: float
    best_immediate_expected_loss: float
    options: tuple[OptionValue, ...]
    signals: tuple[SignalValue, ...]
    reopen: ReopenTrigger | None
    residual: str | None
    coalesced_into: tuple[str, ...]
    containment_required: bool
    urgent_path_first: bool
    input_digest: str
    contract: str = ROUTE_DECISION_CONTRACT

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "best_immediate_expected_loss": self.best_immediate_expected_loss,
            "coalesced_into": list(self.coalesced_into),
            "containment_required": self.containment_required,
            "contract": self.contract,
            "edition": self.edition,
            "incumbent_expected_loss": self.incumbent_expected_loss,
            "input_digest": self.input_digest,
            "options": [option.to_dict() for option in self.options],
            "reason": self.reason,
            "receiver": self.receiver,
            "reopen": None if self.reopen is None else self.reopen.to_dict(),
            "residual": self.residual,
            "root_id": self.root_id,
            "signals": [signal.to_dict() for signal in self.signals],
            "target": self.target,
            "urgent_path_first": self.urgent_path_first,
        }


# ---------------------------------------------------------------------------
# math


def _expected(posterior: Mapping[str, float], losses: Mapping[str, float]) -> float:
    return math.fsum(posterior[w] * losses[w] for w in posterior)


def _fix_losses(fix: LocalFix) -> dict[str, float]:
    return {w: fix.losses[w] + fix.cost for w in fix.losses}


def _study_losses(study: StudyCandidate, incumbent: Mapping[str, float]) -> dict[str, float]:
    return {
        w: incumbent[w]
        - study.horizon * study.pass_probability[w] * study.per_change_loss_delta[w]
        + study.cost
        for w in incumbent
    }


def study_blockers(request: RouterInput, study: StudyCandidate) -> tuple[str, ...]:
    """Feasibility guards for one study; empty means eligible."""
    blockers: list[str] = []
    if study.family_key in request.pending_study_keys:
        blockers.append("duplicate_pending")
    if study.family_key in request.parked_negative_keys:
        blockers.append("negative_disposition_parked")
    if study.family_key in request.adopted_keys:
        blockers.append("already_adopted")
    if len(study.distinct_roots()) < 2:
        blockers.append("insufficient_independent_roots")
    if study.horizon < 1:
        blockers.append("no_remaining_horizon")
    if study.capacity_remaining < 1:
        blockers.append("no_remaining_capacity")
    if not study.authorized:
        blockers.append("not_authorized")
    if sum(1 for w in request.worlds if w.probability > 0.0) < 2:
        blockers.append("no_credible_alternative")
    return tuple(blockers)


def _options(
    request: RouterInput,
) -> tuple[list[tuple[str, str, dict[str, float], tuple[str, ...]]], dict[str, dict[str, float]]]:
    """All non-incumbent options with their loss vectors and blockers, in tie order."""
    incumbent = dict(request.incumbent_losses)
    options: list[tuple[str, str, dict[str, float], tuple[str, ...]]] = []
    gated: dict[str, dict[str, float]] = {}
    for fix in request.local_fixes:
        losses = _fix_losses(fix)
        options.append((f"{LOCAL_FIX}:{fix.name}", LOCAL_FIX, losses, fix.blockers()))
        if fix.witness_gated():
            gated[fix.name] = losses
    for study in request.studies:
        losses = _study_losses(study, incumbent)
        options.append(
            (
                f"{OPEN_DEDUPLICATED_STUDY}:{study.family_key}",
                OPEN_DEDUPLICATED_STUDY,
                losses,
                study_blockers(request, study),
            )
        )
    return options, gated


def signal_value(
    request: RouterInput,
    signal: Signal,
    feasible: Mapping[str, Mapping[str, float]],
    gated: Mapping[str, Mapping[str, float]],
) -> tuple[float, float]:
    """Return ``(gross EVSI, expected terminal loss)`` unrounded for one signal.

    For each outcome ``y`` with positive predictive mass, evaluates only options that
    remain feasible under the posterior conditioned on ``y`` (studies require at least
    two credible worlds after ``y``) plus any witness-gated local fixes unlocked by ``y``.
    """
    posterior = request.posterior()
    best_now = min(_expected(posterior, losses) for losses in feasible.values())
    study_prefix = f"{OPEN_DEDUPLICATED_STUDY}:"
    terms: list[float] = []
    for outcome in signal.outcomes():
        weight = {w: posterior[w] * signal.likelihood[w][outcome] for w in posterior}
        if math.fsum(weight.values()) <= 0.0:
            continue
        credible_after = sum(1 for val in weight.values() if val > 0.0)
        candidates = [
            losses
            for name, losses in feasible.items()
            if not (name.startswith(study_prefix) and credible_after < 2)
        ]
        candidates.extend(gated[name] for name in signal.unlocks.get(outcome, ()) if name in gated)
        terms.append(min(math.fsum(weight[w] * c[w] for w in weight) for c in candidates))
    terminal = math.fsum(terms)
    return best_now - terminal, terminal


def route(request: RouterInput) -> RouteDecision:
    """Apply the deterministic four-action rule. Raises ``DomainSdkError`` on bad input."""
    digest = request.digest()
    posterior = request.posterior()
    incumbent = dict(request.incumbent_losses)
    incumbent_loss = _expected(posterior, incumbent)
    options, gated = _options(request)

    feasible: dict[str, dict[str, float]] = {"keep": incumbent}
    values: list[OptionValue] = []
    for option, kind, losses, blockers in options:
        expected = _expected(posterior, losses)
        gain = None if blockers else _rounded(incumbent_loss - expected)
        if not blockers:
            feasible[option] = losses
        values.append(OptionValue(option, kind, _rounded(expected), gain, blockers))
    best_now = min(_expected(posterior, losses) for losses in feasible.values())

    signals: list[SignalValue] = []
    for signal in request.signals:
        overlap = set(signal.members) & request.observed_members
        gross, terminal = signal_value(request, signal, feasible, gated)
        spend = _rounded(signal.spend)
        budget_ok = spend <= _rounded(signal.registered_cap) and spend <= _rounded(
            request.remaining_budget
        )
        blocked_reason = "member_already_observed" if overlap else None
        affordable = budget_ok and blocked_reason is None
        signals.append(
            SignalValue(
                signal.name,
                _rounded(gross),
                _rounded(terminal),
                _rounded(signal.total_cost),
                spend,
                _rounded(gross - signal.total_cost),
                affordable,
                blocked_reason=blocked_reason,
            )
        )

    coalesced = tuple(
        s.family_key for s in request.studies if s.family_key in request.pending_study_keys
    )

    def decide(action: str, reason: str, target: str | None) -> RouteDecision:
        keep = action == KEEP_INCUMBENT_WITH_REOPEN_TRIGGER
        return RouteDecision(
            action=action,
            reason=reason,
            target=target,
            receiver=request.receiver,
            edition=request.edition,
            root_id=request.root_id,
            incumbent_expected_loss=_rounded(incumbent_loss),
            best_immediate_expected_loss=_rounded(best_now),
            options=tuple(values),
            signals=tuple(signals),
            reopen=request.reopen if keep else None,
            residual=request.open_obligation if keep else None,
            coalesced_into=coalesced,
            containment_required=request.known_hazard,
            urgent_path_first=request.urgent_fix_pending,
            input_digest=digest,
        )

    buyable = [s for s in signals if s.affordable and s.net_value > 0.0]
    if buyable:
        top = max(s.net_value for s in buyable)
        chosen = next(s for s in buyable if s.net_value == top)
        return decide(ACQUIRE_VOI_SIGNAL, REASON_POSITIVE_NET_VOI, chosen.signal)

    eligible = [v for v in values if v.gain is not None and v.gain > 0.0]
    if eligible:
        top_gain = max(v.gain for v in eligible if v.gain is not None)
        best = next(v for v in eligible if v.gain == top_gain)
        reason = REASON_POSITIVE_FIX_GAIN if best.kind == LOCAL_FIX else REASON_POSITIVE_STUDY_RETURN
        return decide(best.kind, reason, best.option.split(":", 1)[1])

    if any(s.gross_evsi > 0.0 for s in signals):
        reason = REASON_ACQUISITION_FAILS_PRICE
    elif values and all(v.gain is None for v in values):
        reason = REASON_NO_SAFE_AUTHORIZED_ACTION
    else:
        reason = REASON_UNCERTAINTY_CANNOT_CHANGE_ACTION
    return decide(KEEP_INCUMBENT_WITH_REOPEN_TRIGGER, reason, None)


def apply_signal_return(request: RouterInput, signal_name: str, outcome: str) -> RouterInput:
    """Re-evaluate on an actual response: Bayes-update, unlock witnesses, charge the spend.

    The bought signal leaves the menu (it is bought at most once). A return with zero
    predictive probability is impossible under the declared law and fails closed.
    """
    request.validate()
    signal = next((s for s in request.signals if s.name == signal_name), None)
    if signal is None:
        raise DomainSdkError(f"unknown signal {signal_name!r}")
    overlap = sorted(set(signal.members) & request.observed_members)
    require(
        not overlap,
        f"signal {signal_name!r} overlaps already observed member(s) {overlap}",
    )
    require(outcome in signal.outcomes(), f"signal {signal_name} has no outcome {outcome!r}")
    spend = signal.spend
    require(
        _rounded(spend) <= _rounded(request.remaining_budget)
        and _rounded(spend) <= _rounded(signal.registered_cap),
        f"signal {signal_name} spend exceeds its registered cap or the remaining budget",
    )
    joint = {w.name: w.probability * signal.likelihood[w.name][outcome] for w in request.worlds}
    mass = math.fsum(joint.values())
    require(mass > 0.0, f"outcome {outcome!r} has zero predictive probability")
    worlds = tuple(World(name, joint[name] / mass) for name in request.world_names())
    unlocked = set(signal.unlocks.get(outcome, ()))
    fixes = tuple(
        replace(fix, known_precondition=True, failing_receiver_oracle=True, passing_near_miss=True)
        if fix.name in unlocked and fix.witness_gated()
        else fix
        for fix in request.local_fixes
    )
    updated = replace(
        request,
        worlds=worlds,
        local_fixes=fixes,
        signals=tuple(s for s in request.signals if s.name != signal_name),
        remaining_budget=max(0.0, request.remaining_budget - spend),
        observed_members=request.observed_members | frozenset(signal.members),
    )
    return updated.validate()


# ---------------------------------------------------------------------------
# wire form


def _fields(doc: Any, name: str, required: set[str], optional: set[str]) -> Mapping[str, Any]:
    require(isinstance(doc, Mapping), f"{name} must be an object")
    missing = sorted(required - set(doc))
    unknown = sorted(set(doc) - required - optional)
    require(not missing, f"{name} is missing fields {missing}")
    require(not unknown, f"{name} has unknown fields {unknown}")
    return doc


def _list(value: Any, name: str) -> list[Any]:
    require(isinstance(value, list | tuple), f"{name} must be a list")
    return list(value)


def router_input_from_dict(doc: Mapping[str, Any]) -> RouterInput:
    """Strictly parse a wire document; unknown or missing fields fail closed."""
    top = _fields(
        doc,
        "router input",
        {
            "contract",
            "receiver",
            "edition",
            "root_id",
            "decided_at_ms",
            "worlds",
            "incumbent_losses",
            "reopen",
            "remaining_budget",
        },
        {
            "local_fixes",
            "studies",
            "signals",
            "pending_study_keys",
            "parked_negative_keys",
            "adopted_keys",
            "observed_members",
            "open_obligation",
            "known_hazard",
            "urgent_fix_pending",
        },
    )
    worlds = []
    for item in _list(top["worlds"], "worlds"):
        entry = _fields(item, "world", {"name", "probability"}, set())
        worlds.append(World(entry["name"], entry["probability"]))
    reopen = _fields(top["reopen"], "reopen", {"owner", "expires_at_ms", "event"}, set())
    fix_fields = {"name", "losses", "cost", *(guard for guard, _ in FIX_GUARDS)}
    fixes = tuple(
        LocalFix(**_fields(item, "local fix", fix_fields, set()))
        for item in _list(top.get("local_fixes", []), "local_fixes")
    )
    study_fields = set(StudyCandidate.__dataclass_fields__)
    studies = []
    for item in _list(top.get("studies", []), "studies"):
        entry = dict(_fields(item, "study", study_fields, set()))
        entry["lead_roots"] = tuple(_list(entry["lead_roots"], "study lead_roots"))
        studies.append(StudyCandidate(**entry))
    signal_fields = set(Signal.__dataclass_fields__)
    signals = []
    for item in _list(top.get("signals", []), "signals"):
        entry = dict(_fields(item, "signal", signal_fields - {"unlocks"}, {"unlocks"}))
        entry["members"] = tuple(_list(entry["members"], "signal members"))
        unlocks = entry.get("unlocks", {})
        require(isinstance(unlocks, Mapping), "signal unlocks must be an object")
        entry["unlocks"] = {y: tuple(_list(v, "signal unlocks")) for y, v in unlocks.items()}
        signals.append(Signal(**entry))
    request = RouterInput(
        receiver=top["receiver"],
        edition=top["edition"],
        root_id=top["root_id"],
        decided_at_ms=top["decided_at_ms"],
        worlds=tuple(worlds),
        incumbent_losses=top["incumbent_losses"],
        reopen=ReopenTrigger(reopen["owner"], reopen["expires_at_ms"], reopen["event"]),
        remaining_budget=top["remaining_budget"],
        local_fixes=fixes,
        studies=tuple(studies),
        signals=tuple(signals),
        pending_study_keys=_key_set(top.get("pending_study_keys", []), "pending_study_keys"),
        parked_negative_keys=_key_set(top.get("parked_negative_keys", []), "parked_negative_keys"),
        adopted_keys=_key_set(top.get("adopted_keys", []), "adopted_keys"),
        observed_members=_key_set(top.get("observed_members", []), "observed_members"),
        open_obligation=top.get("open_obligation"),
        known_hazard=top.get("known_hazard", False),
        urgent_fix_pending=top.get("urgent_fix_pending", False),
        contract=top["contract"],
    )
    return request.validate()


__all__ = [
    "ACQUIRE_VOI_SIGNAL",
    "DECISION_PLACES",
    "KEEP_INCUMBENT_WITH_REOPEN_TRIGGER",
    "LOCAL_FIX",
    "MISSING_OUTCOME",
    "OPEN_DEDUPLICATED_STUDY",
    "PROBABILITY_TOLERANCE",
    "ROUTE_ACTIONS",
    "ROUTE_DECISION_CONTRACT",
    "SELF_IMPROVEMENT_ROUTER_CONTRACT",
    "LocalFix",
    "OptionValue",
    "ReopenTrigger",
    "RouteDecision",
    "RouterInput",
    "Signal",
    "SignalValue",
    "StudyCandidate",
    "World",
    "apply_signal_return",
    "route",
    "router_input_from_dict",
    "signal_value",
    "study_blockers",
]
