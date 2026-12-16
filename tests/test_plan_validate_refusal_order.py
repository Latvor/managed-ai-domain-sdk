"""PlanIR.validate reports the first violation in a fixed order, whatever else is wrong.

The order is: plan header, limits and step count, pinned inputs and node budget, claims, mode
evidence, then each step in sequence, then returns, then the supplied replay key. Each case
below breaks two or more rules at once and pins the step, code and detail of the first
refusal, so moving a group of checks or reordering inside one changes a result. A valid plan
is returned as the same object with an unchanged canonical body and replay key.

The claim and mode checks also hold for PlanIR subclasses: a subtype that defines same-named
no-op methods is still refused by direct validation, by proposal validation and by compiler
selection, before any backend is offered the plan.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field, fields, replace
from typing import Any

import pytest

from managed_ai_domain_sdk.contracts import (
    CompiledEnvelope,
    ObservationPin,
    PlanIR,
    PlanLimits,
    PlanProposal,
    PlanRefused,
    PlanStepIR,
)
from managed_ai_domain_sdk.ports import select_compiler
from managed_ai_domain_sdk.types import canonical_json_bytes, sha256_bytes

EVIDENCE = ObservationPin("synthetic", "mode", 3, "e" * 64)
INPUT = ObservationPin("synthetic", "observation", 3, "1" * 64)
A = PlanStepIR("a", "graph.read", "read")
B = PlanStepIR("b", "graph.read", "read", inputs=("a",))
DUPLICATE_CLAIMS = (("cpu", "slot-1"), ("cpu", "slot-1"))
NO_REPLAY = "supplied replay_key differs from the canonical derivation"
NOT_A_PIN: Any = "not-a-pin"


def _plan(**changes: Any) -> PlanIR:
    plan = PlanIR(
        domain_id="alpha",
        scope="unit",
        registration_ref="registration:alpha@1",
        steps=(A, B),
        limits=PlanLimits(nodes=2, steps=2),
        returns=("b",),
    )
    return replace(plan, **changes)


def _refusal(call: Callable[[], object]) -> tuple[str, str, str]:
    with pytest.raises(PlanRefused) as caught:
        call()
    return caught.value.step, caught.value.code, caught.value.detail


def _first_refusal(plan: PlanIR) -> tuple[str, str, str]:
    return _refusal(plan.validate)


# ---------------------------------------------------------------------------
# Valid plans keep their identity, canonical body and replay key


GUARDED = _plan(
    steps=(A, PlanStepIR("b", "graph.write", "external", inputs=("a",))),
    expected_state="edition-4",
)
WARM = _plan(
    steps=(A, PlanStepIR("b", "graph.write", "external", inputs=("a",))),
    limits=PlanLimits(nodes=3, steps=2),
    inputs=(INPUT,),
    claim=(("cpu", "slot-1"), ("io", "slot-2")),
    mode="warm",
    mode_evidence=EVIDENCE,
    expected_state="edition-4",
)


@pytest.mark.parametrize("plan", [_plan(), GUARDED, WARM], ids=["base", "guarded", "warm"])
def test_a_valid_plan_is_returned_unchanged(plan: PlanIR) -> None:
    body = canonical_json_bytes(plan.to_dict())
    assert plan.validate() is plan
    assert canonical_json_bytes(plan.to_dict()) == body
    replayed = replace(plan, replay_key=plan.derived_replay_key())
    assert replayed.validate() is replayed
    assert replayed.derived_replay_key() == plan.derived_replay_key()
    assert replayed.plan_digest() == plan.plan_digest()


def test_the_canonical_replay_key_of_a_plan_with_claims_and_mode_evidence_is_stable() -> None:
    assert WARM.derived_replay_key() == sha256_bytes(canonical_json_bytes(WARM._body()))
    assert WARM.derived_replay_key() == (
        "5c9c382b733128cb7e09d0e2774b5bfe9bf6e291e57427c979dae2eaad5f9f5f"
    )


# ---------------------------------------------------------------------------
# Single violations from the baseline controls


@pytest.mark.parametrize(
    ("plan", "expected"),
    [
        (
            _plan(steps=(B, A)),
            ("b", "unknown-input", "input 'a' is neither a prior step nor a pinned input"),
        ),
        (
            _plan(steps=(PlanStepIR("a", "graph.read", "read", inputs=("a",)), B)),
            ("a", "unknown-input", "input 'a' is neither a prior step nor a pinned input"),
        ),
        (_plan(steps=(A, A)), ("a", "identity-or-op", "duplicate step id")),
        (
            _plan(steps=(A, PlanStepIR("b", "graph.write", "external", inputs=("a",)))),
            ("b", "guarded-state", "effect 'external' requires expected_state"),
        ),
        (_plan(replay_key="0" * 64), ("plan", "replay-key", NO_REPLAY)),
        (
            _plan(limits=PlanLimits(nodes=1, steps=2)),
            ("plan", "node-budget", "2 nodes exceed the budget of 1"),
        ),
        (
            _plan(limits=PlanLimits(nodes=2, steps=1)),
            ("plan", "step-cap", "2 steps exceed the cap of 1"),
        ),
    ],
    ids=[
        "reversed",
        "self-reference",
        "repeated",
        "unguarded-external",
        "replay",
        "nodes",
        "steps",
    ],
)
def test_single_violations_keep_their_step_code_and_detail(
    plan: PlanIR, expected: tuple[str, str, str]
) -> None:
    assert _first_refusal(plan) == expected


# ---------------------------------------------------------------------------
# Simultaneous violations: the earlier check in the fixed order wins

BATCH_YIELD = (PlanStepIR("a", "graph.read", "read", yield_after="decision"), B)
BAD_STEP = (PlanStepIR("Bad Id", "graph.read", "read"),)


@pytest.mark.parametrize(
    ("plan", "expected"),
    [
        # header before claims
        (
            _plan(mode="stream", claim=DUPLICATE_CLAIMS),
            ("plan", "version-or-scope", "mode must be one of ['single', 'batch', 'warm']"),
        ),
        # node budget before claims
        (
            _plan(limits=PlanLimits(nodes=1, steps=2), claim=DUPLICATE_CLAIMS),
            ("plan", "node-budget", "2 nodes exceed the budget of 1"),
        ),
        # pinned inputs before claims
        (
            _plan(
                inputs=(INPUT, INPUT), limits=PlanLimits(nodes=4, steps=2), claim=DUPLICATE_CLAIMS
            ),
            ("plan", "unknown-input", "duplicate input synthetic/observation@3"),
        ),
        # claims in their own order: shape and duplicates as they occur
        (
            _plan(claim=(("x",), ("cpu", "slot-1"), ("cpu", "slot-1"))),
            ("plan", "duplicate-claim", "claims are (resource_class, slot) pairs"),
        ),
        (
            _plan(claim=(("cpu", "slot-1"), ("cpu", "slot-1"), ("x",))),
            ("plan", "duplicate-claim", "duplicate claim ('cpu', 'slot-1')"),
        ),
        # claims before mode evidence
        (
            _plan(mode="batch", claim=DUPLICATE_CLAIMS),
            ("plan", "duplicate-claim", "duplicate claim ('cpu', 'slot-1')"),
        ),
        # claims before steps, returns and replay
        (
            _plan(claim=DUPLICATE_CLAIMS, steps=BAD_STEP, returns=("ghost",), replay_key="0" * 64),
            ("plan", "duplicate-claim", "duplicate claim ('cpu', 'slot-1')"),
        ),
        # mode evidence before steps
        (
            _plan(mode="batch", steps=BATCH_YIELD),
            ("plan", "mode-evidence", "mode 'batch' requires pinned mode evidence"),
        ),
        (
            _plan(mode_evidence=NOT_A_PIN, steps=BAD_STEP),
            ("plan", "mode-evidence", "mode_evidence must be an ObservationPin"),
        ),
        (
            _plan(
                mode="warm", mode_evidence=ObservationPin("ns", "k@x", 1, "a" * 64), steps=BAD_STEP
            ),
            ("plan", "unknown-input", "observation pin key 'k@x' cannot contain '@'"),
        ),
        # mode evidence before returns and replay
        (
            _plan(mode="warm", returns=("ghost",), replay_key="0" * 64),
            ("plan", "mode-evidence", "mode 'warm' requires pinned mode evidence"),
        ),
        # with valid evidence the step check is reached
        (
            _plan(mode="batch", mode_evidence=EVIDENCE, steps=BATCH_YIELD),
            ("a", "batch-yield", "a batch plan cannot yield for a decision"),
        ),
        # steps before returns, returns before replay
        (
            _plan(steps=(B, A), returns=("ghost",), replay_key="0" * 64),
            ("b", "unknown-input", "input 'a' is neither a prior step nor a pinned input"),
        ),
        (
            _plan(returns=("ghost",), replay_key="0" * 64),
            ("plan", "unknown-input", "return 'ghost' is not a step"),
        ),
    ],
    ids=[
        "header-over-claims",
        "nodes-over-claims",
        "inputs-over-claims",
        "claim-shape-first",
        "claim-duplicate-first",
        "claims-over-mode",
        "claims-over-steps-returns-replay",
        "missing-evidence-over-batch-yield",
        "evidence-type-over-steps",
        "evidence-pin-over-steps",
        "missing-evidence-over-returns-replay",
        "batch-yield-with-evidence",
        "steps-over-returns-replay",
        "returns-over-replay",
    ],
)
def test_simultaneous_violations_report_the_first_in_order(
    plan: PlanIR, expected: tuple[str, str, str]
) -> None:
    assert _first_refusal(plan) == expected


# ---------------------------------------------------------------------------
# A subclass cannot switch the claim and mode checks off

COMPILER = "graph-backend/1@e1"


class _QuietChecks(PlanIR):
    """A subtype defining same-named no-op methods for the claim and mode checks."""

    def _validate_claims_and_mode(self) -> None:
        return None

    def _validate_plan_claims_and_mode(self) -> None:
        return None


@dataclass
class _Backend:
    """Owns the graph family, accepts every plan and records each plan it is asked about."""

    backend_id: str = "graph-backend/1"
    edition: str = "e1"
    families: frozenset[str] = frozenset({"graph."})
    manifest_digest: str = "f" * 64
    asked: list[PlanIR] = field(default_factory=list)

    def accepts(self, ir: PlanIR) -> bool:
        self.asked.append(ir)
        return True

    def compile(
        self,
        ir: PlanIR,
        *,
        registration: Mapping[str, Any] | None = None,
        resolve: Callable[[str], Any] | None = None,
    ) -> CompiledEnvelope:
        raise AssertionError("selection never compiles")


def _quiet(plan: PlanIR, construction: str = "constructor") -> PlanIR:
    if construction == "from_dict":
        quiet = _QuietChecks.from_dict(plan.to_dict())
        assert quiet.to_dict() == plan.to_dict()
    else:
        quiet = _QuietChecks(**{f.name: getattr(plan, f.name) for f in fields(plan)})
    assert type(quiet) is _QuietChecks
    return quiet


def _refused_everywhere(quiet: PlanIR) -> list[tuple[str, str, str]]:
    """Refusals from direct validation, proposal validation and compiler selection, in that order.

    Selection must refuse before it enumerates the offered backends or asks one about the plan.
    """
    backend = _Backend()
    offered: list[_Backend] = []

    def offer() -> Iterator[_Backend]:
        offered.append(backend)
        yield backend

    refusals = [
        _first_refusal(quiet),
        _refusal(PlanProposal("alpha", COMPILER, quiet, "d" * 64).validate),
        _refusal(lambda: select_compiler(quiet, offer(), compiler_ref=COMPILER)),
    ]
    assert offered == []
    assert backend.asked == []
    return refusals


CONSTRUCTIONS = pytest.mark.parametrize("construction", ["constructor", "from_dict"])


@CONSTRUCTIONS
@pytest.mark.parametrize("plan", [_plan(), WARM], ids=["base", "warm"])
def test_a_valid_plan_built_as_a_subclass_reaches_the_compiler(
    plan: PlanIR, construction: str
) -> None:
    quiet = _quiet(plan, construction)
    assert quiet.validate() is quiet
    proposal = PlanProposal("alpha", COMPILER, quiet, "d" * 64)
    assert proposal.validate() is proposal
    backend = _Backend()
    assert select_compiler(quiet, [backend], compiler_ref=COMPILER) is backend
    assert backend.asked == [quiet]


SUBCLASS_REFUSALS = [
    (
        _plan(claim=(("cpu",),)),
        ("plan", "duplicate-claim", "claims are (resource_class, slot) pairs"),
    ),
    (
        _plan(claim=(("cpu", "slot"), ("cpu", "slot"))),
        ("plan", "duplicate-claim", "duplicate claim ('cpu', 'slot')"),
    ),
    (
        _plan(mode="warm"),
        ("plan", "mode-evidence", "mode 'warm' requires pinned mode evidence"),
    ),
    (
        _plan(mode_evidence=NOT_A_PIN),
        ("plan", "mode-evidence", "mode_evidence must be an ObservationPin"),
    ),
    (
        _plan(mode="warm", mode_evidence=ObservationPin("ns", "k@x", 1, "a" * 64)),
        ("plan", "unknown-input", "observation pin key 'k@x' cannot contain '@'"),
    ),
]
SUBCLASS_REFUSAL_IDS = [
    "claim-shape",
    "duplicate-claim",
    "warm-without-evidence",
    "evidence-not-a-pin",
    "evidence-invalid-pin",
]


@pytest.mark.parametrize(("plan", "expected"), SUBCLASS_REFUSALS, ids=SUBCLASS_REFUSAL_IDS)
def test_a_subclass_cannot_switch_off_any_claim_or_mode_refusal(
    plan: PlanIR, expected: tuple[str, str, str]
) -> None:
    assert _refused_everywhere(_quiet(plan)) == [expected] * 3


@pytest.mark.parametrize(
    ("plan", "expected"), SUBCLASS_REFUSALS[1:3], ids=SUBCLASS_REFUSAL_IDS[1:3]
)
def test_a_subclass_parsed_from_a_document_is_refused_the_same_way(
    plan: PlanIR, expected: tuple[str, str, str]
) -> None:
    assert _refused_everywhere(_quiet(plan, "from_dict")) == [expected] * 3
