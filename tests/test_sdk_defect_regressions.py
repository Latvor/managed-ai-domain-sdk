"""Dedicated regression tests for hardened SDK contracts, validators, CLI, and gates."""

from __future__ import annotations

import json
import math
import os
import subprocess
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from managed_ai_domain_sdk import (
    CLUSTER_ORIENTATION_CUE_SCHEMA,
    COORD_CLUSTER_ORIENTATION_CUE_SCHEMA,
    COORD_ORIENTATION_RECEIPT_SCHEMA,
    NODE_CLUSTER_ORIENTATION_CUE_SCHEMA,
    NODE_ORIENTATION_RECEIPT_SCHEMA,
    ORIENTATION_RECEIPT_SCHEMA,
    AmbiguityExtractorRegistry,
    AmbiguityFrontier,
    CapacityBounds,
    CostFlowStep,
    DomainSdkError,
    EpistemicTier,
    FocusedLensSpec,
    GrowthTrajectory,
    OpenUnknown,
    OwnershipExtractorRegistry,
    OwnershipRole,
    RepoOwnershipDescriptor,
    Resolvability,
    ScopeBoundarySpec,
    SeamOwnershipSpec,
    TaskTargetRecord,
    UnknownKind,
    UnknownStatus,
    WorkloadProfile,
    check_eo1_unregistered_and_legacy,
    cost_flow_growth_class,
    default_absent_bounds,
    evaluate_complexity_ceiling,
    evaluate_ecosystem_ownership,
    is_effectively_unbounded,
    optimize_structure,
    sha256_bytes,
    strict_json_loads,
    validate_domain_manifest,
    validate_lifecycle_plan,
    validate_orientation_cue,
    validate_orientation_receipt,
)
from managed_ai_domain_sdk.ambiguity import (
    QualifiedLocalResolution,
    VerifiedLocalResolution,
    apply_qualified_return,
)
from managed_ai_domain_sdk.cli import main as cli_main
from managed_ai_domain_sdk.contracts import (
    CompiledEnvelope,
    ControlInput,
    EvidenceVerdict,
    ObservationEnvelope,
    ObservationPin,
    PlanIR,
    PlanLimits,
    PlanProposal,
    PlanRefused,
    PlanStepIR,
    ProviderDescriptor,
    PublicationIntent,
    Retryable,
    narrow_admission,
    parse_compiler_ref,
    validate_binding_document,
)
from managed_ai_domain_sdk.contracts.motif_accrual import (
    UNKNOWN,
    DistinguishingObservationSpec,
    HigherOrderMotifCertificate,
    LongitudinalAccrualRecord,
    MotifOccurrence,
    MotifRelation,
    WitnessAnchor,
    accrual_heads,
    evaluate_certificate,
)
from managed_ai_domain_sdk.contracts.self_improvement import (
    OPEN_DEDUPLICATED_STUDY,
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
from managed_ai_domain_sdk.inquiry_codec import INQUIRY_SCHEMA_SHA256, _load_pinned_schema
from managed_ai_domain_sdk.ports import ProviderRegistry, validate_binding
from test_inquiry_wire import fixture as wire_fixture

REPO_ROOT = Path(__file__).resolve().parents[1]
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) if os.name == "nt" else 0


def _sha(tag: str) -> str:
    return sha256_bytes(tag.encode("utf-8"))


# ---------------------------------------------------------------------------
# Strict JSON & CLI exit-code / count-coercion hardening


def test_strict_json_loads_rejects_overflow_infinity_and_deep_nesting() -> None:
    with pytest.raises(DomainSdkError, match="non-finite JSON number"):
        strict_json_loads('{"x": 1e400}')
    with pytest.raises(DomainSdkError, match="non-finite JSON number"):
        strict_json_loads('{"x": -1e400}')
    deep = "[" * 5000 + "0" + "]" * 5000
    with pytest.raises(DomainSdkError, match="nesting too deep"):
        strict_json_loads(deep, require_object=False)


def test_cli_coverage_meters_refuses_fractional_string_and_bool_counts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base: dict[str, Any] = {
        "total_anchors": 10,
        "indexed_anchors": 10,
        "static_flags_open": 0,
        "stage5_hits": 0,
        "total_chunks": 4,
        "fresh_chunks": 4,
        "escalations_open": 0,
    }
    for bad in (
        {**base, "total_anchors": 10.9},
        {**base, "total_anchors": "10"},
        {**base, "total_anchors": True},
        {**base, "total_anchors": 1e400},
    ):
        path = tmp_path / "cov.json"
        if bad["total_anchors"] == float("inf"):
            path.write_text(
                '{"total_anchors": 1e400, "indexed_anchors": 10, "static_flags_open": 0, '
                '"stage5_hits": 0, "total_chunks": 4, "fresh_chunks": 4, "escalations_open": 0}',
                encoding="utf-8",
            )
        else:
            path.write_text(json.dumps(bad), encoding="utf-8")
        rc = cli_main(["coverage-meters", str(path), "--fail-on-incomplete"])
        err = capsys.readouterr().err
        assert rc == 2, f"expected exit 2 for {bad}, got {rc} ({err})"
        assert "Traceback" not in err


def test_cli_malformed_inputs_return_exit_2_without_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad_eco = tmp_path / "eco.json"
    bad_eco.write_text('{"repos": ["x"]}', encoding="utf-8")
    assert cli_main(["ecosystem-ownership-check", str(bad_eco), "--fail-on-findings"]) == 2
    assert "Traceback" not in capsys.readouterr().err

    bad_cost = tmp_path / "cost.json"
    bad_cost.write_text(
        json.dumps(
            {
                "steps": [
                    {
                        "step_id": "s1",
                        "daily_frequency": 1,
                        "unit_cost": 1,
                        "ceiling_violation": "false",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    assert cli_main(["compounding-cost", str(bad_cost)]) == 2
    assert "Traceback" not in capsys.readouterr().err

    overflow_cost = tmp_path / "cost_inf.json"
    overflow_cost.write_text(
        '{"steps": [{"step_id": "s1", "daily_frequency": 1, "unit_cost": 1}], '
        '"horizon_days": 1e400}',
        encoding="utf-8",
    )
    assert cli_main(["compounding-cost", str(overflow_cost)]) == 2
    assert "Traceback" not in capsys.readouterr().err

    deep_json = tmp_path / "deep.json"
    deep_json.write_text("[" * 5000 + "0" + "]" * 5000, encoding="utf-8")
    assert cli_main(["coverage-meters", str(deep_json)]) == 2
    assert "Traceback" not in capsys.readouterr().err

    bad_sym = tmp_path / "sym.json"
    bad_sym.write_text('{"incidence": {"a": "not-a-list"}}', encoding="utf-8")
    assert cli_main(["audit-symmetry", str(bad_sym)]) == 2
    assert "Traceback" not in capsys.readouterr().err

    bad_cons = tmp_path / "cons.json"
    bad_cons.write_text(
        '{"before_fields": {}, "after_fields": {}, '
        '"protected_keys": [], "allowed_mutations": "abc"}',
        encoding="utf-8",
    )
    assert cli_main(["audit-conservation", str(bad_cons)]) == 2
    assert "Traceback" not in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Manifest path containment & node orientation value contract / diagnostics


def test_validate_domain_manifest_blocks_paths_escaping_repo_root(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "entry.md"
    secret_bytes = b"# Secret\ningest probe recompose settle\n"
    secret.write_bytes(secret_bytes)

    ext_cat = {
        "format": "managed-ai-source-catalogue/1",
        "sources": [
            {
                "id": "ext/entry",
                "path": "../outside/entry.md",
                "bytes": len(secret_bytes),
                "sha256": sha256_bytes(secret_bytes),
                "exposure": "available",
            }
        ],
    }
    ext_cat_bytes = json.dumps(ext_cat).encode("utf-8")
    (outside / "catalogue.json").write_bytes(ext_cat_bytes)

    repo = tmp_path / "repo"
    repo.mkdir()
    dom = {
        "format": "managed-ai-domain/1",
        "id": "demo",
        "catalogue": {
            "path": "../outside/catalogue.json",
            "sha256": sha256_bytes(ext_cat_bytes),
        },
        "entry_sources": ["ext/entry"],
        "source_root": ".",
    }
    (repo / "domain.json").write_text(json.dumps(dom), encoding="utf-8")
    with pytest.raises(DomainSdkError, match="escapes repository root"):
        validate_domain_manifest(repo)

    # Local catalogue whose row escapes repo_root must fail validation without reading secret
    local_cat_bytes = json.dumps(ext_cat).encode("utf-8")
    (repo / "catalogue.json").write_bytes(local_cat_bytes)
    dom["catalogue"] = {"path": "catalogue.json", "sha256": sha256_bytes(local_cat_bytes)}
    (repo / "domain.json").write_text(json.dumps(dom), encoding="utf-8")
    report = validate_domain_manifest(repo)
    assert report["passed"] is False
    assert any("escapes repository root" in err for err in report["errors"])
    assert report["readiness"]["has_4stage_lifecycle"] is False


def test_node_orientation_cue_golden_body_optional_recipe_and_family_diagnostics() -> None:
    assert COORD_CLUSTER_ORIENTATION_CUE_SCHEMA == CLUSTER_ORIENTATION_CUE_SCHEMA
    assert COORD_ORIENTATION_RECEIPT_SCHEMA == ORIENTATION_RECEIPT_SCHEMA

    # Golden node-produced cue without optional attention_recipe
    golden_cue_no_recipe: dict[str, Any] = {
        "schema": NODE_CLUSTER_ORIENTATION_CUE_SCHEMA,
        "crossing_level": "inter-graph",
        "from_clusters": ["domain:alpha"],
        "entered_cluster": "domain:beta",
        "pinned_edition": "beta@1",
        "trigger_witness": "edge:alpha->beta",
        "authoritative_entry_sources": [{"ref": "beta/entry.md", "sha256": "a" * 64}],
        "composition_mode_hint": "mode_1_single_agent_composed_orientation",
        "required_before_commit": NODE_ORIENTATION_RECEIPT_SCHEMA,
    }
    assert validate_orientation_cue(golden_cue_no_recipe)["valid"] is True

    # Golden cue with attention_recipe present
    golden_cue_with_recipe = {**golden_cue_no_recipe, "attention_recipe": "read-entry-first"}
    assert validate_orientation_cue(golden_cue_with_recipe)["valid"] is True

    # Legacy boolean required_before_commit is refused for node cue contract
    with pytest.raises(DomainSdkError, match="node-orientation-receipt/1"):
        validate_orientation_cue({**golden_cue_no_recipe, "required_before_commit": True})

    # Coordination-shaped bodies receive family-aware diagnostic pointing to attention.check_recue
    coord_cue = {
        "schema": COORD_CLUSTER_ORIENTATION_CUE_SCHEMA,
        "cue_digest": "a" * 64,
        "entered_clusters": ["domain:beta"],
        "entry_sources": {},
        "seam_contract": None,
    }
    with pytest.raises(
        DomainSdkError, match=r"node-cluster-orientation-cue/1.*attention\.check_recue"
    ):
        validate_orientation_cue(coord_cue)

    coord_receipt = {
        "schema": COORD_ORIENTATION_RECEIPT_SCHEMA,
        "cue_digest": "a" * 64,
        "oriented_clusters": ["domain:beta"],
        "consulted_sources": ["beta/entry.md"],
        "prior_defaults_overridden": [],
        "seam_ownership": {},
    }
    with pytest.raises(DomainSdkError, match=r"node-orientation-receipt/1.*attention\.check_recue"):
        validate_orientation_receipt(coord_receipt)


# ---------------------------------------------------------------------------
# Binding conformance depth, envelopes, loop_control, inquiry schema pin, lifecycle


def test_validate_binding_domain_id_sdk_spec_capabilities_and_depth(tmp_path: Path) -> None:
    repo = tmp_path / "vert"
    (repo / "bindings" / "conformance").mkdir(parents=True)
    for mod, sym in (("intake", "observe"), ("propose", "propose"), ("publish", "project")):
        (repo / "bindings" / f"{mod}.py").write_text(
            f"def {sym}(*a):\n    return a\n", encoding="utf-8"
        )
    binding: dict[str, Any] = {
        "format": "domain-binding/1",
        "domain": "alpha",
        "edition": "1",
        "sdk": "managed-ai-domain-sdk >= 0.1.0",
        "ports": {
            "intake": {
                "entry": "bindings/intake.py:observe",
                "contract": "observation-envelope/1",
                "effects": ["read"],
            },
            "propose": {
                "entry": "bindings/propose.py:propose",
                "contract": "plan-proposal/1",
                "compiler": "example/1@e1",
                "effects": ["pure"],
                "capabilities": [{"op": "tool:alpha.run", "entry": "bindings/propose.py:propose"}],
            },
            "evidence": {"status": "unsupported"},
            "publish": {
                "entry": "bindings/publish.py:project",
                "contract": "publication-intent/1",
                "effects": ["guarded-commit-by-receiver"],
                "targets": ["alpha-record"],
            },
        },
        "conformance": "bindings/conformance/",
    }
    raw = json.dumps(binding).encode("utf-8")
    (repo / "bindings" / "binding.json").write_bytes(raw)
    (repo / "domain.json").write_text(
        json.dumps(
            {
                "format": "managed-ai-domain/1",
                "id": "alpha",
                "binding": {"path": "bindings/binding.json", "sha256": sha256_bytes(raw)},
            }
        ),
        encoding="utf-8",
    )

    ok = validate_binding(repo)
    assert ok["passed"] is True, ok["errors"]
    assert ok["conformance_depth"] == "manifest_and_files"
    assert ok["symbol_resolution_verified"] is False

    # Dangling capability entry caught when entry_resolver rejects it
    bad_cap = validate_binding(
        repo,
        entry_resolver=lambda _t, path, sym: not (
            path == "bindings/propose.py" and sym == "propose"
        ),
    )
    assert bad_cap["passed"] is False
    assert bad_cap["conformance_depth"] == "manifest_files_and_symbols"
    assert any("capabilities entry" in e for e in bad_cap["errors"])

    # domain.json id mismatch refused
    (repo / "domain.json").write_text(
        json.dumps(
            {
                "format": "managed-ai-domain/1",
                "id": "wrong-domain",
                "binding": {"path": "bindings/binding.json", "sha256": sha256_bytes(raw)},
            }
        ),
        encoding="utf-8",
    )
    mismatch = validate_binding(repo)
    assert mismatch["passed"] is False
    assert any("does not match binding domain" in e for e in mismatch["errors"])

    # Unsatisfied SDK version spec refused
    binding_future = {**binding, "sdk": "managed-ai-domain-sdk >= 99.0.0"}
    raw_future = json.dumps(binding_future).encode("utf-8")
    (repo / "bindings" / "binding.json").write_bytes(raw_future)
    (repo / "domain.json").write_text(
        json.dumps(
            {
                "format": "managed-ai-domain/1",
                "id": "alpha",
                "binding": {"path": "bindings/binding.json", "sha256": sha256_bytes(raw_future)},
            }
        ),
        encoding="utf-8",
    )
    too_new = validate_binding(repo)
    assert too_new["passed"] is False
    assert any("requires sdk >=" in e for e in too_new["errors"])

    # A declared target is valid only for the domain that declared it.
    summary = validate_binding_document(binding)
    good_intent = PublicationIntent("alpha", _sha("v"), "alpha-record", _sha("p"))
    assert good_intent.validate_against_binding(summary) is good_intent
    bad_intent = PublicationIntent("alpha", _sha("v"), "undeclared-target", _sha("p"))
    with pytest.raises(DomainSdkError, match="not declared in publish.targets"):
        bad_intent.validate_against_binding(summary)

    foreign_intent = replace(good_intent, domain_id="beta")
    with pytest.raises(DomainSdkError, match="'beta' does not match binding domain 'alpha'"):
        foreign_intent.validate_against_binding(summary)

    for invalid in ({"ports": summary["ports"]}, {**summary, "domain": 7}):
        with pytest.raises(DomainSdkError, match="binding summary requires a domain"):
            good_intent.validate_against_binding(invalid)

    unsupported = {**binding, "ports": {**binding["ports"], "publish": {"status": "unsupported"}}}
    with pytest.raises(DomainSdkError, match="supported publish port"):
        good_intent.validate_against_binding(validate_binding_document(unsupported))


def test_envelope_strict_types_loop_control_bounds_schema_pin_and_lifecycle_seams() -> None:
    with pytest.raises(DomainSdkError, match="boolean"):
        ObservationEnvelope("alpha", "cut-1", (), _sha("p"), complete="no").validate()  # type: ignore[arg-type]

    with pytest.raises(DomainSdkError, match="non-empty strings"):
        EvidenceVerdict("alpha", _sha("p"), "s1", "pred", "supports", ("",)).validate()

    # ControlInput max_retries caps Retryable proposal; deadline fails closed if now_ms is None
    ctrl_capped = ControlInput(
        observation_complete=True,
        allocation_class="standard",
        remaining_budget=5,
        retry_count=2,
        max_retries=2,
    )
    dec = narrow_admission(ctrl_capped, Retryable(bound=10, reason="retry"))
    assert (dec.outcome, dec.reason) == ("hold", "retry-bound-exhausted")

    ctrl_deadline = ControlInput(
        observation_complete=True,
        allocation_class="standard",
        remaining_budget=5,
        deadline_ms=100,
    )
    dec_no_clock = narrow_admission(ctrl_deadline, Retryable(bound=3, reason="retry"), now_ms=None)
    assert (dec_no_clock.outcome, dec_no_clock.reason) == ("hold", "deadline-clock-missing")

    # Inquiry schema pin rejects altered bytes at runtime load
    assert len(INQUIRY_SCHEMA_SHA256) == 64
    with pytest.raises(DomainSdkError, match="digest mismatch"):
        _load_pinned_schema(b'{"$defs": {}}')

    # Lifecycle multi-domain overlap refuses unrelated seam
    with pytest.raises(DomainSdkError, match="binding the crossed domains"):
        validate_lifecycle_plan(
            domain_id="products",
            stages=("ingest", "probe-and-enrich", "predict-and-recompose", "validate-and-settle"),
            lenses=(FocusedLensSpec("l1", "ingest", ("a",), "products"),),
            seams=(
                SeamOwnershipSpec(
                    decision_variable="v",
                    supplying_owner="alpha",
                    consuming_domains=("beta",),
                    seam_contract="c/1",
                ),
            ),
            crossed_domains=("products", "writing"),
        )


# ---------------------------------------------------------------------------
# Ambiguity frontier regressions


def _make_proof(
    frontier: AmbiguityFrontier, unknown: OpenUnknown, resolver: Any
) -> QualifiedLocalResolution:
    ref = wire_fixture("GraphRefV2")
    assert frontier.basis is not None
    rec = VerifiedLocalResolution(
        unknown.unknown_id,
        frontier.candidate_id,
        "claim-1",
        unknown.question,
        "criterion",
        frontier.basis,
        frontier.basis,
        ref,
        unknown.resolution_evidence,
        "SOURCE_VERIFIED_LOCAL",
        ref,
        ref,
        unknown.status,
    )
    return QualifiedLocalResolution(rec, resolver)


def test_ambiguity_observe_frontier_single_snapshot_and_transport_fail_closed() -> None:
    basis = wire_fixture("PerspectiveBasis")
    frontier = AmbiguityFrontier(candidate_id="c1", domain="generic", basis=basis)
    u = OpenUnknown(
        "u1", UnknownKind.hidden_guard_or_middleware, Resolvability.resolvable_in_repo, "Guarded?"
    )
    frontier.add(u)
    resolved = frontier.resolve("u1", status=UnknownStatus.resolved_confirmed, evidence="verified")

    calls = 0
    rec_holder: list[VerifiedLocalResolution] = []

    def flaky_resolver(_ref: Any, _basis: Any) -> VerifiedLocalResolution:
        nonlocal calls
        calls += 1
        # Initial call is inside apply_qualified_return (call 1).
        # Next call is the single snapshot read in observe_frontier (call 2).
        # Call 3 simulates revocation between observations.
        if calls <= 2:
            return rec_holder[0]
        if calls == 3:
            raise LookupError("revoked")
        raise ConnectionError("receiver offline")

    proof = _make_proof(frontier, resolved, flaky_resolver)
    rec_holder.append(proof.record)
    apply_qualified_return(frontier, "u1", acceptance=proof)
    assert calls == 1

    # Single read during observe_frontier: never re-opens 6 times
    obs1 = frontier.observe_frontier()
    assert calls == 2
    assert obs1["frontier_state"] == "clear"
    assert obs1["e1_supported"] is True
    assert obs1["max_supported_epistemic_tier"] == "E1"

    # Add a probe unknown and observe again when resolver revokes: no AssertionError/KeyError
    frontier.add(
        OpenUnknown(
            "u_probe",
            UnknownKind.unobserved_runtime_behavior,
            Resolvability.resolvable_by_probe_or_test,
            "Runtime branch?",
        )
    )
    obs2 = frontier.observe_frontier()
    assert calls == 3
    assert obs2["frontier_state"] == "unresolved_local"
    assert obs2["e1_supported"] is False
    assert obs2["max_supported_epistemic_tier"] is None

    # ConnectionError fails closed to unqualified (no uncaught transport exception)
    obs3 = frontier.observe_frontier()
    assert calls == 4
    assert obs3["frontier_state"] == "unresolved_local"
    assert obs3["e1_supported"] is False


def test_ambiguity_qualified_return_preserves_flip_tier_cap_and_counts() -> None:
    basis = wire_fixture("PerspectiveBasis")
    frontier = AmbiguityFrontier(candidate_id="c2", domain="generic", basis=basis)
    frontier.add(
        OpenUnknown(
            "u_flip",
            UnknownKind.hidden_guard_or_middleware,
            Resolvability.resolvable_in_repo,
            "Does guard block?",
        )
    )
    resolved = frontier.resolve(
        "u_flip",
        status=UnknownStatus.resolved_confirmed,
        evidence="confirmed refutation",
        flips_candidate=True,
    )
    rec_box: list[VerifiedLocalResolution] = []
    proof = _make_proof(frontier, resolved, lambda _r, _b: rec_box[0])
    rec_box.append(proof.record)
    qualified = apply_qualified_return(frontier, "u_flip", acceptance=proof)
    assert qualified.flips_candidate is True
    obs = frontier.observe_frontier()
    assert obs["frontier_state"] == "refuted_or_reframed"
    assert obs["e1_supported"] is False
    assert obs["premature_stop_hop"]["detected"] is True

    # Caller max_tier_cap never loosens E3 default to E2
    u_rt = OpenUnknown(
        "u_rt",
        UnknownKind.unobserved_runtime_behavior,
        Resolvability.resolvable_by_probe_or_test,
        "Live path?",
        max_tier_cap=EpistemicTier.E1,
    )
    assert u_rt.effective_tier_cap() == EpistemicTier.E3

    # Whitespace-padded enum strings are normalized in validate()
    padded = OpenUnknown(
        "u_pad",
        " hidden_guard_or_middleware ",  # type: ignore[arg-type]
        " resolvable_in_repo ",  # type: ignore[arg-type]
        "Padded?",
        status=" open ",  # type: ignore[arg-type]
    )
    padded.validate()
    assert padded.status is UnknownStatus.open
    assert padded.resolvability is Resolvability.resolvable_in_repo

    # Unqualified resolved_confirmed reports effective_tier_cap None and partitions counts
    f_counts = AmbiguityFrontier(candidate_id="c3")
    f_counts.add(
        OpenUnknown(
            "u_a", UnknownKind.hidden_guard_or_middleware, Resolvability.resolvable_in_repo, "Q1?"
        )
    )
    f_counts.add(
        OpenUnknown(
            "u_b", UnknownKind.hidden_guard_or_middleware, Resolvability.resolvable_in_repo, "Q2?"
        )
    )
    f_counts.resolve("u_a", status=UnknownStatus.resolved_confirmed, evidence="ev1")
    f_counts.resolve("u_b", status=UnknownStatus.resolved_refuted, evidence="ev2")
    assert f_counts.get("u_a").to_dict()["effective_tier_cap"] is None
    obs_c = f_counts.observe_frontier()
    c = obs_c["counts"]
    assert c["total"] == 2
    assert c["resolved_unqualified"] == 2
    assert (
        c["open_total"]
        + c["resolved_confirmed"]
        + c["resolved_reframed"]
        + c["resolved_refuted"]
        + c["resolved_unqualified"]
        == c["total"]
    )


def test_ambiguity_extractor_registry_pinned_to_v1_edition() -> None:
    class Ext:
        def extract(self, artifact: str, **_kwargs: Any) -> list[OpenUnknown]:
            return []

    shared = ProviderRegistry()
    ext_v1, ext_v2 = Ext(), Ext()
    shared.register(
        ProviderDescriptor("py", "ambiguity-extractor", "open-unknown/2", "2"),
        ext_v2,
    )
    view = AmbiguityExtractorRegistry(shared)
    view.register("py", ext_v1)
    assert view.get("py") is ext_v1
    assert view.registered_keys() == ("py",)
    with pytest.raises(DomainSdkError, match="already registered"):
        view.register("py", ext_v1)


# ---------------------------------------------------------------------------
# Growth bounds regressions


def test_growth_bounds_overflow_inverse_infeasible_and_none_assumed() -> None:
    # Combinatorial pow overflow eliminated
    comb_big = GrowthTrajectory("combinatorial", n0=1.0, branch_b=10.0, d0=1.0, lam_d=1.0)
    assert math.isinf(comb_big.n_at(400.0))
    comb_d0 = GrowthTrajectory("combinatorial", n0=1.0, branch_b=10.0, d0=400.0, lam_d=0.0)
    assert comb_d0.time_to_cliff(1e6) == 0.0

    # Degenerate inverse consistency
    comb_b1 = GrowthTrajectory("combinatorial", n0=100.0, branch_b=1.0, d0=1.0, lam_d=1.0)
    assert comb_b1.n_at(1e6) == 100.0
    assert comb_b1.time_to_cliff(50.0) == 0.0
    assert comb_b1.has_unbounded_growth() is False

    comb_zero = GrowthTrajectory("combinatorial", n0=0.0, branch_b=2.0, d0=1.0, lam_d=10.0)
    assert comb_zero.n_at(100.0) == 0.0
    assert comb_zero.time_to_cliff(1e3) is None
    assert comb_zero.has_unbounded_growth() is False

    backlog_q = GrowthTrajectory("equilibrium_queue", n0=10_000.0, lam=50.0, mu=100.0)
    assert backlog_q.n_at(0.0) == 10_000.0
    assert backlog_q.time_to_cliff(500.0) == 0.0

    # Infeasible fallback respects hard range/order capability and reports infeasible_sla
    infeasible = optimize_structure(
        GrowthTrajectory("static_bounded", n0=1e6),
        CapacityBounds(1.0, 1e6, 1e5, 1e6, "explicit_cap_or_limit"),
        WorkloadProfile(
            read_rate_r=100.0,
            write_rate_w=100.0,
            latency_budget_ns=10.0,
            memory_budget_bytes=10**12,
            requires_range_or_order=True,
            alpha_mem=0.0,
            beta_drift=0.0,
        ),
    )
    assert infeasible["feasible_count"] == 0
    assert infeasible["decision_rule"] == "infeasible_sla"
    chosen = next(
        c for c in infeasible["candidates"] if c["structure"] == infeasible["optimal_structure"]
    )
    assert "lacks_range_or_order" not in chosen["infeasible_reasons"]

    # Finite n_max with none_assumed under growth triggers enforce_bound_or_evict
    lin = GrowthTrajectory("linear_append", n0=10.0, lam=500.0)
    assumed = CapacityBounds(0.0, 50_000.0, 200.0, 5_000.0, "none_assumed")
    assert is_effectively_unbounded(lin, assumed) is True
    res_assumed = optimize_structure(
        lin,
        assumed,
        WorkloadProfile(
            read_rate_r=2000.0,
            write_rate_w=500.0,
            latency_budget_ns=5_000.0,
            memory_budget_bytes=64_000_000,
        ),
    )
    assert res_assumed["decision_rule"] == "enforce_bound_or_evict"

    absent = default_absent_bounds()
    assert absent.n_max is None and absent.enforced_by == "none_assumed"

    blowup_q = GrowthTrajectory("equilibrium_queue", n0=10.0, lam=120.0, mu=100.0)
    assert cost_flow_growth_class(blowup_q) == "equilibrium_queue_blowup"

    # E1 above O(N log N) requires an explicit witness
    e1_bad = evaluate_complexity_ceiling(
        asymptotic_class="O(b^d)",
        hot_or_growing=True,
        bounds=absent,
        exception_claim="E1_info_theoretic_or_output_bound",
    )
    assert e1_bad["compliant"] is False
    step = CostFlowStep.from_growth_assessment(
        step_id="hot_search",
        daily_frequency=100.0,
        unit_cost=1.0,
        trajectory=blowup_q,
        bounds=absent,
        ceiling_verdict=e1_bad,
    )
    assert step.growth_class == "equilibrium_queue_blowup"
    assert step.ceiling_violation is True
    assert step.solver_contract_verified is False


# ---------------------------------------------------------------------------
# Plan IR regressions


def _base_plan_doc() -> dict[str, Any]:
    pin = ObservationPin("synthetic", "obs", 1, _sha("obs"))
    return PlanIR(
        domain_id="alpha",
        scope="check",
        registration_ref="reg:alpha@1",
        steps=(PlanStepIR("s1", "graph.read", "read", inputs=(pin.ref,), options={"n": 1}),),
        limits=PlanLimits(nodes=4, steps=2),
        inputs=(pin,),
        returns=("s1",),
    ).to_dict()


def test_plan_ir_strict_from_dict_replay_stability_and_refusals() -> None:
    # parse_compiler_ref and PlanProposal raise PlanRefused
    with pytest.raises(PlanRefused) as exc_ref:
        parse_compiler_ref("malformed")
    assert exc_ref.value.code == "adapter-edition"

    plan = PlanIR.from_dict(_base_plan_doc()).validate()
    with pytest.raises(PlanRefused) as exc_prop:
        PlanProposal("alpha", "b/1@e1", plan, "not-a-sha").validate()
    assert exc_prop.value.code == "unknown-input"

    # batch mode refuses effect='yield'
    batch_yield = replace(
        plan,
        mode="batch",
        mode_evidence=ObservationPin("synthetic", "m", 1, _sha("m")),
        expected_state="ed-1",
        steps=(PlanStepIR("s1", "graph.yield", "yield"),),
        returns=(),
    )
    with pytest.raises(PlanRefused) as exc_by:
        batch_yield.validate()
    assert exc_by.value.code == "batch-yield"

    # CompiledEnvelope validates backend identity and restricts effect_key when bound
    env = CompiledEnvelope(
        backend_id="b/1",
        backend_manifest_digest=_sha("m"),
        plan_digest=plan.plan_digest(),
        replay_key=plan.derived_replay_key(),
        wire=b"wire",
        step_ids=("s1",),
    )
    env.validate(plan, backend_id="b/1", backend_manifest_digest=_sha("m"))
    with pytest.raises(PlanRefused) as exc_be:
        env.validate(plan, backend_id="other/1")
    assert exc_be.value.code == "adapter-edition"
    with pytest.raises(PlanRefused) as exc_ek:
        env.effect_key("nonexistent")
    assert exc_ek.value.code == "unknown-input"

    # plan_version bool/float refused
    for bad_ver in (True, 1.0):
        with pytest.raises(PlanRefused) as exc_v:
            replace(plan, plan_version=bad_ver).validate()  # type: ignore[arg-type]
        assert exc_v.value.code == "version-or-scope"

    # Strict from_dict: unknown keys, non-object, str coercion, deep options
    doc = _base_plan_doc()
    with pytest.raises(PlanRefused):
        PlanIR.from_dict("not-a-mapping")  # type: ignore[arg-type]
    with pytest.raises(PlanRefused) as exc_unk:
        PlanIR.from_dict({**doc, "limits": {**doc["limits"], "deadline-ms": 500}})
    assert exc_unk.value.code == "unknown-option"
    with pytest.raises(PlanRefused):
        PlanIR.from_dict({**doc, "claim": ["ab"]})
    with pytest.raises(PlanRefused):
        PlanIR.from_dict({**doc, "steps": [{**doc["steps"][0], "selector": None}]})

    nested: dict[str, Any] = {}
    cur = nested
    for _ in range(40):
        nxt: dict[str, Any] = {}
        cur["a"] = nxt
        cur = nxt
    with pytest.raises(PlanRefused) as exc_depth:
        PlanIR.from_dict({**doc, "steps": [{**doc["steps"][0], "options": nested}]})
    assert exc_depth.value.code == "unknown-option"

    # Pin ref ambiguity: '/' or '@' in namespace, '@' in key refused
    with pytest.raises(PlanRefused):
        ObservationPin("ns/sub", "k", 1, _sha("x")).validate()
    with pytest.raises(PlanRefused):
        ObservationPin("ns", "k@1", 1, _sha("x")).validate()

    # mode_evidence validated in single mode too
    with pytest.raises(PlanRefused):
        replace(
            plan,
            mode="single",
            mode_evidence=ObservationPin("ns", "k", -1, _sha("x")),
        ).validate()

    # Replay key stability under source mutation, numeric respelling, and unguarded expected_state
    mutable_opts: dict[str, Any] = {"n": 1, "inner": {"z": 0.0}}
    step_a = PlanStepIR("s1", "graph.read", "read", options=mutable_opts)
    p_a = PlanIR(
        "alpha", "check", "reg:1", (step_a,), PlanLimits(4, 2), expected_state=None
    ).validate()
    rk_before = p_a.derived_replay_key()
    mutable_opts["n"] = 999
    mutable_opts["inner"]["z"] = 42.0
    assert p_a.derived_replay_key() == rk_before

    step_b = PlanStepIR("s1", "graph.read", "read", options={"n": 1.0, "inner": {"z": -0.0}})
    p_b = PlanIR(
        "alpha", "check", "reg:1", (step_b,), PlanLimits(4, 2), expected_state=""
    ).validate()
    assert p_b.derived_replay_key() == rk_before


# ---------------------------------------------------------------------------
# Self-improvement router regressions


def test_self_improvement_evsi_post_return_feasibility_digest_and_member_ledger() -> None:
    trigger = ReopenTrigger("owner", 10_000, "reopen")
    study = StudyCandidate(
        family_key="fam-1",
        rival="rival",
        predicted_opposite="opp",
        owner="owner",
        stop_condition="stop",
        reopen_condition="reopen",
        lead_roots=("r1", "r2"),
        horizon=1,
        cost=0.0,
        pass_probability={"A": 1.0, "B": 1.0},
        per_change_loss_delta={"A": 4.0, "B": 4.0},
        authorized=True,
        capacity_remaining=1,
    )
    perfect = Signal(
        name="perfect",
        members=("m_perfect",),
        likelihood={"A": {"a": 1.0, "b": 0.0, "?": 0.0}, "B": {"a": 0.0, "b": 1.0, "?": 0.0}},
        acquisition=0.1,
        verification=0.0,
        delay=0.0,
        opportunity=0.0,
        registered_cap=1.0,
    )
    req = RouterInput(
        receiver="rx",
        edition="ed1",
        root_id="root1",
        decided_at_ms=100,
        worlds=(World("A", 0.5), World("B", 0.5)),
        incumbent_losses={"A": 10.0, "B": 10.0},
        reopen=trigger,
        remaining_budget=5.0,
        studies=(study,),
        signals=(perfect,),
    )
    dec = route(req)
    assert dec.signals[0].gross_evsi == pytest.approx(-4.0)
    assert dec.action == OPEN_DEDUPLICATED_STUDY

    # Numeric canonicalization of RouterInput.digest
    r_float = RouterInput(
        "rx", "ed1", "r1", 100, (World("A", 1.0),), {"A": 0.0}, trigger, 5.0
    )
    r_int = RouterInput(
        "rx", "ed1", "r1", 100, (World("A", 1),), {"A": 0}, trigger, 5
    )
    r_neg0 = RouterInput(
        "rx", "ed1", "r1", 100, (World("A", 1.0),), {"A": -0.0}, trigger, 5.0
    )
    assert r_float.digest() == r_int.digest() == r_neg0.digest()

    # Purchased member ledger prevents double-counting overlapping bundles
    obs_x = Signal(
        name="obs_x",
        members=("x",),
        likelihood={"A": {"p": 0.8, "n": 0.2, "?": 0.0}, "B": {"p": 0.2, "n": 0.8, "?": 0.0}},
        acquisition=0.05,
        verification=0.0,
        delay=0.0,
        opportunity=0.0,
        registered_cap=1.0,
    )
    bundle_xy = Signal(
        name="bundle_xy",
        members=("x", "y"),
        likelihood={
            "A": {"pp": 0.64, "pn": 0.16, "np": 0.16, "nn": 0.04, "?": 0.0},
            "B": {"pp": 0.04, "pn": 0.16, "np": 0.16, "nn": 0.64, "?": 0.0},
        },
        acquisition=0.1,
        verification=0.0,
        delay=0.0,
        opportunity=0.0,
        registered_cap=1.0,
    )
    fix_a = LocalFix("fix-a", {"A": 0.0, "B": 10.0}, 0.0, True, True, True, True, True)
    req_ov = RouterInput(
        "rx",
        "ed1",
        "r1",
        100,
        (World("A", 0.5), World("B", 0.5)),
        {"A": 10.0, "B": 0.0},
        trigger,
        5.0,
        local_fixes=(fix_a,),
        signals=(obs_x, bundle_xy),
    )
    after_x = apply_signal_return(req_ov, "obs_x", "p")
    assert "x" in after_x.observed_members
    roundtripped = router_input_from_dict(after_x.to_dict())
    assert roundtripped.observed_members == frozenset({"x"})
    dec_after = route(after_x)
    assert dec_after.target != "bundle_xy"
    assert dec_after.signals[0].affordable is False
    assert dec_after.signals[0].blocked_reason == "member_already_observed"
    with pytest.raises(DomainSdkError, match="overlaps already observed"):
        apply_signal_return(after_x, "bundle_xy", "pp")


# ---------------------------------------------------------------------------
# Motif accrual regressions


def _anchor(seed: str, sel: str = "s") -> WitnessAnchor:
    return WitnessAnchor(ObservationPin("syn", f"rec/{seed}", 1, _sha(seed)), sel)


def _occ(opp_id: str, root: str, seed_prefix: str) -> MotifOccurrence:
    return MotifOccurrence(
        opportunity_id=opp_id,
        independent_root=root,
        roles={
            "r1": _anchor(f"{seed_prefix}-1"),
            "r2": _anchor(f"{seed_prefix}-2"),
            "r3": _anchor(f"{seed_prefix}-3"),
        },
        relations=(
            MotifRelation("rel1", "p/1", "r1", "r2", _anchor(f"{seed_prefix}-e1")),
            MotifRelation("rel2", "p/1", "r2", "r3", _anchor(f"{seed_prefix}-e2")),
        ),
    )


def test_motif_accrual_chain_monotonicity_and_content_root_independence() -> None:
    def mk(**over: Any) -> LongitudinalAccrualRecord:
        base: dict[str, Any] = {
            "domain_id": "dom-a",
            "family_id": "fam-a",
            "regime": "r1",
            "window": "w1",
            "generation": 1,
            "sequence": 0,
            "predecessor_digest": None,
            "ledger_cut": (ObservationPin("syn", "cut", 1, _sha("cut")),),
            "mature": True,
            "roster_n": 4000,
            "independent_roots": 4000,
            "issued": 1600,
            "wrong": 300,
            "unknown": 400,
            "null_n": 2000,
            "null_false_calls": 400,
            "family_occurrences": 1500,
            "family_hits": 1200,
            "natural_sites": 500,
            "proposed_natural_sites": 470,
        }
        base.update(over)
        return LongitudinalAccrualRecord(**base)

    e0 = mk()
    # Silent downward wrong restatement under unchanged roster refused
    with pytest.raises(DomainSdkError, match="correction_reason"):
        accrual_heads([e0, mk(sequence=1, predecessor_digest=e0.digest(), wrong=4)])
    # Explicit correction_reason allowed and digested
    e1_corr = mk(
        sequence=1,
        predecessor_digest=e0.digest(),
        wrong=4,
        correction_reason="re-adjudicated false positive batch",
    )
    assert accrual_heads([e0, e1_corr])[e1_corr.stream] is e1_corr
    # Shrinking null_n, natural_sites, issued, or mature->False refused
    with pytest.raises(DomainSdkError, match="null_n shrank"):
        accrual_heads(
            [e0, mk(sequence=1, predecessor_digest=e0.digest(), null_n=50, null_false_calls=0)]
        )
    with pytest.raises(DomainSdkError, match="natural_sites shrank"):
        accrual_heads([e0, mk(sequence=1, predecessor_digest=e0.digest(), natural_sites=470)])
    with pytest.raises(DomainSdkError, match="issued calls shrank"):
        accrual_heads(
            [e0, mk(sequence=1, predecessor_digest=e0.digest(), issued=1000, family_hits=600)]
        )
    with pytest.raises(DomainSdkError, match="reverted mature"):
        accrual_heads([e0, mk(sequence=1, predecessor_digest=e0.digest(), mature=False)])

    # Relabelled byte-identical occurrence collapses to 1 root -> UNKNOWN
    obs = DistinguishingObservationSpec(
        observation_id="obs1",
        rival_history="rival",
        differs_in="join",
        channel="joint",
        required_relations=("rel1", "rel2"),
        matched_summary_digest_claimed=_sha("m"),
        matched_summary_digest_rival=_sha("m"),
        predicted_outcome_claimed="out_a",
        predicted_outcome_rival="out_b",
        expected_signature_claimed=_sha("sig_a"),
        expected_signature_rival=_sha("sig_b"),
        ablated_outcomes={"rel1": "out_b", "rel2": "out_b"},
        nominator_id="nom",
        custodian_id="cust",
        recovery=_anchor("recovery-distinct"),
        returned_signature=_sha("sig_a"),
        blinded=True,
        future_return=True,
    )
    cert_dup = HigherOrderMotifCertificate(
        domain_id="dom-a",
        family_id="fam-a",
        motif_edition="1",
        regime="r1",
        occurrences=(_occ("opp-1", "root-a", "same"), _occ("opp-2", "root-z", "same")),
        observation=obs,
        claimed_strength="predictive",
        breaking_twin="twin",
        reopen_trigger="reopen",
        expiry="2027-01-01",
    )
    verdict = evaluate_certificate(cert_dup)
    assert verdict.status == UNKNOWN
    assert "insufficient_independent_roots" in verdict.reasons

    # Whitespace-padded identical root label collapses to 1 root even with distinct pages
    cert_ws = replace(
        cert_dup,
        occurrences=(_occ("opp-1", "root-a", "p1"), _occ("opp-2", "root-a ", "p2")),
    )
    assert len(cert_ws.independent_roots()) == 1
    assert evaluate_certificate(cert_ws).status == UNKNOWN

    # Distinct roots sharing one common anchor still count as 2 independent roots
    occ_shared_a = _occ("opp-1", "root-a", "p1")
    occ_shared_b = replace(
        _occ("opp-2", "root-b", "p2"),
        roles={**(_occ("opp-2", "root-b", "p2").roles), "r1": occ_shared_a.roles["r1"]},
    )
    cert_two = replace(cert_dup, occurrences=(occ_shared_a, occ_shared_b))
    assert len(cert_two.independent_roots()) == 2
    assert evaluate_certificate(cert_two).status == "CERTIFIED"


# ---------------------------------------------------------------------------
# Ecosystem ownership regressions


def test_ecosystem_ownership_strict_admission_eo1_determinism_and_registry_pin() -> None:
    # String-as-list coercion refused
    with pytest.raises(DomainSdkError, match="must be a list"):
        RepoOwnershipDescriptor.from_mapping({"repo_id": "a", "cli_binaries": "tool"})
    with pytest.raises(DomainSdkError, match="must be a list"):
        ScopeBoundarySpec.from_mapping({"role": "vertical_domain", "forbidden_scope_tokens": "e"})
    with pytest.raises(DomainSdkError, match="must be a list"):
        TaskTargetRecord.from_mapping({"task_id": "t1", "target_repos": "legacy"})
    with pytest.raises(DomainSdkError, match="boolean"):
        RepoOwnershipDescriptor.from_mapping({"repo_id": "a", "registered": "false"})
    with pytest.raises(DomainSdkError, match="disagrees"):
        RepoOwnershipDescriptor.from_mapping(
            {
                "repo_id": "a",
                "role": "horizontal_platform",
                "scope_boundary": {"role": "vertical_domain"},
            }
        )
    # Omitted scope_boundary.role inherits descriptor role (parity with validate_ownership_metadata)
    inherited = RepoOwnershipDescriptor.from_mapping(
        {
            "repo_id": "a",
            "role": "horizontal_platform",
            "scope_boundary": {"declared_summary": "core"},
        }
    )
    assert inherited.scope_boundary is not None
    assert inherited.scope_boundary.role == OwnershipRole.horizontal_platform

    with pytest.raises(DomainSdkError, match="must be a list"):
        RepoOwnershipDescriptor.from_mapping(
            {"repo_id": "a", "defined_schemas": {"s/1": "abc"}}
        )
    with pytest.raises(DomainSdkError, match="non-empty strings"):
        RepoOwnershipDescriptor.from_mapping(
            {"repo_id": "a", "prod_file_hashes": {"a.py": None}}
        )

    # Duplicate repo_id refused
    with pytest.raises(DomainSdkError, match="duplicate repo_id"):
        evaluate_ecosystem_ownership(
            [
                RepoOwnershipDescriptor("dup", cli_binaries=("tool",)),
                RepoOwnershipDescriptor("dup", cli_binaries=("tool",)),
            ]
        )

    # Host-independent archive exclusion (backslash vs slash)
    r_win = RepoOwnershipDescriptor("a", prod_file_hashes={"vendor\\lib\\x.py": "a" * 64})
    r_pos = RepoOwnershipDescriptor("a", prod_file_hashes={"vendor/lib/x.py": "a" * 64})
    r_b = RepoOwnershipDescriptor("b", prod_file_hashes={"src/x.py": "a" * 64})
    assert evaluate_ecosystem_ownership([r_win, r_b])["findings"] == []
    assert evaluate_ecosystem_ownership([r_pos, r_b])["findings"] == []

    # EO-1 live g60 cw-task envelope + effective_state + undescribed target + order independence
    legacy = RepoOwnershipDescriptor("route", registered=True, role=OwnershipRole.legacy_frozen)
    env_open = TaskTargetRecord.from_mapping(
        {
            "id": "env-open",
            "kind": "cw-task",
            "content": {
                "state": "open",
                "tags": ["repo:route", "repo:ghost-repo"],
                "title": "Live task",
            },
        }
    )
    env_done = TaskTargetRecord.from_mapping(
        {
            "id": "env-done",
            "kind": "cw-task",
            "content": {"state": "open", "effective_state": "done", "tags": ["repo:route"]},
        }
    )
    assert env_done.is_terminal() is True
    findings = check_eo1_unregistered_and_legacy([legacy], [env_open, env_done])
    subjects = {f.subject for f in findings}
    assert subjects == {"route", "ghost-repo"}

    # Permutation and duplicate task invariance
    t1 = TaskTargetRecord("t1", "ns", "open", ("route",))
    t2 = TaskTargetRecord("t2", "ns", "open", ("route",))
    doc_a = evaluate_ecosystem_ownership([legacy], [t1, t2])
    doc_b = evaluate_ecosystem_ownership([legacy], [t2, t1, t1])
    assert doc_a["findings"] == doc_b["findings"]
    assert doc_a["content_sha256"] != ""
    assert doc_a["findings"][0]["evidence"]["open_task_count"] == 2
    assert (
        evaluate_ecosystem_ownership([legacy], [t1, t2])["content_sha256"]
        == evaluate_ecosystem_ownership([legacy], [t2, t1])["content_sha256"]
    )

    # OwnershipExtractorRegistry pinned to ecosystem-ownership/1 edition 1
    class OwnExt:
        def extract_repo(self, repo_root: Path) -> RepoOwnershipDescriptor:
            return RepoOwnershipDescriptor(repo_root.name)

    shared = ProviderRegistry()
    v1, v2 = OwnExt(), OwnExt()
    shared.register(
        ProviderDescriptor("py", "ownership-extractor", "ecosystem-ownership/2", "2"),
        v2,
    )
    view = OwnershipExtractorRegistry(shared)
    view.register("py", v1)
    assert view.get("py") is v1
    assert view.registered_keys() == ("py",)
    with pytest.raises(DomainSdkError, match="already registered"):
        view.register("py", v1)
