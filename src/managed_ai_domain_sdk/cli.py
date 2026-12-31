"""Command-line interface for managed-ai-domain-sdk (`python -m managed_ai_domain_sdk`).

Subcommands:
    pack-domain REPO_DIR DESTINATION --commit HASH
    verify-pack DIRECTORY
    validate-domain REPO_DIR [--out FILE]
    audit-symmetry INPUT.json [--out FILE]
    audit-conservation INPUT.json [--out FILE]
    compounding-cost INPUT.json [--out FILE]
    coverage-meters INPUT.json [--fail-on-incomplete] [--out FILE]
    ambiguity-frontier INPUT.json [--requested-tier E1|E2|E3] [--out FILE]
    ecosystem-ownership-check INPUT.json [--fail-on-findings] [--out FILE]
    validate-binding REPO_DIR [--out FILE]
    self-check [--out FILE]

The self-check uses neutral synthetic fixtures; it names no vertical domain or model.
"""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from . import contracts, ports
from .ambiguity import (
    AmbiguityFrontier,
    EpistemicTier,
    OpenUnknown,
    Resolvability,
    UnknownKind,
    UnknownStatus,
)
from .attention import (
    AttentionCandidate,
    CostFlowStep,
    audit_conservation,
    audit_peer_symmetry,
    build_attention_queues,
    compute_compounding_cost,
)
from .coverage import (
    CoverageBatchPolicy,
    CoverageTarget,
    chunk_blob,
    compute_coverage_meters,
    plan_incremental_coverage,
    verify_chunk_coverage,
)
from .ecosystem_ownership import (
    OwnershipRole,
    RepoOwnershipDescriptor,
    ScopeBoundarySpec,
    TaskTargetRecord,
    evaluate_ecosystem_ownership,
)
from .lifecycle import (
    LIFECYCLE_STAGES,
    FocusedLensSpec,
    SeamOwnershipSpec,
    validate_lifecycle_plan,
)
from .manifest import (
    validate_domain_manifest,
    validate_orientation_cue,
    validate_orientation_receipt,
)
from .pack import read_domain_pack, write_domain_pack
from .sensor_binding import validate_sensor_binding
from .types import (
    SELF_CHECK_SCHEMA,
    AttestationKey,
    CalibratedScoutSpec,
    DomainSdkError,
    require,
    seal_document,
    sha256_text,
    strict_json_dumps,
    strict_json_loads,
)


def _load_json(path: Path) -> dict[str, Any]:
    return strict_json_loads(path.read_bytes(), label=path.name)


def _emit(doc: dict[str, Any], out_path: str | None) -> None:
    rendered = strict_json_dumps(doc, indent=2) + "\n"
    if out_path:
        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(rendered.encode("utf-8"))
    sys.stdout.write(rendered)


def _require_strict_int(value: Any, label: str) -> int:
    require(type(value) is int, f"{label} must be an integer")
    assert type(value) is int
    return value


def _require_strict_float(value: Any, label: str) -> float:
    require(
        type(value) in (int, float) and math.isfinite(value),
        f"{label} must be a finite number",
    )
    return float(value)


def _require_strict_bool(value: Any, label: str) -> bool:
    require(type(value) is bool, f"{label} must be a boolean")
    assert type(value) is bool
    return value


def _require_strict_str(value: Any, label: str) -> str:
    require(isinstance(value, str), f"{label} must be a string")
    assert isinstance(value, str)
    return value


def run_audit_symmetry(raw: dict[str, Any]) -> dict[str, Any]:
    incidence = raw.get("incidence")
    require(
        isinstance(incidence, dict) and len(incidence) > 0,
        "input requires non-empty 'incidence' mapping",
    )
    assert isinstance(incidence, dict)
    for key, cols in incidence.items():
        require(isinstance(key, str), "incidence keys must be strings")
        require(
            isinstance(cols, list) and all(isinstance(item, str) for item in cols),
            f"incidence[{key!r}] must be a list of strings",
        )
    return audit_peer_symmetry(
        incidence,
        jaccard_threshold=_require_strict_float(
            raw.get("jaccard_threshold", 0.50), "jaccard_threshold"
        ),
        min_column_density=_require_strict_float(
            raw.get("min_column_density", 0.75), "min_column_density"
        ),
        min_peer_group_size=_require_strict_int(
            raw.get("min_peer_group_size", 3), "min_peer_group_size"
        ),
    )


def run_audit_conservation(raw: dict[str, Any]) -> dict[str, Any]:
    before = raw.get("before_fields")
    after = raw.get("after_fields")
    protected = raw.get("protected_keys")
    require(
        isinstance(before, dict) and isinstance(after, dict),
        "before_fields and after_fields must be objects",
    )
    require(
        isinstance(protected, list) and all(isinstance(k, str) for k in protected),
        "protected_keys must be a list of strings",
    )
    allowed_raw = raw.get("allowed_mutations")
    if allowed_raw is None:
        allowed_list: list[str] = []
    else:
        require(
            isinstance(allowed_raw, list) and all(isinstance(k, str) for k in allowed_raw),
            "allowed_mutations must be a list of strings",
        )
        assert isinstance(allowed_raw, list)
        allowed_list = list(allowed_raw)
    assert isinstance(before, dict) and isinstance(after, dict) and isinstance(protected, list)
    return audit_conservation(
        transformation_id=_require_strict_str(
            raw.get("transformation_id", "transform"), "transformation_id"
        ),
        before_fields=before,
        after_fields=after,
        protected_keys=list(protected),
        allowed_mutations=allowed_list,
    )


def run_compounding_cost(raw: dict[str, Any]) -> dict[str, Any]:
    steps_raw = raw.get("steps")
    require(
        isinstance(steps_raw, list) and len(steps_raw) > 0, "input requires non-empty 'steps' list"
    )
    assert isinstance(steps_raw, list)
    steps: list[CostFlowStep] = []
    for idx, s in enumerate(steps_raw):
        require(isinstance(s, Mapping), f"steps[{idx}] must be an object")
        assert isinstance(s, Mapping)
        steps.append(
            CostFlowStep(
                step_id=_require_strict_str(s["step_id"], f"steps[{idx}].step_id"),
                daily_frequency=_require_strict_float(
                    s["daily_frequency"], f"steps[{idx}].daily_frequency"
                ),
                unit_cost=_require_strict_float(s["unit_cost"], f"steps[{idx}].unit_cost"),
                loop_multiplier=_require_strict_float(
                    s.get("loop_multiplier", 1.0), f"steps[{idx}].loop_multiplier"
                ),
                growth_class=_require_strict_str(
                    s.get("growth_class", "static_bounded"), f"steps[{idx}].growth_class"
                ),
                enforced_by=_require_strict_str(
                    s.get("enforced_by", "compile_time_const"), f"steps[{idx}].enforced_by"
                ),
                control_mode=_require_strict_str(
                    s.get("control_mode", "elastic_bandwidth"), f"steps[{idx}].control_mode"
                ),
                read_share=_require_strict_float(
                    s.get("read_share", 0.5), f"steps[{idx}].read_share"
                ),
                ceiling_violation=_require_strict_bool(
                    s.get("ceiling_violation", False), f"steps[{idx}].ceiling_violation"
                ),
                solver_contract_verified=_require_strict_bool(
                    s.get("solver_contract_verified", True),
                    f"steps[{idx}].solver_contract_verified",
                ),
            )
        )
    return compute_compounding_cost(
        steps,
        horizon_days=_require_strict_int(raw.get("horizon_days", 30), "horizon_days"),
        weight_by_growth=_require_strict_bool(
            raw.get("weight_by_growth", False), "weight_by_growth"
        ),
    )


def run_coverage_meters(raw: dict[str, Any]) -> dict[str, Any]:
    probe_evidence = raw.get("probe_evidence")
    if probe_evidence is None and "probe_evidence" in raw:
        probe_evidence = {}
    return compute_coverage_meters(
        total_anchors=_require_strict_int(raw["total_anchors"], "total_anchors"),
        indexed_anchors=_require_strict_int(raw["indexed_anchors"], "indexed_anchors"),
        static_flags_open=_require_strict_int(raw["static_flags_open"], "static_flags_open"),
        stage5_hits=_require_strict_int(raw["stage5_hits"], "stage5_hits"),
        total_chunks=_require_strict_int(raw["total_chunks"], "total_chunks"),
        fresh_chunks=_require_strict_int(raw["fresh_chunks"], "fresh_chunks"),
        escalations_open=_require_strict_int(raw["escalations_open"], "escalations_open"),
        empty_span_chunks=raw.get("empty_span_chunks", 0),
        probe_evidence=probe_evidence,
        min_anchors_pct=_require_strict_float(raw.get("min_anchors_pct", 100.0), "min_anchors_pct"),
        min_fresh_pct=_require_strict_float(raw.get("min_fresh_pct", 95.0), "min_fresh_pct"),
    )


def run_ambiguity_frontier(
    raw: dict[str, Any], *, requested_tier: str | None = None
) -> dict[str, Any]:
    """Emit a non-gating `open-unknown/1` observation over a JSON frontier specification."""
    require("unknowns" in raw, "input requires 'unknowns' list (use [] for an empty frontier)")
    frontier = AmbiguityFrontier.from_dict(raw)
    tier = requested_tier or str(raw.get("requested_tier", EpistemicTier.E1.value))
    return frontier.observe_frontier(requested_tier=tier)


def run_ecosystem_ownership_check(raw: dict[str, Any]) -> dict[str, Any]:
    """Evaluate deterministic EO-1..EO-5 ecosystem-ownership checks from a JSON specification."""
    repos_raw = raw.get("repos")
    require(isinstance(repos_raw, list), "input requires 'repos' list")
    assert isinstance(repos_raw, list)
    repos: list[RepoOwnershipDescriptor] = []
    for idx, item in enumerate(repos_raw):
        require(isinstance(item, Mapping), f"repos[{idx}] must be an object")
        assert isinstance(item, Mapping)
        repos.append(RepoOwnershipDescriptor.from_mapping(item))
    tasks_raw = raw.get("tasks")
    if tasks_raw is None:
        tasks_list: list[Any] = []
    else:
        require(isinstance(tasks_raw, list), "'tasks' must be a list when provided")
        assert isinstance(tasks_raw, list)
        tasks_list = tasks_raw
    tasks: list[TaskTargetRecord] = []
    for idx, item in enumerate(tasks_list):
        require(isinstance(item, Mapping), f"tasks[{idx}] must be an object")
        assert isinstance(item, Mapping)
        tasks.append(TaskTargetRecord.from_mapping(item))
    return evaluate_ecosystem_ownership(
        repos,
        tasks,
        min_closed_modalities=_require_strict_int(
            raw.get("min_closed_modalities", 3), "min_closed_modalities"
        ),
    )


def _check_lifecycle_and_coverage() -> tuple[bool, bool, CalibratedScoutSpec]:
    lc = validate_lifecycle_plan(
        domain_id="alpha",
        stages=LIFECYCLE_STAGES,
        lenses=[
            FocusedLensSpec(
                "lens_claim", "probe-and-enrich", ("claim_honesty", "evidence_pin"), "alpha"
            ),
            FocusedLensSpec("lens_copy", "validate-and-settle", ("register_fit",), "beta"),
        ],
        seams=[
            SeamOwnershipSpec(
                decision_variable="access_mode",
                supplying_owner="alpha",
                consuming_domains=("beta",),
                seam_contract="access-policy/1",
            )
        ],
        crossed_domains=("alpha", "beta"),
        composed_entry_bytes=52_000,
        max_phi_g=0.40,
    )
    lifecycle_ok = bool(lc["valid"]) and lc["composition"]["branch_and_rejoin"] is True

    large_blob = "".join(f"row_{i:04d} content_payload_mid_{i}\n" for i in range(850))
    chunks = chunk_blob(large_blob)
    cached_key = AttestationKey(
        "small.txt", 0, sha256_text("sample record\n"), "slice0", "v1", "pol1"
    ).digest()
    scout = CalibratedScoutSpec(
        model_id="synthetic-observer",
        effort="standard",
        calibration_receipt_sha="b" * 64,
    )
    cov = plan_incremental_coverage(
        [
            CoverageTarget("small.txt", "sample record\n", "generic", "slice0"),
            CoverageTarget("big.txt", large_blob, "generic", "slice0"),
        ],
        {cached_key},
        sensor_version="v1",
        policy_context_sha="pol1",
        domain="generic",
        scout=scout,
        policy=CoverageBatchPolicy(5, 5),
    )
    coverage_ok = (
        verify_chunk_coverage(chunks, len(large_blob.encode()))
        and len(chunks) >= 3
        and cov["policy"]["batch_size"] == 5
        and cov["delta_chunks"] == len(chunks)
    )
    return lifecycle_ok, coverage_ok, scout


def _check_attention_and_cost() -> bool:
    queues = build_attention_queues(
        [
            AttentionCandidate("hub_handler", i_pot=0.80, c_graph=0.90, dominant_axis="state"),
            AttentionCandidate("stealth_seam", i_pot=0.80, c_graph=0.05, dominant_axis="wire"),
        ]
    )
    sym = audit_peer_symmetry(
        {
            "h_users": ["auth_guard", "rate_limit", "audit_log", "timeout"],
            "h_orders": ["auth_guard", "rate_limit", "audit_log", "timeout"],
            "h_billing": ["auth_guard", "rate_limit", "audit_log", "timeout"],
            "h_admin": ["auth_guard", "rate_limit", "timeout"],
        }
    )
    cons = audit_conservation(
        transformation_id="RotateAPIKey",
        before_fields={"key_hash": "old", "expires_at": "2027-01-01", "scopes": ["read"]},
        after_fields={"key_hash": "new", "expires_at": None, "scopes": ["read"]},
        protected_keys=["expires_at", "scopes"],
        allowed_mutations=["key_hash"],
    )
    cost = compute_compounding_cost(
        [
            CostFlowStep("per_request_reencode", daily_frequency=10000.0, unit_cost=0.02),
            CostFlowStep("startup_load", daily_frequency=1.0, unit_cost=5.0),
        ]
    )
    return (
        queues["known_graph_risk_queue"][0]["entity_id"] == "hub_handler"
        and queues["graph_underrepresentation_queue"][0]["entity_id"] == "stealth_seam"
        and sym["hole_count"] == 1
        and sym["holes"][0]["entity_id"] == "h_admin"
        and sym["holes"][0]["column"] == "audit_log"
        and not cons["conserved"]
        and cons["violations"][0]["field"] == "expires_at"
        and cost["top_leverage_step"] == "per_request_reencode"
    )


def _check_orientation_and_binding(scout: CalibratedScoutSpec) -> bool:
    cue = validate_orientation_cue(
        {
            "schema": "node-cluster-orientation-cue/1",
            "crossing_level": "implicit-domain",
            "from_clusters": ["domain:beta"],
            "entered_cluster": "domain:alpha",
            "pinned_edition": "ed-1",
            "trigger_witness": "pricing-cta",
            "authoritative_entry_sources": [{"ref": "alpha/entry.md", "sha256": "a" * 64}],
            "attention_recipe": "read-entry",
            "composition_mode_hint": "mode_1_single_agent_composed_orientation",
            "required_before_commit": "node-orientation-receipt/1",
        }
    )
    receipt = validate_orientation_receipt(
        {
            "schema": "node-orientation-receipt/1",
            "oriented_clusters": ["domain:alpha"],
            "crossed_clusters": ["domain:beta", "domain:alpha"],
            "entry_sources_read": [
                {"cluster_id": "domain:alpha", "ref": "alpha/entry.md", "sha256": "a" * 64}
            ],
            "applicable_invariants": ["access-honesty"],
            "seam_ownership": {"access_mode": "domain:alpha"},
            "prior_override_check": "none",
        }
    )
    sb = validate_sensor_binding(
        {
            "schema": "domain-sdk-sensor-binding/1",
            "domain_id": "beta",
            "profiling_engine": {
                "command": "sensor-discovery",
                "registry_format": "sensor-registry/1",
                "operations": [
                    "plan-delta",
                    "harvest-collisions",
                    "register-sensor",
                ],
            },
            "chunking": {
                "no_middle_truncation": True,
                "max_chunk_bytes": 12288,
                "overlap_bytes": 1024,
            },
            "transducer_policy": {
                "scout": scout.to_dict(),
                "batch_policy": {"limit": 10, "default_size": 10},
            },
            "channels": [
                {"sensor_id": "ch_brand", "tier": "deterministic"},
                {
                    "sensor_id": "ch_claim",
                    "tier": "observational",
                    "covered_dimensions": ["S065"],
                },
                {
                    "sensor_id": "c_fidelity",
                    "tier": "observational",
                    "open_residual": True,
                },
            ],
        }
    )
    return (
        bool(cue["valid"])
        and bool(receipt["valid"])
        and bool(sb["valid"])
        and sb["channel_tiers"] == {"deterministic": 1, "observational": 2}
    )


def _check_ambiguity_frontier() -> bool:
    frontier = AmbiguityFrontier(candidate_id="self-check-candidate", domain="generic")
    frontier.add(
        OpenUnknown(
            unknown_id="u_repo",
            kind=UnknownKind.hidden_guard_or_middleware,
            resolvability=Resolvability.resolvable_in_repo,
            question="Does the guard cover every entry route?",
            anchor="artifact:2",
        )
    )
    frontier.add(
        OpenUnknown(
            unknown_id="u_env",
            kind=UnknownKind.external_config_or_env,
            resolvability=Resolvability.irreducible_static_boundary,
            question="What is the external runtime mode setting?",
            anchor="artifact:1",
        )
    )
    initial = frontier.observe_frontier()
    frontier.resolve(
        "u_repo",
        status=UnknownStatus.resolved_confirmed,
        evidence="entry table mounts guard across every active group",
        evidence_anchor="registry:14",
        hop_index=1,
    )
    unqualified = frontier.observe_frontier()
    return (
        initial["frontier_state"] == "unresolved_local"
        and unqualified["frontier_state"] == "unresolved_local"
        and unqualified["max_supported_epistemic_tier"] is None
        and len(unqualified["bounded_uncertainty_attachments"]) == 1
    )


def _check_ecosystem_ownership() -> bool:
    clean = evaluate_ecosystem_ownership(
        [
            RepoOwnershipDescriptor(
                repo_id="platform-core",
                registered=True,
                role=OwnershipRole.horizontal_platform,
                scope_boundary=ScopeBoundarySpec(
                    role=OwnershipRole.horizontal_platform,
                    declared_summary="Domain-neutral platform vocabulary",
                    forbidden_scope_tokens=("vertical_pack/",),
                ),
                module_paths=("src/registry.mod", "src/tokens.mod"),
            ),
            RepoOwnershipDescriptor(
                repo_id="domain-alpha",
                registered=True,
                role=OwnershipRole.vertical_domain,
                cli_binaries=("alpha-check",),
                defined_schemas={"alpha-profile/1": ("alpha",)},
            ),
        ],
        tasks=[
            TaskTargetRecord(
                task_id="t-done",
                namespace="eng",
                state="done",
                target_repos=("legacy-proto",),
            )
        ],
    )
    drift = evaluate_ecosystem_ownership(
        [
            RepoOwnershipDescriptor(
                repo_id="platform-core",
                registered=True,
                role=OwnershipRole.horizontal_platform,
                hardcoded_vertical_modalities=("mod_a", "mod_b", "mod_c"),
                defined_schemas={"region-selector/1": ("mod_a", "mod_b", "mod_c")},
            ),
            RepoOwnershipDescriptor(
                repo_id="etl-core",
                registered=True,
                role=OwnershipRole.horizontal_platform,
                defined_schemas={"region-selector/1": ("mod_a", "mod_x", "mod_y")},
            ),
        ]
    )
    return (
        bool(clean["passed"])
        and not bool(drift["passed"])
        and drift["counts_by_invariant"]["EO-3"] == 1
        and drift["counts_by_invariant"]["EO-4"] == 1
        and drift["counts_by_severity"]["critical"] == 1
    )


def _synthetic_binding() -> dict[str, Any]:
    return {
        "format": contracts.BINDING_FORMAT,
        "domain": "alpha",
        "edition": "self-check",
        "ports": {
            "intake": {
                "entry": "bindings/intake.py:observe",
                "contract": contracts.PORT_CONTRACTS["intake"],
                "effects": ["read"],
            },
            "propose": {
                "entry": "bindings/propose.py:propose",
                "contract": contracts.PORT_CONTRACTS["propose"],
                "compiler": "example-backend/1@self-check",
                "effects": ["pure"],
            },
            "evidence": {"status": contracts.UNSUPPORTED},
            "publish": {"status": contracts.UNSUPPORTED, "reason": "no publication target"},
        },
        "conformance": "bindings/conformance/",
    }


def _synthetic_plan(observation_sha: str, op: str = "graph.read") -> contracts.PlanIR:
    pin = contracts.ObservationPin("synthetic", "observation", 1, observation_sha)
    return contracts.PlanIR(
        domain_id="alpha",
        scope="self_check",
        registration_ref="registration:alpha@1",
        steps=(
            contracts.PlanStepIR("read", op, "read", inputs=(pin.ref,)),
            contracts.PlanStepIR("note", "tool:annotate", "pure", inputs=("read",)),
        ),
        limits=contracts.PlanLimits(nodes=8, steps=4),
        inputs=(pin,),
        returns=("note",),
    )


def _check_contracts_and_ports() -> bool:
    good = contracts.validate_binding_document(_synthetic_binding())
    missing = _synthetic_binding()
    del missing["ports"]["evidence"]
    missing_errors, _ = contracts.binding_errors(missing)

    plan_a = _synthetic_plan("1" * 64)
    plan_b = _synthetic_plan("2" * 64)
    try:
        ports.ProviderRegistry().select_compiler(plan_a)
    except contracts.PlanRefused as exc:
        unowned_code = exc.code
    else:
        unowned_code = ""
    control = contracts.ControlInput(
        observation_complete=False, allocation_class="standard", remaining_budget=1
    )
    held = contracts.narrow_admission(control, contracts.Proceed("work", "ready"))
    return (
        contracts.supported_ports(good) == ("intake", "propose")
        and any("ports.evidence is missing" in item for item in missing_errors)
        and plan_a.validate().plan_digest() == _synthetic_plan("1" * 64).plan_digest()
        and plan_a.plan_digest() != plan_b.plan_digest()
        and plan_a.families() == frozenset({"graph.", "tool:"})
        and unowned_code == "identity-or-op"
        and held.outcome == "hold"
        and held.reason == "observation-incomplete"
    )


def run_self_check() -> tuple[int, dict[str, Any]]:
    """Deterministic end-to-end invariant check across all SDK modules."""
    lifecycle_ok, coverage_ok, scout = _check_lifecycle_and_coverage()
    attention_ok = _check_attention_and_cost()
    binding_ok = _check_orientation_and_binding(scout)
    ambiguity_ok = _check_ambiguity_frontier()
    ownership_ok = _check_ecosystem_ownership()
    ports_ok = _check_contracts_and_ports()
    all_ok = (
        lifecycle_ok
        and coverage_ok
        and attention_ok
        and binding_ok
        and ambiguity_ok
        and ownership_ok
        and ports_ok
    )
    doc = seal_document(
        {
            "all_passed": all_ok,
            "checks": {
                "ambiguity_frontier": ambiguity_ok,
                "attention_symmetry_conservation_cost": attention_ok,
                "contracts_and_ports": ports_ok,
                "coverage_o_delta_and_meters": coverage_ok,
                "ecosystem_ownership_eo1_to_eo5": ownership_ok,
                "lifecycle_4stage_and_seams": lifecycle_ok,
                "orientation_and_sensor_binding": binding_ok,
            },
            "schema": SELF_CHECK_SCHEMA,
        }
    )
    return (0 if all_ok else 1), doc


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="managed-ai-domain-sdk",
        description="Shared pure-stdlib Managed AI Domain SDK CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    pack = sub.add_parser("pack-domain", help="build a hash-pinned domain-pack/1")
    pack.add_argument("repo_dir")
    pack.add_argument("destination", help="new pack directory")
    pack.add_argument("--commit", required=True, help="full source Git commit hash")
    verify = sub.add_parser("verify-pack", help="verify a domain-pack/1 directory")
    verify.add_argument("directory")

    p_dom = sub.add_parser(
        "validate-domain", help="validate domain.json, catalogue.json pins, and readiness"
    )
    p_dom.add_argument("repo_dir", help="path to domain repository root")
    p_dom.add_argument("--out", help="optional JSON output path")

    p_sym = sub.add_parser(
        "audit-symmetry", help="run Jaccard peer-group sibling-symmetry hole detector"
    )
    p_sym.add_argument("input", help="JSON with incidence mapping")
    p_sym.add_argument("--out", help="optional JSON output path")

    p_cons = sub.add_parser("audit-conservation", help="run T->T field/claim conservation audit")
    p_cons.add_argument("input", help="JSON with before_fields, after_fields, protected_keys")
    p_cons.add_argument("--out", help="optional JSON output path")

    p_cost = sub.add_parser(
        "compounding-cost", help="compute end-to-end and compounding daily cost-flow"
    )
    p_cost.add_argument("input", help="JSON with steps[]")
    p_cost.add_argument("--out", help="optional JSON output path")

    p_cov = sub.add_parser(
        "coverage-meters", help="compute the 5 universal Ingestion-Done coverage meters"
    )
    p_cov.add_argument("input", help="JSON with anchor/chunk/flag/escalation counts")
    p_cov.add_argument(
        "--fail-on-incomplete",
        action="store_true",
        help="exit 1 if coverage or supplied probe evidence is incomplete",
    )
    p_cov.add_argument("--out", help="optional JSON output path")

    p_amb = sub.add_parser(
        "ambiguity-frontier",
        help="emit a non-gating open-unknown/1 observation over a frontier JSON document",
    )
    p_amb.add_argument(
        "input", help="JSON with candidate_id, domain, and a required unknowns list ([] if empty)"
    )
    p_amb.add_argument(
        "--requested-tier",
        choices=["E1", "E2", "E3"],
        default=None,
        help="override requested epistemic tier",
    )
    p_amb.add_argument("--out", help="optional JSON output path")

    p_own = sub.add_parser(
        "ecosystem-ownership-check",
        help="run deterministic EO-1..EO-5 ecosystem-ownership checks on a JSON descriptor graph",
    )
    p_own.add_argument("input", help="JSON spec with repos[] and optional tasks[]")
    p_own.add_argument(
        "--fail-on-findings",
        action="store_true",
        help="exit 1 if any EO-1..EO-5 violation is found",
    )
    p_own.add_argument("--out", help="optional JSON output path")

    p_bind = sub.add_parser(
        "validate-binding",
        help="check a vertical repository's domain-binding/1 plug-in surface",
    )
    p_bind.add_argument("repo_dir", help="path to the vertical domain repository root")
    p_bind.add_argument("--out", help="optional JSON output path")

    p_chk = sub.add_parser(
        "self-check", help="run deterministic invariant self-check across all SDK modules"
    )
    p_chk.add_argument("--out", help="optional JSON output path")
    return parser


def _dispatch(args: argparse.Namespace) -> int:
    if args.command == "pack-domain":
        _emit(write_domain_pack(Path(args.repo_dir), args.commit, Path(args.destination)), None)
        return 0
    if args.command == "verify-pack":
        files = read_domain_pack(Path(args.directory))
        _emit(strict_json_loads(files["pack.json"]), None)
        return 0
    if args.command == "validate-domain":
        doc = validate_domain_manifest(Path(args.repo_dir))
        _emit(doc, args.out)
        return 0 if doc["passed"] else 1
    if args.command == "audit-symmetry":
        _emit(run_audit_symmetry(_load_json(Path(args.input))), args.out)
        return 0
    if args.command == "audit-conservation":
        _emit(run_audit_conservation(_load_json(Path(args.input))), args.out)
        return 0
    if args.command == "compounding-cost":
        _emit(run_compounding_cost(_load_json(Path(args.input))), args.out)
        return 0
    if args.command == "coverage-meters":
        coverage = run_coverage_meters(_load_json(Path(args.input)))
        _emit(coverage, args.out)
        if args.fail_on_incomplete and not coverage["meters"]["ingestion_done"]:
            return 1
        return 0
    if args.command == "ambiguity-frontier":
        doc = run_ambiguity_frontier(
            _load_json(Path(args.input)),
            requested_tier=args.requested_tier,
        )
        _emit(doc, args.out)
        return 0
    if args.command == "ecosystem-ownership-check":
        doc = run_ecosystem_ownership_check(_load_json(Path(args.input)))
        _emit(doc, args.out)
        if args.fail_on_findings and not doc["passed"]:
            return 1
        return 0
    if args.command == "validate-binding":
        doc = ports.validate_binding(Path(args.repo_dir))
        _emit(doc, args.out)
        return 0 if doc["passed"] else 1
    code, doc = run_self_check()
    _emit(doc, args.out)
    return code


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        return _dispatch(args)
    except (
        DomainSdkError,
        ValueError,
        KeyError,
        TypeError,
        OSError,
        OverflowError,
        RecursionError,
    ) as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2
