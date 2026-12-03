"""Command-line interface for managed-ai-domain-sdk (`python -m managed_ai_domain_sdk`).

Subcommands:
    validate-domain REPO_DIR [--out FILE]
    audit-symmetry INPUT.json [--out FILE]
    audit-conservation INPUT.json [--out FILE]
    compounding-cost INPUT.json [--out FILE]
    coverage-meters INPUT.json [--out FILE]
    ambiguity-scan FILE [--language auto] [--start-line N] [--end-line N] [--out FILE]
    promotion-gate INPUT.json [--requested-tier E1|E2|E3] [--out FILE]
    self-check [--out FILE]
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .ambiguity import (
    AmbiguityFrontier,
    EpistemicTier,
    OpenUnknown,
    PromotionGateVerdict,
    Resolvability,
    UnknownKind,
    UnknownStatus,
    extract_code_ambiguities,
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
    CoverageTarget,
    chunk_blob,
    compute_coverage_meters,
    plan_incremental_coverage,
    verify_chunk_coverage,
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
from .sensor_binding import (
    ACTION_COMPILE_TIER0,
    ACTION_PRUNE_NOISY_COLLINEAR,
    ACTION_RETAIN_Q4,
    classify_nyquist_action,
    validate_sensor_binding,
)
from .types import (
    CALIBRATED_SCOUT_TIER,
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


def run_audit_symmetry(raw: dict[str, Any]) -> dict[str, Any]:
    incidence = raw.get("incidence")
    require(
        isinstance(incidence, dict) and len(incidence) > 0,
        "input requires non-empty 'incidence' mapping",
    )
    assert isinstance(incidence, dict)
    return audit_peer_symmetry(
        incidence,
        jaccard_threshold=float(raw.get("jaccard_threshold", 0.50)),
        min_column_density=float(raw.get("min_column_density", 0.75)),
        min_peer_group_size=int(raw.get("min_peer_group_size", 3)),
    )


def run_audit_conservation(raw: dict[str, Any]) -> dict[str, Any]:
    before = raw.get("before_fields")
    after = raw.get("after_fields")
    protected = raw.get("protected_keys")
    require(
        isinstance(before, dict) and isinstance(after, dict),
        "before_fields and after_fields must be objects",
    )
    require(isinstance(protected, list), "protected_keys must be a list")
    assert isinstance(before, dict) and isinstance(after, dict) and isinstance(protected, list)
    return audit_conservation(
        transformation_id=str(raw.get("transformation_id", "transform")),
        before_fields=before,
        after_fields=after,
        protected_keys=[str(k) for k in protected],
        allowed_mutations=[str(k) for k in (raw.get("allowed_mutations") or [])],
    )


def run_compounding_cost(raw: dict[str, Any]) -> dict[str, Any]:
    steps_raw = raw.get("steps")
    require(
        isinstance(steps_raw, list) and len(steps_raw) > 0, "input requires non-empty 'steps' list"
    )
    assert isinstance(steps_raw, list)
    steps = [
        CostFlowStep(
            step_id=str(s["step_id"]),
            daily_frequency=float(s["daily_frequency"]),
            unit_cost=float(s["unit_cost"]),
            loop_multiplier=float(s.get("loop_multiplier", 1.0)),
            growth_class=str(s.get("growth_class", "static_bounded")),
            enforced_by=str(s.get("enforced_by", "compile_time_const")),
            control_mode=str(s.get("control_mode", "elastic_bandwidth")),
            read_share=float(s.get("read_share", 0.5)),
            ceiling_violation=bool(s.get("ceiling_violation", False)),
            solver_contract_verified=bool(s.get("solver_contract_verified", True)),
        )
        for s in steps_raw
    ]
    return compute_compounding_cost(
        steps,
        horizon_days=int(raw.get("horizon_days", 30)),
        weight_by_growth=bool(raw.get("weight_by_growth", False)),
    )


def run_coverage_meters(raw: dict[str, Any]) -> dict[str, Any]:
    return compute_coverage_meters(
        total_anchors=int(raw["total_anchors"]),
        indexed_anchors=int(raw["indexed_anchors"]),
        static_flags_open=int(raw["static_flags_open"]),
        stage5_hits=int(raw["stage5_hits"]),
        total_chunks=int(raw["total_chunks"]),
        fresh_chunks=int(raw["fresh_chunks"]),
        escalations_open=int(raw["escalations_open"]),
        min_anchors_pct=float(raw.get("min_anchors_pct", 100.0)),
        min_fresh_pct=float(raw.get("min_fresh_pct", 95.0)),
    )


def run_ambiguity_scan(
    source_path: Path,
    *,
    language: str = "auto",
    start_line: int = 1,
    end_line: int | None = None,
    context_lines: int = 0,
    domain: str = "code",
    max_findings: int = 100,
) -> dict[str, Any]:
    """Scan a source file or line range for deterministic open unknowns."""
    require(start_line >= 1, f"start_line must be >= 1, got {start_line}")
    require(context_lines >= 0, f"context_lines must be >= 0, got {context_lines}")
    text = source_path.read_text(encoding="utf-8", errors="replace")
    all_lines = text.splitlines()
    if end_line is not None:
        require(end_line >= start_line, f"end_line ({end_line}) must be >= start_line")
        slice_text = "\n".join(all_lines[start_line - 1 : end_line])
        if context_lines > 0:
            ctx_lo = max(0, start_line - 1 - context_lines)
            ctx_hi = min(len(all_lines), end_line + context_lines)
            ctx_text = "\n".join(all_lines[ctx_lo:ctx_hi])
        else:
            ctx_text = ""
    else:
        slice_text = "\n".join(all_lines[start_line - 1 :]) if start_line > 1 else text
        ctx_text = ""
    return extract_code_ambiguities(
        slice_text,
        language=language,
        file_path=source_path.name,
        start_line=start_line,
        enclosing_context=ctx_text,
        domain=domain,
        candidate_id=source_path.name,
        max_findings=max_findings,
    )


def run_promotion_gate(
    raw: dict[str, Any], *, requested_tier: str | None = None
) -> dict[str, Any]:
    """Evaluate `open-unknown/1` pre-promotion gate over a JSON frontier specification."""
    frontier = AmbiguityFrontier.from_dict(raw)
    tier = requested_tier or str(raw.get("requested_tier", EpistemicTier.E1.value))
    return frontier.evaluate_promotion_gate(requested_tier=tier)


def _check_lifecycle_and_coverage() -> tuple[bool, bool, CalibratedScoutSpec]:
    lc = validate_lifecycle_plan(
        domain_id="products",
        stages=LIFECYCLE_STAGES,
        lenses=[
            FocusedLensSpec(
                "lens_claim", "probe-and-enrich", ("claim_honesty", "evidence_pin"), "products"
            ),
            FocusedLensSpec("lens_copy", "validate-and-settle", ("register_fit",), "writing"),
        ],
        seams=[
            SeamOwnershipSpec(
                decision_variable="access_mode",
                supplying_owner="products",
                consuming_domains=("writing",),
                seam_contract="access-policy/1",
            )
        ],
        crossed_domains=("products", "writing"),
        composed_entry_bytes=52_000,
        max_phi_g=0.40,
    )
    lifecycle_ok = bool(lc["valid"]) and lc["composition"]["branch_and_rejoin"] is True

    large_blob = "".join(f"row_{i:04d} content_payload_mid_{i}\n" for i in range(850))
    chunks = chunk_blob(large_blob)
    cached_key = AttestationKey(
        "small.go", 0, sha256_text("package p\n"), "slice0", "v1", "pol1"
    ).digest()
    scout = CalibratedScoutSpec(
        scout_tier=CALIBRATED_SCOUT_TIER,
        model_id="gpt-6.2-sol",
        effort="low",
        calibration_receipt_sha="b" * 64,
    )
    cov = plan_incremental_coverage(
        [
            CoverageTarget("small.go", "package p\n", "code", "slice0"),
            CoverageTarget("big.go", large_blob, "code", "slice0"),
        ],
        {cached_key},
        sensor_version="v1",
        policy_context_sha="pol1",
        domain="code",
        scout=scout,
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
            "schema": "cluster-orientation-cue/1",
            "crossing_level": "implicit-domain",
            "from_clusters": ["domain:writing"],
            "entered_cluster": "domain:products",
            "pinned_edition": "ed-1",
            "trigger_witness": "pricing-cta",
            "authoritative_entry_sources": [{"ref": "products/entry.md", "sha256": "a" * 64}],
            "attention_recipe": "read-entry",
            "composition_mode_hint": "mode_1_single_agent_composed_orientation",
            "required_before_commit": True,
        }
    )
    receipt = validate_orientation_receipt(
        {
            "schema": "orientation-receipt/1",
            "oriented_clusters": ["domain:products"],
            "crossed_clusters": ["domain:writing", "domain:products"],
            "entry_sources_read": [
                {"cluster_id": "domain:products", "ref": "products/entry.md", "sha256": "a" * 64}
            ],
            "applicable_invariants": ["access-honesty"],
            "seam_ownership": {"access_mode": "domain:products"},
            "prior_override_check": "none",
        }
    )
    sb = validate_sensor_binding(
        {
            "schema": "domain-sdk-sensor-binding/1",
            "domain_id": "writing",
            "profiling_engine": {
                "command": "sensor-discovery",
                "registry_format": "sensor-registry/1",
                "operations": [
                    "plan-delta",
                    "nyquist-gate",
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
                "mechanism": "A_direct_triad_with_repo_invariants",
                "max_dimensions_per_prompt": 6,
            },
            "channels": [
                {"sensor_id": "ch_brand", "tier": "tier0_deterministic"},
                {
                    "sensor_id": "ch_claim",
                    "tier": "tier1_transducer",
                    "q_levels": 4,
                    "covered_dimensions": ["S065"],
                },
                {
                    "sensor_id": "c_fidelity",
                    "tier": "tier1_transducer",
                    "q_levels": 4,
                    "open_residual": True,
                },
            ],
        }
    )
    return (
        bool(cue["valid"])
        and bool(receipt["valid"])
        and bool(sb["valid"])
        and classify_nyquist_action(sigma_norm=0.0, kappa_w=1.0) == ACTION_COMPILE_TIER0
        and classify_nyquist_action(sigma_norm=0.08, kappa_w=0.92) == ACTION_RETAIN_Q4
        and classify_nyquist_action(sigma_norm=0.30, kappa_w=0.0) == ACTION_PRUNE_NOISY_COLLINEAR
    )


def _check_ambiguity_and_gate() -> bool:
    scan = extract_code_ambiguities(
        'cfg_val := os.Getenv("API_MODE")\nif cfg.EnableStrict { r.Use(authGuard) }\n',
        language="go",
        file_path="handler.go",
    )
    frontier = AmbiguityFrontier(candidate_id="self-check-candidate", domain="code")
    frontier.add(
        OpenUnknown(
            unknown_id="u_repo",
            kind=UnknownKind.hidden_guard_or_middleware,
            resolvability=Resolvability.resolvable_in_repo,
            question="Does middleware run on all routes?",
            anchor="handler.go:2",
        )
    )
    frontier.add(
        OpenUnknown(
            unknown_id="u_env",
            kind=UnknownKind.external_config_or_env,
            resolvability=Resolvability.irreducible_static_boundary,
            question="What is API_MODE in production?",
            anchor="handler.go:1",
        )
    )
    blocked = frontier.evaluate_promotion_gate()
    frontier.resolve(
        "u_repo",
        status=UnknownStatus.resolved_confirmed,
        evidence="router.go:14 mounts authGuard on root group",
        evidence_anchor="router.go:14",
        hop_index=1,
    )
    bounded = frontier.evaluate_promotion_gate()
    return (
        scan["counts"]["total"] >= 2
        and blocked["verdict"] == PromotionGateVerdict.BLOCK_UNRESOLVED_IN_REPO.value
        and bounded["verdict"] == PromotionGateVerdict.PASS_BOUNDED_E2_E3.value
        and bounded["max_allowed_epistemic_tier"] == EpistemicTier.E2.value
        and len(bounded["bounded_uncertainty_attachments"]) == 1
    )


def run_self_check() -> tuple[int, dict[str, Any]]:
    """Deterministic end-to-end invariant check across all SDK modules."""
    lifecycle_ok, coverage_ok, scout = _check_lifecycle_and_coverage()
    attention_ok = _check_attention_and_cost()
    binding_ok = _check_orientation_and_binding(scout)
    ambiguity_ok = _check_ambiguity_and_gate()
    all_ok = lifecycle_ok and coverage_ok and attention_ok and binding_ok and ambiguity_ok
    doc = seal_document(
        {
            "all_passed": all_ok,
            "checks": {
                "ambiguity_frontier_and_promotion_gate": ambiguity_ok,
                "attention_symmetry_conservation_cost": attention_ok,
                "coverage_o_delta_and_meters": coverage_ok,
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
    p_cov.add_argument("--out", help="optional JSON output path")

    p_scan = sub.add_parser(
        "ambiguity-scan",
        help="deterministically scan a source file or line slice for open-unknown/1 ambiguities",
    )
    p_scan.add_argument("source_file", help="path to source file to scan")
    p_scan.add_argument("--language", default="auto", help="language override or 'auto'")
    p_scan.add_argument("--start-line", type=int, default=1, help="1-based start line")
    p_scan.add_argument("--end-line", type=int, default=None, help="optional inclusive end line")
    p_scan.add_argument(
        "--context-lines", type=int, default=0, help="enclosing context lines around slice"
    )
    p_scan.add_argument("--domain", default="code", help="domain tag for extracted unknowns")
    p_scan.add_argument("--max-findings", type=int, default=100, help="max unknowns to emit")
    p_scan.add_argument(
        "--fail-on-blockers",
        action="store_true",
        help="exit 1 if any resolvable_in_repo open unknown is detected",
    )
    p_scan.add_argument("--out", help="optional JSON output path")

    p_gate = sub.add_parser(
        "promotion-gate",
        help="evaluate open-unknown/1 pre-promotion gate on a frontier JSON document",
    )
    p_gate.add_argument("input", help="JSON with candidate_id, domain, and unknowns[]")
    p_gate.add_argument(
        "--requested-tier",
        choices=["E1", "E2", "E3"],
        default=None,
        help="override requested epistemic tier",
    )
    p_gate.add_argument("--out", help="optional JSON output path")

    p_chk = sub.add_parser(
        "self-check", help="run deterministic invariant self-check across all SDK modules"
    )
    p_chk.add_argument("--out", help="optional JSON output path")
    return parser


def _dispatch(args: argparse.Namespace) -> int:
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
        _emit(run_coverage_meters(_load_json(Path(args.input))), args.out)
        return 0
    if args.command == "ambiguity-scan":
        doc = run_ambiguity_scan(
            Path(args.source_file),
            language=args.language,
            start_line=args.start_line,
            end_line=args.end_line,
            context_lines=args.context_lines,
            domain=args.domain,
            max_findings=args.max_findings,
        )
        _emit(doc, args.out)
        if args.fail_on_blockers and doc["counts"]["open_resolvable_in_repo"] > 0:
            return 1
        return 0
    if args.command == "promotion-gate":
        doc = run_promotion_gate(
            _load_json(Path(args.input)),
            requested_tier=args.requested_tier,
        )
        _emit(doc, args.out)
        return 0 if doc["allowed_to_promote"] else 1
    code, doc = run_self_check()
    _emit(doc, args.out)
    return code


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        return _dispatch(args)
    except (DomainSdkError, ValueError, KeyError, TypeError, OSError) as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2
