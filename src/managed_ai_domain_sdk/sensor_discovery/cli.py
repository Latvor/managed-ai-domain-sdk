"""Command-line interface for the Cross-Domain Recursive Sensor-Discovery Engine.

Subcommands:
    plan-delta INPUT.json [--out FILE]
    nyquist-gate INPUT.json [--out FILE]
    harvest-collisions INPUT.json [--out FILE]
    register-sensor REGISTRY.json SENSOR.json [--targets TARGETS.json] [--out FILE]
    scan-u3 ROOT [--backend-root DIR] [--out FILE]
    self-check [--out FILE]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from .attestation import (
    AttestationKey,
    AttestationPolicyError,
    AttestationTarget,
    chunk_blob,
    compute_interface_sig_sha256,
    plan_delta_batches,
    sha256_text,
    verify_chunk_coverage,
)
from .collisions import (
    EvaluatedUnit,
    SensorRegistry,
    SensorSpec,
    default_builtin_registry,
    fuse_incremental_scores,
    harvest_fiber_collisions,
    plan_incremental_extension,
    route_attestation,
)
from .cross_stack_sensors import (
    U3_SENSOR_ID,
    detect_u3,
    scan_cross_stack_tree,
)
from .nyquist_gate import (
    ACTION_COMPILE_TIER0,
    ACTION_PRUNE_NOISY_COLLINEAR,
    ACTION_RETAIN_Q4,
    evaluate_nyquist_orthogonality_gate,
)


def _reject_non_finite(token: str) -> Any:
    raise ValueError(f"non-finite JSON constant not allowed: {token}")


def _load_json_object(path: Path) -> dict[str, Any]:
    raw = json.loads(path.read_bytes().decode("utf-8"), parse_constant=_reject_non_finite)
    if not isinstance(raw, dict):
        raise ValueError(f"{path.name}: expected a top-level JSON object")
    return raw


def _seal(doc: dict[str, Any]) -> dict[str, Any]:
    if "content_sha256" in doc:
        return doc
    canonical = json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return {**doc, "content_sha256": hashlib.sha256(canonical).hexdigest()}


def _emit(doc: dict[str, Any], out_path: str | None) -> None:
    rendered = json.dumps(doc, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if out_path:
        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(rendered.encode("utf-8"))
    sys.stdout.write(rendered)


def run_plan_delta(raw: dict[str, Any]) -> dict[str, Any]:
    targets = [
        AttestationTarget(
            anchor_id=str(item["anchor_id"]),
            content=str(item["content"]),
            domain=str(item.get("domain", raw.get("domain", "code"))),
            interface_slice_sha256=str(item.get("interface_slice_sha256", "")),
        )
        for item in raw.get("targets", [])
    ]
    cached = set(str(x) for x in raw.get("cached_key_digests", []))
    plan = plan_delta_batches(
        targets,
        cached,
        sensor_version=str(raw["sensor_version"]),
        policy_context_sha=str(raw["policy_context_sha"]),
        domain=str(raw.get("domain", "code")),
        model=str(raw.get("model", "flash")),
        mechanism=str(raw.get("mechanism", "A_direct_triad_with_repo_invariants")),
        batch_size=None if raw.get("batch_size") is None else int(raw["batch_size"]),
        max_chunk_bytes=int(raw.get("max_chunk_bytes", 12288)),
        overlap_bytes=int(raw.get("overlap_bytes", 1024)),
    )
    return _seal(plan)


def run_nyquist_gate(raw: dict[str, Any]) -> dict[str, Any]:
    replicates = raw.get("replicates")
    if not isinstance(replicates, dict) or not replicates:
        raise ValueError("input requires non-empty 'replicates' mapping")
    channel_scores = raw.get("channel_scores")
    return evaluate_nyquist_orthogonality_gate(
        replicates,
        channel_scores=channel_scores if isinstance(channel_scores, dict) else None,
        q_levels=int(raw.get("q_levels", 4)),
        sigma_q4_max=float(raw.get("sigma_q4_max", 0.125)),
        sigma_prune_min=float(raw.get("sigma_prune_min", 0.25)),
        collinear_r_max=float(raw.get("collinear_r_max", 0.85)),
    )


def run_harvest_collisions(raw: dict[str, Any]) -> dict[str, Any]:
    raw_units = raw.get("units")
    if not isinstance(raw_units, list) or not raw_units:
        raise ValueError("input requires non-empty 'units' list")
    units = [EvaluatedUnit.from_dict(u) for u in raw_units]
    return harvest_fiber_collisions(
        units,
        delta_f=float(raw.get("delta_f", 0.15)),
        distance_metric=str(raw.get("distance_metric", "linf")),
        c_fidelity_threshold=float(raw.get("c_fidelity_threshold", 0.50)),
        same_domain_only=bool(raw.get("same_domain_only", True)),
    )


def run_self_check() -> tuple[int, dict[str, Any]]:
    """Deterministic end-to-end invariant check across chunking, Nyquist gate, collisions, and registry."""
    # 1. No-Middle-Truncation (>12KB) + O(delta) caching + flash_lite/code-batch policy enforcement
    big_blob = "".join(f"line_{i:04d} payload_marker_mid_{i}\n" for i in range(900))
    chunks = chunk_blob(big_blob, max_chunk_bytes=12288, overlap_bytes=1024)
    full_cov = verify_chunk_coverage(chunks, len(big_blob.encode("utf-8"))) and len(chunks) >= 3
    mid_marker_preserved = any("payload_marker_mid_450" in ch.text for ch in chunks)

    cached_keys = {
        AttestationKey(
            anchor_id="mod_clean.go",
            chunk_index=0,
            chunk_blob_hash=sha256_text("package clean\nfunc Ok() int { return 1 }\n"),
            sensor_version="v1",
            policy_context_sha="pol_a",
        ).digest()
    }
    plan = plan_delta_batches(
        [
            AttestationTarget("mod_clean.go", "package clean\nfunc Ok() int { return 1 }\n", "code"),
            AttestationTarget("mod_large.go", big_blob, "code"),
        ],
        cached_keys,
        sensor_version="v1",
        policy_context_sha="pol_a",
        domain="code",
        model="flash",
    )
    flash_lite_blocked = False
    try:
        plan_delta_batches([], set(), sensor_version="v1", policy_context_sha="pol_a", domain="code", model="flash_lite")
    except AttestationPolicyError:
        flash_lite_blocked = True
    oversized_code_batch_blocked = False
    try:
        plan_delta_batches([], set(), sensor_version="v1", policy_context_sha="pol_a", domain="code", model="flash", batch_size=6)
    except AttestationPolicyError:
        oversized_code_batch_blocked = True

    sig_v1 = compute_interface_sig_sha256("rust", "pub fn run(x: i32) -> i32 { x + 1 }\n#[cfg(test)]\nmod tests { fn t() {} }\n")
    sig_v2 = compute_interface_sig_sha256("rust", "pub fn run(x: i32) -> i32 { x + 2 }\n#[cfg(test)]\nmod tests { fn t2() {} }\n")
    s1_private_body_invariant = sig_v1 == sig_v2

    attestation_ok = (
        full_cov
        and mid_marker_preserved
        and plan["summary"]["cache_hit_chunks"] == 1
        and plan["summary"]["delta_chunks"] == len(chunks)
        and flash_lite_blocked
        and oversized_code_batch_blocked
        and s1_private_body_invariant
    )

    # 2. Corollary 8.1 Nyquist Jitter + Stage-2 Orthogonality Gate (Hadamard-orthogonal distinct channels)
    nyq = evaluate_nyquist_orthogonality_gate(
        {
            "ch_det": {"run1": [0, 0, 0, 0, 3, 3, 3, 3], "run2": [0, 0, 0, 0, 3, 3, 3, 3]},
            "ch_atomic": {"run1": [0, 0, 3, 3, 0, 0, 3, 3], "run2": [0, 0, 3, 3, 0, 0, 3, 2]},
            "ch_noisy": {"run1": [0, 3, 3, 0, 3, 0, 0, 3], "run2": [3, 0, 0, 3, 0, 3, 3, 0]},
            "ch_collinear_a": {"run1": [0, 3, 3, 0, 0, 3, 3, 0], "run2": [0, 3, 3, 0, 0, 3, 3, 0]},
            "ch_collinear_b": {"run1": [0, 3, 3, 0, 0, 3, 3, 0], "run2": [0, 3, 3, 0, 0, 3, 3, 0]},
        }
    )
    nyquist_ok = (
        nyq["channels"]["ch_det"]["recommendation"] == ACTION_COMPILE_TIER0
        and nyq["channels"]["ch_atomic"]["recommendation"] == ACTION_RETAIN_Q4
        and nyq["channels"]["ch_noisy"]["recommendation"] == ACTION_PRUNE_NOISY_COLLINEAR
        and nyq["channels"]["ch_collinear_a"]["recommendation"] == ACTION_PRUNE_NOISY_COLLINEAR
        and nyq["orthogonality"]["participation_ratio_eff_rank"] > 1.0
    )

    # 3. Stage-3 Fiber-Collision Harvester + Stage-5 Incremental Registry f' = (f, g)
    harvest = harvest_fiber_collisions(
        [
            EvaluatedUnit("u_defect", "code", {"a": 0.10, "b": 0.10}, outcome=1, c_fidelity=0.25, suspicion_score=0.20, unenumerated=("implicit_contract_flip",)),
            EvaluatedUnit("u_clean", "code", {"a": 0.12, "b": 0.10}, outcome=0, c_fidelity=0.95, suspicion_score=0.10),
        ],
        delta_f=0.15,
    )
    base_reg = SensorRegistry(
        registry_version=1,
        sensors=(
            SensorSpec("ch_a", "1.0", "tier1_transducer", ("code",), q_levels=4, model_floor="flash", max_batch_size=5),
        ),
    )
    new_g = SensorSpec("g1_contract", "1.0", "tier1_transducer", ("code",), q_levels=3, model_floor="flash", max_batch_size=5)
    cached_slots = {("u_defect", "ch_a", "1.0"): 0.10, ("u_clean", "ch_a", "1.0"): 0.12}
    ext_reg, inc_plan = plan_incremental_extension(base_reg, new_g, ["u_defect", "u_clean"], cached_slots)
    fused = fuse_incremental_scores(p_t1=0.24, p_g1=0.90)
    route = route_attestation(suspicion_score=fused, c_code=0.80, c_fidelity=0.25)

    stage35_ok = (
        harvest["summary"]["collision_count"] == 1
        and harvest["summary"]["residual_unit_count"] == 1
        and ext_reg.registry_version == 2
        and inc_plan["cached_existing_reruns"] == 0
        and inc_plan["reused_cached_slots"] == 2
        and inc_plan["to_execute_count"] == 2
        and fused > 0.70
        and route == "escalate_frontier_and_consider_stage5_compilation"
    )

    u3_ok, u3_report = _self_check_u3()
    all_passed = attestation_ok and nyquist_ok and stage35_ok and u3_ok
    doc = _seal(
        {
            "all_passed": all_passed,
            "checks": {
                "attestation_o_delta": {
                    "chunk_count_over_12kb": len(chunks),
                    "flash_lite_blocked": flash_lite_blocked,
                    "full_coverage_verified": full_cov,
                    "mid_marker_preserved": mid_marker_preserved,
                    "oversized_code_batch_blocked": oversized_code_batch_blocked,
                    "passed": attestation_ok,
                    "s1_private_body_invariant": s1_private_body_invariant,
                },
                "nyquist_orthogonality_gate": {
                    "lifecycle_counts": nyq["lifecycle_counts"],
                    "participation_ratio_eff_rank": nyq["orthogonality"]["participation_ratio_eff_rank"],
                    "passed": nyquist_ok,
                },
                "stage3_stage5_recursive_loop": {
                    "cached_existing_reruns": inc_plan["cached_existing_reruns"],
                    "collision_count": harvest["summary"]["collision_count"],
                    "fused_rescue_score": fused,
                    "passed": stage35_ok,
                    "reused_cached_slots": inc_plan["reused_cached_slots"],
                    "route": route,
                },
                "u3_cross_stack_sensor": u3_report,
            },
            "format": "sensor-discovery-self-check/1",
        }
    )
    return (0 if all_passed else 1), doc


def _self_check_u3() -> tuple[bool, dict[str, Any]]:
    builtin = default_builtin_registry()
    has_u3 = any(s.sensor_id == U3_SENSOR_ID for s in builtin.sensors)
    sample_ts = (
        "export interface RouterConfig {\n"
        "  provider_name: string;\n"
        "  max_tokens: number;\n"
        "  ghost_only_flag: boolean;\n"
        "}\n"
        "const model = selected === OTHER_MODELS_GROUP ? undefined : selected;\n"
        "// PowerShell and npx setup\n"
        "const cmd = `$env:API_KEY=${rawKey} npx demo`;\n"
    )
    hits = detect_u3(sample_ts, "src/sample.tsx", {"provider_name", "max_tokens"})
    subs = sorted(h["sub"] for h in hits)
    expected = [
        "U3a_ghost_backend_json_field",
        "U3b_folded_other_group_wildcard_collapse",
        "U3c_raw_secret_inlined_in_shell_command",
    ]
    passed = has_u3 and subs == expected
    return passed, {
        "builtin_registered": has_u3,
        "detected_subchecks": subs,
        "passed": passed,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sensor-discovery",
        description="Cross-Domain Recursive Sensor-Discovery Engine CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p_plan = sub.add_parser("plan-delta")
    p_plan.add_argument("input")
    p_plan.add_argument("--out")
    p_nyq = sub.add_parser("nyquist-gate")
    p_nyq.add_argument("input")
    p_nyq.add_argument("--out")
    p_harv = sub.add_parser("harvest-collisions")
    p_harv.add_argument("input")
    p_harv.add_argument("--out")
    p_reg = sub.add_parser("register-sensor")
    p_reg.add_argument("registry")
    p_reg.add_argument("sensor")
    p_reg.add_argument("--targets")
    p_reg.add_argument("--out")
    p_scan = sub.add_parser("scan-u3")
    p_scan.add_argument("root")
    p_scan.add_argument("--backend-root")
    p_scan.add_argument("--out")
    p_chk = sub.add_parser("self-check")
    p_chk.add_argument("--out")
    return parser


def _execute_args(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    if args.command == "plan-delta":
        return 0, run_plan_delta(_load_json_object(Path(args.input)))
    if args.command == "nyquist-gate":
        return 0, run_nyquist_gate(_load_json_object(Path(args.input)))
    if args.command == "harvest-collisions":
        return 0, run_harvest_collisions(_load_json_object(Path(args.input)))
    if args.command == "register-sensor":
        reg = SensorRegistry.from_dict(_load_json_object(Path(args.registry)))
        sensor = SensorSpec.from_dict(_load_json_object(Path(args.sensor)))
        if args.targets:
            t_raw = _load_json_object(Path(args.targets))
            tids = [str(x) for x in t_raw.get("target_ids", [])]
            cached_map = {
                (str(row["target_id"]), str(row["sensor_id"]), str(row["sensor_version"])): True
                for row in t_raw.get("cached_attestations", [])
            }
            ext, plan = plan_incremental_extension(reg, sensor, tids, cached_map)
            return 0, _seal({"plan": plan, "registry": ext.to_dict()})
        ext = reg.register_incremental(sensor)
        return 0, ext.to_dict()
    if args.command == "scan-u3":
        backend_root = Path(args.backend_root) if args.backend_root else None
        return 0, scan_cross_stack_tree(Path(args.root), backend_root=backend_root)
    return run_self_check()


def dispatch_operation(
    operation: str, extra_args: list[str] | None = None
) -> tuple[int, dict[str, Any]]:
    """Execute one sensor-discovery subcommand in-process and return (exit_code, document)."""
    parser = _build_parser()
    try:
        args = parser.parse_args([operation, *(extra_args or [])])
    except SystemExit as exc:
        raise ValueError(f"invalid sensor-discovery arguments for {operation!r}") from exc
    return _execute_args(args)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="sensor-discovery",
        description="Cross-Domain Recursive Sensor-Discovery Engine CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_plan = sub.add_parser("plan-delta", help="plan O(delta) chunked content-addressed attestation batches")
    p_plan.add_argument("input", help="JSON specification of targets, cached keys, and policy")
    p_plan.add_argument("--out", help="optional output path")

    p_nyq = sub.add_parser("nyquist-gate", help="run Corollary 8.1 Nyquist jitter and Stage-2 orthogonality gate")
    p_nyq.add_argument("input", help="JSON specification of order-reversed replicate channel scores")
    p_nyq.add_argument("--out", help="optional output path")

    p_harv = sub.add_parser("harvest-collisions", help="harvest Stage-3 fiber collisions and C_fidelity residuals")
    p_harv.add_argument("input", help="JSON specification of evaluated units")
    p_harv.add_argument("--out", help="optional output path")

    p_reg = sub.add_parser("register-sensor", help="register incremental sensor g into f'=(f, g) without re-running cached channels")
    p_reg.add_argument("registry", help="sensor-registry/1 JSON")
    p_reg.add_argument("sensor", help="new SensorSpec JSON")
    p_reg.add_argument("--targets", help="optional JSON with target_ids[] and cached_attestations[]")
    p_reg.add_argument("--out", help="optional output path")

    p_scan = sub.add_parser("scan-u3", help="run Tier-0 U3 cross-stack schema, filter, and secret/shell sensor")
    p_scan.add_argument("root", help="frontend or full-stack directory to scan")
    p_scan.add_argument("--backend-root", help="optional backend Go repository root for json tag extraction")
    p_scan.add_argument("--out", help="optional output path")

    p_chk = sub.add_parser("self-check", help="run deterministic invariant self-check across all stages")
    p_chk.add_argument("--out", help="optional output path")

    args = parser.parse_args(argv)
    try:
        if args.command == "plan-delta":
            doc = run_plan_delta(_load_json_object(Path(args.input)))
            _emit(doc, args.out)
            return 0
        if args.command == "nyquist-gate":
            doc = run_nyquist_gate(_load_json_object(Path(args.input)))
            _emit(doc, args.out)
            return 0
        if args.command == "harvest-collisions":
            doc = run_harvest_collisions(_load_json_object(Path(args.input)))
            _emit(doc, args.out)
            return 0
        if args.command == "register-sensor":
            reg = SensorRegistry.from_dict(_load_json_object(Path(args.registry)))
            sensor = SensorSpec.from_dict(_load_json_object(Path(args.sensor)))
            if args.targets:
                t_raw = _load_json_object(Path(args.targets))
                tids = [str(x) for x in t_raw.get("target_ids", [])]
                cached_map = {
                    (str(row["target_id"]), str(row["sensor_id"]), str(row["sensor_version"])): True
                    for row in t_raw.get("cached_attestations", [])
                }
                ext, plan = plan_incremental_extension(reg, sensor, tids, cached_map)
                _emit(_seal({"plan": plan, "registry": ext.to_dict()}), args.out)
            else:
                ext = reg.register_incremental(sensor)
                _emit(ext.to_dict(), args.out)
            return 0
        if args.command == "scan-u3":
            backend_root = Path(args.backend_root) if args.backend_root else None
            doc = scan_cross_stack_tree(Path(args.root), backend_root=backend_root)
            _emit(doc, args.out)
            return 0
        code, doc = run_self_check()
        _emit(doc, args.out)
        return code
    except (AttestationPolicyError, ValueError, KeyError, TypeError, OSError) as exc:
        sys.stderr.write(f"invalid input: {exc}\n")
        return 2


if __name__ == "__main__":
    sys.exit(main())
