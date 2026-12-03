"""Tests for ambiguity.py (`open-unknown/1`), pre-promotion gate, scanner, and CLI commands."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from managed_ai_domain_sdk import (
    BOUNDED_UNCERTAINTY_TAG,
    OPEN_UNKNOWN_SCHEMA,
    SUPPORTED_SCAN_LANGUAGES,
    AmbiguityFrontier,
    DomainSdkError,
    EpistemicTier,
    OpenUnknown,
    PromotionGateVerdict,
    Resolvability,
    UnknownKind,
    UnknownStatus,
    detect_language,
    extract_code_ambiguities,
    normalize_language,
    scan_to_frontier,
)
from managed_ai_domain_sdk.cli import run_self_check

REPO_ROOT = Path(__file__).resolve().parents[1]
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) if os.name == "nt" else 0


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    return subprocess.run(
        [sys.executable, "-B", "-m", "managed_ai_domain_sdk", *args],
        capture_output=True,
        text=True,
        check=False,
        env=env,
        creationflags=CREATE_NO_WINDOW,
    )


def test_all_unknown_kinds_and_resolvability_levels_across_domains() -> None:
    assert len(list(UnknownKind)) == 6
    assert len(list(Resolvability)) == 3
    domains = ("code", "products", "presentation", "business", "media", "writing", "research")
    frontier = AmbiguityFrontier(candidate_id="cross-domain-claim", domain="products")

    for idx, kind in enumerate(UnknownKind):
        res = list(Resolvability)[idx % len(Resolvability)]
        u = OpenUnknown(
            unknown_id=f"u_{idx}",
            kind=kind,
            resolvability=res,
            question=f"Verify {kind.value} for {domains[idx]}?",
            anchor=f"{domains[idx]}/artifact:{idx + 1}",
            domain=domains[idx],
        )
        frontier.add(u)

    assert len(frontier.all_unknowns()) == 6
    assert len(frontier.open_blockers()) == 2
    assert len(frontier.probe_unknowns()) == 2
    assert len(frontier.irreducible_unknowns()) == 2

    # Round-trip serialization preserves every field
    rebuilt = AmbiguityFrontier.from_dict(frontier.to_dict())
    assert rebuilt.to_dict() == frontier.to_dict()


def test_resolvable_in_repo_hard_blocks_promotion_until_verbatim_evidence() -> None:
    frontier = AmbiguityFrontier(candidate_id="cand-auth-bypass", domain="code")
    frontier.add(
        OpenUnknown(
            unknown_id="u_guard",
            kind=UnknownKind.hidden_guard_or_middleware,
            resolvability=Resolvability.resolvable_in_repo,
            question="Does requireAuth run on all routes mounting UpdateProfile?",
            anchor="routes.go:42",
        )
    )

    gate_blocked = frontier.evaluate_promotion_gate(requested_tier=EpistemicTier.E1)
    assert gate_blocked["schema"] == OPEN_UNKNOWN_SCHEMA
    assert gate_blocked["verdict"] == PromotionGateVerdict.BLOCK_UNRESOLVED_IN_REPO.value
    assert gate_blocked["allowed_to_promote"] is False
    assert gate_blocked["e1_allowed"] is False
    assert gate_blocked["max_allowed_epistemic_tier"] is None
    assert gate_blocked["effective_tier"] is None
    assert len(gate_blocked["open_blockers"]) == 1

    # Even requesting E2/E3 cannot bypass an unresolved resolvable_in_repo blocker
    gate_e3 = frontier.evaluate_promotion_gate(requested_tier=EpistemicTier.E3)
    assert gate_e3["verdict"] == PromotionGateVerdict.BLOCK_UNRESOLVED_IN_REPO.value
    assert gate_e3["allowed_to_promote"] is False

    # Cannot park resolvable_in_repo as bounded_uncertainty
    with pytest.raises(DomainSdkError, match="resolvable_in_repo"):
        frontier.mark_bounded_uncertainty("u_guard", note="skipping check")

    # Cannot resolve without verbatim evidence
    with pytest.raises(DomainSdkError, match="verbatim evidence"):
        frontier.resolve("u_guard", status=UnknownStatus.resolved_confirmed, evidence="   ")

    # Resolving with verbatim evidence clears blocker and enables PASS_E1
    frontier.resolve(
        "u_guard",
        status=UnknownStatus.resolved_confirmed,
        evidence="routes.go:19 registers /profile outside authGroup.Use(requireAuth)",
        evidence_anchor="routes.go:19",
        hop_index=1,
    )
    gate_pass = frontier.evaluate_promotion_gate(requested_tier=EpistemicTier.E1)
    assert gate_pass["verdict"] == PromotionGateVerdict.PASS_E1.value
    assert gate_pass["allowed_to_promote"] is True
    assert gate_pass["e1_allowed"] is True
    assert gate_pass["max_allowed_epistemic_tier"] == EpistemicTier.E1.value
    assert gate_pass["effective_tier"] == EpistemicTier.E1.value
    assert gate_pass["counts"]["resolved_confirmed"] == 1
    assert gate_pass["premature_stop_hop"]["detected"] is False


def test_irreducible_and_probe_unknowns_cap_epistemic_tier_below_e1() -> None:
    frontier = AmbiguityFrontier(candidate_id="cand-waf-timeout", domain="code")
    frontier.add(
        OpenUnknown(
            unknown_id="u_waf",
            kind=UnknownKind.cross_repo_or_runtime_boundary,
            resolvability=Resolvability.irreducible_static_boundary,
            question="Does upstream edge proxy enforce a 10s idle timeout?",
            anchor="client.go:88",
        )
    )
    frontier.mark_bounded_uncertainty(
        "u_waf",
        note="Edge proxy config lives outside this repository.",
    )

    gate_e2 = frontier.evaluate_promotion_gate(requested_tier=EpistemicTier.E1)
    assert gate_e2["verdict"] == PromotionGateVerdict.PASS_BOUNDED_E2_E3.value
    assert gate_e2["allowed_to_promote"] is True
    assert gate_e2["e1_allowed"] is False
    assert gate_e2["max_allowed_epistemic_tier"] == EpistemicTier.E2.value
    assert gate_e2["effective_tier"] == EpistemicTier.E2.value
    assert len(gate_e2["bounded_uncertainty_attachments"]) == 1
    att = gate_e2["bounded_uncertainty_attachments"][0]
    assert att["tag"] == BOUNDED_UNCERTAINTY_TAG
    assert att["tier_cap"] == EpistemicTier.E2.value

    # Adding an unobserved_runtime_behavior probe tightens cap to E3
    frontier.add(
        OpenUnknown(
            unknown_id="u_live",
            kind=UnknownKind.unobserved_runtime_behavior,
            resolvability=Resolvability.resolvable_by_probe_or_test,
            question="Does production tenant traffic actually hit the legacy SQL dialect?",
            anchor="query.py:15",
        )
    )
    gate_e3 = frontier.evaluate_promotion_gate(requested_tier=EpistemicTier.E1)
    assert gate_e3["verdict"] == PromotionGateVerdict.PASS_BOUNDED_E2_E3.value
    assert gate_e3["max_allowed_epistemic_tier"] == EpistemicTier.E3.value
    assert gate_e3["effective_tier"] == EpistemicTier.E3.value
    assert gate_e3["requires_repro_or_downgrade"] is True
    assert len(gate_e3["bounded_uncertainty_attachments"]) == 2

    # bounded_uncertainty may never request E1 cap
    with pytest.raises(DomainSdkError, match="cannot allow epistemic tier E1"):
        frontier.mark_bounded_uncertainty("u_live", note="bad cap", max_tier_cap=EpistemicTier.E1)


def test_premature_stop_hop_diagnostics_on_refuted_and_reframed_unknowns() -> None:
    frontier = AmbiguityFrontier(candidate_id="cand-unbounded-scan", domain="code")
    frontier.add(
        OpenUnknown(
            unknown_id="u_caller_cap",
            kind=UnknownKind.unresolved_caller_or_dispatch,
            resolvability=Resolvability.resolvable_in_repo,
            question="Do all callers cap input slice length before passing to scanItems?",
            anchor="service.go:101",
            hop_index=1,
        )
    )
    frontier.add(
        OpenUnknown(
            unknown_id="u_flag",
            kind=UnknownKind.external_config_or_env,
            resolvability=Resolvability.resolvable_in_repo,
            question="Is legacy fast-path disabled by default in config?",
            anchor="config.go:22",
            hop_index=2,
        )
    )

    frontier.resolve(
        "u_caller_cap",
        status=UnknownStatus.resolved_refuted,
        evidence="handler.go:55 rejects len(items) > 16 with HTTP 400 before calling scanItems",
        evidence_anchor="handler.go:55",
        hop_index=2,
    )
    frontier.resolve(
        "u_flag",
        status=UnknownStatus.resolved_reframed,
        evidence=(
            "config.go:22 defaults LegacyFastPath=false; "
            "issue only applies when opt-in enabled"
        ),
        evidence_anchor="config.go:22",
        hop_index=4,
    )

    gate = frontier.evaluate_promotion_gate()
    assert gate["verdict"] == PromotionGateVerdict.REFRAME_OR_REFUTE.value
    assert gate["allowed_to_promote"] is False
    assert gate["max_allowed_epistemic_tier"] is None
    psh = gate["premature_stop_hop"]
    assert psh["detected"] is True
    assert psh["flipping_unknown_count"] == 2
    assert psh["min_flip_hop"] == 2
    assert psh["max_flip_hop"] == 4
    assert "hop 2" in psh["flips"][0]["diagnostic"]
    assert "hop 4" in psh["flips"][1]["diagnostic"]

    # Refuted/reframed cannot pass flips_candidate=False
    f2 = AmbiguityFrontier(candidate_id="c2")
    f2.add(
        OpenUnknown(
            unknown_id="u1",
            kind=UnknownKind.data_scale_or_cardinality,
            resolvability=Resolvability.resolvable_in_repo,
            question="Is table bounded?",
        )
    )
    with pytest.raises(DomainSdkError, match="necessarily flips"):
        f2.resolve(
            "u1",
            status=UnknownStatus.resolved_refuted,
            evidence="table has max 10 rows",
            flips_candidate=False,
        )


def test_multilanguage_static_ambiguity_extractor_go_rust_python_ts_sql_shell() -> None:
    assert set(SUPPORTED_SCAN_LANGUAGES) == {"go", "rust", "python", "typescript", "sql", "shell"}
    assert detect_language("cmd/server/main.go") == "go"
    assert detect_language("src/lib.rs") == "rust"
    assert detect_language("app/routes.py") == "python"
    assert detect_language("web/api.tsx") == "typescript"
    assert detect_language("migrations/001.sql") == "sql"
    assert detect_language("scripts/deploy.sh") == "shell"
    assert normalize_language("ts") == "typescript"
    with pytest.raises(DomainSdkError, match="unsupported language"):
        normalize_language("cobol")

    # Go slice: env, config guard, middleware, dynamic dispatch, HTTP boundary, unbounded read
    go_code = """\
package srv
import "os"
// os.Getenv("IGNORED_COMMENT")
func handle(w http.ResponseWriter, r *http.Request) {
    mode := os.Getenv("BILLING_MODE")
    if cfg.EnableBeta {
        mux.Use(requireAuth)
    }
    h := v.(*CustomHandler)
    resp, _ := http.Get("https://api.example.test/v1")
    body, _ := io.ReadAll(resp.Body)
    _ = mode; _ = h; _ = body
}
"""
    go_res = extract_code_ambiguities(go_code, language="go", file_path="srv.go")
    go_rules = {u["rule_id"] for u in go_res["unknowns"]}
    assert "env_lookup_go" in go_rules
    assert "feature_flag_or_config_guard" in go_rules
    assert "middleware_or_guard_hook" in go_rules
    assert "dynamic_dispatch_go" in go_rules
    assert "external_network_or_rpc" in go_rules
    assert "unbounded_stream_or_fetchall" in go_rules
    assert all("IGNORED_COMMENT" not in u["question"] for u in go_res["unknowns"])
    assert (
        go_res["promotion_gate"]["verdict"]
        == PromotionGateVerdict.BLOCK_UNRESOLVED_IN_REPO.value
    )

    # Rust slice: env, dyn trait, subprocess, platform cfg, unbounded channel
    rust_code = """\
use std::env;
/* std::env::var("COMMENTED_OUT") */
#[cfg(test)]
mod tests {}
pub fn boot(svc: Box<dyn Executor>) {
    let token = std::env::var("SERVICE_TOKEN").unwrap_or_default();
    let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
    if cfg!(target_os = "windows") {
        let _ = Command::new("helper").output();
    }
    let _ = (svc, token, tx);
}
"""
    rs_res = extract_code_ambiguities(rust_code, language="rust", file_path="boot.rs")
    rs_rules = {u["rule_id"] for u in rs_res["unknowns"]}
    assert {
        "env_lookup_rust",
        "dynamic_dispatch_rust",
        "unbounded_queue_or_channel",
        "platform_or_dialect_branch",
        "external_subprocess_boundary",
    }.issubset(rs_rules)
    assert all("COMMENTED_OUT" not in u["question"] for u in rs_res["unknowns"])
    assert all("#[cfg(test)]" not in u["question"] for u in rs_res["unknowns"])

    # Python slice: docstring ignored, env, getattr, subprocess, fetchall, loop append
    py_code = '''\
"""Docstring mentioning os.getenv("DOC_ONLY") and subprocess.run("noop")."""
import os
def load_records(cursor, items):
    dsn = os.environ.get("DATABASE_URL")
    fn = getattr(cursor, "execute")
    rows = cursor.fetchall()
    out = []
    for item in items:
        out.append(item)
    return dsn, fn, rows, out
'''
    py_res = extract_code_ambiguities(py_code, language="python", file_path="loader.py")
    py_rules = {u["rule_id"] for u in py_res["unknowns"]}
    assert {
        "env_lookup_python",
        "dynamic_dispatch_python",
        "unbounded_stream_or_fetchall",
        "unbounded_loop_accumulation",
    }.issubset(py_rules)
    assert all("DOC_ONLY" not in u["question"] for u in py_res["unknowns"])

    # TypeScript slice: process.env, feature flag, route, fetch, findMany
    ts_code = """\
export function register(app: any) {
  const endpoint = process.env.UPSTREAM_URL;
  if (isFeatureEnabled("new_checkout")) {
    app.post("/checkout", async () => {
      const rows = await prisma.order.findMany();
      return fetch(endpoint);
    });
  }
}
"""
    ts_res = extract_code_ambiguities(ts_code, language="ts", file_path="routes.ts")
    ts_rules = {u["rule_id"] for u in ts_res["unknowns"]}
    assert {
        "env_lookup_ts",
        "feature_flag_or_config_guard",
        "route_or_callback_registration",
        "unbounded_query_missing_limit",
        "external_network_or_rpc",
    }.issubset(ts_rules)

    # SQL + Shell slices
    sql_res = extract_code_ambiguities(
        "SELECT id, email FROM accounts;\nALTER TABLE accounts ADD COLUMN tier TEXT;\n",
        language="sql",
        file_path="mig.sql",
    )
    assert {u["rule_id"] for u in sql_res["unknowns"]} >= {
        "unbounded_query_missing_limit",
        "external_db_or_sql_boundary",
    }
    sh_res = extract_code_ambiguities(
        'curl -sS "${API_BASE:-https://example.test}/health"\n',
        language="shell",
        file_path="probe.sh",
    )
    assert {u["rule_id"] for u in sh_res["unknowns"]} >= {
        "env_lookup_shell",
        "external_network_or_rpc",
    }


def test_bounded_sites_not_falsely_flagged_and_enclosing_context_and_determinism() -> None:
    bounded_sql = "SELECT id, email FROM accounts LIMIT 50;\n"
    res_sql = extract_code_ambiguities(bounded_sql, language="sql")
    assert res_sql["counts"]["total"] == 0
    assert res_sql["promotion_gate"]["verdict"] == PromotionGateVerdict.PASS_E1.value

    bounded_go = """\
func readSmall(r io.Reader) ([]byte, error) {
    limited := io.LimitReader(r, 4096)
    return io.ReadAll(limited)
}
"""
    res_go = extract_code_ambiguities(bounded_go, language="go")
    assert all(u["rule_id"] != "unbounded_stream_or_fetchall" for u in res_go["unknowns"])

    # Enclosing context adds scope="enclosing_context" without duplicating slice hits
    ctx_code = 'val := os.Getenv("SHARED_ENV")\nrouter.Use(withAuth)\n'
    slice_code = 'val := os.Getenv("SHARED_ENV")\n'
    f1 = scan_to_frontier(
        slice_code,
        language="go",
        file_path="app.go",
        start_line=10,
        enclosing_context=ctx_code,
    )
    scopes = {u.rule_id: u.scope for u in f1.all_unknowns()}
    assert scopes["env_lookup_go"] == "slice"
    assert scopes["middleware_or_guard_hook"] == "enclosing_context"

    # Deterministic content_sha256 across repeated invocations
    d1 = extract_code_ambiguities(ctx_code, language="go", file_path="app.go")
    d2 = extract_code_ambiguities(ctx_code, language="go", file_path="app.go")
    assert d1["content_sha256"] == d2["content_sha256"]


def test_cli_ambiguity_scan_and_promotion_gate_and_self_check(tmp_path: Path) -> None:
    # self-check covers ambiguity_frontier_and_promotion_gate
    code, self_doc = run_self_check()
    assert code == 0
    assert self_doc["checks"]["ambiguity_frontier_and_promotion_gate"] is True

    # ambiguity-scan CLI on sliced source file
    src_file = tmp_path / "sample.py"
    src_file.write_text(
        "import os\n"
        "def f(cfg, cur):\n"
        "    if cfg.enable_fast:\n"
        "        return cur.fetchall()\n"
        "    return os.getenv('MODE')\n",
        encoding="utf-8",
    )
    scan_out = tmp_path / "scan.json"
    p_scan = _run_cli("ambiguity-scan", str(src_file), "--out", str(scan_out))
    assert p_scan.returncode == 0, p_scan.stderr
    parsed_scan = json.loads(p_scan.stdout)
    assert parsed_scan["language"] == "python"
    assert parsed_scan["counts"]["open_resolvable_in_repo"] >= 2
    assert scan_out.exists()

    # --fail-on-blockers exits 1 when resolvable_in_repo blockers exist
    p_fail = _run_cli("ambiguity-scan", str(src_file), "--fail-on-blockers")
    assert p_fail.returncode == 1

    # Slice lines 5..5 (only os.getenv -> irreducible_static_boundary, 0 in-repo blockers)
    p_slice = _run_cli(
        "ambiguity-scan",
        str(src_file),
        "--start-line",
        "5",
        "--end-line",
        "5",
        "--fail-on-blockers",
    )
    assert p_slice.returncode == 0, p_slice.stderr
    slice_doc = json.loads(p_slice.stdout)
    assert slice_doc["counts"]["open_resolvable_in_repo"] == 0
    assert slice_doc["counts"]["open_irreducible_static_boundary"] == 1
    assert (
        slice_doc["promotion_gate"]["verdict"]
        == PromotionGateVerdict.PASS_BOUNDED_E2_E3.value
    )

    # promotion-gate CLI: blocked (exit 1) -> resolved (exit 0) -> malformed (exit 2)
    blocked_file = tmp_path / "blocked.json"
    blocked_file.write_text(
        json.dumps(
            {
                "schema": OPEN_UNKNOWN_SCHEMA,
                "candidate_id": "cli-cand",
                "domain": "code",
                "unknowns": [
                    {
                        "unknown_id": "u1",
                        "kind": "hidden_guard_or_middleware",
                        "resolvability": "resolvable_in_repo",
                        "question": "Is auth applied to all routes?",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    p_blk = _run_cli("promotion-gate", str(blocked_file))
    assert p_blk.returncode == 1
    assert json.loads(p_blk.stdout)["verdict"] == "BLOCK_UNRESOLVED_IN_REPO"

    pass_file = tmp_path / "pass.json"
    pass_file.write_text(
        json.dumps(
            {
                "schema": OPEN_UNKNOWN_SCHEMA,
                "candidate_id": "cli-cand",
                "domain": "code",
                "unknowns": [
                    {
                        "unknown_id": "u1",
                        "kind": "hidden_guard_or_middleware",
                        "resolvability": "resolvable_in_repo",
                        "question": "Is auth applied to all routes?",
                        "status": "resolved_confirmed",
                        "resolution_evidence": "routes.py:12 omits auth decorator",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    p_ok = _run_cli("promotion-gate", str(pass_file), "--requested-tier", "E1")
    assert p_ok.returncode == 0, p_ok.stderr
    assert json.loads(p_ok.stdout)["verdict"] == "PASS_E1"

    bad_file = tmp_path / "bad.json"
    bad_file.write_text(
        '{"unknowns": [{"unknown_id": "x", "kind": "invalid"}]}\n', encoding="utf-8"
    )
    p_bad = _run_cli("promotion-gate", str(bad_file))
    assert p_bad.returncode == 2
    assert "Traceback" not in p_bad.stderr


def test_ambiguity_module_tenant_and_host_path_hygiene() -> None:
    forbidden = tuple(
        "".join(parts)
        for parts in (
            ("Wea", "ve"),
            ("Ou", "lipoly"),
            ("Lat", "vor"),
            ("Counter", "poise"),
        )
    )
    tenant_re = re.compile("|".join(forbidden), re.IGNORECASE)
    drive_re = re.compile(r"\b[CD]:[/\\]", re.IGNORECASE)
    for rel in (
        "src/managed_ai_domain_sdk/ambiguity.py",
        "src/managed_ai_domain_sdk/cli.py",
        "src/managed_ai_domain_sdk/__init__.py",
        "src/managed_ai_domain_sdk/types.py",
        "README.md",
    ):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert tenant_re.search(text) is None, f"tenant name leaked in {rel}"
        assert drive_re.search(text) is None, f"host path leaked in {rel}"
