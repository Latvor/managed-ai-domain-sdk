"""Tests for sensor_binding.py, cli.py, and hygiene (stdlib, 0 cycles, CREATE_NO_WINDOW)."""

from __future__ import annotations

import ast
import copy
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from managed_ai_domain_sdk import (
    ACTION_CAP_Q3_OR_SPLIT,
    ACTION_COMPILE_TIER0,
    ACTION_PRUNE_NOISY_COLLINEAR,
    ACTION_RETAIN_Q4,
    CALIBRATED_SCOUT_TIER,
    DomainSdkError,
    classify_nyquist_action,
    invoke_profiling_sensor_discovery,
    locate_profiling_cli,
    validate_sensor_binding,
)
from managed_ai_domain_sdk.cli import run_self_check

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src" / "managed_ai_domain_sdk"
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) if os.name == "nt" else 0


def _valid_sensor_binding() -> dict[str, Any]:
    return {
        "schema": "domain-sdk-sensor-binding/1",
        "domain_id": "writing",
        "profiling_engine": {
            "command": "sensor-discovery",
            "registry_format": "sensor-registry/1",
            "operations": ["plan-delta", "nyquist-gate", "harvest-collisions", "register-sensor"],
        },
        "chunking": {
            "no_middle_truncation": True,
            "max_chunk_bytes": 12288,
            "overlap_bytes": 1024,
        },
        "transducer_policy": {
            "scout": {
                "scout_tier": CALIBRATED_SCOUT_TIER,
                "model_id": "terra",
                "effort": "medium",
                "calibration_receipt_sha": "c" * 64,
            },
            "mechanism": "A_direct_triad_with_repo_invariants",
            "max_dimensions_per_prompt": 6,
            "batch_policy": {"limit": 10, "default_size": 10},
        },
        "channels": [
            {"sensor_id": "ch_brand", "tier": "tier0_deterministic"},
            {
                "sensor_id": "ch_claim",
                "tier": "tier1_transducer",
                "q_levels": 4,
                "covered_dimensions": ["S065", "S071"],
            },
            {
                "sensor_id": "c_fidelity",
                "tier": "tier1_transducer",
                "q_levels": 4,
                "open_residual": True,
            },
        ],
    }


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


@pytest.mark.parametrize(
    "sigma,kappa,max_r,expected",
    [
        (0.0, 1.0, 0.10, ACTION_COMPILE_TIER0),
        (0.08, 0.94, 0.30, ACTION_RETAIN_Q4),
        (0.18, 0.60, 0.40, ACTION_CAP_Q3_OR_SPLIT),
        (0.29, 0.00, 0.10, ACTION_PRUNE_NOISY_COLLINEAR),
        (0.05, 0.95, 0.89, ACTION_PRUNE_NOISY_COLLINEAR),
    ],
)
def test_classify_nyquist_action_branches(
    sigma: float, kappa: float, max_r: float, expected: str
) -> None:
    assert classify_nyquist_action(sigma_norm=sigma, kappa_w=kappa, max_abs_r=max_r) == expected


def test_sensor_binding_accepts_calibrated_scout_and_rejects_violations() -> None:
    ok = validate_sensor_binding(_valid_sensor_binding())
    assert ok["valid"] is True
    assert ok["scout"]["model_id"] == "terra"
    assert ok["scout_tier"] == CALIBRATED_SCOUT_TIER

    # Reject solo flash_lite
    bad_fl = copy.deepcopy(_valid_sensor_binding())
    bad_fl["transducer_policy"]["scout"]["model_id"] = "flash_lite"
    with pytest.raises(DomainSdkError, match="prohibited"):
        validate_sensor_binding(bad_fl)

    # Reject monolithic >10 dimensions
    bad_mono = copy.deepcopy(_valid_sensor_binding())
    bad_mono["transducer_policy"]["max_dimensions_per_prompt"] = 25
    with pytest.raises(DomainSdkError, match="monolithic"):
        validate_sensor_binding(bad_mono)

    # Reject over-Nyquist q > 4
    bad_q = copy.deepcopy(_valid_sensor_binding())
    bad_q["channels"][1]["q_levels"] = 6
    with pytest.raises(DomainSdkError, match="Nyquist"):
        validate_sensor_binding(bad_q)

    # Reject middle truncation
    bad_trunc = copy.deepcopy(_valid_sensor_binding())
    bad_trunc["chunking"]["no_middle_truncation"] = False
    with pytest.raises(DomainSdkError, match="No-Middle-Truncation"):
        validate_sensor_binding(bad_trunc)

    # Reject missing open_residual
    bad_res = copy.deepcopy(_valid_sensor_binding())
    bad_res["channels"][2]["open_residual"] = False
    with pytest.raises(DomainSdkError, match="open_residual"):
        validate_sensor_binding(bad_res)


@pytest.mark.parametrize(
    ("stdout", "exit_code", "message"),
    [
        ("", 0, "empty probe output"),
        ("not JSON", 0, "invalid probe output"),
        ("{}", 0, "empty probe output"),
        ('{"all_passed": false}', 0, "probe failed self-check"),
        ('{"all_passed": true}', 1, "exit 1"),
    ],
)
def test_profiling_delegation_rejects_empty_and_failed_results(
    tmp_path: Path, stdout: str, exit_code: int, message: str,
) -> None:
    cli = tmp_path / "profiling.py"
    cli.write_text(f"print({stdout!r})\nraise SystemExit({exit_code})\n", encoding="utf-8")
    with pytest.raises(
        DomainSdkError, match=f"profiling sensor-discovery self-check: .*{message}"
    ):
        invoke_profiling_sensor_discovery("self-check", profiling_cli=cli)


def test_sibling_profiling_sensor_discovery_delegation() -> None:
    cli = locate_profiling_cli(REPO_ROOT)
    if cli is None:
        pytest.skip("sibling profiling/trunk/profiling.py not present")
    res = invoke_profiling_sensor_discovery("self-check", profiling_cli=cli)
    assert res["all_passed"] is True


def test_sibling_plan_probing_cli_with_no_inputs() -> None:
    relative_cli = Path(
        "managed-ai-domain-presentation", "trunk", "presentation_surface_profiler.py"
    )
    candidates = (parent / relative_cli for parent in REPO_ROOT.parents)
    cli = next((candidate for candidate in candidates if candidate.is_file()), None)
    if cli is None:
        pytest.skip("sibling Presentation plan-probing CLI not present")

    result = subprocess.run(
        [sys.executable, "-B", str(cli), "plan-probing"],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")},
        creationflags=CREATE_NO_WINDOW,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    coverage = json.loads(result.stdout)["coverage"]
    assert coverage["total_chunks"] == 0
    assert coverage["meters"]["anchors_pct"] == 0.0
    assert coverage["meters"]["attestations_fresh_pct"] == 0.0
    assert coverage["meters"]["ingestion_done"] is False
    assert coverage["incomplete_reason"] == "no_eligible_units"


def test_cli_all_subcommands_deterministic_and_exit_2_on_bad_input(tmp_path: Path) -> None:
    c1, d1 = run_self_check()
    c2, d2 = run_self_check()
    assert (c1, c2) == (0, 0)
    assert d1["all_passed"] is True
    assert d1["content_sha256"] == d2["content_sha256"]

    p_chk = _run_cli("self-check")
    assert p_chk.returncode == 0, p_chk.stderr
    assert json.loads(p_chk.stdout)["content_sha256"] == d1["content_sha256"]

    sym_in = tmp_path / "sym.json"
    sym_in.write_text(
        json.dumps(
            {
                "incidence": {
                    "a": ["x", "y", "z"],
                    "b": ["x", "y", "z"],
                    "c": ["x", "y", "z"],
                    "d": ["x", "y"],
                }
            }
        ),
        encoding="utf-8",
    )
    p_sym = _run_cli("audit-symmetry", str(sym_in))
    assert p_sym.returncode == 0, p_sym.stderr
    assert json.loads(p_sym.stdout)["hole_count"] == 1

    cons_in = tmp_path / "cons.json"
    cons_in.write_text(
        json.dumps(
            {
                "transformation_id": "rewrite",
                "before_fields": {"k": 1, "m": 2},
                "after_fields": {"k": 1, "m": 3},
                "protected_keys": ["k"],
                "allowed_mutations": ["m"],
            }
        ),
        encoding="utf-8",
    )
    p_cons = _run_cli("audit-conservation", str(cons_in))
    assert p_cons.returncode == 0, p_cons.stderr
    assert json.loads(p_cons.stdout)["conserved"] is True

    cost_in = tmp_path / "cost.json"
    cost_in.write_text(
        json.dumps({"steps": [{"step_id": "s1", "daily_frequency": 100, "unit_cost": 0.5}]}),
        encoding="utf-8",
    )
    p_cost = _run_cli("compounding-cost", str(cost_in))
    assert p_cost.returncode == 0, p_cost.stderr
    assert json.loads(p_cost.stdout)["total_daily_cost"] == 50.0

    cov_in = tmp_path / "cov.json"
    cov_in.write_text(
        json.dumps(
            {
                "total_anchors": 10,
                "indexed_anchors": 10,
                "static_flags_open": 0,
                "stage5_hits": 0,
                "total_chunks": 10,
                "fresh_chunks": 10,
                "escalations_open": 0,
            }
        ),
        encoding="utf-8",
    )
    p_cov = _run_cli("coverage-meters", str(cov_in))
    assert p_cov.returncode == 0, p_cov.stderr
    assert json.loads(p_cov.stdout)["meters"]["ingestion_done"] is True

    bad_json = tmp_path / "dup.json"
    bad_json.write_text('{"a": 1, "a": 2}\n', encoding="utf-8")
    p_bad = _run_cli("audit-symmetry", str(bad_json))
    assert p_bad.returncode == 2
    assert "Traceback" not in p_bad.stderr


@pytest.mark.parametrize(
    ("extra", "reason"),
    [
        ({"empty_span_chunks": 1}, "empty_byte_span"),
        ({"probe_evidence": None}, "missing_probe_evidence"),
    ],
)
def test_coverage_cli_forwards_incomplete_inputs(
    tmp_path: Path, extra: dict[str, Any], reason: str,
) -> None:
    path = tmp_path / "coverage.json"
    path.write_text(
        json.dumps({
            "total_anchors": 1,
            "indexed_anchors": 1,
            "static_flags_open": 0,
            "stage5_hits": 0,
            "total_chunks": 1,
            "fresh_chunks": 1,
            "escalations_open": 0,
            **extra,
        }),
        encoding="utf-8",
    )
    result = _run_cli("coverage-meters", str(path))
    assert result.returncode == int("probe_evidence" in extra), result.stderr
    report = json.loads(result.stdout)
    assert report["meters"]["ingestion_done"] is False
    assert report["incomplete_reason"] == reason
    if "empty_span_chunks" in extra:
        assert report["meters"]["attestations_fresh_pct"] == 0.0
    else:
        assert report["probe_evidence"]["coverage_pct"] == 0.0


def test_architectural_hygiene_stdlib_zero_cycles_no_window_and_tenant_agnostic() -> None:
    allowed_stdlib = {
        "__future__",
        "argparse",
        "collections",
        "dataclasses",
        "datetime",
        "decimal",
        "importlib",
        "enum",
        "hashlib",
        "json",
        "math",
        "os",
        "pathlib",
        "re",
        "subprocess",
        "sys",
        "typing",
    }
    prod_files = sorted(SRC_DIR.glob("*.py"))
    local_mods = {p.stem for p in prod_files}
    edges: dict[str, set[str]] = {m: set() for m in local_mods}

    for path in prod_files:
        src = path.read_text(encoding="utf-8")
        assert "type: ignore" not in src, path.name
        assert "noqa" not in src, path.name
        tree = ast.parse(src, filename=path.name)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top in allowed_stdlib, f"unexpected import {top} in {path.name}"
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0 and node.module:
                    # Subpackages (contracts/, ports/, adapters/) are covered by the
                    # package-wide import graph check in test_contracts_and_ports.
                    target = node.module.split(".")[0]
                    if target in local_mods:
                        edges[path.stem].add(target)
                elif node.module:
                    top = node.module.split(".")[0]
                    assert top in allowed_stdlib, f"unexpected import {top} in {path.name}"
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "subprocess"
            ):
                assert "creationflags" in {kw.arg for kw in node.keywords}, path.name

    # Strict DAG check (0 SCCs) + verify types.py is a pure fan_out=0 leaf
    assert edges["types"] == set()
    visiting: set[str] = set()
    visited: set[str] = set()

    def dfs(node: str) -> None:
        assert node not in visiting, f"cycle at {node}"
        if node in visited:
            return
        visiting.add(node)
        for nxt in edges[node]:
            dfs(nxt)
        visiting.remove(node)
        visited.add(node)

    for mod in sorted(local_mods):
        dfs(mod)

    # Tenant-agnostic & zero machine paths scan
    real_tenants = tuple(
        "".join(parts)
        for parts in (
            ("Ou", "lipoly"),
            ("Lat", "vor"),
            ("Counter", "poise"),
            ("Os", "tina"),
            ("Head", "land"),
            ("Stanza", "turn"),
        )
    )
    tenant_re = re.compile("|".join(real_tenants), re.IGNORECASE)
    drive_re = re.compile(r"\b[CD]:[/\\]", re.IGNORECASE)
    for path in [*prod_files, REPO_ROOT / "README.md", REPO_ROOT / "pyproject.toml"]:
        text = path.read_text(encoding="utf-8")
        assert tenant_re.search(text) is None, f"tenant name in {path.name}"
        assert drive_re.search(text) is None, f"host drive path in {path.name}"


def test_normalized_sensor_batch_requires_enrolled_translation():
    legacy = _valid_sensor_binding()
    policy = legacy['transducer_policy']
    del policy['batch_policy']
    policy['historic_limit'] = 5
    with pytest.raises(DomainSdkError, match='unbound'):
        validate_sensor_binding(legacy)
    normalized = validate_sensor_binding(legacy, translate_legacy=lambda supplied: {
        'limit': supplied['historic_limit'], 'default_size': supplied['historic_limit']})
    assert normalized['valid']
    with pytest.raises(DomainSdkError):
        validate_sensor_binding(legacy, translate_legacy=lambda supplied: {'limit': True, 'default_size':1})
