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
    DomainSdkError,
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
            "operations": ["plan-delta", "harvest-collisions", "register-sensor"],
        },
        "chunking": {
            "no_middle_truncation": True,
            "max_chunk_bytes": 12288,
            "overlap_bytes": 1024,
        },
        "transducer_policy": {
            "scout": {
                "scout_tier": "observer",
                "model_id": "observer-a",
                "effort": "standard",
                "calibration_receipt_sha": "c" * 64,
            },
            "batch_policy": {"limit": 10, "default_size": 10},
        },
        "channels": [
            {"sensor_id": "ch_brand", "tier": "deterministic"},
            {
                "sensor_id": "ch_claim",
                "tier": "observational",
                "covered_dimensions": ["S065", "S071"],
            },
            {
                "sensor_id": "c_fidelity",
                "tier": "observational",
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


def test_sensor_binding_validates_neutral_framing_without_model_or_tier_bans() -> None:
    ok = validate_sensor_binding(_valid_sensor_binding())
    assert ok["valid"] is True
    assert ok["scout"]["model_id"] == "observer-a"
    assert ok["channel_tiers"] == {"deterministic": 1, "observational": 2}

    # Horizontal SDK imposes no model-family blacklist or closed tier enum
    any_model = copy.deepcopy(_valid_sensor_binding())
    any_model["transducer_policy"]["scout"]["model_id"] = "lightweight-observer"
    any_model["channels"][1]["tier"] = "custom_observer_tier"
    res = validate_sensor_binding(any_model)
    assert res["valid"] is True
    assert res["channel_tiers"]["custom_observer_tier"] == 1

    # Structural framing invariants still hold: reject middle truncation and duplicate channel IDs
    bad_trunc = copy.deepcopy(_valid_sensor_binding())
    bad_trunc["chunking"]["no_middle_truncation"] = False
    with pytest.raises(DomainSdkError, match="No-Middle-Truncation"):
        validate_sensor_binding(bad_trunc)

    dup_chan = copy.deepcopy(_valid_sensor_binding())
    dup_chan["channels"][1]["sensor_id"] = "ch_brand"
    with pytest.raises(DomainSdkError, match="duplicate channel"):
        validate_sensor_binding(dup_chan)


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
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["meters"]["ingestion_done"] is False
    assert report["incomplete_reason"] == reason
    if "empty_span_chunks" in extra:
        assert report["meters"]["attestations_fresh_pct"] == 0.0
    else:
        assert report["probe_evidence"]["coverage_pct"] == 0.0
    gated = _run_cli("coverage-meters", str(path), "--fail-on-incomplete")
    assert gated.returncode == 1, gated.stderr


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
        if path == REPO_ROOT / "pyproject.toml":
            # The distribution publisher's name is required package metadata.
            text = text.replace('\nauthors = [{ name = "Oulipoly LLC" }]\n', "\n", 1)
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


MIT_LICENSE_TEXT = """\
MIT License

Copyright (c) 2026 Oulipoly LLC

Permission is hereby granted, free of charge, to any person obtaining a copy of this software
and associated documentation files (the "Software"), to deal in the Software without
restriction, including without limitation the rights to use, copy, modify, merge, publish,
distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the
Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or
substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING
BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""


def test_mit_license_file_and_pyproject_metadata() -> None:
    import tomllib

    license_path = REPO_ROOT / "LICENSE"
    assert license_path.is_file(), "LICENSE file is missing"
    license_text = license_path.read_text(encoding="utf-8")
    lines = license_text.splitlines()
    assert lines[0] == "MIT License"
    assert lines[2] == "Copyright (c) 2026 Oulipoly LLC"
    # Complete MIT terms (grant, notice condition, disclaimer) and nothing else; wrapping is free.
    assert license_text.split() == MIT_LICENSE_TEXT.split()

    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = pyproject["project"]
    assert project["license"] == "MIT"
    assert project["license-files"] == ["LICENSE"]
    assert project["authors"] == [{"name": "Oulipoly LLC"}]
    assert "Private :: Do Not Upload" in project["classifiers"]
    # PEP 639: a License-Expression excludes "License ::" trove classifiers.
    assert not any(c.startswith("License ::") for c in project["classifiers"])

    # PEP 639 license metadata needs setuptools 77; 77.0.1 is the lowest tested floor.
    build_system = pyproject["build-system"]
    assert build_system["build-backend"] == "setuptools.build_meta"
    (requirement,) = build_system["requires"]
    floor = re.fullmatch(r"setuptools>=(\d+(?:\.\d+)*)", requirement)
    assert floor is not None, requirement
    assert tuple(int(part) for part in floor.group(1).split(".")) >= (77, 0, 1)
