"""Tests for domain-neutral ecosystem-ownership/1 (EO-1..EO-5), registry, CLI, and EO-3 guard."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from managed_ai_domain_sdk import (
    ECOSYSTEM_OWNERSHIP_SCHEMA,
    DomainSdkError,
    FindingSeverity,
    OwnershipExtractorRegistry,
    OwnershipInvariant,
    OwnershipRole,
    RepoOwnershipDescriptor,
    RepoOwnershipExtractor,
    ScopeBoundarySpec,
    TaskTargetRecord,
    check_eo1_unregistered_and_legacy,
    check_eo2_duplication_and_stack_drift,
    check_eo3_horizontal_vertical_leaks,
    check_eo4_split_source_of_truth,
    check_eo5_scope_drift,
    evaluate_ecosystem_ownership,
    sha256_bytes,
    validate_domain_manifest,
    validate_ownership_metadata,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src" / "managed_ai_domain_sdk"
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


def test_eo1_flags_legacy_and_unregistered_while_ignoring_done_and_common_words() -> None:
    repos = [
        RepoOwnershipDescriptor(
            repo_id="legacy-proto",
            registered=False,
            role=OwnershipRole.legacy_frozen,
        ),
        RepoOwnershipDescriptor(
            repo_id="active-unregistered",
            registered=False,
            role=OwnershipRole.vertical_domain,
        ),
        RepoOwnershipDescriptor(
            repo_id="click",
            registered=False,
            role=OwnershipRole.tooling,
        ),
        RepoOwnershipDescriptor(
            repo_id="upstream-mirror",
            registered=False,
            role=OwnershipRole.external_mirror,
        ),
    ]
    tasks = [
        TaskTargetRecord(
            task_id="t-open-legacy",
            namespace="eng",
            state="open",
            target_repos=("legacy-proto",),
        ),
        TaskTargetRecord(
            task_id="t-done-legacy",
            namespace="eng",
            state="done",
            target_repos=("legacy-proto",),
        ),
        TaskTargetRecord(
            task_id="t-parked-legacy",
            namespace="eng",
            state="parked",
            target_repos=("legacy-proto",),
        ),
        TaskTargetRecord(
            task_id="t-unreg",
            namespace="prod",
            state="blocked",
            body_text="Ship feature in active-unregistered right away",
        ),
        TaskTargetRecord(
            task_id="t-click-verb-fp",
            namespace="ux",
            state="open",
            body_text="User can click the primary button to submit.",
        ),
        TaskTargetRecord(
            task_id="t-mirror",
            namespace="eng",
            state="open",
            target_repos=("upstream-mirror",),
        ),
    ]
    findings = check_eo1_unregistered_and_legacy(repos, tasks)
    by_subj = {f.subject: f for f in findings}
    assert set(by_subj.keys()) == {"legacy-proto", "active-unregistered"}
    assert by_subj["legacy-proto"].severity == FindingSeverity.critical
    assert by_subj["legacy-proto"].evidence["open_task_count"] == 1
    assert by_subj["active-unregistered"].severity == FindingSeverity.high
    assert "click" not in by_subj
    assert "upstream-mirror" not in by_subj


def test_eo2_flags_provenance_dups_pin_skew_and_runtime_stack_split_ignoring_archives() -> None:
    shared_hash = "a" * 64
    archive_hash = "b" * 64
    repos = [
        RepoOwnershipDescriptor(
            repo_id="app-console",
            role=OwnershipRole.host_app,
            runtime_stacks=("stack-primary",),
            package_pins={"@org/ui-kit": "0.1.0-aaa111"},
            prod_file_hashes={
                "src/shared.mod": shared_hash,
                "originals/snapshot/eval.mod": archive_hash,
            },
        ),
        RepoOwnershipDescriptor(
            repo_id="app-studio",
            role=OwnershipRole.host_app,
            runtime_stacks=("stack-primary",),
            package_pins={"@org/ui-kit": "0.1.0-bbb222"},
            prod_file_hashes={
                "pkg/shared.mod": shared_hash,
                "eval.mod": archive_hash,
            },
        ),
        RepoOwnershipDescriptor(
            repo_id="legacy-alt-proto",
            role=OwnershipRole.legacy_frozen,
            runtime_stacks=("stack-legacy",),
            provenance_sources=("app-studio",),
        ),
    ]
    findings = check_eo2_duplication_and_stack_drift(repos)
    subjects = {f.subject for f in findings}
    assert "legacy-alt-proto<-app-studio" in subjects
    assert "app-console::app-studio" in subjects
    assert "@org/ui-kit" in subjects
    assert "runtime-stack-split" in subjects
    dup_finding = next(f for f in findings if f.subject == "app-console::app-studio")
    assert dup_finding.evidence["duplicate_count"] == 1


def test_eo3_flags_closed_vertical_enums_only_in_horizontal_platforms() -> None:
    repos = [
        RepoOwnershipDescriptor(
            repo_id="presentation-platform",
            role=OwnershipRole.horizontal_platform,
            hardcoded_vertical_modalities=("mod_a", "mod_b", "mod_c", "mod_d"),
        ),
        RepoOwnershipDescriptor(
            repo_id="domain-alpha",
            role=OwnershipRole.vertical_domain,
            hardcoded_vertical_modalities=("mod_a", "mod_b", "mod_c"),
        ),
    ]
    findings = check_eo3_horizontal_vertical_leaks(repos)
    assert len(findings) == 1
    assert findings[0].invariant == OwnershipInvariant.EO3
    assert findings[0].subject == "presentation-platform"


def test_eo4_detects_duplicate_clis_and_critical_enum_drift() -> None:
    repos = [
        RepoOwnershipDescriptor(
            repo_id="domain-alpha",
            role=OwnershipRole.vertical_domain,
            cli_binaries=("shared-tool",),
            defined_schemas={
                "artifact-region-selector/1": ("mod_a", "mod_b", "mod_c"),
                "shared-note/1": (),
            },
        ),
        RepoOwnershipDescriptor(
            repo_id="etl-platform",
            role=OwnershipRole.horizontal_platform,
            cli_binaries=("shared-tool",),
            defined_schemas={
                "artifact-region-selector/1": ("mod_a", "mod_x", "mod_y"),
                "shared-note/1": (),
            },
        ),
    ]
    findings = check_eo4_split_source_of_truth(repos)
    by_subj = {f.subject: f for f in findings}
    assert by_subj["cli:shared-tool"].severity == FindingSeverity.high
    assert by_subj["schema:artifact-region-selector/1"].severity == FindingSeverity.critical
    assert by_subj["schema:shared-note/1"].severity == FindingSeverity.medium


def test_eo5_detects_declared_scope_vs_actual_contents_drift() -> None:
    sb = ScopeBoundarySpec(
        role=OwnershipRole.vertical_domain,
        domain_id="ai-alignment",
        declared_summary="Strictly AI system alignment and model artifacts",
        forbidden_scope_tokens=("code_settlement/", "architecture_health/"),
    )
    repos = [
        RepoOwnershipDescriptor(
            repo_id="domain-ai-alignment",
            role=OwnershipRole.vertical_domain,
            scope_boundary=sb,
            module_paths=(
                "model_artifacts/describe.mod",
                "code_settlement/provider.mod",
                "architecture_health/smells.mod",
            ),
        )
    ]
    findings = check_eo5_scope_drift(repos)
    assert len(findings) == 1
    assert findings[0].invariant == OwnershipInvariant.EO5
    assert findings[0].evidence["drift_count"] == 2


def test_validate_ownership_metadata_and_manifest_integration(tmp_path: Path) -> None:
    omitted = validate_ownership_metadata({"id": "sample"})
    assert omitted == {
        "declared": False,
        "ownership_role": None,
        "scope_boundary": None,
        "valid": True,
    }

    valid_meta = validate_ownership_metadata(
        {
            "ownership_role": "horizontal_platform",
            "scope_boundary": {
                "declared_summary": "Domain-neutral presentation primitives",
                "forbidden_scope_tokens": ["src/vertical/"],
            },
        }
    )
    assert valid_meta["declared"] is True
    assert valid_meta["ownership_role"] == "horizontal_platform"
    assert valid_meta["scope_boundary"]["role"] == "horizontal_platform"

    with pytest.raises(DomainSdkError, match="ownership_role"):
        validate_ownership_metadata({"ownership_role": "invalid_role"})
    with pytest.raises(DomainSdkError, match="disagrees"):
        validate_ownership_metadata(
            {
                "ownership_role": "horizontal_platform",
                "scope_boundary": {"role": "vertical_domain"},
            }
        )

    repo = tmp_path / "demo-domain"
    repo.mkdir()
    entry_bytes = b"# Entry\nIngest, probe, recompose, settle.\n"
    (repo / "ENTRY.md").write_bytes(entry_bytes)
    cat_doc: dict[str, Any] = {
        "format": "managed-ai-source-catalogue/1",
        "sources": [
            {
                "id": "entry",
                "path": "ENTRY.md",
                "bytes": len(entry_bytes),
                "sha256": sha256_bytes(entry_bytes),
            }
        ],
    }
    cat_bytes = json.dumps(cat_doc, indent=2).encode("utf-8")
    (repo / "catalogue.json").write_bytes(cat_bytes)
    dom_doc: dict[str, Any] = {
        "format": "managed-ai-domain/1",
        "id": "demo",
        "ownership_role": "horizontal_platform",
        "scope_boundary": {
            "declared_summary": "Domain-neutral primitives",
            "forbidden_scope_tokens": ["src/vertical/"],
        },
        "catalogue": {"path": "catalogue.json", "sha256": sha256_bytes(cat_bytes)},
        "entry_sources": ["entry"],
    }
    (repo / "domain.json").write_bytes(json.dumps(dom_doc, indent=2).encode("utf-8"))
    audit = validate_domain_manifest(repo)
    assert audit["passed"] is True
    assert audit["ownership_role"] == "horizontal_platform"
    assert audit["readiness"]["has_ownership_metadata"] is True


def test_open_ownership_extractor_registry_and_cli_subcommand(tmp_path: Path) -> None:
    class StubExtractor:
        def extract_repo(self, repo_root: Path) -> RepoOwnershipDescriptor:
            return RepoOwnershipDescriptor(
                repo_id=repo_root.name,
                registered=True,
                role=OwnershipRole.vertical_domain,
            )

    ext = StubExtractor()
    assert isinstance(ext, RepoOwnershipExtractor)
    reg = OwnershipExtractorRegistry()
    reg.register("stub", ext)
    assert reg.registered_keys() == ("stub",)
    assert reg.get("stub").extract_repo(tmp_path).repo_id == tmp_path.name
    with pytest.raises(DomainSdkError, match="no ownership extractor"):
        reg.get("missing")

    # CLI failing spec with EO-3 & EO-4 critical enum drift
    drift_in = tmp_path / "drift.json"
    drift_in.write_text(
        json.dumps(
            {
                "repos": [
                    {
                        "repo_id": "presentation-ui",
                        "registered": True,
                        "role": "horizontal_platform",
                        "hardcoded_vertical_modalities": ["m1", "m2", "m3"],
                        "defined_schemas": {"region-selector/1": ["m1", "m2", "m3"]},
                    },
                    {
                        "repo_id": "etl-core",
                        "registered": True,
                        "role": "horizontal_platform",
                        "defined_schemas": {"region-selector/1": ["m1", "m9", "m8"]},
                    },
                ],
                "tasks": [],
            }
        ),
        encoding="utf-8",
    )
    p1 = _run_cli("ecosystem-ownership-check", str(drift_in), "--fail-on-findings")
    p2 = _run_cli("ecosystem-ownership-check", str(drift_in), "--fail-on-findings")
    assert p1.returncode == 1
    doc1 = json.loads(p1.stdout)
    assert doc1["schema"] == ECOSYSTEM_OWNERSHIP_SCHEMA
    assert doc1["content_sha256"] == json.loads(p2.stdout)["content_sha256"]
    assert doc1["counts_by_invariant"]["EO-3"] == 1
    assert doc1["counts_by_invariant"]["EO-4"] == 1

    # CLI passing spec
    clean_in = tmp_path / "clean.json"
    clean_in.write_text(
        json.dumps(
            {
                "repos": [
                    {"repo_id": "core-sdk", "registered": True, "role": "horizontal_platform"},
                    {"repo_id": "domain-a", "registered": True, "role": "vertical_domain"},
                ],
                "tasks": [
                    {
                        "task_id": "t1",
                        "namespace": "eng",
                        "state": "open",
                        "target_repos": ["domain-a"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    p_clean = _run_cli("ecosystem-ownership-check", str(clean_in), "--fail-on-findings")
    assert p_clean.returncode == 0, p_clean.stderr
    assert json.loads(p_clean.stdout)["passed"] is True
    assert evaluate_ecosystem_ownership([])["passed"] is True


def test_eo3_sdk_contains_zero_hardcoded_vertical_language_or_domain_scanners() -> None:
    """EO-3 guard: horizontal managed-ai-domain-sdk must contain zero vertical syntax scanners."""
    forbidden_patterns: tuple[tuple[str, re.Pattern[str]], ...] = (
        ("go_env_scanner", re.compile(r"os\.Getenv|LookupEnv|io\.ReadAll|runtime\.GOOS")),
        ("rust_syntax_scanner", re.compile(r"std::env::var|pub\s+enum\s+Modality|Cargo\.toml")),
        ("ts_js_syntax_scanner", re.compile(r"process\.env\.|import\.meta\.env|package\.json")),
        ("sql_syntax_scanner", re.compile(r"ALTER\s+TABLE|CREATE\s+.*INDEX|SELECT\b.*FROM")),
        (
            "ui_framework_enum",
            re.compile(r"\b(?:solid-js|svelte|angular)\b", re.IGNORECASE),
        ),
        (
            "closed_vertical_modalities",
            re.compile(r"\b(?:model3d|manuscript)\b", re.IGNORECASE),
        ),
    )
    for prod_file in sorted(SRC_DIR.glob("*.py")):
        text = prod_file.read_text(encoding="utf-8")
        for label, rx in forbidden_patterns:
            assert rx.search(text) is None, (
                f"EO-3 violation: {label} leaked into horizontal SDK file {prod_file.name}"
            )
