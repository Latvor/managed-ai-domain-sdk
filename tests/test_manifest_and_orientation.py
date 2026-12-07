"""Tests for manifest.py: domain/catalogue SHA-256 pins, 2nd-hop pointers, orientation contracts."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from managed_ai_domain_sdk import (
    MANIFEST_AUDIT_SCHEMA,
    DomainSdkError,
    locate_domain_manifest,
    sha256_bytes,
    strict_json_loads,
    validate_domain_manifest,
    validate_orientation_cue,
    validate_orientation_receipt,
)


def _build_synthetic_domain(
    root: Path,
    *,
    nested: bool = False,
    break_cat_sha: bool = False,
    break_file_sha: bool = False,
    break_second_hop: bool = False,
    include_sensor_binding: bool = False,
) -> Path:
    manifest_dir = (root / "domain") if nested else root
    manifest_dir.mkdir(parents=True, exist_ok=True)
    docs_dir = manifest_dir / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)

    practice_path = docs_dir / "practice.md"
    practice_bytes = b"# Practice\n\nSecond-hop procedure.\n"
    practice_path.write_bytes(practice_bytes)

    link_target = "missing-hop.md" if break_second_hop else "practice.md"
    entry_path = docs_dir / "entry.md"
    entry_bytes = (
        f"# Entry\n\nStages: ingest, probe, recompose, settle.\n"
        f"See [practice]({link_target}) and cluster-orientation-cue.\n"
    ).encode()
    entry_path.write_bytes(entry_bytes)

    cat_sources = [
        {
            "bytes": len(entry_bytes),
            "exposure": "available",
            "id": "demo/entry.md",
            "kind": "document",
            "path": "docs/entry.md",
            "sha256": ("0" * 64) if break_file_sha else sha256_bytes(entry_bytes),
            "summary": "Entry",
            "title": "Entry",
        },
        {
            "bytes": len(practice_bytes),
            "exposure": "available",
            "id": "demo/practice.md",
            "kind": "document",
            "path": "docs/practice.md",
            "sha256": sha256_bytes(practice_bytes),
            "summary": "Practice",
            "title": "Practice",
        },
    ]
    cat_doc = {"format": "managed-ai-source-catalogue/1", "sources": cat_sources}
    cat_bytes = (json.dumps(cat_doc, indent=2, sort_keys=True) + "\n").encode("utf-8")
    (manifest_dir / "catalogue.json").write_bytes(cat_bytes)

    tools = [{"id": "sensor-discovery-binding"}] if include_sensor_binding else []
    dom_doc = {
        "catalogue": {
            "path": "catalogue.json",
            "sha256": ("f" * 64) if break_cat_sha else sha256_bytes(cat_bytes),
        },
        "engine_api": "managed-ai-runtime/1",
        "entry_sources": ["demo/entry.md"],
        "format": "managed-ai-domain/1",
        "id": "demo",
        "schemas": {"demo-record": {"type": "object"}},
        "source_root": ".",
        "tools": tools,
        "version": "1",
    }
    (manifest_dir / "domain.json").write_text(json.dumps(dom_doc, indent=2), encoding="utf-8")
    return root


def _valid_cue() -> dict[str, object]:
    return {
        "schema": "node-cluster-orientation-cue/1",
        "crossing_level": "implicit-domain",
        "from_clusters": ["domain:writing"],
        "entered_cluster": "domain:products",
        "pinned_edition": "ed-1",
        "trigger_witness": "pricing-cta",
        "authoritative_entry_sources": [{"ref": "products/entry.md", "sha256": "a" * 64}],
        "attention_recipe": "read-entry",
        "composition_mode_hint": "mode_1_single_agent_composed_orientation",
        "required_before_commit": "node-orientation-receipt/1",
    }


def _valid_receipt() -> dict[str, object]:
    return {
        "schema": "node-orientation-receipt/1",
        "oriented_clusters": ["domain:products"],
        "crossed_clusters": ["domain:writing", "domain:products"],
        "entry_sources_read": [
            {"cluster_id": "domain:products", "ref": "products/entry.md", "sha256": "a" * 64}
        ],
        "applicable_invariants": ["access-honesty"],
        "seam_ownership": {"access_mode": "domain:products"},
        "prior_override_check": "none",
    }


def test_validate_domain_manifest_root_and_nested_layouts(tmp_path: Path) -> None:
    d_root = _build_synthetic_domain(tmp_path / "flat", include_sensor_binding=True)
    res_flat = validate_domain_manifest(d_root)
    assert res_flat["passed"] is True
    assert res_flat["domain_id"] == "demo"
    assert res_flat["manifest_relpath"] == "domain.json"
    assert res_flat["readiness"]["has_2nd_hop_pointers"] is True
    assert res_flat["readiness"]["has_4stage_lifecycle"] is True
    assert res_flat["readiness"]["has_sensor_binding"] is True
    assert res_flat["readiness"]["has_orientation_contract"] is True
    assert res_flat["schema"] == MANIFEST_AUDIT_SCHEMA == "domain-sdk-manifest-audit/1"
    assert res_flat["catalogue_source_count"] >= 1
    assert res_flat["entry_source_count"] >= 1

    d_nested = _build_synthetic_domain(tmp_path / "nested", nested=True)
    assert locate_domain_manifest(d_nested) == (d_nested / "domain" / "domain.json").resolve()
    res_nested = validate_domain_manifest(d_nested)
    assert res_nested["passed"] is True
    assert res_nested["manifest_relpath"] == "domain/domain.json"
    assert res_nested["readiness"]["has_sensor_binding"] is False
    assert res_nested["schema"] == MANIFEST_AUDIT_SCHEMA
    assert res_nested["catalogue_source_count"] >= 1
    assert res_nested["entry_source_count"] >= 1


def test_validate_domain_manifest_detects_pin_and_second_hop_breaks(tmp_path: Path) -> None:
    d_cat = _build_synthetic_domain(tmp_path / "bad_cat", break_cat_sha=True)
    res_cat = validate_domain_manifest(d_cat)
    assert res_cat["passed"] is False
    assert any("catalogue sha256 mismatch" in e for e in res_cat["errors"])

    d_file = _build_synthetic_domain(tmp_path / "bad_file", break_file_sha=True)
    res_file = validate_domain_manifest(d_file)
    assert res_file["passed"] is False
    assert any("sha256 mismatch" in e for e in res_file["errors"])

    d_hop = _build_synthetic_domain(tmp_path / "bad_hop", break_second_hop=True)
    res_hop = validate_domain_manifest(d_hop)
    assert res_hop["passed"] is True
    assert res_hop["readiness"]["has_2nd_hop_pointers"] is False
    assert len(res_hop["readiness"]["broken_second_hop_pointers"]) == 1


def test_locate_domain_manifest_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(DomainSdkError, match="domain.json not found"):
        locate_domain_manifest(tmp_path)


def test_strict_json_rejects_duplicates_and_non_finite() -> None:
    with pytest.raises(DomainSdkError, match="duplicate JSON key"):
        strict_json_loads('{"a": 1, "a": 2}')
    with pytest.raises(DomainSdkError, match="non-finite"):
        strict_json_loads('{"a": NaN}')
    with pytest.raises(DomainSdkError, match="non-finite"):
        strict_json_loads('{"a": Infinity}')


def test_orientation_cue_validation_positive_and_negative() -> None:
    ok = validate_orientation_cue(_valid_cue())
    assert ok["valid"] is True
    assert ok["schema"] == "node-cluster-orientation-cue/1"
    assert ok["entered_cluster"] == "domain:products"

    # Coordination-layer schema ID must fail closed against node cue validator
    coord_schema_cue = {**_valid_cue(), "schema": "cluster-orientation-cue/1"}
    with pytest.raises(DomainSdkError, match="node-cluster-orientation-cue/1"):
        validate_orientation_cue(coord_schema_cue)

    bad_extra = {**_valid_cue(), "extra": 1}
    with pytest.raises(DomainSdkError, match="unexpected cue keys"):
        validate_orientation_cue(bad_extra)

    bad_cluster = copy.deepcopy(_valid_cue())
    bad_cluster["entered_cluster"] = "unprefixed-cluster"
    with pytest.raises(DomainSdkError, match="invalid entered_cluster"):
        validate_orientation_cue(bad_cluster)

    bad_level = copy.deepcopy(_valid_cue())
    bad_level["crossing_level"] = "unknown"
    with pytest.raises(DomainSdkError, match="invalid crossing_level"):
        validate_orientation_cue(bad_level)

    bad_sha = copy.deepcopy(_valid_cue())
    bad_sha["authoritative_entry_sources"] = [{"ref": "a.md", "sha256": "not-hex"}]
    with pytest.raises(DomainSdkError, match="64-hex"):
        validate_orientation_cue(bad_sha)


def test_orientation_receipt_validation_positive_and_negative() -> None:
    ok = validate_orientation_receipt(_valid_receipt())
    assert ok["valid"] is True
    assert ok["schema"] == "node-orientation-receipt/1"
    assert ok["seam_count"] == 1

    # Coordination-layer schema ID must fail closed against node receipt validator
    coord_schema_receipt = {**_valid_receipt(), "schema": "orientation-receipt/1"}
    with pytest.raises(DomainSdkError, match="node-orientation-receipt/1"):
        validate_orientation_receipt(coord_schema_receipt)

    bad_missing = copy.deepcopy(_valid_receipt())
    del bad_missing["prior_override_check"]
    with pytest.raises(DomainSdkError, match="missing receipt keys"):
        validate_orientation_receipt(bad_missing)

    bad_seam = copy.deepcopy(_valid_receipt())
    bad_seam["seam_ownership"] = {"access_mode": "bad-owner"}
    with pytest.raises(DomainSdkError, match="valid cluster id"):
        validate_orientation_receipt(bad_seam)


@pytest.mark.parametrize(
    "cluster_id",
    ["graph:core", "repo:profiling", "zone:auth-surface", "domain:writing"],
)
def test_orientation_cue_accepts_all_three_level_cluster_prefixes(cluster_id: str) -> None:
    cue = _valid_cue()
    cue["entered_cluster"] = cluster_id
    assert validate_orientation_cue(cue)["valid"] is True


@pytest.mark.parametrize(
    "bad_cluster_id",
    ["unknown:foo", "domain:", "domain:bad space", "plain-name"],
)
def test_orientation_cue_rejects_malformed_cluster_ids(bad_cluster_id: str) -> None:
    cue = _valid_cue()
    cue["entered_cluster"] = bad_cluster_id
    with pytest.raises(DomainSdkError, match="invalid entered_cluster"):
        validate_orientation_cue(cue)


def test_validate_domain_manifest_respects_sealed_exposure_custody(tmp_path: Path) -> None:
    d_root = _build_synthetic_domain(tmp_path / "sealed-ok")
    cat_path = d_root / "catalogue.json"
    cat = json.loads(cat_path.read_text(encoding="utf-8"))
    cat["sources"].append(
        {
            "bytes": 1024,
            "exposure": "sealed",
            "id": "demo/sealed-corpus.jsonl",
            "kind": "data",
            "path": "sealed/corpus.jsonl",
            "sha256": "b" * 64,
            "summary": "Sealed corpus metadata",
            "title": "Sealed corpus",
        }
    )
    cat_bytes = (json.dumps(cat, indent=2, sort_keys=True) + "\n").encode("utf-8")
    cat_path.write_bytes(cat_bytes)
    dom_path = d_root / "domain.json"
    dom = json.loads(dom_path.read_text(encoding="utf-8"))
    dom["catalogue"]["sha256"] = sha256_bytes(cat_bytes)
    dom_path.write_text(json.dumps(dom, indent=2), encoding="utf-8")

    ok = validate_domain_manifest(d_root)
    assert ok["passed"] is True
    assert ok["sealed_source_count"] == 1
    assert ok["errors"] == []

    # Exposing a sealed file on disk must fail custody validation.
    leaked = d_root / "sealed" / "corpus.jsonl"
    leaked.parent.mkdir(parents=True, exist_ok=True)
    leaked.write_bytes(b"leaked")
    fail_leaked = validate_domain_manifest(d_root)
    assert fail_leaked["passed"] is False
    assert any("must not be exposed on disk" in e for e in fail_leaked["errors"])
    leaked.unlink()

    # Invalid sha256 metadata on a sealed entry must also fail.
    cat["sources"][-1]["sha256"] = "not-a-sha256"
    cat_bytes = (json.dumps(cat, indent=2, sort_keys=True) + "\n").encode("utf-8")
    cat_path.write_bytes(cat_bytes)
    dom["catalogue"]["sha256"] = sha256_bytes(cat_bytes)
    dom_path.write_text(json.dumps(dom, indent=2), encoding="utf-8")
    fail_sha = validate_domain_manifest(d_root)
    assert fail_sha["passed"] is False
    assert any("requires 64-hex sha256" in e for e in fail_sha["errors"])

