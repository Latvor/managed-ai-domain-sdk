"""Domain manifest & catalogue integrity checker and orientation-cue/receipt validators."""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .types import (
    CATALOGUE_FORMAT,
    COORD_CLUSTER_ORIENTATION_CUE_SCHEMA,
    COORD_ORIENTATION_RECEIPT_SCHEMA,
    DOMAIN_FORMAT,
    MANIFEST_AUDIT_SCHEMA,
    NODE_CLUSTER_ORIENTATION_CUE_SCHEMA,
    NODE_ORIENTATION_RECEIPT_SCHEMA,
    DomainSdkError,
    require,
    seal_document,
    sha256_bytes,
    strict_json_loads,
    validate_ownership_metadata,
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}\Z")
_CLUSTER_ID_RE = re.compile(r"^(?:graph|repo|zone|domain):[a-zA-Z0-9][a-zA-Z0-9._/-]{0,115}\Z")
_MD_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)#?\s]+)\)")

_VALID_CROSSING_LEVELS: frozenset[str] = frozenset(
    {"inter-graph", "intra-graph-cluster", "implicit-domain"}
)
_VALID_CUE_MODES: frozenset[str] = frozenset(
    {
        "single_cluster_orientation",
        "mode_1_single_agent_composed_orientation",
        "mode_2_compass_branch_and_rejoin",
    }
)
_CUE_REQUIRED_KEYS: frozenset[str] = frozenset(
    {
        "schema",
        "crossing_level",
        "from_clusters",
        "entered_cluster",
        "pinned_edition",
        "trigger_witness",
        "authoritative_entry_sources",
        "composition_mode_hint",
        "required_before_commit",
    }
)
_CUE_KEYS: frozenset[str] = _CUE_REQUIRED_KEYS | {"attention_recipe"}
_COORD_CUE_KEYS: frozenset[str] = frozenset(
    {"cue_digest", "entered_clusters", "entry_sources", "seam_contract"}
)
_RECEIPT_KEYS: frozenset[str] = frozenset(
    {
        "schema",
        "oriented_clusters",
        "crossed_clusters",
        "entry_sources_read",
        "applicable_invariants",
        "seam_ownership",
        "prior_override_check",
    }
)
_COORD_RECEIPT_KEYS: frozenset[str] = frozenset(
    {"cue_digest", "consulted_sources", "prior_defaults_overridden"}
)


def _is_within_root(path: Path, root: Path) -> bool:
    try:
        return path.is_relative_to(root)
    except ValueError:
        return False


def _resolve_contained(base: Path, rel: str, root: Path, label: str) -> Path:
    require(
        isinstance(rel, str)
        and bool(rel.strip())
        and not rel.startswith(("/", "\\"))
        and not Path(rel).is_absolute(),
        f"{label} must be a repository-relative path, got {rel!r}",
    )
    cand = (base / rel).resolve()
    require(_is_within_root(cand, root), f"{label} escapes repository root: {rel!r}")
    return cand


def locate_domain_manifest(repo_root: Path) -> Path:
    """Resolve `domain.json` at repo root or `domain/domain.json` for nested layouts."""
    root = repo_root.resolve()
    direct = root / "domain.json"
    if direct.is_file():
        return direct
    nested = root / "domain" / "domain.json"
    if nested.is_file():
        return nested
    raise DomainSdkError(f"domain.json not found under {root.name}")


def _extract_second_hop_pointers(base_dir: Path, entry_files: list[Path]) -> tuple[int, list[str]]:
    """Inspect markdown links inside entry_sources and verify resolved 2nd-hop pointers."""
    resolved_count = 0
    broken: list[str] = []
    for entry_path in entry_files:
        if entry_path.suffix.lower() not in {".md", ".txt"}:
            continue
        text = entry_path.read_text(encoding="utf-8", errors="replace")
        for match in _MD_LINK_RE.finditer(text):
            target = match.group(1).strip()
            if target.startswith(("http://", "https://", "mailto:", "file://")):
                continue
            cand = (entry_path.parent / target).resolve()
            try:
                in_repo = cand.is_relative_to(base_dir.resolve())
            except ValueError:
                in_repo = False
            if in_repo and cand.exists():
                resolved_count += 1
            elif in_repo:
                broken.append(f"{entry_path.name} -> {target}")
    return resolved_count, sorted(set(broken))


def _check_catalogue_pins(
    manifest_dir: Path, dom: Mapping[str, Any], repo_root: Path
) -> tuple[dict[str, dict[str, Any]], list[str], str, int]:
    root_resolved = repo_root.resolve()
    cat_ref = dom.get("catalogue")
    require(
        isinstance(cat_ref, Mapping)
        and isinstance(cat_ref.get("path"), str)
        and isinstance(cat_ref.get("sha256"), str),
        "domain.json requires catalogue.{path, sha256}",
    )
    assert isinstance(cat_ref, Mapping)
    cat_path = _resolve_contained(
        manifest_dir, str(cat_ref["path"]), root_resolved, "catalogue.path"
    )
    require(cat_path.is_file(), f"missing catalogue file: {cat_ref['path']}")
    cat_raw = cat_path.read_bytes()
    actual_cat_sha = sha256_bytes(cat_raw)
    errors: list[str] = []
    if actual_cat_sha != str(cat_ref["sha256"]):
        errors.append(
            f"catalogue sha256 mismatch: expected {cat_ref['sha256']}, got {actual_cat_sha}"
        )

    cat_doc = strict_json_loads(cat_raw, label="catalogue.json")
    require(
        cat_doc.get("format") == CATALOGUE_FORMAT,
        f"catalogue format must be {CATALOGUE_FORMAT!r}",
    )
    sources = cat_doc.get("sources")
    require(isinstance(sources, list), "catalogue.json requires sources list")
    assert isinstance(sources, list)

    source_root_raw = dom.get("source_root", ".")
    require(isinstance(source_root_raw, str), "source_root must be a string")
    source_root = _resolve_contained(
        manifest_dir, str(source_root_raw), root_resolved, "source_root"
    )
    by_id: dict[str, dict[str, Any]] = {}
    sealed_count = 0
    for row in sources:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str):
            errors.append("malformed source row in catalogue.json")
            continue
        sid = row["id"]
        if sid in by_id:
            errors.append(f"duplicate catalogue source id: {sid}")
            continue
        by_id[sid] = row
        rel_path = row.get("path")
        if not isinstance(rel_path, str):
            errors.append(f"{sid}: missing path")
            continue
        if (
            not rel_path.strip()
            or rel_path.startswith(("/", "\\"))
            or Path(rel_path).is_absolute()
        ):
            errors.append(f"{sid}: path escapes repository root: {rel_path}")
            continue
        fpath = (source_root / rel_path).resolve()
        if not _is_within_root(fpath, root_resolved):
            errors.append(f"{sid}: path escapes repository root: {rel_path}")
            continue
        if row.get("exposure") == "sealed":
            sealed_count += 1
            raw_bytes = row.get("bytes")
            if type(raw_bytes) is not int or raw_bytes < 0:
                errors.append(f"{sid}: sealed source requires non-negative integer bytes")
            raw_sha = row.get("sha256")
            if not isinstance(raw_sha, str) or not _SHA256_RE.match(raw_sha):
                errors.append(f"{sid}: sealed source requires 64-hex sha256")
            if fpath.exists():
                errors.append(f"{sid}: sealed source must not be exposed on disk at {rel_path}")
            continue
        if not fpath.is_file():
            errors.append(f"{sid}: missing file {rel_path}")
            continue
        raw = fpath.read_bytes()
        if row.get("bytes") != len(raw):
            errors.append(f"{sid}: bytes mismatch ({row.get('bytes')} != {len(raw)})")
        actual_sha = sha256_bytes(raw)
        if row.get("sha256") != actual_sha:
            errors.append(f"{sid}: sha256 mismatch")
    return by_id, errors, actual_cat_sha, sealed_count


def validate_domain_manifest(repo_root: Path) -> dict[str, Any]:
    """Validate domain.json, catalogue.json pins, entry_sources, 2nd-hop pointers, and readiness."""
    root_resolved = repo_root.resolve()
    manifest_path = locate_domain_manifest(repo_root)
    manifest_dir = manifest_path.parent
    dom_raw = manifest_path.read_bytes()
    dom = strict_json_loads(dom_raw, label="domain.json")
    require(dom.get("format") == DOMAIN_FORMAT, f"domain format must be {DOMAIN_FORMAT!r}")

    domain_id = str(dom.get("id", "")).strip()
    require(bool(domain_id), "domain.json requires non-empty id")

    by_id, errors, cat_sha, sealed_count = _check_catalogue_pins(manifest_dir, dom, root_resolved)
    source_root = _resolve_contained(
        manifest_dir, str(dom.get("source_root", ".")), root_resolved, "source_root"
    )

    entry_ids_raw = dom.get("entry_sources")
    require(
        isinstance(entry_ids_raw, list) and len(entry_ids_raw) > 0,
        "entry_sources must be non-empty",
    )
    assert isinstance(entry_ids_raw, list)
    entry_files: list[Path] = []
    for eid in entry_ids_raw:
        if not isinstance(eid, str) or eid not in by_id:
            errors.append(f"entry_source not in catalogue: {eid!r}")
            continue
        rel_entry = by_id[eid].get("path")
        if (
            not isinstance(rel_entry, str)
            or not rel_entry.strip()
            or rel_entry.startswith(("/", "\\"))
            or Path(rel_entry).is_absolute()
        ):
            continue
        epath = (source_root / rel_entry).resolve()
        if _is_within_root(epath, root_resolved) and epath.is_file():
            entry_files.append(epath)

    second_hop_count, broken_second_hop = _extract_second_hop_pointers(repo_root, entry_files)
    all_source_ids = set(by_id.keys())
    all_paths = {str(r.get("path", "")).lower() for r in by_id.values()}
    tools_raw = dom.get("tools")
    tool_ids = [
        str(t.get("id", ""))
        for t in (tools_raw if isinstance(tools_raw, list) else [])
        if isinstance(t, dict)
    ]

    entry_text = "\n".join(
        p.read_text(encoding="utf-8", errors="replace").lower()
        for p in entry_files
        if p.suffix.lower() in {".md", ".txt"}
    )
    has_4stage = all(
        tok in entry_text for tok in ("ingest", "probe", "recompose", "settle")
    ) or any("lifecycle" in p for p in all_paths)
    has_sensor_binding = (
        "sensor-discovery-binding" in tool_ids
        or any("sensor_discovery" in p or "sensor-discovery" in p for p in all_paths)
        or any("sensor-discovery" in s.lower() for s in all_source_ids)
    )
    has_orientation = (
        "cluster-orientation-cue" in entry_text
        or "orientation-receipt" in entry_text
        or any("orientation" in p for p in all_paths)
    )
    has_graph_profile = (repo_root / "profiles" / "graph-profile.json").is_file() or (
        manifest_dir / "profiles" / "graph-profile.json"
    ).is_file()
    ownership_meta = validate_ownership_metadata(dom)

    return seal_document(
        {
            "catalogue_sha256": cat_sha,
            "catalogue_source_count": len(by_id),
            "domain_id": domain_id,
            "domain_sha256": sha256_bytes(dom_raw),
            "entry_source_count": len(entry_ids_raw),
            "errors": errors,
            "manifest_relpath": manifest_path.relative_to(repo_root.resolve()).as_posix(),
            "ownership_role": ownership_meta["ownership_role"],
            "passed": len(errors) == 0,
            "readiness": {
                "broken_second_hop_pointers": broken_second_hop,
                "has_2nd_hop_pointers": second_hop_count > 0 and len(broken_second_hop) == 0,
                "has_4stage_lifecycle": has_4stage,
                "has_graph_profile": has_graph_profile,
                "has_orientation_contract": has_orientation,
                "has_ownership_metadata": bool(ownership_meta["declared"]),
                "has_sensor_binding": has_sensor_binding,
                "second_hop_pointer_count": second_hop_count,
            },
            "schema": MANIFEST_AUDIT_SCHEMA,
            "schema_count": len(dom.get("schemas") or {})
            if isinstance(dom.get("schemas"), dict)
            else 0,
            "sealed_source_count": sealed_count,
            "tool_count": len(tool_ids),
            "version": str(dom.get("version", "")),
        }
    )


def validate_orientation_cue(doc: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a `node-cluster-orientation-cue/1` payload aligned with the node component."""
    require(isinstance(doc, Mapping), "cue must be a JSON object")
    schema = doc.get("schema")
    if schema == COORD_CLUSTER_ORIENTATION_CUE_SCHEMA or (set(doc.keys()) & _COORD_CUE_KEYS):
        raise DomainSdkError(
            f"cue schema must be {NODE_CLUSTER_ORIENTATION_CUE_SCHEMA!r}; "
            f"received coordination-layer orientation cue ({schema!r}); "
            "route coordination cues to attention.check_recue"
        )
    require(
        schema == NODE_CLUSTER_ORIENTATION_CUE_SCHEMA,
        f"cue schema must be {NODE_CLUSTER_ORIENTATION_CUE_SCHEMA!r}",
    )
    unknown = set(doc.keys()) - _CUE_KEYS
    missing = _CUE_REQUIRED_KEYS - set(doc.keys())
    require(not unknown, f"unexpected cue keys: {sorted(unknown)}")
    require(not missing, f"missing cue keys: {sorted(missing)}")
    require(
        doc["crossing_level"] in _VALID_CROSSING_LEVELS,
        f"invalid crossing_level: {doc['crossing_level']!r}",
    )
    require(
        doc["composition_mode_hint"] in _VALID_CUE_MODES,
        f"invalid composition_mode_hint: {doc['composition_mode_hint']!r}",
    )
    entered = doc["entered_cluster"]
    require(
        isinstance(entered, str) and bool(_CLUSTER_ID_RE.match(entered)),
        f"invalid entered_cluster: {entered!r}",
    )
    assert isinstance(entered, str)
    from_clusters = doc["from_clusters"]
    require(isinstance(from_clusters, list), "from_clusters must be a list")
    assert isinstance(from_clusters, list)
    for cid in from_clusters:
        require(
            isinstance(cid, str) and bool(_CLUSTER_ID_RE.match(cid)),
            f"invalid from_cluster id: {cid!r}",
        )
    refs = doc["authoritative_entry_sources"]
    require(
        isinstance(refs, list) and 1 <= len(refs) <= 4,
        "authoritative_entry_sources must have 1..4 entries",
    )
    assert isinstance(refs, list)
    for ref in refs:
        require(isinstance(ref, Mapping), "entry source ref must be an object")
        require(
            isinstance(ref.get("ref"), str) and bool(ref["ref"].strip()),
            "entry ref requires non-empty ref",
        )
        if ref.get("sha256") is not None:
            require(
                isinstance(ref["sha256"], str) and bool(_SHA256_RE.match(ref["sha256"])),
                "entry ref sha256 must be 64-hex",
            )
    if "attention_recipe" in doc and doc["attention_recipe"] is not None:
        require(
            isinstance(doc["attention_recipe"], str) and bool(doc["attention_recipe"].strip()),
            "attention_recipe must be a non-empty string when provided",
        )
    require(
        doc["required_before_commit"] == NODE_ORIENTATION_RECEIPT_SCHEMA,
        f"required_before_commit must be {NODE_ORIENTATION_RECEIPT_SCHEMA!r}",
    )
    return {
        "crossing_level": doc["crossing_level"],
        "entered_cluster": entered,
        "entry_source_count": len(refs),
        "schema": NODE_CLUSTER_ORIENTATION_CUE_SCHEMA,
        "valid": True,
    }


def validate_orientation_receipt(doc: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a `node-orientation-receipt/1` payload aligned with the node component."""
    require(isinstance(doc, Mapping), "receipt must be a JSON object")
    schema = doc.get("schema")
    if schema == COORD_ORIENTATION_RECEIPT_SCHEMA or (set(doc.keys()) & _COORD_RECEIPT_KEYS):
        raise DomainSdkError(
            f"receipt schema must be {NODE_ORIENTATION_RECEIPT_SCHEMA!r}; "
            f"received coordination-layer orientation receipt ({schema!r}); "
            "route coordination receipts to attention.check_recue"
        )
    require(
        schema == NODE_ORIENTATION_RECEIPT_SCHEMA,
        f"receipt schema must be {NODE_ORIENTATION_RECEIPT_SCHEMA!r}",
    )
    unknown = set(doc.keys()) - _RECEIPT_KEYS
    missing = _RECEIPT_KEYS - set(doc.keys())
    require(not unknown, f"unexpected receipt keys: {sorted(unknown)}")
    require(not missing, f"missing receipt keys: {sorted(missing)}")
    for field in ("oriented_clusters", "crossed_clusters"):
        vals = doc[field]
        require(isinstance(vals, list), f"{field} must be a list")
        assert isinstance(vals, list)
        for cid in vals:
            require(
                isinstance(cid, str) and bool(_CLUSTER_ID_RE.match(cid)),
                f"{field}: invalid cluster id {cid!r}",
            )
    reads = doc["entry_sources_read"]
    require(isinstance(reads, list), "entry_sources_read must be a list")
    assert isinstance(reads, list)
    for item in reads:
        require(isinstance(item, Mapping), "entry_sources_read item must be an object")
        require(
            isinstance(item.get("cluster_id"), str)
            and bool(_CLUSTER_ID_RE.match(item["cluster_id"])),
            "entry_sources_read item requires valid cluster_id",
        )
        require(
            isinstance(item.get("ref"), str) and bool(item["ref"].strip()),
            "entry_sources_read requires ref",
        )
        if item.get("sha256") is not None:
            require(
                isinstance(item["sha256"], str) and bool(_SHA256_RE.match(item["sha256"])),
                "entry_sources_read sha256 must be 64-hex",
            )
    seams = doc["seam_ownership"]
    require(isinstance(seams, Mapping), "seam_ownership must be a mapping")
    assert isinstance(seams, Mapping)
    for var_name, owner_id in seams.items():
        require(
            isinstance(var_name, str) and bool(var_name.strip()), "seam variable must be non-empty"
        )
        require(
            isinstance(owner_id, str) and bool(_CLUSTER_ID_RE.match(owner_id)),
            f"seam owner for {var_name!r} must be a valid cluster id",
        )
    require(
        isinstance(doc["prior_override_check"], str) and bool(doc["prior_override_check"].strip()),
        "prior_override_check must be non-empty",
    )
    return {
        "crossed_count": len(doc["crossed_clusters"]),
        "entry_sources_read_count": len(reads),
        "oriented_count": len(doc["oriented_clusters"]),
        "schema": NODE_ORIENTATION_RECEIPT_SCHEMA,
        "seam_count": len(seams),
        "valid": True,
    }
