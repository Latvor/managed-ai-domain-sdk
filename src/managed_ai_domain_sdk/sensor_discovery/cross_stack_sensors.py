"""Tier-0 Deterministic Cross-Stack Schema, Filter Conservation & Secret/Shell Sensor (U3).

Zero-LLM-cost deterministic checks compatible with ``sensor-registry/1``:
- ``U3a_ghost_backend_json_field``: TypeScript API DTO interface (``*Config``,
  ``*Response``, ``*Status``, ``*Settings``, ``*Summary``) whose snake_case fields
  mostly match backend ``json:"..."`` tags (>= 50% peer match) while declaring
  one or more ghost snake_case fields completely absent from backend JSON tags.
- ``U3b_folded_other_group_wildcard_collapse``: folded ``"other"`` / ``OTHER_*``
  sentinel collapsed to ``undefined``/``null``/``""`` without forwarding explicit
  folded group members or exclusion keys.
- ``U3c_raw_secret_inlined_in_shell_command``: copy-paste CLI command builder in a
  PowerShell-supporting module that interpolates a raw secret/token directly into
  a shell environment assignment.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

SCAN_FORMAT = "cross-stack-sensor-scan/1"
U3_SENSOR_ID = "U3_cross_stack_schema_and_filter_conservation"

SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        "node_modules",
        ".next",
        "target",
        "dist",
        "build",
        ".venv",
        ".venv2",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        "coverage",
        "vendor",
        "out",
        ".turbo",
        "storybook-static",
        "testdata",
        "fixtures",
        "tests",
        "test",
    }
)

_GO_JSON_TAG_RE = re.compile(r'json:"([a-zA-Z0-9_]+)')
_TS_DTO_IFACE_RE = re.compile(
    r"\binterface\s+(\w+(?:Config|Response|Status|Settings|Summary))\s*\{([^}]+)\}"
)
_SNAKE_FIELD_RE = re.compile(
    r"^\s*([a-z][a-z0-9]*(?:_[a-z0-9]+)+)\??\s*:\s*([^;\n]+)", re.M
)
_FOLDED_OTHER_RE = re.compile(
    r"""(\w+)\s*===\s*(OTHER_[A-Z0-9_]+|"other"|'other')\s*\?\s*(?:undefined|null|""|'')\s*:\s*\1\b"""
)
_FOLDED_MEMBER_CTX_RE = re.compile(
    r"\b(exclude|excluded|models|items|members|ids)\s*:"
)
_POWERSHELL_RE = re.compile(r"\b(powershell|PowerShell)\b")
_CLI_TOOL_RE = re.compile(r"\b(npx|curl|bash|sh)\b")
_RAW_SECRET_ASSIGN_RE = re.compile(
    r"(?:\$env:)?[A-Z][A-Z0-9_]*(?:KEY|TOKEN|SECRET)\s*=\s*\$\{[^}]*\b(?:token|apiKey|secret|rawKey)\b"
)


def _line_number(text: str, offset: int) -> int:
    return text[:offset].count("\n") + 1


def _iter_pruned_files(root: Path) -> list[Path]:
    """Deterministically enumerate ordinary non-symlink files while pruning ignored dirs."""
    results: list[Path] = []
    stack: list[Path] = [root]
    while stack:
        cur = stack.pop()
        try:
            entries = sorted(cur.iterdir(), key=lambda p: p.name)
        except OSError:
            continue
        subdirs: list[Path] = []
        for entry in entries:
            if entry.is_symlink():
                continue
            name = entry.name
            if entry.is_dir():
                if name in SKIP_DIRS or name.startswith("."):
                    continue
                subdirs.append(entry)
            elif entry.is_file():
                results.append(entry)
        for sub in reversed(subdirs):
            stack.append(sub)
    return results


def collect_backend_json_tags(root: Path) -> set[str]:
    """Collect Go struct ``json:"..."`` field tags from non-test ``.go`` files under ``root``."""
    if not root.exists() or not root.is_dir():
        return set()
    api_dir = root / "internal" / "api"
    scan_dir = api_dir if api_dir.is_dir() else root
    tags: set[str] = set()
    for fp in _iter_pruned_files(scan_dir):
        if not fp.name.endswith(".go") or fp.name.endswith("_test.go"):
            continue
        txt = fp.read_text(encoding="utf-8", errors="replace")
        for match in _GO_JSON_TAG_RE.finditer(txt):
            tags.add(match.group(1))
    return tags


def _detect_u3a_ghost_fields(
    text: str, backend_json_tags: set[str] | frozenset[str] | None
) -> list[dict[str, Any]]:
    if not backend_json_tags:
        return []
    hits: list[dict[str, Any]] = []
    for im in _TS_DTO_IFACE_RE.finditer(text):
        iface_name, iface_body = im.group(1), im.group(2)
        fields = _SNAKE_FIELD_RE.findall(iface_body)
        if len(fields) < 2:
            continue
        present = [f for f, _ in fields if f in backend_json_tags]
        missing = [f for f, _ in fields if f not in backend_json_tags]
        if present and missing and (len(present) / len(fields)) >= 0.5:
            hits.append(
                {
                    "detail": f"interface {iface_name} declares {missing} absent from all backend json tags (matched peers: {present})",
                    "line": _line_number(text, im.start()),
                    "sensor": U3_SENSOR_ID,
                    "sub": "U3a_ghost_backend_json_field",
                }
            )
    return hits


def _detect_u3b_folded_other(text: str) -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    for match in _FOLDED_OTHER_RE.finditer(text):
        ctx = text[max(0, match.start() - 120) : min(len(text), match.end() + 180)]
        if not _FOLDED_MEMBER_CTX_RE.search(ctx):
            hits.append(
                {
                    "detail": f"sentinel {match.group(2)} mapped to undefined/empty without passing folded group members/exclusions",
                    "line": _line_number(text, match.start()),
                    "sensor": U3_SENSOR_ID,
                    "sub": "U3b_folded_other_group_wildcard_collapse",
                }
            )
    return hits


def _detect_u3c_raw_secret_shell(text: str) -> list[dict[str, Any]]:
    if not (_POWERSHELL_RE.search(text) and _CLI_TOOL_RE.search(text)):
        return []
    tm = _RAW_SECRET_ASSIGN_RE.search(text)
    if not tm:
        return []
    return [
        {
            "detail": "generated copy-paste shell command inlines raw secret/token directly into shell history",
            "line": _line_number(text, tm.start()),
            "sensor": U3_SENSOR_ID,
            "sub": "U3c_raw_secret_inlined_in_shell_command",
        }
    ]


def detect_u3(
    text: str,
    rel: str,
    backend_json_tags: set[str] | frozenset[str] | None = None,
) -> list[dict[str, Any]]:
    """Run U3 deterministic cross-stack schema, filter, and secret/shell checks."""
    if not rel.endswith((".ts", ".tsx", ".js", ".jsx")):
        return []
    return (
        _detect_u3a_ghost_fields(text, backend_json_tags)
        + _detect_u3b_folded_other(text)
        + _detect_u3c_raw_secret_shell(text)
    )


def _is_scannable_frontend_file(rel_posix: str) -> bool:
    low = Path(rel_posix).name.lower()
    if any(tok in low for tok in (".test.", ".spec.", ".stories.", "_test.")):
        return False
    return low.endswith((".ts", ".tsx", ".js", ".jsx"))


def scan_cross_stack_tree(
    root: Path,
    *,
    backend_root: Path | None = None,
    backend_json_tags: Sequence[str] | set[str] | frozenset[str] | None = None,
) -> dict[str, Any]:
    """Scan a frontend/full-stack tree with Tier-0 U3 deterministic checks."""
    if not root.exists() or not root.is_dir():
        raise ValueError(f"scan root is not an existing directory: {root}")
    tags: set[str] = (
        set(backend_json_tags)
        if backend_json_tags is not None
        else collect_backend_json_tags(backend_root or root)
    )

    hits: list[dict[str, Any]] = []
    files_scanned = 0
    for fp in _iter_pruned_files(root):
        rel = fp.relative_to(root).as_posix()
        if not _is_scannable_frontend_file(rel):
            continue
        files_scanned += 1
        txt = fp.read_text(encoding="utf-8", errors="replace")
        for hit in detect_u3(txt, rel, tags):
            hits.append({"path": rel, **hit})

    doc: dict[str, Any] = {
        "backend_json_tag_count": len(tags),
        "files_scanned": files_scanned,
        "flagged_files": len({h["path"] for h in hits}),
        "format": SCAN_FORMAT,
        "hits": hits,
        "passed": len(hits) == 0,
        "sensor_id": U3_SENSOR_ID,
        "total_hits": len(hits),
    }
    canonical = json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    doc["content_sha256"] = hashlib.sha256(canonical).hexdigest()
    return doc


def u3_sensor_spec_dict() -> Mapping[str, Any]:
    """Return the canonical ``sensor-registry/1`` SensorSpec mapping for U3."""
    return {
        "domains": ["code", "presentation", "products"],
        "max_batch_size": None,
        "model_floor": None,
        "origin_collision_ids": [],
        "q_levels": 2,
        "sensor_id": U3_SENSOR_ID,
        "tier": "tier0_deterministic",
        "version": "1.0",
    }
