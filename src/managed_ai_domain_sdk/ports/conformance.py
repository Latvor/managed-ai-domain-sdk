"""Conformance checks for vertical bindings and plan backends.

`validate_binding(repo_root)` is what `python -m managed_ai_domain_sdk validate-binding`
runs. It reads `domain.json` and `bindings/binding.json` and checks entry modules
statically. It never imports or executes vertical code and never writes.

`run_compiler_vectors` runs the shared plan vectors against any `PlanCompilerPort`.
"""

from __future__ import annotations

import ast
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..contracts.binding import (
    BINDING_FORMAT,
    DEFAULT_BINDING_PATH,
    PORT_NAMES,
    binding_errors,
    safe_relative_path,
)
from ..contracts.plan import PlanIR, PlanRefused
from ..types import DomainSdkError, seal_document, sha256_bytes, strict_json_loads
from .plan_compiler import PlanCompilerPort

CONFORMANCE_SCHEMA = "domain-binding-conformance/1"
COMPILER_CONFORMANCE_SCHEMA = "plan-backend-conformance/1"


def _top_level_symbols(source: bytes, label: str) -> set[str]:
    try:
        tree = ast.parse(source, filename=label)
    except SyntaxError as exc:
        raise DomainSdkError(f"{label}: does not parse ({exc.msg})") from exc
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, ast.ImportFrom | ast.Import):
            names.update((alias.asname or alias.name).split(".")[0] for alias in node.names)
    return names


def _binding_location(root: Path, errors: list[str]) -> tuple[str, str | None]:
    manifest = root / "domain.json"
    if not manifest.is_file():
        return DEFAULT_BINDING_PATH, None
    try:
        doc = strict_json_loads(manifest.read_bytes(), label="domain.json")
    except DomainSdkError as exc:
        errors.append(str(exc))
        return DEFAULT_BINDING_PATH, None
    pointer = doc.get("binding")
    if pointer is None:
        return DEFAULT_BINDING_PATH, None
    if not isinstance(pointer, Mapping):
        errors.append("domain.json binding must be an object with path and sha256")
        return DEFAULT_BINDING_PATH, None
    path = pointer.get("path", DEFAULT_BINDING_PATH)
    if path != DEFAULT_BINDING_PATH:
        errors.append(f"domain.json binding.path must be {DEFAULT_BINDING_PATH!r}")
    pinned = pointer.get("sha256")
    if pinned is not None and not isinstance(pinned, str):
        errors.append("domain.json binding.sha256 must be a string")
        pinned = None
    return DEFAULT_BINDING_PATH, pinned


def validate_binding(repo_root: Path | str) -> dict[str, Any]:
    """Check a vertical repository's `domain-binding/1` plug-in surface."""
    root = Path(repo_root)
    errors: list[str] = []
    if not root.is_dir():
        raise DomainSdkError(f"{root.name or root}: repository directory not found")
    rel_path, pinned = _binding_location(root, errors)
    binding_path = root / rel_path
    binding_sha: str | None = None
    summary: dict[str, Any] = {"ports": {}}

    if not binding_path.is_file():
        errors.append(f"{rel_path} not found")
    else:
        raw = binding_path.read_bytes()
        binding_sha = sha256_bytes(raw)
        if pinned is not None and pinned != binding_sha:
            errors.append(f"domain.json pins {rel_path} at {pinned}, file is {binding_sha}")
        try:
            doc = strict_json_loads(raw, label=rel_path)
        except DomainSdkError as exc:
            errors.append(str(exc))
        else:
            doc_errors, summary = binding_errors(doc)
            errors.extend(doc_errors)
            if not doc_errors:
                errors.extend(_repository_errors(root, doc, summary))

    report = {
        "binding_path": rel_path,
        "binding_sha256": binding_sha,
        "domain": summary.get("domain"),
        "edition": summary.get("edition"),
        "errors": errors,
        "format": BINDING_FORMAT,
        "passed": not errors,
        "pinned_by_domain_json": pinned is not None,
        "ports": {
            name: summary.get("ports", {}).get(name, {"status": "missing"}) for name in PORT_NAMES
        },
        "schema": CONFORMANCE_SCHEMA,
    }
    return seal_document(report)


def _repository_errors(root: Path, doc: Mapping[str, Any], summary: Mapping[str, Any]) -> list[str]:
    errors: list[str] = []
    symbols: dict[str, set[str]] = {}
    for name in PORT_NAMES:
        port = summary["ports"][name]
        if port.get("status") != "supported":
            continue
        path, symbol = port["entry_path"], port["entry_symbol"]
        target = root / path
        if not target.is_file():
            errors.append(f"ports.{name}.entry {path} not found")
            continue
        if path not in symbols:
            try:
                symbols[path] = _top_level_symbols(target.read_bytes(), path)
            except DomainSdkError as exc:
                errors.append(str(exc))
                symbols[path] = set()
                continue
        if symbol not in symbols[path]:
            errors.append(f"ports.{name}.entry {path} does not define {symbol}")
        for listed in (*port.get("sources", ()), *port.get("schemas", ())):
            if not safe_relative_path(listed) or not (root / listed).is_file():
                errors.append(f"ports.{name} references missing file {listed}")
    conformance = doc.get("conformance")
    if isinstance(conformance, str) and not (root / conformance).is_dir():
        errors.append(f"conformance directory {conformance} not found")
    return errors


def run_compiler_vectors(
    compiler: PlanCompilerPort,
    *,
    replay: PlanIR,
    distinct: PlanIR,
    stale_registration: Mapping[str, Any] | None = None,
    registration: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Shared backend vectors.

    - identical replay: the same IR compiles twice to the same digest and wire bytes;
    - distinct observations: a second IR yields a different plan digest;
    - binding: each envelope is bound to its IR's digest and replay key;
    - stale registration (optional): refused with `adapter-edition`.
    """
    checks: dict[str, bool] = {}
    detail: dict[str, str] = {}

    def attempt(name: str, ir: PlanIR, reg: Mapping[str, Any] | None) -> Any:
        try:
            return compiler.compile(ir.validate(), registration=reg)
        except PlanRefused as exc:
            detail[name] = f"{exc.step}: {exc.code}"
            return None

    first = attempt("replay_first", replay, registration)
    second = attempt("replay_second", replay, registration)
    other = attempt("distinct", distinct, registration)
    bound = True
    for envelope, ir in ((first, replay), (second, replay), (other, distinct)):
        try:
            if envelope is None:
                bound = False
            else:
                envelope.validate(ir)
        except PlanRefused as exc:
            bound = False
            detail.setdefault("binding", f"{exc.step}: {exc.code}")
    checks["envelope_bound_to_ir"] = bound
    checks["identical_replay"] = bool(
        first is not None
        and second is not None
        and first.plan_digest == second.plan_digest
        and first.wire == second.wire
    )
    checks["distinct_observations"] = bool(
        first is not None and other is not None and first.plan_digest != other.plan_digest
    )
    if stale_registration is not None:
        try:
            compiler.compile(replay, registration=stale_registration)
        except PlanRefused as exc:
            checks["stale_edition_refused"] = exc.code == "adapter-edition"
            detail["stale"] = f"{exc.step}: {exc.code}"
        else:
            checks["stale_edition_refused"] = False
    return seal_document(
        {
            "backend_id": compiler.backend_id,
            "checks": checks,
            "detail": detail,
            "edition": compiler.edition,
            "passed": all(checks.values()),
            "schema": COMPILER_CONFORMANCE_SCHEMA,
        }
    )
