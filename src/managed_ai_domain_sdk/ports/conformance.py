"""Conformance checks for vertical bindings and plan backends.

`validate_binding(repo_root)` is what `python -m managed_ai_domain_sdk validate-binding`
runs. It reads `domain.json` and `bindings/binding.json` and checks declared manifest
pins, relative file paths, and optional caller-supplied runtime `DomainProvider` or
`entry_resolver` checks without parsing source ASTs or executing vertical code.

`run_compiler_vectors` runs the shared plan vectors against any `PlanCompilerPort`.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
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
from .provider import DomainProvider

CONFORMANCE_SCHEMA = "domain-binding-conformance/1"
COMPILER_CONFORMANCE_SCHEMA = "plan-backend-conformance/1"

_PORT_METHODS: dict[str, str] = {
    "intake": "observe",
    "propose": "propose",
    "evidence": "verify",
    "publish": "project",
}


_SDK_VERSION: tuple[int, int, int] = (0, 1, 0)
_SDK_SPEC_RE = re.compile(
    r"^managed-ai-domain-sdk\s*(?P<op>>=|==)\s*(?P<major>\d+)\.(?P<minor>\d+)\.(?P<patch>\d+)\Z"
)


def _check_sdk_spec(sdk_value: object, errors: list[str]) -> None:
    if not isinstance(sdk_value, str):
        return
    match = _SDK_SPEC_RE.match(sdk_value.strip())
    if match is None:
        return
    req = (int(match.group("major")), int(match.group("minor")), int(match.group("patch")))
    cur = _SDK_VERSION
    op = match.group("op")
    if (op == ">=" and cur < req) or (op == "==" and cur != req):
        cur_str = ".".join(str(x) for x in cur)
        req_str = ".".join(str(x) for x in req)
        errors.append(f"binding requires sdk {op} {req_str}, installed SDK is {cur_str}")


def _binding_location(root: Path, errors: list[str]) -> tuple[str, str | None, str | None]:
    manifest = root / "domain.json"
    if not manifest.is_file():
        return DEFAULT_BINDING_PATH, None, None
    try:
        doc = strict_json_loads(manifest.read_bytes(), label="domain.json")
    except (DomainSdkError, RecursionError) as exc:
        errors.append(str(exc))
        return DEFAULT_BINDING_PATH, None, None
    manifest_domain_id = doc.get("id") or doc.get("domain_id")
    if not isinstance(manifest_domain_id, str) or not manifest_domain_id.strip():
        manifest_domain_id = None
    else:
        manifest_domain_id = manifest_domain_id.strip()
    pointer = doc.get("binding")
    if pointer is None:
        return DEFAULT_BINDING_PATH, None, manifest_domain_id
    if not isinstance(pointer, Mapping):
        errors.append("domain.json binding must be an object with path and sha256")
        return DEFAULT_BINDING_PATH, None, manifest_domain_id
    path = pointer.get("path", DEFAULT_BINDING_PATH)
    if path != DEFAULT_BINDING_PATH:
        errors.append(f"domain.json binding.path must be {DEFAULT_BINDING_PATH!r}")
    pinned = pointer.get("sha256")
    if pinned is not None and not isinstance(pinned, str):
        errors.append("domain.json binding.sha256 must be a string")
        pinned = None
    return DEFAULT_BINDING_PATH, pinned, manifest_domain_id


def validate_binding(
    repo_root: Path | str,
    *,
    provider: DomainProvider | None = None,
    entry_resolver: Callable[[Path, str, str], bool] | None = None,
    capability_entry_resolver: Callable[[Path, str, str], bool] | None = None,
) -> dict[str, Any]:
    """Check a vertical repository's `domain-binding/1` manifest and optional runtime provider."""
    root = Path(repo_root)
    errors: list[str] = []
    if not root.is_dir():
        raise DomainSdkError(f"{root.name or root}: repository directory not found")
    rel_path, pinned, manifest_domain_id = _binding_location(root, errors)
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
        except (DomainSdkError, RecursionError) as exc:
            errors.append(str(exc))
        else:
            doc_errors, summary = binding_errors(doc)
            errors.extend(doc_errors)
            if not doc_errors:
                errors.extend(
                    _repository_errors(
                        root,
                        doc,
                        summary,
                        manifest_domain_id=manifest_domain_id,
                        provider=provider,
                        entry_resolver=entry_resolver,
                        capability_entry_resolver=capability_entry_resolver,
                    )
                )

    depth = "manifest_and_files"
    if provider is not None and entry_resolver is not None:
        depth = "runtime_provider_and_symbols"
    elif provider is not None:
        depth = "runtime_provider"
    elif entry_resolver is not None:
        depth = "manifest_files_and_symbols"

    report = {
        "binding_path": rel_path,
        "binding_sha256": binding_sha,
        "conformance_depth": depth,
        "domain": summary.get("domain"),
        "edition": summary.get("edition"),
        "errors": errors,
        "format": BINDING_FORMAT,
        "passed": not errors,
        "pinned_by_domain_json": pinned is not None,
        "ports": {
            name: summary.get("ports", {}).get(name, {"status": "missing"}) for name in PORT_NAMES
        },
        "provider_verified": provider is not None,
        "schema": CONFORMANCE_SCHEMA,
        "symbol_resolution_verified": entry_resolver is not None,
    }
    return seal_document(report)


def _repository_errors(
    root: Path,
    doc: Mapping[str, Any],
    summary: Mapping[str, Any],
    *,
    manifest_domain_id: str | None = None,
    provider: DomainProvider | None = None,
    entry_resolver: Callable[[Path, str, str], bool] | None = None,
    capability_entry_resolver: Callable[[Path, str, str], bool] | None = None,
) -> list[str]:
    errors: list[str] = []
    if manifest_domain_id is not None and manifest_domain_id != summary.get("domain"):
        errors.append(
            f"domain.json id {manifest_domain_id!r} does not match "
            f"binding domain {summary.get('domain')!r}"
        )
    _check_sdk_spec(doc.get("sdk"), errors)
    if provider is not None:
        if not isinstance(provider, DomainProvider):
            errors.append("provider does not implement DomainProvider protocol")
        else:
            desc = provider.descriptor()
            if desc.provider_id != summary.get("domain"):
                errors.append(
                    f"provider descriptor id {desc.provider_id!r} does not match "
                    f"binding domain {summary.get('domain')!r}"
                )
    for name in PORT_NAMES:
        port = summary["ports"][name]
        if port.get("status") != "supported":
            continue
        path, symbol = port["entry_path"], port["entry_symbol"]
        target = root / path
        if not target.is_file():
            errors.append(f"ports.{name}.entry {path} not found")
            continue
        if entry_resolver is not None and not entry_resolver(target, path, symbol):
            errors.append(f"ports.{name}.entry {path} does not expose {symbol}")
        if provider is not None:
            method_name = _PORT_METHODS[name]
            if not callable(getattr(provider, method_name, None)):
                errors.append(f"provider missing callable {method_name} for supported port {name}")
        for listed in (*port.get("sources", ()), *port.get("schemas", ())):
            if not safe_relative_path(listed) or not (root / listed).is_file():
                errors.append(f"ports.{name} references missing file {listed}")
        cap_path = port.get("capabilities_path")
        if isinstance(cap_path, str) and (
            not safe_relative_path(cap_path) or not (root / cap_path).is_file()
        ):
            errors.append(f"ports.{name}.capabilities references missing file {cap_path}")
        for cap_file in port.get("capability_files", ()):
            if not safe_relative_path(cap_file) or not (root / cap_file).is_file():
                errors.append(f"ports.{name}.capabilities references missing file {cap_file}")
        cap_resolver = capability_entry_resolver or entry_resolver
        for cap_entry in port.get("capability_entries", ()):
            cap_target, cap_sym = cap_entry.split(":", 1)
            if cap_target.endswith(".py"):
                if not safe_relative_path(cap_target) or not (root / cap_target).is_file():
                    errors.append(f"ports.{name}.capabilities entry {cap_target} not found")
                    continue
                if cap_resolver is not None and not cap_resolver(
                    root / cap_target, cap_target, cap_sym
                ):
                    errors.append(
                        f"ports.{name}.capabilities entry {cap_target} does not expose {cap_sym}"
                    )
            elif capability_entry_resolver is not None and not capability_entry_resolver(
                root, cap_target, cap_sym
            ):
                errors.append(
                    f"ports.{name}.capabilities entry {cap_target} does not expose {cap_sym}"
                )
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
