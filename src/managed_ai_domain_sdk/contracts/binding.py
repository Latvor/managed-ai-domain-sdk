"""`domain-binding/1`: the single plug-in manifest a vertical domain publishes.

A vertical repository's `domain.json` points at `bindings/binding.json`. Platforms read
only that file. It declares four ports. Each one either names a pure entry point over
an SDK envelope or says `{"status": "unsupported"}`, so a missing port is an explicit
refusal and never an omission.

This module validates documents only. It reads no files and imports no vertical code;
`ports.conformance.validate_binding` adds the repository-level checks.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from ..types import DomainSdkError
from .plan import PLAN_PROPOSAL_CONTRACT, parse_compiler_ref

BINDING_FORMAT = "domain-binding/1"
DEFAULT_BINDING_PATH = "bindings/binding.json"
BINDINGS_DIR = "bindings/"

PORT_NAMES: tuple[str, ...] = ("intake", "propose", "evidence", "publish")
PORT_CONTRACTS: dict[str, str] = {
    "intake": "observation-envelope/1",
    "propose": PLAN_PROPOSAL_CONTRACT,
    "evidence": "evidence-verdict/1",
    "publish": "publication-intent/1",
}
# Effects a port may declare. The receiving platform performs every effect; a port that
# declares `guarded-commit-by-receiver` hands the receiver an intent and never commits.
PORT_EFFECTS: dict[str, frozenset[str]] = {
    "intake": frozenset({"pure", "read"}),
    "propose": frozenset({"pure"}),
    "evidence": frozenset({"pure", "read"}),
    "publish": frozenset({"pure", "guarded-commit-by-receiver"}),
}
_PORT_LIST_FIELDS: dict[str, tuple[str, ...]] = {
    "intake": ("sources", "schemas"),
    "propose": ("schemas",),
    "evidence": ("predicates", "schemas"),
    "publish": ("targets", "schemas"),
}
_PORT_EXTRA_FIELDS: dict[str, tuple[str, ...]] = {"propose": ("compiler", "capabilities")}
_COMMON_PORT_FIELDS = ("entry", "contract", "effects")
_TOP_LEVEL_FIELDS = frozenset(
    {"format", "domain", "edition", "sdk", "ports", "conformance", "declared_indexes"}
)
_REQUIRED_TOP_LEVEL = ("format", "domain", "edition", "ports", "conformance")
UNSUPPORTED = "unsupported"
INDEX_KINDS: frozenset[str] = frozenset({"Graph", "Ordered"})
_INDEX_SPEC_FIELDS: frozenset[str] = frozenset({"index_id", "kind", "description"})
_MAX_INDEX_DESCRIPTION_BYTES = 1024

_DOMAIN_RE = re.compile(r"^[a-z][a-z0-9-]{0,63}\Z")
_ENTRY_RE = re.compile(
    r"^(?P<path>[A-Za-z0-9_][A-Za-z0-9_./-]*\.py):(?P<symbol>[A-Za-z_][A-Za-z0-9_]*)\Z"
)
_TOKEN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,127}\Z")


def safe_relative_path(value: object) -> bool:
    """A repository-relative POSIX path that cannot leave the repository."""
    if not isinstance(value, str) or not value or value.startswith("/") or "\\" in value:
        return False
    if ":" in value.split("/", 1)[0]:
        return False
    return all(part not in ("", ".", "..") for part in value.rstrip("/").split("/"))


def parse_entry(entry: object) -> tuple[str, str]:
    """Split `bindings/<file>.py:<symbol>` into `(path, symbol)`."""
    match = _ENTRY_RE.match(entry) if isinstance(entry, str) else None
    if match is None or not safe_relative_path(match.group("path")):
        raise DomainSdkError(f"entry {entry!r} must be '<relative path>.py:<symbol>'")
    path = match.group("path")
    if not path.startswith(BINDINGS_DIR):
        raise DomainSdkError(f"entry {entry!r} must live under {BINDINGS_DIR}")
    return path, match.group("symbol")


_CAP_ENTRY_RE = re.compile(
    r"^(?P<target>[A-Za-z0-9_][A-Za-z0-9_./-]*):(?P<symbol>[A-Za-z_][A-Za-z0-9_]*)\Z"
)


def _validate_capabilities(
    value: object, label: str, errors: list[str], summary: dict[str, Any]
) -> None:
    if isinstance(value, str):
        if not safe_relative_path(value):
            errors.append(f"{label}.capabilities path {value!r} must be a safe relative path")
        else:
            summary["capabilities_path"] = value
        return
    if isinstance(value, Mapping):
        return
    if not isinstance(value, list):
        errors.append(f"{label}.capabilities must be a list, object or schema path")
        return
    cap_files: list[str] = []
    cap_entries: list[str] = []
    for idx, item in enumerate(value):
        if isinstance(item, str):
            if not item.strip():
                errors.append(f"{label}.capabilities[{idx}] must be a non-empty string")
            continue
        if not isinstance(item, Mapping):
            errors.append(f"{label}.capabilities[{idx}] must be an object or string")
            continue
        impl = item.get("implementation")
        if impl is not None:
            if not safe_relative_path(impl):
                errors.append(
                    f"{label}.capabilities[{idx}].implementation {impl!r} "
                    "must be a safe relative path"
                )
            else:
                cap_files.append(str(impl))
        entry = item.get("entry")
        if entry is not None:
            if not isinstance(entry, str) or _CAP_ENTRY_RE.match(entry) is None:
                errors.append(
                    f"{label}.capabilities[{idx}].entry {entry!r} "
                    "must be '<module-or-path>:<symbol>'"
                )
            else:
                cap_entries.append(entry)
    if cap_files:
        summary["capability_files"] = cap_files
    if cap_entries:
        summary["capability_entries"] = cap_entries


def _string_list(value: object, label: str, errors: list[str], *, paths: bool = False) -> list[str]:
    if not isinstance(value, list) or not value:
        errors.append(f"{label} must be a non-empty list")
        return []
    out: list[str] = []
    for item in value:
        valid = (
            safe_relative_path(item)
            if paths
            else isinstance(item, str) and bool(_TOKEN_RE.match(item))
        )
        if not valid:
            errors.append(f"{label} has an invalid entry {item!r}")
        elif item in out:
            errors.append(f"{label} repeats {item!r}")
        else:
            out.append(item)
    return out


def _port_errors(name: str, port: object) -> tuple[list[str], dict[str, Any]]:
    label = f"ports.{name}"
    errors: list[str] = []
    if not isinstance(port, Mapping):
        return [f"{label} must be an object"], {}
    if "status" in port:
        if port.get("status") != UNSUPPORTED:
            errors.append(f"{label}.status must be {UNSUPPORTED!r}")
        extra = set(port) - {"status", "reason"}
        if extra:
            errors.append(
                f"{label}: an unsupported port declares only status and reason, not {sorted(extra)}"
            )
        if "reason" in port and not (isinstance(port["reason"], str) and port["reason"].strip()):
            errors.append(f"{label}.reason must be a non-empty string")
        return errors, {"status": UNSUPPORTED}

    allowed = {*_COMMON_PORT_FIELDS, *_PORT_LIST_FIELDS[name], *_PORT_EXTRA_FIELDS.get(name, ())}
    unknown = set(port) - allowed
    if unknown:
        errors.append(f"{label} has unknown fields {sorted(unknown)}")
    for required in (*_COMMON_PORT_FIELDS, *(("compiler",) if name == "propose" else ())):
        if required not in port:
            errors.append(
                f'{label}.{required} is required (or declare {{"status": "{UNSUPPORTED}"}})'
            )

    summary: dict[str, Any] = {"status": "supported"}
    if "entry" in port:
        try:
            path, symbol = parse_entry(port["entry"])
            summary.update(entry_path=path, entry_symbol=symbol)
        except DomainSdkError as exc:
            errors.append(f"{label}: {exc}")
    if "contract" in port and port["contract"] != PORT_CONTRACTS[name]:
        errors.append(f"{label}.contract must be {PORT_CONTRACTS[name]!r}")
    if "effects" in port:
        effects = _string_list(port["effects"], f"{label}.effects", errors)
        illegal = sorted(set(effects) - PORT_EFFECTS[name])
        if illegal:
            errors.append(
                f"{label}.effects {illegal} not allowed; use {sorted(PORT_EFFECTS[name])}"
            )
        summary["effects"] = effects
    if "compiler" in port:
        try:
            backend_id, edition = parse_compiler_ref(port["compiler"])
            summary.update(compiler_backend=backend_id, compiler_edition=edition)
        except DomainSdkError as exc:
            errors.append(f"{label}: {exc}")
    if "capabilities" in port:
        _validate_capabilities(port["capabilities"], label, errors, summary)
    for field_name in _PORT_LIST_FIELDS[name]:
        if field_name in port:
            as_paths = field_name in ("sources", "schemas")
            values = _string_list(port[field_name], f"{label}.{field_name}", errors, paths=as_paths)
            if as_paths or field_name == "targets":
                summary[field_name] = values
    return errors, summary


def _validate_declared_indexes(value: object, errors: list[str]) -> list[dict[str, str]]:
    if not isinstance(value, list) or not value:
        errors.append("declared_indexes must be a non-empty list")
        return []
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for idx, item in enumerate(value):
        label = f"declared_indexes[{idx}]"
        if not isinstance(item, Mapping):
            errors.append(f"{label} must be an object")
            continue
        unknown = set(item) - _INDEX_SPEC_FIELDS
        if unknown:
            errors.append(f"{label} has unknown fields {sorted(unknown)}")
        missing = sorted(_INDEX_SPEC_FIELDS - set(item))
        if missing:
            errors.append(f"{label} is missing required fields {missing}")
            continue
        index_id = item.get("index_id")
        kind = item.get("kind")
        description = item.get("description")
        if (
            not isinstance(index_id, str)
            or not _TOKEN_RE.match(index_id)
            or "*" in index_id
            or any(c.isspace() or ord(c) < 32 for c in index_id)
        ):
            errors.append(f"{label}.index_id {index_id!r} must be an exact index identifier")
            continue
        if index_id in seen:
            errors.append(f"{label}.index_id repeats {index_id!r}")
            continue
        if not isinstance(kind, str) or kind not in INDEX_KINDS:
            errors.append(f"{label}.kind must be one of {sorted(INDEX_KINDS)}")
            continue
        if (
            not isinstance(description, str)
            or not description.strip()
            or len(description.encode("utf-8")) > _MAX_INDEX_DESCRIPTION_BYTES
        ):
            errors.append(f"{label}.description must be a non-empty string <= 1024 bytes")
            continue
        seen.add(index_id)
        out.append({"index_id": index_id, "kind": kind, "description": description})
    return out


def binding_errors(doc: object) -> tuple[list[str], dict[str, Any]]:
    """Return every problem in a `domain-binding/1` document plus a per-port summary."""
    if not isinstance(doc, Mapping):
        return ["binding must be a JSON object"], {}
    errors: list[str] = []
    if doc.get("format") != BINDING_FORMAT:
        errors.append(f"format must be {BINDING_FORMAT!r}")
    unknown = set(doc) - _TOP_LEVEL_FIELDS
    if unknown:
        errors.append(f"unknown top-level fields {sorted(unknown)}")
    for required in _REQUIRED_TOP_LEVEL:
        if required not in doc:
            errors.append(f"{required} is required")
    domain = doc.get("domain")
    if "domain" in doc and not (isinstance(domain, str) and _DOMAIN_RE.match(domain)):
        errors.append("domain must be a lowercase identifier")
    edition = doc.get("edition")
    if "edition" in doc and not (isinstance(edition, str) and _TOKEN_RE.match(edition)):
        errors.append("edition must be a non-empty token")
    if "sdk" in doc and not (isinstance(doc["sdk"], str) and doc["sdk"].strip()):
        errors.append("sdk must be a non-empty string")
    conformance = doc.get("conformance")
    if "conformance" in doc and not (
        safe_relative_path(conformance) and str(conformance).startswith(BINDINGS_DIR)
    ):
        errors.append(f"conformance must be a relative directory under {BINDINGS_DIR}")

    ports_summary: dict[str, Any] = {}
    ports = doc.get("ports")
    if "ports" in doc and not isinstance(ports, Mapping):
        errors.append("ports must be an object")
    elif isinstance(ports, Mapping):
        extra = set(ports) - set(PORT_NAMES)
        if extra:
            errors.append(f"unknown ports {sorted(extra)}; ports are {list(PORT_NAMES)}")
        for name in PORT_NAMES:
            if name not in ports:
                errors.append(
                    f'ports.{name} is missing; declare it or {{"status": "{UNSUPPORTED}"}}'
                )
                continue
            port_errors, summary = _port_errors(name, ports[name])
            errors.extend(port_errors)
            ports_summary[name] = summary
    summary_doc: dict[str, Any] = {
        "conformance": conformance if isinstance(conformance, str) else None,
        "domain": domain if isinstance(domain, str) else None,
        "edition": edition if isinstance(edition, str) else None,
        "format": BINDING_FORMAT,
        "ports": ports_summary,
    }
    if "declared_indexes" in doc:
        summary_doc["declared_indexes"] = _validate_declared_indexes(
            doc["declared_indexes"], errors
        )
    return errors, summary_doc


def validate_binding_document(doc: object) -> dict[str, Any]:
    """Validate a `domain-binding/1` document or raise `DomainSdkError` listing every problem."""
    errors, summary = binding_errors(doc)
    if errors:
        raise DomainSdkError("invalid domain-binding/1: " + "; ".join(errors))
    return summary


def supported_ports(summary: Mapping[str, Any]) -> tuple[str, ...]:
    ports = summary.get("ports", {})
    return tuple(name for name in PORT_NAMES if ports.get(name, {}).get("status") == "supported")
