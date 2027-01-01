"""Build and verify a portable domain-pack/1 without importing domain code.

The edition is SHA-256 of canonical pack.json excluding edition_sha256.
The caller supplies the full source commit. Only pack metadata, the five required
payloads and an optional Graph-Flow evaluator module travel.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol

from .contracts.binding import DEFAULT_BINDING_PATH, validate_binding_document
from .manifest import locate_domain_manifest, validate_domain_manifest
from .pack_signals import validate_signals
from .types import (
    CATALOGUE_FORMAT,
    DOMAIN_FORMAT,
    DomainSdkError,
    canonical_json_bytes,
    require,
    sha256_bytes,
    strict_json_loads,
)

PACK_FORMAT = "domain-pack/1"
REGISTRY_NAMESPACE = "platform-domains"
_MANIFEST = "pack.json"
_DOMAIN = "domain.json"
_CATALOGUE = "catalogue.json"
_BINDING = DEFAULT_BINDING_PATH
_SIGNALS = "signals/graph-flow-signals.json"
_SEED = "seed/records.ndjson"
_WASM = "runtime/evaluators.wasm"
_MAX_WASM_BYTES = 1024 * 1024
_REQUIRED_PAYLOAD = (_DOMAIN, _CATALOGUE, _BINDING, _SIGNALS, _SEED)
_PAYLOAD = (*_REQUIRED_PAYLOAD, _WASM)
_RELEASE_FIELDS = {"version", "semver"}


def _payload_names(files: Mapping[str, object]) -> tuple[str, ...]:
    return _PAYLOAD if _WASM in files else _REQUIRED_PAYLOAD


def _read(root: Path, name: str) -> bytes:
    path = root / name
    require(path.resolve().is_relative_to(root) and path.is_file(), f"missing or unsafe {name}")
    if name == _WASM:
        with path.open("rb") as stream:
            return stream.read(_MAX_WASM_BYTES + 1)
    return path.read_bytes()


def _pin(data: bytes) -> dict[str, Any]:
    return {"sha256": sha256_bytes(data), "bytes": len(data)}


def _check_ref(domain: dict[str, Any], field: str, path: str, data: bytes) -> None:
    ref = domain.get(field)
    require(
        isinstance(ref, dict)
        and ref.get("path") == path
        and ref.get("sha256") == sha256_bytes(data)
        and ref.get("bytes", len(data)) == len(data),
        f"stale {field} pin",
    )


def _seed(rows: Any) -> bytes:
    require(isinstance(rows, list), "expected a list of seed records")
    records: dict[str, bytes] = {}
    for row in rows:
        require(
            isinstance(row, dict) and isinstance(row.get("content"), dict),
            "expected seed record content",
        )
        for key in ("id", "kind"):
            require(
                isinstance(row.get(key), str) and bool(row[key].strip()),
                f"missing seed record {key}",
            )
        key = row["id"]
        require(key not in records, f"duplicate seed id {key!r}")
        records[key] = canonical_json_bytes(row) + b"\n"
    return b"".join(records[key] for key in sorted(records))


def _ndjson(data: bytes) -> bytes:
    return _seed(
        [
            strict_json_loads(line, label=f"{_SEED} line {i}")
            for i, line in enumerate(data.splitlines(), 1)
        ]
    )


def _source_seed(root: Path, domain: str) -> bytes:
    if (root / _SEED).exists():
        return _ndjson(_read(root, _SEED))
    source = "workflow_records.json"
    if not (root / source).exists():
        return b""
    doc = strict_json_loads(_read(root, source), label=source)
    require(
        doc.get("format") == "coord-ecosystem-workflow-records/1"
        and doc.get("domain_id") == domain,
        "wrong workflow record source",
    )
    return _seed(doc.get("records"))


def _manifest(payload: Mapping[str, bytes], commit: str) -> dict[str, Any]:
    require(
        isinstance(commit, str) and bool(re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", commit)),
        "expected a full lowercase commit hash",
    )
    domain = strict_json_loads(payload[_DOMAIN], label=_DOMAIN)
    catalogue = strict_json_loads(payload[_CATALOGUE], label=_CATALOGUE)
    binding = validate_binding_document(strict_json_loads(payload[_BINDING], label=_BINDING))
    require(
        domain.get("format") == DOMAIN_FORMAT and domain.get("id") == binding["domain"],
        "domain and binding must match",
    )
    require(
        catalogue.get("format") == CATALOGUE_FORMAT and isinstance(catalogue.get("sources"), list),
        "invalid catalogue",
    )
    for doc in (domain, catalogue):
        require(_RELEASE_FIELDS.isdisjoint(doc), "unexpected release metadata")
    _check_ref(domain, "catalogue", _CATALOGUE, payload[_CATALOGUE])
    _check_ref(domain, "binding", _BINDING, payload[_BINDING])
    needs_wasm = validate_signals(payload[_SIGNALS])
    require(not needs_wasm or _WASM in payload, f"missing {_WASM}")
    if _WASM in payload:
        module = payload[_WASM]
        require(len(module) <= _MAX_WASM_BYTES, "wasm module exceeds 1 MiB")
        require(module.startswith(b"\0asm\x01\0\0\0"), "invalid wasm module header")
    require(_ndjson(payload[_SEED]) == payload[_SEED], "noncanonical seed records")
    body = {
        "format": PACK_FORMAT,
        "domain": domain["id"],
        "commit": commit,
        "files": {name: _pin(payload[name]) for name in _payload_names(payload)},
    }
    return {**body, "edition_sha256": sha256_bytes(canonical_json_bytes(body))}


def build_domain_pack(repo: Path, commit: str) -> dict[str, bytes]:
    """Validate the source checkout and produce deterministic package bytes."""
    root = locate_domain_manifest(repo).parent.resolve()
    require(root.is_relative_to(repo.resolve()), "manifest outside repository")
    raw = _read(root, _DOMAIN)
    domain = strict_json_loads(raw, label=_DOMAIN)
    catalogue_raw = _read(root, _CATALOGUE)
    binding = _read(root, _BINDING)
    _check_ref(domain, "catalogue", _CATALOGUE, catalogue_raw)
    if "binding" in domain:
        _check_ref(domain, "binding", _BINDING, binding)
    audit = validate_domain_manifest(repo)
    require(audit["domain_sha256"] == sha256_bytes(raw), "source manifest changed")
    require(audit["passed"], f"invalid source manifest: {audit['errors']}")
    catalogue = strict_json_loads(catalogue_raw, label=_CATALOGUE)
    for doc in (domain, catalogue):
        for key in _RELEASE_FIELDS:
            doc.pop(key, None)
    catalogue_raw = canonical_json_bytes(catalogue)
    domain["catalogue"] = {"path": _CATALOGUE, **_pin(catalogue_raw)}
    domain["binding"] = {"path": _BINDING, **_pin(binding)}
    payload = {
        _DOMAIN: canonical_json_bytes(domain),
        _CATALOGUE: catalogue_raw,
        _BINDING: binding,
        _SIGNALS: _read(root, _SIGNALS),
        _SEED: _source_seed(root, domain["id"]),
    }
    if (root / _WASM).exists():
        payload[_WASM] = _read(root, _WASM)
    return {_MANIFEST: canonical_json_bytes(_manifest(payload, commit)), **payload}


def _declared_payload(manifest: bytes) -> tuple[str, ...]:
    """Select a known layout without using untrusted manifest keys as paths."""
    pins = strict_json_loads(manifest, label=_MANIFEST).get("files")
    require(isinstance(pins, dict), "invalid domain pack files")
    paths = _payload_names(pins)
    require(pins.keys() == set(paths), "unexpected domain pack file set")
    return paths


def verify_domain_pack(files: Mapping[str, bytes]) -> dict[str, Any]:
    """Recompute every pin and require the exact canonical manifest."""
    require(set(files) == {_MANIFEST, *_payload_names(files)}, "unexpected domain pack file set")
    doc = strict_json_loads(files[_MANIFEST], label=_MANIFEST)
    expected = _manifest(files, doc.get("commit"))
    require(files[_MANIFEST] == canonical_json_bytes(expected), "domain pack digest mismatch")
    return expected


def declared_indexes_from_pack(files: Mapping[str, bytes]) -> list[dict[str, str]]:
    """Verify a domain pack and return its canonical Membus `declared_indexes` specs."""
    verify_domain_pack(files)
    binding = validate_binding_document(strict_json_loads(files[_BINDING], label=_BINDING))
    return [dict(spec) for spec in binding.get("declared_indexes", ())]


def write_domain_pack(repo: Path, commit: str, destination: Path) -> dict[str, Any]:
    """Create a new directory and write the manifest last as the completion marker."""
    files = build_domain_pack(repo, commit)
    destination.mkdir(parents=True)
    for name in (*_payload_names(files), _MANIFEST):
        path = destination / name
        path.parent.mkdir(exist_ok=True)
        with path.open("xb") as stream:
            stream.write(files[name])
    return verify_domain_pack(files)


def read_domain_pack(directory: Path) -> dict[str, bytes]:
    """Read only the known paths. Reject extra entries and escaping links."""
    root = directory.resolve()
    manifest = _read(root, _MANIFEST)
    payload = _declared_payload(manifest)
    layout: dict[Path, set[str]] = {}
    for name in (_MANIFEST, *payload):
        path = Path(name)
        for folder in path.parents:
            layout.setdefault(folder, set()).add(path.relative_to(folder).parts[0])
    for folder, expected in layout.items():
        parent = (root / folder).resolve()
        require(parent.is_relative_to(root), "unsafe pack directory")
        require({p.name for p in parent.iterdir()} == expected, "unexpected pack entries")
    files = {name: _read(root, name) for name in payload}
    files[_MANIFEST] = manifest
    verify_domain_pack(files)
    return files


class MembusWriter(Protocol):
    """The transaction subset of a caller-supplied Membus client."""

    def commit_tx(
        self, *, guards: list[dict[str, Any]], mutations: list[dict[str, Any]], ack: str
    ) -> object: ...


def _prefix(owner: str, domain: str, edition: str) -> str:
    require(bool(re.fullmatch(r"[a-zA-Z0-9_-]{1,96}", owner)), "invalid registry owner")
    require(bool(re.fullmatch(r"[a-z][a-z0-9-]{0,63}", domain)), "invalid registry domain")
    require(bool(re.fullmatch(r"[0-9a-f]{64}", edition)), "invalid registry edition")
    return f"domains/{owner}/{domain}/editions/{edition}/"


def register_domain_pack(store: MembusWriter, owner: str, files: Mapping[str, bytes]) -> str:
    """Install an immutable edition in platform-domains in one create-only transaction.

    The authenticated host supplies the owner. Consumers can list editions under
    domains/<owner>/<domain>/editions/ and pin any edition without replacing others.
    No seed is executed or published as a live graph head by installation.
    """
    snapshot = dict(files)
    doc = verify_domain_pack(snapshot)
    prefix = _prefix(owner, doc["domain"], doc["edition_sha256"])
    guards = []
    mutations = []
    for name in (_MANIFEST, *_payload_names(snapshot)):
        address = {"namespace": REGISTRY_NAMESPACE, "key": prefix + name}
        guards.append({**address, "expected": "Absent"})
        mutations.append({**address, "value": snapshot[name]})
    store.commit_tx(guards=guards, mutations=mutations, ack="Flush")
    return prefix


class StoredValue(Protocol):
    @property
    def value(self) -> bytes: ...


class MembusReader(Protocol):
    def get(self, namespace: str, key: str) -> StoredValue | None: ...


def load_domain_pack(
    store: MembusReader, owner: str, domain: str, edition_sha256: str
) -> dict[str, bytes]:
    """Read an exact edition and reject missing, damaged or substituted payloads."""
    prefix = _prefix(owner, domain, edition_sha256)

    def read(name: str) -> bytes:
        row = store.get(REGISTRY_NAMESPACE, prefix + name)
        if row is None:
            raise DomainSdkError(f"missing registry file {name}")
        return row.value

    manifest = read(_MANIFEST)
    files = {name: read(name) for name in _declared_payload(manifest)}
    files[_MANIFEST] = manifest
    doc = verify_domain_pack(files)
    require(
        doc["domain"] == domain and doc["edition_sha256"] == edition_sha256,
        "registry edition mismatch",
    )
    return files
