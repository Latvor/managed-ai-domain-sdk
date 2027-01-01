"""Offline domain pack and registry contract tests."""

import json
from pathlib import Path
from typing import Any, NamedTuple

import pytest

from managed_ai_domain_sdk.cli import main
from managed_ai_domain_sdk.contracts.binding import PORT_NAMES
from managed_ai_domain_sdk.pack import (
    build_domain_pack,
    declared_indexes_from_pack,
    load_domain_pack,
    read_domain_pack,
    register_domain_pack,
    verify_domain_pack,
    write_domain_pack,
)
from managed_ai_domain_sdk.types import (
    CATALOGUE_FORMAT,
    DOMAIN_FORMAT,
    DomainSdkError,
    canonical_json_bytes,
    sha256_bytes,
)

COMMIT = "a" * 40
SIGNALS = "signals/graph-flow-signals.json"
SEED = "seed/records.ndjson"
BINDING = "bindings/binding.json"
WASM = "runtime/evaluators.wasm"
# One page of exported memory and check(i32, i32) -> i32 returning 1.
MODULE = bytes.fromhex(
    "0061736d01000000 01070160027f7f017f 03020100 0503010001"
    " 071202066d656d6f7279020005636865636b0000 0a0601040041010b"
)


def _put(root: Path, name: str, doc: Any) -> str:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = canonical_json_bytes(doc)
    path.write_bytes(raw)
    return sha256_bytes(raw)


@pytest.fixture
def source(tmp_path: Path) -> Path:
    repo = tmp_path / "source"
    data = b"sample"
    repo.mkdir()
    (repo / "entry.txt").write_bytes(data)
    pin = _put(
        repo,
        "catalogue.json",
        {
            "format": CATALOGUE_FORMAT,
            "version": "2.3.4",
            "sources": [
                {
                    "id": "entry",
                    "path": "entry.txt",
                    "bytes": len(data),
                    "sha256": sha256_bytes(data),
                }
            ],
        },
    )
    _put(
        repo,
        "domain.json",
        {
            "format": DOMAIN_FORMAT,
            "id": "custom",
            "version": "2.3.4",
            "entry_sources": ["entry"],
            "catalogue": {"path": "catalogue.json", "sha256": pin},
        },
    )
    _put(
        repo,
        BINDING,
        {
            "format": "domain-binding/1",
            "domain": "custom",
            "edition": "sample",
            "ports": {name: {"status": "unsupported"} for name in PORT_NAMES},
            "conformance": "bindings/conformance/",
        },
    )
    _put(
        repo,
        SIGNALS,
        {
            "active": True,
            "id": "graph-flow-signals",
            "content": {
                "witness": "assessment",
                "namespace": "/owner",
                "reference": "/run",
                "base": "/source",
                "signals": [
                    {
                        "id": "ready",
                        "path": "/value",
                        "evaluator": {
                            "all": [
                                {"gt": 0},
                                {"at": {"path": "/ok", "evaluator": {"equals": True}}},
                            ]
                        },
                    }
                ],
            },
        },
    )
    return repo


def _evaluators(source: Path, *expressions: dict[str, Any]) -> None:
    doc = json.loads((source / SIGNALS).read_bytes())
    doc["content"]["signals"] = [
        {"id": f"check-{i}", "path": "/value", "evaluator": expr}
        for i, expr in enumerate(expressions)
    ]
    _put(source, SIGNALS, doc)


def _module(source: Path, data: bytes = MODULE) -> None:
    path = source / WASM
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(data)


def test_round_trip(source: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    dest = tmp_path / "result"
    args = ["pack-domain", str(source), str(dest), "--commit", COMMIT]
    assert main(args) == 0
    first = json.loads(capsys.readouterr().out)
    assert main(["verify-pack", str(dest)]) == 0
    assert json.loads(capsys.readouterr().out) == first
    files = read_domain_pack(dest)
    assert files == build_domain_pack(source, COMMIT)
    assert set(files) == {"pack.json", "domain.json", "catalogue.json", BINDING, SIGNALS, SEED}
    assert files[SEED] == b""
    assert first["format"] == "domain-pack/1" and first["commit"] == COMMIT
    edition = first.pop("edition_sha256")
    assert edition == sha256_bytes(canonical_json_bytes(first))
    assert b"2.3.4" not in b"".join(files.values())
    assert b"2.3.4" in (source / "domain.json").read_bytes()
    domain = json.loads(files["domain.json"])
    assert domain["catalogue"]["sha256"] == sha256_bytes(files["catalogue.json"])
    assert domain["binding"]["sha256"] == sha256_bytes(files[BINDING])
    for name in files:
        with pytest.raises(DomainSdkError):
            verify_domain_pack({**files, name: files[name] + b" "})
    assert main(args) == 2
    (dest / "seed" / "extra").touch()
    assert main(["verify-pack", str(dest)]) == 2


def test_measurements_wrap_evaluators_without_wasm(source: Path) -> None:
    _evaluators(
        source,
        {"graph_health_labels": {"at": {"path": "/inactive", "evaluator": {"equals": 0}}}},
        {"secret_shape_count": {"uint_at_most": 0}},
    )
    files = build_domain_pack(source, COMMIT)
    assert WASM not in verify_domain_pack(files)["files"]
    with pytest.raises(DomainSdkError, match="digest mismatch"):
        verify_domain_pack({**files, WASM: MODULE})


def test_wasm_round_trip(source: Path, tmp_path: Path) -> None:
    _evaluators(source, {"any": [{"equals": True}, {"wasm": {"export": "check"}}]})
    with pytest.raises(DomainSdkError, match="missing runtime/evaluators.wasm"):
        build_domain_pack(source, COMMIT)
    _module(source)
    dest = tmp_path / "pack"
    doc = write_domain_pack(source, COMMIT, dest)
    files = read_domain_pack(dest)
    assert files == build_domain_pack(source, COMMIT)
    assert files[WASM] == MODULE
    assert doc["files"][WASM] == {"bytes": len(MODULE), "sha256": sha256_bytes(MODULE)}
    with pytest.raises(DomainSdkError):
        verify_domain_pack({k: v for k, v in files.items() if k != WASM})
    changed = MODULE[:-2] + b"\x00\x0b"
    _module(source, changed)
    updated = verify_domain_pack(build_domain_pack(source, COMMIT))
    assert updated["edition_sha256"] != doc["edition_sha256"]
    _module(dest, changed)
    with pytest.raises(DomainSdkError, match="digest mismatch"):
        read_domain_pack(dest)
    (dest / WASM).unlink()
    with pytest.raises(DomainSdkError, match="unexpected pack entries"):
        read_domain_pack(dest)


def test_wasm_budget_is_shared_across_signals(source: Path) -> None:
    _module(source)
    predicate = {"wasm": {"export": "check"}}
    group = {"all": [predicate] * 8}
    _evaluators(source, group, group)
    build_domain_pack(source, COMMIT)
    _evaluators(source, group, group, {"secret_shape_count": predicate})
    with pytest.raises(DomainSdkError, match="wasm evaluator budget"):
        build_domain_pack(source, COMMIT)


@pytest.mark.parametrize(
    "export", ["check", {}, {"export": ""}, {"export": "a.b"}, {"export": "x", "url": ""}]
)
def test_wasm_requires_one_named_export(source: Path, export: Any) -> None:
    _module(source)
    _evaluators(source, {"wasm": export})
    with pytest.raises(DomainSdkError, match="invalid wasm export"):
        build_domain_pack(source, COMMIT)


def test_optional_module_is_checked_even_when_unused(source: Path) -> None:
    _module(source)
    assert build_domain_pack(source, COMMIT)[WASM] == MODULE
    _module(source, b"invalid")
    with pytest.raises(DomainSdkError, match="wasm module header"):
        build_domain_pack(source, COMMIT)
    _module(source, MODULE.ljust(1024 * 1024 + 1, b"\0"))
    with pytest.raises(DomainSdkError, match="exceeds 1 MiB"):
        build_domain_pack(source, COMMIT)


def test_seed_sources(source: Path) -> None:
    rows = [{"id": k, "kind": "example", "content": {}} for k in ("b", "a")]
    _put(
        source,
        "workflow_records.json",
        {
            "format": "coord-ecosystem-workflow-records/1",
            "domain_id": "custom",
            "records": rows,
        },
    )
    baseline = build_domain_pack(source, COMMIT)
    assert [json.loads(line)["id"] for line in baseline[SEED].splitlines()] == ["a", "b"]
    (source / "seed").mkdir()
    path = source / SEED
    path.write_bytes(b"\r\n".join(canonical_json_bytes(row) for row in rows))
    assert build_domain_pack(source, COMMIT) == baseline
    path.write_bytes(baseline[SEED] * 2)
    with pytest.raises(DomainSdkError, match="duplicate seed"):
        build_domain_pack(source, COMMIT)


@pytest.mark.parametrize("bad", ["main", "v1.2.3", "a" * 39, "G" * 40])
def test_hash_only(source: Path, bad: str) -> None:
    with pytest.raises(DomainSdkError, match="commit"):
        build_domain_pack(source, bad)


def test_reject_disconnected_inputs(source: Path) -> None:
    binding = json.loads((source / BINDING).read_bytes())
    _put(source, BINDING, {**binding, "domain": "different"})
    with pytest.raises(DomainSdkError, match="must match"):
        build_domain_pack(source, COMMIT)
    (source / "catalogue.json").write_bytes(b"{}")
    with pytest.raises(DomainSdkError, match="stale catalogue"):
        build_domain_pack(source, COMMIT)


@pytest.mark.parametrize(
    "bad",
    [
        {"run": "external"},
        {"uint_at_most": True},
        {"in": []},
        {"not": {"at": {"path": "/bad~2", "evaluator": {"equals": True}}}},
        {"any": [{"equals": True}, {"len_eq": -1}]},
        {"regex_bounded": "x" * 257},
        {"all": [{"exists": True}] * 65},
        {"graph_health_labels": {"unknown": 0}},
        {"secret_shape_count": 0},
    ],
)
def test_refuse_malformed_signals(source: Path, bad: dict[str, Any]) -> None:
    _evaluators(source, bad)
    with pytest.raises(DomainSdkError):
        build_domain_pack(source, COMMIT)


@pytest.mark.parametrize("with_wasm", [False, True])
def test_independent_registry_editions(source: Path, with_wasm: bool) -> None:
    class Row(NamedTuple):
        value: bytes

    class Receiver:
        def __init__(self) -> None:
            self.installed: dict[str, bytes] = {}

        def get(self, namespace: str, key: str) -> Row | None:
            assert namespace == "platform-domains"
            return Row(self.installed[key]) if key in self.installed else None

        def commit_tx(
            self, *, guards: list[dict[str, Any]], mutations: list[dict[str, Any]], ack: str
        ) -> None:
            assert ack == "Flush"
            assert guards == [
                {"namespace": "platform-domains", "key": row["key"], "expected": "Absent"}
                for row in mutations
            ]
            assert all(row["namespace"] == "platform-domains" for row in mutations)
            if any(row["key"] in self.installed for row in guards):
                raise ValueError("conflict")
            self.installed.update({row["key"]: row["value"] for row in mutations})

    receiver = Receiver()
    first = build_domain_pack(source, COMMIT)
    if with_wasm:
        _module(source)
        _evaluators(source, {"wasm": {"export": "check"}})
    other = build_domain_pack(source, "b" * 64)
    for owner, files in (("one", first), ("two", first), ("one", other)):
        prefix = register_domain_pack(receiver, owner, files)
        edition = verify_domain_pack(files)["edition_sha256"]
        assert prefix == f"domains/{owner}/custom/editions/{edition}/"
        assert load_domain_pack(receiver, owner, "custom", edition) == files
    with pytest.raises(ValueError, match="conflict"):
        register_domain_pack(receiver, "one", first)
    with pytest.raises(DomainSdkError):
        register_domain_pack(receiver, "../one", first)
    with pytest.raises(DomainSdkError):
        register_domain_pack(receiver, "three", {**first, SEED: b"{}"})
    assert len(receiver.installed) == 2 * len(first) + len(other)

    with pytest.raises(DomainSdkError, match="missing registry file"):
        load_domain_pack(receiver, "unknown", "custom", edition)
    if with_wasm:
        receiver.installed[prefix + WASM] += b"x"
        with pytest.raises(DomainSdkError, match="digest mismatch"):
            load_domain_pack(receiver, "one", "custom", edition)
        del receiver.installed[prefix + WASM]
        with pytest.raises(DomainSdkError, match="missing registry file"):
            load_domain_pack(receiver, "one", "custom", edition)
    receiver.installed.update({prefix + name: data for name, data in first.items()})
    with pytest.raises(DomainSdkError, match="registry edition mismatch"):
        load_domain_pack(receiver, "one", "custom", edition)


def test_domain_pack_declared_indexes_roundtrip_and_rejection(source: Path) -> None:
    # Packs omitting declared_indexes remain valid and return an empty list.
    base_pack = build_domain_pack(source, COMMIT)
    assert declared_indexes_from_pack(base_pack) == []

    # Valid declared_indexes survive build + verify + extraction.
    specs = [
        {
            "index_id": "custom-semantic-v1",
            "kind": "Graph",
            "description": "Custom semantic incidence graph",
        },
        {
            "index_id": "custom-order-v1",
            "kind": "Ordered",
            "description": "Custom ordered sequence index",
        },
    ]
    _put(
        source,
        BINDING,
        {
            "format": "domain-binding/1",
            "domain": "custom",
            "edition": "sample",
            "ports": {name: {"status": "unsupported"} for name in PORT_NAMES},
            "conformance": "bindings/conformance/",
            "declared_indexes": specs,
        },
    )
    packed = build_domain_pack(source, COMMIT)
    assert declared_indexes_from_pack(packed) == specs

    # Invalid wildcard or duplicate index_id fails closed at build time.
    for bad in (
        [{"index_id": "custom-*", "kind": "Graph", "description": "Wildcard rejected"}],
        [{"index_id": "custom-a", "kind": "Unknown", "description": "Bad kind"}],
        [
            {"index_id": "custom-a", "kind": "Graph", "description": "First"},
            {"index_id": "custom-a", "kind": "Graph", "description": "Duplicate"},
        ],
    ):
        _put(
            source,
            BINDING,
            {
                "format": "domain-binding/1",
                "domain": "custom",
                "edition": "sample",
                "ports": {name: {"status": "unsupported"} for name in PORT_NAMES},
                "conformance": "bindings/conformance/",
                "declared_indexes": bad,
            },
        )
        with pytest.raises(DomainSdkError, match="declared_indexes"):
            build_domain_pack(source, COMMIT)
