"""strict_json_loads accepts at most 256 nested containers, whatever the interpreter.

The boundary depths are literals so they pin the contract independently of the
implementation constant.
"""

from __future__ import annotations

import importlib
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from test_contracts_and_ports import _binding, _write_vertical
from test_manifest_and_orientation import _build_synthetic_domain

import managed_ai_domain_sdk as sdk
from managed_ai_domain_sdk import DomainSdkError, ports, types
from managed_ai_domain_sdk.cli import main as cli_main
from managed_ai_domain_sdk.inquiry_codec import decode_wire
from managed_ai_domain_sdk.types import strict_json_loads

ACCEPTED = [255, 256]
REFUSED = [257, 512, 513, 1024, 5000]
REASON = "JSON nesting too deep"


def arrays(depth: int) -> str:
    return "[" * depth + "0" + "]" * depth


def objects(depth: int) -> str:
    return '{"k":' * depth + "0" + "}" * depth


def alternating(depth: int) -> str:
    opens = "".join("[" if level % 2 else '{"k":' for level in range(depth))
    closes = "".join("]" if level % 2 else "}" for level in reversed(range(depth)))
    return opens + "0" + closes


def empty_array_terminal(depth: int) -> str:
    return "[" * (depth - 1) + "[]" + "]" * (depth - 1)


def empty_object_terminal(depth: int) -> str:
    return '{"k":' * (depth - 1) + "{}" + "}" * (depth - 1)


def deepest_branch_off_first_path(depth: int) -> str:
    return '[0, {"a": [1]}, {"b": ' + arrays(depth - 2) + "}]"


SHAPES: list[Callable[[int], str]] = [
    arrays,
    objects,
    alternating,
    empty_array_terminal,
    empty_object_terminal,
    deepest_branch_off_first_path,
]


def as_text(doc: str) -> str:
    return doc


def as_bytes(doc: str) -> bytes:
    return doc.encode("utf-8")


ENCODINGS: list[Callable[[str], Any]] = [as_text, as_bytes]


def depth_of(value: Any) -> int:
    deepest, stack = 0, [(value, 1)]
    while stack:
        item, depth = stack.pop()
        if isinstance(item, dict | list):
            deepest = max(deepest, depth)
            children = item.values() if isinstance(item, dict) else item
            stack.extend((child, depth + 1) for child in children)
    return deepest


def refusal(label: str) -> str:
    return f"^{re.escape(label)}: {REASON}$"


@pytest.mark.parametrize("encode", ENCODINGS)
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("depth", ACCEPTED)
def test_otherwise_valid_nesting_up_to_256_is_accepted(
    depth: int, shape: Callable[[int], str], encode: Callable[[str], Any]
) -> None:
    parsed = strict_json_loads(encode(shape(depth)), require_object=False)
    assert depth_of(parsed) == depth


@pytest.mark.parametrize("encode", ENCODINGS)
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("depth", REFUSED)
def test_nesting_past_256_is_refused_with_the_labelled_reason(
    depth: int, shape: Callable[[int], str], encode: Callable[[str], Any]
) -> None:
    with pytest.raises(DomainSdkError, match=refusal("probe.json")):
        strict_json_loads(encode(shape(depth)), label="probe.json", require_object=False)


@pytest.mark.parametrize("shape", SHAPES)
def test_level_257_is_refused_by_the_fixed_bound_not_by_host_recursion(
    shape: Callable[[int], str],
) -> None:
    with pytest.raises(DomainSdkError, match=refusal("JSON")) as excinfo:
        strict_json_loads(shape(257), require_object=False)
    assert excinfo.value.__cause__ is None


def test_depth_is_enforced_before_the_root_shape_check() -> None:
    with pytest.raises(DomainSdkError, match=refusal("doc.json")):
        strict_json_loads(arrays(257), label="doc.json")
    with pytest.raises(DomainSdkError, match="doc.json: expected a top-level JSON object"):
        strict_json_loads(arrays(256), label="doc.json")
    with pytest.raises(DomainSdkError, match="doc.json: expected a top-level JSON object"):
        strict_json_loads("[]", label="doc.json")
    assert depth_of(strict_json_loads(objects(256))) == 256
    assert depth_of(strict_json_loads(alternating(256))) == 256
    for scalar, value in (("0", 0), ('"[{"', "[{"), ("null", None)):
        assert strict_json_loads(scalar, require_object=False) == value
        with pytest.raises(DomainSdkError, match="expected a top-level JSON object"):
            strict_json_loads(scalar)


def test_keys_strings_and_escaped_delimiters_do_not_add_levels() -> None:
    note = "[{" * 300 + '"' + "]" * 300 + "\\"

    def document(total_depth: int) -> str:
        key = json.dumps("[[{" + "\\")
        return "{" + key + ": " + json.dumps(note) + ', "nested": ' + arrays(total_depth - 1) + "}"

    accepted = strict_json_loads(document(256))
    assert accepted["[[{\\"] == note
    assert depth_of(accepted) == 256
    with pytest.raises(DomainSdkError, match=refusal("JSON")):
        strict_json_loads(document(257))


def test_wide_shallow_values_are_accepted() -> None:
    doc = strict_json_loads('{"rows": [' + ",".join(['{"a": [1, 2]}'] * 2000) + "]}")
    assert len(doc["rows"]) == 2000
    assert depth_of(doc) == 4


@pytest.mark.parametrize(
    ("leaf", "reason"),
    [
        ('{"a": 1, "a": 2}', "duplicate JSON key"),
        ("NaN", "non-finite JSON constant"),
        ("Infinity", "non-finite JSON constant"),
        ("-Infinity", "non-finite JSON constant"),
        ("1e400", "non-finite JSON number"),
        ("-1e400", "non-finite JSON number"),
        ("[1,]", "invalid JSON"),
    ],
)
def test_strict_refusals_keep_their_reasons_at_the_bound(leaf: str, reason: str) -> None:
    with pytest.raises(DomainSdkError, match=reason):
        strict_json_loads("[" * 255 + leaf + "]" * 255, require_object=False)


def test_invalid_utf8_keeps_its_reason_at_the_bound() -> None:
    with pytest.raises(DomainSdkError, match="invalid UTF-8"):
        strict_json_loads(b"[" * 255 + b'"\xff"' + b"]" * 255, require_object=False)


def test_wire_reader_refuses_depth_before_schema_validation() -> None:
    with pytest.raises(DomainSdkError, match=REASON):
        decode_wire("PerspectiveBasis", arrays(257).encode("utf-8"))
    with pytest.raises(DomainSdkError, match="expected object") as excinfo:
        decode_wire("PerspectiveBasis", arrays(256).encode("utf-8"))
    assert REASON not in str(excinfo.value)


def test_every_consumer_and_public_alias_shares_the_one_reader() -> None:
    reader = types.strict_json_loads
    assert sdk.strict_json_loads is reader
    for name in (
        "managed_ai_domain_sdk.adapters.profiling_sensor",
        "managed_ai_domain_sdk.attention",
        "managed_ai_domain_sdk.cli",
        "managed_ai_domain_sdk.inquiry_codec",
        "managed_ai_domain_sdk.manifest",
        "managed_ai_domain_sdk.ports.conformance",
        "managed_ai_domain_sdk.sensor_binding",
    ):
        assert importlib.import_module(name).strict_json_loads is reader, name


def _add_depth_probe(manifest: Path, total_depth: int) -> None:
    doc = json.loads(manifest.read_text(encoding="utf-8"))
    text = json.dumps(doc)[:-1] + ', "depth_probe": ' + arrays(total_depth - 1) + "}"
    manifest.write_text(text, encoding="utf-8")


def test_validate_domain_refuses_a_valid_manifest_only_for_an_excessive_value(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for total_depth, code in ((256, 0), (257, 2)):
        root = _build_synthetic_domain(tmp_path / str(total_depth))
        _add_depth_probe(root / "domain.json", total_depth)
        assert cli_main(["validate-domain", str(root)]) == code
        out, err = capsys.readouterr()
        if code == 0:
            assert json.loads(out)["passed"] is True
            assert err == ""
        else:
            assert out == ""
            assert err == f"error: domain.json: {REASON}\n"


def test_validate_binding_reports_the_depth_reason_for_an_excessive_manifest_value(
    tmp_path: Path,
) -> None:
    for total_depth, code in ((256, 0), (257, 1)):
        repo = tmp_path / str(total_depth)
        _write_vertical(repo, _binding())
        _add_depth_probe(repo / "domain.json", total_depth)
        out = repo.parent / f"report-{total_depth}.json"
        assert cli_main(["validate-binding", str(repo), "--out", str(out)]) == code
        report = json.loads(out.read_text(encoding="utf-8"))
        assert report == ports.validate_binding(repo)
        if code == 0:
            assert report["passed"] is True, report["errors"]
        else:
            assert report["passed"] is False
            assert f"domain.json: {REASON}" in report["errors"]
