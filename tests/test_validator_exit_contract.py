"""validate-domain and validate-binding keep their paired exit contract on identical inputs.

Exit 0 and 1 mean the evaluation completed. A fresh sealed report on stdout, and in --out,
says passed or failed. Exit 2 means a refusal: a diagnostic on stderr, no traceback, nothing
on stdout and nothing written to --out, so an earlier report stays as it was.

The commands differ in what they evaluate. validate-domain audits the selected domain
manifest, so a manifest it cannot use leaves no audit basis and is refused (2).
validate-binding evaluates the repository, so the same unusable manifest is a repository
defect it reports as a finding (1). Read failures, interpreter decoding limits and an output
path that cannot be written stop either command, because no fresh report can be delivered.

Each scenario runs both commands against the same repository bytes. A report is accepted only
if its digests match the input files hashed here. Each finding is traced, in order, to the file
that caused it and must not name the other file.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from test_contracts_and_ports import _binding, _write_vertical
from test_manifest_and_orientation import _build_synthetic_domain

from managed_ai_domain_sdk import (
    DomainSdkError,
    ports,
    sha256_bytes,
    strict_json_loads,
    validate_domain_manifest,
)
from managed_ai_domain_sdk.cli import main as cli_main

REPO_ROOT = Path(__file__).resolve().parents[1]
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) if os.name == "nt" else 0

DOMAIN, BINDING = "validate-domain", "validate-binding"
COMMANDS = (DOMAIN, BINDING)
SCHEMA = {DOMAIN: "domain-sdk-manifest-audit/1", BINDING: "domain-binding-conformance/1"}
EVALUATE: dict[str, Callable[[Path], dict[str, Any]]] = {
    DOMAIN: validate_domain_manifest,
    BINDING: ports.validate_binding,
}
STALE = b'{"passed": true, "stale": "earlier invocation"}\n'
BINDING_REL = "bindings/binding.json"
NOT_FOUND = f"{BINDING_REL} not found"

# The name each source goes by in a finding. A finding may name its own source or no file at
# all (some decoder reasons carry no file name). Naming the other source misattributes the
# defect. The root manifest name and the binding path are told apart because neither name
# contains the other.
SOURCE_NAMES = {"domain": "domain.json", "binding": "binding.json"}

# Per reason family: bad domain.json bytes, different bad binding bytes, and the family text.
# The two files never share a diagnostic, so every finding can be traced to its file.
MALFORMED = {
    "syntax": (b"{", b'{"b": ', "invalid JSON"),
    "utf8": (b"\xff", b'{"b": "\xfe"}', "invalid UTF-8"),
    "array_root": (b"[]", b"[0]", "expected a top-level JSON object"),
    "nesting": (b"[" * 5000 + b"0" + b"]" * 5000, b"[" * 300 + b"]" * 300, "JSON nesting too deep"),
    "duplicate_key": (b'{"d": 1, "d": 2}', b'{"b": 1, "b": 2}', "duplicate JSON key"),
    "overflow": (b'{"d": 1e400}', b'{"b": -1e400}', "non-finite JSON number"),
    "nan": (b'{"d": NaN}', b'{"b": Infinity}', "non-finite JSON constant"),
}


def _write_json(path: Path, doc: dict[str, Any]) -> None:
    path.write_bytes((json.dumps(doc, indent=2, sort_keys=True) + "\n").encode("utf-8"))


def _repository(root: Path, *, nested: bool = False) -> Path:
    """Both validators pass: the synthetic domain, named alpha, pins the vertical's binding."""
    _build_synthetic_domain(root, nested=nested)
    manifest = root / "domain" / "domain.json" if nested else root / "domain.json"
    domain = json.loads(manifest.read_text(encoding="utf-8"))
    _write_vertical(root, _binding(), pin=False)
    domain["id"] = "alpha"
    if nested:
        (root / "domain.json").unlink()
    else:
        domain["binding"] = {
            "path": BINDING_REL,
            "sha256": sha256_bytes((root / BINDING_REL).read_bytes()),
        }
    _write_json(manifest, domain)
    return root


def _pin_binding(root: Path, digest: str) -> None:
    domain = json.loads((root / "domain.json").read_text(encoding="utf-8"))
    domain["binding"] = {"path": BINDING_REL, "sha256": digest}
    _write_json(root / "domain.json", domain)


def _replace_binding(root: Path, raw: bytes) -> None:
    """Swap the binding bytes and re-pin them, so only the new bytes can be a finding."""
    (root / BINDING_REL).write_bytes(raw)
    _pin_binding(root, sha256_bytes(raw))


# ---------------------------------------------------------------------------
# Independent expectations: input digests, selection, pins and per-file diagnostics


def _file_sha256(path: Path) -> str | None:
    """Hash the bytes on disk with plain file I/O, apart from the SDK and any patched reader."""
    if not path.is_file():
        return None
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def _selected_manifest(repo: Path) -> str:
    return "domain.json" if (repo / "domain.json").is_file() else "domain/domain.json"


def _pins_binding(repo: Path) -> bool:
    manifest = repo / "domain.json"
    if not manifest.is_file():
        return False
    with open(manifest, "rb") as handle:
        raw = handle.read()
    try:
        doc = strict_json_loads(raw, label="domain.json")
    except (ValueError, RecursionError):
        return False
    pointer = doc.get("binding")
    return isinstance(pointer, dict) and isinstance(pointer.get("sha256"), str)


def _diagnostic(raw: bytes, label: str) -> str:
    """The strict decoder's own diagnostic for one file's bytes, apart from either validator."""
    with pytest.raises(DomainSdkError) as caught:
        strict_json_loads(raw, label=label)
    return str(caught.value)


def _seal_holds(report: dict[str, Any]) -> bool:
    body = {k: v for k, v in report.items() if k != "content_sha256"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return report["content_sha256"] == hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _inputs_hold(command: str, repo: Path, report: dict[str, Any]) -> None:
    """The report describes the bytes actually on disk, not just itself."""
    if command == DOMAIN:
        selected = _selected_manifest(repo)
        manifest = repo / selected
        assert report["manifest_relpath"] == selected
        assert report["domain_sha256"] == _file_sha256(manifest)
        assert report["catalogue_sha256"] == _file_sha256(manifest.parent / "catalogue.json")
    else:
        assert report["binding_path"] == BINDING_REL
        assert report["binding_sha256"] == _file_sha256(repo / BINDING_REL)
        assert report["pinned_by_domain_json"] is _pins_binding(repo)


Outcome = tuple[int, str, str]


def _check(command: str, repo: Path, out: Path, outcome: Outcome, expected: int) -> Any:
    """Assert one invocation kept the contract; return its report when it completed."""
    code, stdout, stderr = outcome
    assert code == expected, (command, code, stderr)
    assert "Traceback" not in stderr
    if code == 2:
        assert stdout == ""
        assert stderr.strip()
        assert out.read_bytes() == STALE
        return None
    assert stderr == ""
    assert out.read_bytes().decode("utf-8") == stdout
    report: dict[str, Any] = json.loads(stdout)
    assert report["schema"] == SCHEMA[command]
    assert report["passed"] is (code == 0)
    assert bool(report["errors"]) is (code == 1)
    assert _seal_holds(report)
    _inputs_hold(command, repo, report)
    assert report == EVALUATE[command](repo)
    return report


def _pair(
    repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], codes: tuple[int, int]
) -> dict[str, tuple[Outcome, Any]]:
    seen = {}
    for command, expected in zip(COMMANDS, codes, strict=True):
        out = tmp_path / f"{command}.json"
        out.write_bytes(STALE)
        code = cli_main([command, str(repo), "--out", str(out)])
        stdout, stderr = capsys.readouterr()
        outcome = (code, stdout, stderr)
        seen[command] = (outcome, _check(command, repo, out, outcome, expected))
    return seen


def _same_reason(seen: dict[str, tuple[Outcome, Any]]) -> None:
    """For the same domain bytes, the audit's refusal gives the binding check's first finding."""
    assert seen[BINDING][1]["errors"][0] in seen[DOMAIN][0][2]


def _attributed(report: Any, *expected: tuple[str, str]) -> None:
    """Findings appear in order, one per (source, text) pair.

    Each finding contains its own text and none of the others, and names no source but its
    own. An unlabeled reason or one carrying its own file name is accepted.
    """
    texts = [text for _, text in expected]
    for i, own in enumerate(texts):
        for other in texts[i + 1 :]:
            assert own not in other and other not in own, (own, other)
    errors = report["errors"]
    assert len(errors) == len(expected), errors
    for error, (source, own) in zip(errors, expected, strict=True):
        assert own in error, (own, error)
        assert not any(other in error for other in texts if other != own), (error, texts)
        foreign = [name for key, name in SOURCE_NAMES.items() if key != source and name in error]
        assert not foreign, (error, source, foreign)


def _mentions(report: Any, *fragments: str) -> None:
    """One finding containing every fragment, for a finding that relates both files."""
    errors = report["errors"]
    assert len(errors) == 1, errors
    assert all(fragment in errors[0] for fragment in fragments), (fragments, errors)


# ---------------------------------------------------------------------------
# Completed evaluations, missing inputs and undeliverable reports


def test_a_repository_passing_both_validators_exits_0_and_0(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    seen = _pair(_repository(tmp_path / "repo"), tmp_path, capsys, (0, 0))
    assert seen[BINDING][1]["pinned_by_domain_json"] is True


def test_a_missing_repository_leaves_nothing_to_evaluate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _pair(tmp_path / "absent", tmp_path, capsys, (2, 2))


def test_a_refusal_creates_no_output_file_or_directory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for command in COMMANDS:
        out = tmp_path / f"never-{command}" / "report.json"
        assert cli_main([command, str(tmp_path / "absent"), "--out", str(out)]) == 2
        assert capsys.readouterr().out == ""
        assert not out.parent.exists()


@pytest.mark.parametrize("with_findings", [False, True])
def test_a_report_that_cannot_be_written_is_refused_not_reported(
    with_findings: bool, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _repository(tmp_path / "repo")
    if with_findings:
        entry = repo / "docs" / "entry.md"
        entry.write_bytes(entry.read_bytes().replace(b"ingest", b"INGEST"))
        (repo / BINDING_REL).unlink()
    for command in COMMANDS:
        out = tmp_path / f"directory-{command}"
        out.mkdir()
        (out / "kept.json").write_bytes(STALE)
        assert cli_main([command, str(repo), "--out", str(out)]) == 2
        stdout, stderr = capsys.readouterr()
        assert stdout == ""
        assert stderr.strip()
        assert "Traceback" not in stderr
        assert [p.name for p in out.iterdir()] == ["kept.json"]
        assert (out / "kept.json").read_bytes() == STALE


def test_an_empty_directory_has_no_audit_basis_but_a_reportable_missing_binding(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = tmp_path / "empty"
    repo.mkdir()
    seen = _pair(repo, tmp_path, capsys, (2, 1))
    _attributed(seen[BINDING][1], ("binding", NOT_FOUND))


def test_a_missing_binding_is_a_finding_and_leaves_the_audit_passing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _repository(tmp_path / "repo")
    (repo / BINDING_REL).unlink()
    seen = _pair(repo, tmp_path, capsys, (0, 1))
    _attributed(seen[BINDING][1], ("binding", NOT_FOUND))


def test_a_binding_without_a_declared_port_is_a_finding(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _repository(tmp_path / "repo")
    binding = _binding()
    del binding["ports"]["evidence"]
    _replace_binding(repo, json.dumps(binding, indent=2).encode("utf-8"))
    seen = _pair(repo, tmp_path, capsys, (0, 1))
    _attributed(seen[BINDING][1], ("binding", "ports.evidence"))


def test_a_missing_port_entry_file_is_a_finding(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _repository(tmp_path / "repo")
    (repo / "bindings" / "evidence.py").unlink()
    seen = _pair(repo, tmp_path, capsys, (0, 1))
    _attributed(seen[BINDING][1], ("binding", "bindings/evidence.py"))


def test_an_unknown_binding_field_is_a_finding(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _repository(tmp_path / "repo")
    binding = _binding()
    binding["extra"] = 0
    _replace_binding(repo, json.dumps(binding, indent=2).encode("utf-8"))
    seen = _pair(repo, tmp_path, capsys, (0, 1))
    _attributed(seen[BINDING][1], ("binding", "'extra'"))


def test_a_pin_that_does_not_match_the_binding_is_a_finding_naming_both_digests(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _repository(tmp_path / "repo")
    _pin_binding(repo, "0" * 64)
    seen = _pair(repo, tmp_path, capsys, (0, 1))
    actual = _file_sha256(repo / BINDING_REL)
    assert actual is not None
    _mentions(seen[BINDING][1], "0" * 64, actual)


def test_a_changed_catalogue_source_is_an_audit_finding_and_leaves_the_binding_passing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _repository(tmp_path / "repo")
    entry = repo / "docs" / "entry.md"
    entry.write_bytes(entry.read_bytes().replace(b"ingest", b"INGEST"))
    seen = _pair(repo, tmp_path, capsys, (1, 0))
    _attributed(seen[DOMAIN][1], ("domain", "entry.md"))
    assert "sha256 mismatch" in seen[DOMAIN][1]["errors"][0]


# ---------------------------------------------------------------------------
# Root selection: root domain.json first; only the audit falls back to domain/domain.json


def test_an_absent_domain_manifest_leaves_no_audit_basis_and_no_binding_finding(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _repository(tmp_path / "repo")
    (repo / "domain.json").unlink()
    seen = _pair(repo, tmp_path, capsys, (2, 0))
    assert seen[BINDING][1]["pinned_by_domain_json"] is False


def test_a_valid_nested_manifest_is_the_audit_basis(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    seen = _pair(_repository(tmp_path / "repo", nested=True), tmp_path, capsys, (0, 0))
    assert seen[DOMAIN][1]["manifest_relpath"] == "domain/domain.json"
    assert seen[BINDING][1]["pinned_by_domain_json"] is False


def test_a_malformed_nested_manifest_is_refused_by_the_audit_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raw, _, _ = MALFORMED["syntax"]
    repo = _repository(tmp_path / "repo", nested=True)
    (repo / "domain" / "domain.json").write_bytes(raw)
    seen = _pair(repo, tmp_path, capsys, (2, 0))
    assert _diagnostic(raw, "domain.json") in seen[DOMAIN][0][2]


def test_a_malformed_root_manifest_is_selected_before_a_valid_nested_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raw, _, _ = MALFORMED["syntax"]
    repo = _repository(tmp_path / "repo", nested=True)
    (repo / "domain.json").write_bytes(raw)
    seen = _pair(repo, tmp_path, capsys, (2, 1))
    reason = _diagnostic(raw, "domain.json")
    assert reason in seen[DOMAIN][0][2]
    _attributed(seen[BINDING][1], ("domain", reason))
    _same_reason(seen)


# ---------------------------------------------------------------------------
# Malformed manifests: identical repository bytes for both commands


@pytest.mark.parametrize("variant", sorted(MALFORMED))
def test_a_malformed_binding_is_a_finding_even_when_its_pin_matches(
    variant: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, raw, family = MALFORMED[variant]
    repo = _repository(tmp_path / "repo")
    _replace_binding(repo, raw)
    seen = _pair(repo, tmp_path, capsys, (0, 1))
    reason = _diagnostic(raw, BINDING_REL)
    assert family in reason
    _attributed(seen[BINDING][1], ("binding", reason))


@pytest.mark.parametrize("variant", sorted(MALFORMED))
def test_a_malformed_domain_is_refused_by_the_audit_and_reported_by_the_binding_check(
    variant: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raw, _, family = MALFORMED[variant]
    repo = _repository(tmp_path / "repo")
    (repo / "domain.json").write_bytes(raw)
    seen = _pair(repo, tmp_path, capsys, (2, 1))
    reason = _diagnostic(raw, "domain.json")
    assert family in reason
    assert reason in seen[DOMAIN][0][2]
    _attributed(seen[BINDING][1], ("domain", reason))
    _same_reason(seen)


@pytest.mark.parametrize("variant", sorted(MALFORMED))
def test_both_malformed_manifests_give_one_refusal_and_two_attributed_findings(
    variant: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    domain_raw, binding_raw, family = MALFORMED[variant]
    repo = _repository(tmp_path / "repo")
    (repo / BINDING_REL).write_bytes(binding_raw)
    (repo / "domain.json").write_bytes(domain_raw)
    seen = _pair(repo, tmp_path, capsys, (2, 1))
    domain_reason = _diagnostic(domain_raw, "domain.json")
    binding_reason = _diagnostic(binding_raw, BINDING_REL)
    assert family in domain_reason and family in binding_reason
    assert domain_reason in seen[DOMAIN][0][2]
    assert binding_reason not in seen[DOMAIN][0][2]
    _attributed(seen[BINDING][1], ("domain", domain_reason), ("binding", binding_reason))
    _same_reason(seen)


@pytest.mark.parametrize("variant", sorted(MALFORMED))
def test_a_malformed_domain_and_an_absent_binding_give_two_attributed_findings(
    variant: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raw, _, _ = MALFORMED[variant]
    repo = _repository(tmp_path / "repo")
    (repo / BINDING_REL).unlink()
    (repo / "domain.json").write_bytes(raw)
    seen = _pair(repo, tmp_path, capsys, (2, 1))
    _attributed(
        seen[BINDING][1], ("domain", _diagnostic(raw, "domain.json")), ("binding", NOT_FOUND)
    )
    _same_reason(seen)


@pytest.mark.parametrize(("total_depth", "codes"), [(256, (0, 0)), (257, (2, 1)), (5000, (2, 1))])
def test_an_otherwise_valid_domain_is_unusable_only_past_256_levels(
    total_depth: int, codes: tuple[int, int], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _repository(tmp_path / "repo")
    manifest = repo / "domain.json"
    probe = "[" * (total_depth - 1) + "0" + "]" * (total_depth - 1)
    text = manifest.read_text(encoding="utf-8").rstrip()
    manifest.write_text(text[:-1] + ', "depth_probe": ' + probe + "}\n", encoding="utf-8")
    seen = _pair(repo, tmp_path, capsys, codes)
    if codes == (2, 1):
        reason = _diagnostic(manifest.read_bytes(), "domain.json")
        assert "JSON nesting too deep" in reason
        _attributed(seen[BINDING][1], ("domain", reason))
        _same_reason(seen)


# ---------------------------------------------------------------------------
# Read failures stop the evaluation, even after an earlier finding


def _fail_reading(monkeypatch: pytest.MonkeyPatch, *targets: Path) -> None:
    real = Path.read_bytes
    blocked = {target.resolve() for target in targets}

    def read_bytes(self: Path) -> bytes:
        if self.resolve() in blocked:
            raise PermissionError(13, "simulated read failure", str(self))
        return real(self)

    monkeypatch.setattr(Path, "read_bytes", read_bytes)


def test_a_domain_read_failure_stops_both(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repository(tmp_path / "repo")
    _fail_reading(monkeypatch, repo / "domain.json")
    _pair(repo, tmp_path, capsys, (2, 2))


def test_a_binding_read_failure_stops_only_the_binding_check(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repository(tmp_path / "repo")
    _fail_reading(monkeypatch, repo / BINDING_REL)
    _pair(repo, tmp_path, capsys, (0, 2))


def test_an_earlier_finding_does_not_turn_a_later_read_failure_into_a_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repository(tmp_path / "repo")
    (repo / "domain.json").write_bytes(MALFORMED["syntax"][0])
    _fail_reading(monkeypatch, repo / BINDING_REL)
    _pair(repo, tmp_path, capsys, (2, 2))


# ---------------------------------------------------------------------------
# Module entry point. The child's integer conversion limit is configured here, so the limit
# control does not depend on the interpreter's default.

LONG_INTEGER = b'{"x": ' + b"1" * 5000 + b"}"


def _module_shapes(tmp_path: Path) -> dict[str, tuple[Path, tuple[int, int]]]:
    passing = _repository(tmp_path / "passing")
    bad_domain = _repository(tmp_path / "bad-domain")
    (bad_domain / "domain.json").write_bytes(MALFORMED["syntax"][0])
    long_domain = _repository(tmp_path / "long-domain")
    (long_domain / "domain.json").write_bytes(LONG_INTEGER)
    long_binding = _repository(tmp_path / "long-binding")
    _replace_binding(long_binding, LONG_INTEGER)
    return {
        "passing": (passing, (0, 0)),
        "malformed_domain": (bad_domain, (2, 1)),
        "domain_over_integer_limit": (long_domain, (2, 2)),
        "binding_over_integer_limit": (long_binding, (0, 2)),
    }


def _run_module(command: str, repo: Path, out: Path) -> Outcome:
    out.write_bytes(STALE)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONINTMAXSTRDIGITS"}
    env.update({"PYTHONPATH": str(REPO_ROOT / "src"), "PYTHONUTF8": "1"})
    result = subprocess.run(
        [sys.executable, "-B", "-X", "int_max_str_digits=4300", "-m", "managed_ai_domain_sdk"]
        + [command, str(repo), "--out", str(out)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        env=env,
        creationflags=CREATE_NO_WINDOW,
        timeout=120,
    )
    return result.returncode, result.stdout, result.stderr


@pytest.mark.parametrize(
    "shape",
    ["passing", "malformed_domain", "domain_over_integer_limit", "binding_over_integer_limit"],
)
def test_the_module_entry_point_keeps_the_paired_contract(shape: str, tmp_path: Path) -> None:
    repo, codes = _module_shapes(tmp_path)[shape]
    for command, expected in zip(COMMANDS, codes, strict=True):
        out = tmp_path / f"{shape}-{command}.json"
        _check(command, repo, out, _run_module(command, repo, out), expected)
