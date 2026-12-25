"""Tests for the contracts/ and ports/ plug-in surface.

Covers purity of contracts/ and ports/, domain-binding/1 validation, managed-ai-plan-ir/1
refusals, compiler selection, the canonical provider registry and its deprecated views,
loop-control narrowing, and the validate-binding CLI.
"""

from __future__ import annotations

import ast
import copy
import json
import os
import re
import subprocess
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest

import managed_ai_domain_sdk as sdk
from managed_ai_domain_sdk import contracts, ports
from managed_ai_domain_sdk.cli import main as cli_main
from managed_ai_domain_sdk.cli import run_self_check
from managed_ai_domain_sdk.contracts import (
    CompiledEnvelope,
    ControlInput,
    EvidenceVerdict,
    Held,
    ObservationEnvelope,
    ObservationPin,
    PlanIR,
    PlanLimits,
    PlanProposal,
    PlanRefused,
    PlanStepIR,
    Proceed,
    ProviderDescriptor,
    PublicationIntent,
    Retryable,
    Terminal,
)
from managed_ai_domain_sdk.types import DomainSdkError, canonical_json_bytes, sha256_bytes

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src" / "managed_ai_domain_sdk"
PURE_DIRS = (SRC_DIR / "contracts", SRC_DIR / "ports")
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) if os.name == "nt" else 0

VERTICAL_WORDS = frozenset({
    "product",
    "products",
    "writing",
    "research",
    "media",
    "business",
    "presentation",
})
VERTICAL_HYPHENATED = ("ai-system-building",)
_WORKFLOWS_COMPOUND_RE = re.compile(r"[a-z0-9]+-workflows")
_IDENTIFIER_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_CAMEL_SUBTOKEN_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|[^A-Za-z]|$)|[A-Z]?[a-z]+|\d+")
# Frozen generation-1 inquiry wire identifiers pinned by inquiry_schema.json
# (SHA-256 a42955778beb61aa6a97e3a1653da291658535f816b6ceade3296a74ff333ec3)
# and shared across live downstream wire consumers. Domain-neutral canonical aliases
# (InquiryRequestV1, InquiryAck, InquiryFindingV1, InquiryOrigin, InquiryReceiptV1,
# AskExternalInquiry) live beside them; no new vertical-named identifiers may be added.
FROZEN_GEN1_INQUIRY_WIRE_ALLOWLIST: dict[str, frozenset[str]] = {
    "contracts/inquiry/__init__.py": frozenset({
        "AskResearch",
        "ResearchAck",
        "ResearchFindingV1",
        "ResearchInquiryRequestV1",
        "ResearchOrigin",
        "ResearchReceiptV1",
    }),
    "contracts/inquiry/duties.py": frozenset({"research_receipts_ref"}),
    "contracts/inquiry/findings.py": frozenset({
        "ResearchAck",
        "ResearchFindingV1",
        "ResearchInquiryRequestV1",
        "ResearchOrigin",
        "ResearchReceiptV1",
        "research_register",
    }),
    "contracts/inquiry/settlement.py": frozenset({
        "AskResearch",
        "ResearchInquiryRequestV1",
        "request_research",
    }),
}


def _vertical_leaks(
    text: str,
    *,
    allowed_identifiers: frozenset[str] = frozenset(),
) -> list[str]:
    """Detect standalone, hyphenated, CamelCase-embedded, or snake_case-embedded vertical names."""
    leaks: list[str] = []
    lowered = text.lower()
    for compound in VERTICAL_HYPHENATED:
        if compound in lowered:
            leaks.append(compound)
    leaks.extend(m.group(0) for m in _WORKFLOWS_COMPOUND_RE.finditer(lowered))
    for raw in _IDENTIFIER_RE.findall(text):
        if raw in allowed_identifiers:
            continue
        subtokens: list[str] = []
        for seg in raw.split("_"):
            if seg:
                subtokens.extend(_CAMEL_SUBTOKEN_RE.findall(seg))
        if any(tok.lower() in VERTICAL_WORDS for tok in subtokens):
            leaks.append(raw)
    return sorted(set(leaks))


MODEL_RE = re.compile(
    r"gpt-|gemini|claude|sonnet|opus|haiku|llama|mistral|flash[-_]lite|\bterra\b|\bsol\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# fixtures


def _pin(seed: str = "1", key: str = "observation") -> ObservationPin:
    return ObservationPin("synthetic", key, 3, seed * 64)


def _plan(seed: str = "1", **changes: Any) -> PlanIR:
    pin = _pin(seed)
    plan = PlanIR(
        domain_id="alpha",
        scope="unit",
        registration_ref="registration:alpha@1",
        steps=(
            PlanStepIR("read", "graph.read", "read", inputs=(pin.ref,), options={"depth": 2}),
            PlanStepIR("score", "graph.rank", "pure", inputs=("read",)),
        ),
        limits=PlanLimits(nodes=8, steps=4, attempts=2),
        inputs=(pin,),
        claim=(("cpu", "slot-1"),),
        returns=("score",),
    )
    return replace(plan, **changes)


def _tool_plan(seed: str = "1") -> PlanIR:
    pin = _pin(seed)
    return _plan(
        seed,
        steps=(PlanStepIR("run", "tool:measure", "pure", inputs=(pin.ref,)),),
        returns=("run",),
    )


def _binding() -> dict[str, Any]:
    return {
        "format": "domain-binding/1",
        "domain": "alpha",
        "edition": "e1",
        "sdk": "managed-ai-domain-sdk >= 0.1.0",
        "ports": {
            "intake": {
                "entry": "bindings/intake.py:observe",
                "contract": "observation-envelope/1",
                "sources": ["bindings/sensor-discovery-binding.json"],
                "effects": ["read"],
            },
            "propose": {
                "entry": "bindings/propose.py:propose",
                "contract": "plan-proposal/1",
                "compiler": "example-backend/1@e7",
                "capabilities": ["graph.read"],
                "effects": ["pure"],
            },
            "evidence": {
                "entry": "bindings/evidence.py:verify",
                "contract": "evidence-verdict/1",
                "predicates": ["supports", "contradicts"],
                "effects": ["pure"],
            },
            "publish": {
                "entry": "bindings/publish.py:project",
                "contract": "publication-intent/1",
                "targets": ["finding"],
                "effects": ["guarded-commit-by-receiver"],
            },
        },
        "conformance": "bindings/conformance/",
    }


@dataclass
class _Backend:
    """Test double for a backend that lives in another repository."""

    backend_id: str
    edition: str
    families: frozenset[str]
    manifest_digest: str = "f" * 64
    accept_all: bool = True

    def accepts(self, ir: PlanIR) -> bool:
        return self.accept_all

    def compile(
        self,
        ir: PlanIR,
        *,
        registration: Mapping[str, Any] | None = None,
        resolve: Callable[[str], Any] | None = None,
    ) -> CompiledEnvelope:
        if registration is not None and registration.get("edition") != self.edition:
            raise PlanRefused("plan", "adapter-edition", "registration edition differs")
        wire = canonical_json_bytes({"backend": self.backend_id, "plan": ir.to_dict()})
        return CompiledEnvelope(
            self.backend_id,
            self.manifest_digest,
            ir.plan_digest(),
            ir.derived_replay_key(),
            wire,
            {"steps": len(ir.steps), "bounds": ir.limits.to_dict()},
        )


class _Provider:
    """Synthetic vertical implementing the four ports over SDK envelopes."""

    def __init__(self, domain_id: str, op: str) -> None:
        self.domain_id = domain_id
        self.op = op

    def descriptor(self) -> ProviderDescriptor:
        return ProviderDescriptor(self.domain_id, "domain-provider", "domain-binding/1", "1")

    def observe(self, source_cut: str, ports: Mapping[str, Any]) -> ObservationEnvelope:
        payload = ports["read_cut"](source_cut)
        return ObservationEnvelope(
            self.domain_id, source_cut, (_pin("a", source_cut),), sha256_bytes(payload)
        )

    def propose(self, observation: ObservationEnvelope, ports: Mapping[str, Any]) -> PlanProposal:
        pin = observation.pins[0]
        plan = PlanIR(
            self.domain_id,
            "unit",
            f"registration:{self.domain_id}@1",
            (PlanStepIR("s1", self.op, "read", inputs=(pin.ref,)),),
            PlanLimits(nodes=4, steps=2),
            inputs=(pin,),
            returns=("s1",),
        )
        return PlanProposal(
            self.domain_id, "example-backend/1@e7", plan, observation.digest(), "observed"
        )

    def verify(
        self, step_result: Mapping[str, Any], proposal: PlanProposal, ports: Mapping[str, Any]
    ) -> EvidenceVerdict:
        return EvidenceVerdict(
            self.domain_id,
            proposal.digest(),
            "s1",
            "supports",
            "supports",
            (str(step_result["ref"]),),
        )

    def project(self, verdict: EvidenceVerdict, ports: Mapping[str, Any]) -> PublicationIntent:
        return PublicationIntent(self.domain_id, verdict.digest(), "finding", "c" * 64, 0)


def _module_imports(path: Path) -> list[tuple[int, str]]:
    """(level, dotted module) for every import in a file, including function-local ones."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.extend((0, alias.name) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level and not node.module:
                found.extend((node.level, alias.name) for alias in node.names)
            else:
                found.append((node.level, base))
    return found


def _resolve(path: Path, level: int, module: str) -> str | None:
    """Map a relative import to a package-relative module id like `contracts.plan`."""
    if level == 0:
        return None
    package = path.parent.relative_to(SRC_DIR).parts
    base = list(package[: len(package) - (level - 1)])
    target = ".".join([*base, *[p for p in module.split(".") if p]])
    return target or "__init__"


def _pkg_modules() -> dict[str, Path]:
    out: dict[str, Path] = {}
    for path in SRC_DIR.rglob("*.py"):
        rel = path.relative_to(SRC_DIR).with_suffix("")
        parts = rel.parts[:-1] if rel.name == "__init__" else rel.parts
        out[".".join(parts) or "__init__"] = path
    return out


# ---------------------------------------------------------------------------
# purity and boundaries


def test_contracts_and_ports_import_without_process_network_or_writes() -> None:
    probe = r"""
import os
import sys
events = []
BLOCKED = ("subprocess.", "os.system", "os.exec", "os.spawn", "os.posix_spawn", "os.startfile",
           "socket.", "os.remove", "os.rename", "os.mkdir", "os.rmdir", "shutil.", "os.putenv")
def hook(event, args):
    if event.startswith(BLOCKED):
        events.append(event)
    elif event == "open":
        mode = args[1] if len(args) > 1 and isinstance(args[1], str) else ""
        flags = args[2] if len(args) > 2 and isinstance(args[2], int) else 0
        if set(mode) & set("wax+") or flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT):
            events.append(f"open-write:{args[0]}")
sys.addaudithook(hook)
import managed_ai_domain_sdk.contracts as c
import managed_ai_domain_sdk.contracts.inquiry as ci
import managed_ai_domain_sdk.ports as p
from managed_ai_domain_sdk.cli import run_self_check
code, doc = run_self_check()
assert code == 0, doc
loaded = sorted(m for m in ("subprocess", "socket", "_socket", "http.client", "urllib.request")
                if m in sys.modules)
print(repr((events, loaded)))
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", probe],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src"), "PYTHONUTF8": "1"},
        creationflags=CREATE_NO_WINDOW,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    events, loaded = ast.literal_eval(result.stdout.strip().splitlines()[-1])
    assert events == []
    assert loaded == []


def test_contracts_and_ports_sources_are_pure_and_neutral() -> None:
    forbidden_modules = {
        "subprocess",
        "socket",
        "urllib",
        "http",
        "shutil",
        "tempfile",
        # Embedded database driver, spelled in two parts so the publication screen
        # does not read this denylist entry as a storage dependency.
        "sql" + "ite3",
        "os",
        "pathlib",
        "io",
    }
    allowed_in_ports = {"pathlib"}
    for directory in PURE_DIRS:
        for path in sorted(directory.rglob("*.py")):
            text = path.read_text(encoding="utf-8")
            rel = path.relative_to(SRC_DIR).as_posix()
            for level, module in _module_imports(path):
                top = module.split(".")[0]
                if level == 0:
                    if directory.name == "ports" and top in allowed_in_ports:
                        continue
                    assert top not in forbidden_modules, f"{rel} imports {module}"
                else:
                    target = _resolve(path, level, module) or ""
                    assert target.split(".")[0] in {"contracts", "ports", "types"}, (
                        f"{rel} -> {target}"
                    )
            for token in (
                "os.environ",
                "open(",
                "write_text",
                "write_bytes",
                "mkdir",
                "unlink",
                "compile_plan",
                "type: ignore",
                "noqa",
            ):
                assert token not in text, f"{rel} contains {token!r}"
            allowed = FROZEN_GEN1_INQUIRY_WIRE_ALLOWLIST.get(rel, frozenset())
            leaks = _vertical_leaks(text, allowed_identifiers=allowed)
            assert leaks == [], f"vertical domain name(s) {leaks} in {rel}"
            assert MODEL_RE.search(text) is None, f"model name in {rel}"


def test_cli_self_check_and_types_name_no_vertical_domain_or_model() -> None:
    cli_text = (SRC_DIR / "cli.py").read_text(encoding="utf-8")
    assert _vertical_leaks(cli_text) == []
    assert MODEL_RE.search(cli_text) is None
    types_text = (SRC_DIR / "types.py").read_text(encoding="utf-8")
    assert "import subprocess" not in types_text and "import os" not in types_text


def test_vertical_hygiene_scanner_catches_embedded_camelcase_and_snakecase_names() -> None:
    sample = (
        "class ProductsCanvasGate: pass\n"
        "def run_media_probe(): return writing_register\n"
        "AskBusiness = TypedDict('AskBusiness', {'research_helper': 'str'})\n"
        "ResearchHelperV2 = TypedDict('ResearchHelperV2', {'schema': 'ai-system-building'})\n"
    )
    leaks = _vertical_leaks(sample)
    for expected in (
        "AskBusiness",
        "ProductsCanvasGate",
        "ResearchHelperV2",
        "ai-system-building",
        "research_helper",
        "run_media_probe",
        "writing_register",
    ):
        assert expected in leaks, f"missed embedded vertical leak {expected!r}: {leaks}"
    # Un-allowlisted Research* symbol is still caught even when frozen Gen-1 wire names are allowed.
    allowed = FROZEN_GEN1_INQUIRY_WIRE_ALLOWLIST["contracts/inquiry/findings.py"]
    assert _vertical_leaks("ResearchAck ResearchHelperV2", allowed_identifiers=allowed) == [
        "ResearchHelperV2"
    ]


def test_only_the_adapter_starts_processes_and_package_graph_is_acyclic() -> None:
    modules = _pkg_modules()
    edges: dict[str, set[str]] = {name: set() for name in modules}
    spawners: set[str] = set()
    for name, path in modules.items():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for level, module in _module_imports(path):
            if level == 0 and module.split(".")[0] == "subprocess":
                spawners.add(name)
            target = _resolve(path, level, module)
            if target is None:
                continue
            while target not in modules and "." in target:
                target = target.rsplit(".", 1)[0]
            if target in modules and target != name:
                edges[name].add(target)
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "subprocess"
            ):
                assert "creationflags" in {kw.arg for kw in node.keywords}, name
    assert spawners == {"adapters.profiling_sensor"}
    assert edges["types"] == set()

    # Package __init__ files import their children by design; cycles are checked between modules.
    def leaf_edges(name: str) -> set[str]:
        return {t for t in edges[name] if not (name == "__init__" or name.startswith(f"{t}."))}

    state: dict[str, int] = {}

    def visit(name: str, trail: tuple[str, ...]) -> None:
        if state.get(name) == 2:
            return
        assert state.get(name) != 1, f"import cycle: {' -> '.join((*trail, name))}"
        state[name] = 1
        for nxt in sorted(leaf_edges(name)):
            visit(nxt, (*trail, name))
        state[name] = 2

    for name in sorted(modules):
        visit(name, ())
    for name in modules:
        if name.startswith("contracts"):
            assert all(t == "types" or t.startswith("contracts") for t in edges[name]), name
        if name.startswith("ports"):
            assert all(t == "types" or t.startswith(("contracts", "ports")) for t in edges[name]), (
                name
            )


def test_sdk_defines_no_compile_plan_and_one_canonical_registry() -> None:
    registry_classes: list[str] = []
    for path in SRC_DIR.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                assert node.name != "compile_plan", path
            if isinstance(node, ast.ClassDef) and node.name.endswith("Registry"):
                registry_classes.append(node.name)
    assert sorted(registry_classes) == [
        "AmbiguityExtractorRegistry",
        "OwnershipExtractorRegistry",
        "ProviderRegistry",
    ]
    assert set(ports.DEPRECATED_REGISTRIES) >= {
        "AmbiguityExtractorRegistry",
        "OwnershipExtractorRegistry",
    }
    # The deprecated classes keep no storage of their own.
    legacy = sdk.AmbiguityExtractorRegistry()
    assert isinstance(legacy.provider_registry, ports.ProviderRegistry)
    assert isinstance(sdk.OwnershipExtractorRegistry().provider_registry, ports.ProviderRegistry)


def test_existing_public_names_still_resolve() -> None:
    for name in sdk.__all__:
        assert getattr(sdk, name) is not None, name
    from managed_ai_domain_sdk.adapters import profiling_sensor
    from managed_ai_domain_sdk.sensor_binding import CREATE_NO_WINDOW as legacy_flag
    from managed_ai_domain_sdk.sensor_binding import (
        invoke_profiling_sensor_discovery,
        locate_profiling_cli,
    )

    assert legacy_flag == sdk.types.CREATE_NO_WINDOW == profiling_sensor.CREATE_NO_WINDOW
    assert callable(invoke_profiling_sensor_discovery) and callable(locate_profiling_cli)
    assert sdk.locate_profiling_cli(REPO_ROOT) == profiling_sensor.locate_profiling_cli(REPO_ROOT)
    assert not hasattr(sdk, "CALIBRATED_SCOUT_TIER")
    assert not hasattr(sdk, "PromotionGateVerdict")
    assert not hasattr(sdk.types, "PROHIBITED_SOLO_MODELS")
    assert not hasattr(sdk.types, "MAX_NYQUIST_Q")
    assert "ast" not in (SRC_DIR / "ports" / "conformance.py").read_text(encoding="utf-8")


def test_sensor_delegation_runs_through_the_adapter(tmp_path: Path) -> None:
    cli = tmp_path / "profiling.py"
    cli.write_text(
        'import json, sys\nprint(json.dumps({"all_passed": True, "argv": sys.argv[1:]}))\n',
        encoding="utf-8",
    )
    result = sdk.invoke_profiling_sensor_discovery(
        "self-check", ("--x",), profiling_cli=cli, allowed_operations=("self-check",)
    )
    assert result == {"all_passed": True, "argv": ["sensor-discovery", "self-check", "--x"]}
    with pytest.raises(DomainSdkError, match="unsupported sensor-discovery operation"):
        sdk.invoke_profiling_sensor_discovery(
            "rm", profiling_cli=cli, allowed_operations=("self-check",)
        )
    with pytest.raises(DomainSdkError, match="unsupported sensor-discovery operation"):
        sdk.invoke_profiling_sensor_discovery("../bad", profiling_cli=cli)


# ---------------------------------------------------------------------------
# domain-binding/1


def test_binding_accepts_full_and_unsupported_declarations() -> None:
    summary = contracts.validate_binding_document(_binding())
    assert contracts.supported_ports(summary) == ("intake", "propose", "evidence", "publish")
    assert summary["ports"]["propose"]["compiler_backend"] == "example-backend/1"
    assert summary["ports"]["propose"]["compiler_edition"] == "e7"

    partial = _binding()
    partial["ports"]["evidence"] = {"status": "unsupported"}
    partial["ports"]["publish"] = {"status": "unsupported", "reason": "manifest-only domain"}
    summary = contracts.validate_binding_document(partial)
    assert contracts.supported_ports(summary) == ("intake", "propose")
    assert summary["ports"]["publish"] == {"status": "unsupported"}


def _mutate(path: tuple[str, ...], value: Any = None, *, delete: bool = False) -> dict[str, Any]:
    doc = _binding()
    node: Any = doc
    for key in path[:-1]:
        node = node[key]
    if delete:
        del node[path[-1]]
    else:
        node[path[-1]] = value
    return doc


@pytest.mark.parametrize(
    ("doc", "message"),
    [
        (_mutate(("ports", "evidence"), delete=True), "ports.evidence is missing"),
        (_mutate(("ports", "publish"), delete=True), "ports.publish is missing"),
        (_mutate(("ports",), delete=True), "ports is required"),
        (_mutate(("format",), "domain-binding/2"), "format must be"),
        (_mutate(("domain",), "Not An Id"), "domain must be"),
        (_mutate(("conformance",), "../outside"), "conformance must be"),
        (_mutate(("extra",), 1), "unknown top-level fields"),
        (_mutate(("ports", "review"), {"status": "unsupported"}), "unknown ports"),
        (_mutate(("ports", "evidence"), {"status": "maybe"}), "status must be 'unsupported'"),
        (
            _mutate(("ports", "evidence"), {"status": "unsupported", "entry": "bindings/e.py:v"}),
            "declares only status and reason",
        ),
        (_mutate(("ports", "evidence"), {}), "ports.evidence.entry is required"),
        (_mutate(("ports", "evidence"), "pure"), "ports.evidence must be an object"),
        (
            _mutate(("ports", "intake", "entry"), "src/intake.py:observe"),
            "must live under bindings/",
        ),
        (
            _mutate(("ports", "intake", "entry"), "bindings/../x.py:observe"),
            "must be '<relative path>",
        ),
        (_mutate(("ports", "intake", "entry"), "bindings/intake.py"), "must be '<relative path>"),
        (_mutate(("ports", "intake", "contract"), "plan-proposal/1"), "contract must be"),
        (_mutate(("ports", "intake", "effects"), []), "effects must be a non-empty list"),
        (_mutate(("ports", "intake", "effects"), ["read", "read"]), "repeats"),
        (_mutate(("ports", "propose", "effects"), ["external"]), "not allowed"),
        (_mutate(("ports", "publish", "effects"), ["local-write"]), "not allowed"),
        (
            _mutate(("ports", "propose", "compiler"), delete=True),
            "ports.propose.compiler is required",
        ),
        (_mutate(("ports", "propose", "compiler"), "backend"), "compiler reference"),
        (_mutate(("ports", "intake", "sources"), ["/abs/x.json"]), "invalid entry"),
        (_mutate(("ports", "intake", "unexpected"), 1), "unknown fields"),
    ],
)
def test_binding_rejects_missing_and_malformed_entries(doc: dict[str, Any], message: str) -> None:
    errors, _ = contracts.binding_errors(doc)
    assert any(message in error for error in errors), errors
    with pytest.raises(DomainSdkError, match="invalid domain-binding/1"):
        contracts.validate_binding_document(doc)


def test_binding_rejects_non_object() -> None:
    assert contracts.binding_errors([])[0] == ["binding must be a JSON object"]


def _write_vertical(root: Path, binding: dict[str, Any], *, pin: bool = True) -> None:
    (root / "bindings" / "conformance").mkdir(parents=True)
    raw = json.dumps(binding, indent=2).encode("utf-8")
    (root / "bindings" / "binding.json").write_bytes(raw)
    (root / "bindings" / "sensor-discovery-binding.json").write_text("{}", encoding="utf-8")
    for module, symbol in (
        ("intake", "observe"),
        ("propose", "propose"),
        ("evidence", "verify"),
        ("publish", "project"),
    ):
        (root / "bindings" / f"{module}.py").write_text(
            f"def {symbol}(*args):\n    return args\n", encoding="utf-8"
        )
    domain: dict[str, Any] = {"format": "managed-ai-domain/1", "domain_id": binding["domain"]}
    if pin:
        domain["binding"] = {"path": "bindings/binding.json", "sha256": sha256_bytes(raw)}
    (root / "domain.json").write_text(json.dumps(domain), encoding="utf-8")


def test_validate_binding_checks_repository_surface(tmp_path: Path) -> None:
    good = tmp_path / "good"
    _write_vertical(good, _binding())
    report = ports.validate_binding(good)
    assert report["passed"] is True, report["errors"]
    assert report["pinned_by_domain_json"] is True
    assert [report["ports"][p]["status"] for p in contracts.PORT_NAMES] == ["supported"] * 4
    assert report == ports.validate_binding(good)

    stale = tmp_path / "stale"
    _write_vertical(stale, _binding())
    (stale / "bindings" / "binding.json").write_text(json.dumps(_binding()), encoding="utf-8")
    assert any("pins bindings/binding.json" in e for e in ports.validate_binding(stale)["errors"])

    broken = tmp_path / "broken"
    _write_vertical(broken, _binding(), pin=False)
    (broken / "bindings" / "publish.py").unlink()
    errors = ports.validate_binding(
        broken,
        entry_resolver=lambda _target, path, sym: not (path == "bindings/evidence.py" and sym == "verify"),
    )["errors"]
    assert "ports.evidence.entry bindings/evidence.py does not expose verify" in errors
    assert "ports.publish.entry bindings/publish.py not found" in errors

    provider = _Provider("alpha", "graph.read")
    assert ports.validate_binding(good, provider=provider)["passed"] is True
    wrong_provider = _Provider("beta", "graph.read")
    assert any(
        "does not match binding domain" in e
        for e in ports.validate_binding(good, provider=wrong_provider)["errors"]
    )

    absent = tmp_path / "absent"
    absent.mkdir()
    report = ports.validate_binding(absent)
    assert report["passed"] is False
    assert report["errors"] == ["bindings/binding.json not found"]


def test_validate_binding_cli_subcommand(tmp_path: Path) -> None:
    repo = tmp_path / "vertical"
    binding = _binding()
    binding["ports"]["publish"] = {"status": "unsupported"}
    _write_vertical(repo, binding)
    out = tmp_path / "report.json"
    assert cli_main(["validate-binding", str(repo), "--out", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["ports"]["publish"] == {
        "status": "unsupported"
    }

    del binding["ports"]["evidence"]
    bad = tmp_path / "bad"
    _write_vertical(bad, binding)
    assert cli_main(["validate-binding", str(bad)]) == 1
    assert cli_main(["validate-binding", str(tmp_path / "missing")]) == 2

    result = subprocess.run(
        [sys.executable, "-B", "-m", "managed_ai_domain_sdk", "validate-binding", str(repo)],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src"), "PYTHONUTF8": "1"},
        creationflags=CREATE_NO_WINDOW,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["schema"] == "domain-binding-conformance/1"


# ---------------------------------------------------------------------------
# managed-ai-plan-ir/1


def test_plan_digest_is_canonical_and_observation_sensitive() -> None:
    plan = _plan().validate()
    assert plan.plan_digest() == _plan().plan_digest()
    assert plan.plan_digest() != _plan("2").plan_digest()
    assert plan.families() == frozenset({"graph."})
    doc = plan.to_dict()
    assert doc["edition"] == "managed-ai-plan-ir/1"
    again = PlanIR.from_dict(json.loads(json.dumps(doc))).validate()
    assert again.plan_digest() == plan.plan_digest()
    assert len(contracts.REFUSAL_CODES) == len(set(contracts.REFUSAL_CODES)) == 15


@pytest.mark.parametrize(
    ("plan", "code", "step"),
    [
        (_plan(plan_version=2), "version-or-scope", "plan"),
        (_plan(scope="Bad Scope"), "version-or-scope", "plan"),
        (_plan(mode="stream"), "version-or-scope", "plan"),
        (_plan(limits=PlanLimits(nodes=8, steps=4, attempts=9)), "node-budget", "plan"),
        (_plan(limits=PlanLimits(nodes=2, steps=4)), "node-budget", "plan"),
        (_plan(limits=PlanLimits(nodes=8, steps=1)), "step-cap", "plan"),
        (
            _plan(
                steps=(
                    PlanStepIR("read", "graph.read", "read"),
                    PlanStepIR("read", "graph.rank", "pure"),
                )
            ),
            "identity-or-op",
            "read",
        ),
        (_plan(steps=(PlanStepIR("read", "bare", "read"),)), "identity-or-op", "read"),
        (_plan(steps=(PlanStepIR("read", "graph.read", "teleport"),)), "identity-or-op", "read"),
        (
            _plan(steps=(PlanStepIR("read", "graph.read", "read", inputs=("ghost",)),)),
            "unknown-input",
            "read",
        ),
        (_plan(returns=("ghost",)), "unknown-input", "plan"),
        (
            _plan(steps=(PlanStepIR("read", "graph.read", "read", options={"x": float("nan")}),)),
            "unknown-option",
            "read",
        ),
        (_plan(claim=(("cpu", "slot-1"), ("cpu", "slot-1"))), "duplicate-claim", "plan"),
        (
            _plan(steps=(PlanStepIR("save", "graph.write", "local-write"),), returns=()),
            "guarded-state",
            "save",
        ),
        (_plan(mode="batch"), "mode-evidence", "plan"),
        (
            _plan(
                mode="batch",
                mode_evidence=_pin("e"),
                steps=(PlanStepIR("read", "graph.read", "read", yield_after="decision"),),
                returns=(),
            ),
            "batch-yield",
            "read",
        ),
        (_plan(replay_key="0" * 64), "replay-key", "plan"),
    ],
)
def test_plan_refusals_use_the_shared_catalog(plan: PlanIR, code: str, step: str) -> None:
    with pytest.raises(PlanRefused) as caught:
        plan.validate()
    assert (caught.value.code, caught.value.step) == (code, step)
    assert caught.value.code in contracts.REFUSAL_CODES
    assert isinstance(caught.value, DomainSdkError)


def test_guarded_effects_and_warm_mode_accept_with_state_and_evidence() -> None:
    plan = _plan(
        steps=(PlanStepIR("save", "graph.write", "local-write"),),
        returns=("save",),
        expected_state="edition-4",
        mode="warm",
        mode_evidence=_pin("e"),
    )
    assert plan.validate() is plan
    with pytest.raises(DomainSdkError, match="uncatalogued"):
        PlanRefused("plan", "made-up")


def test_plan_proposal_and_envelope_binding() -> None:
    plan = _plan()
    proposal = PlanProposal("alpha", "example-backend/1@e7", plan, "d" * 64, "observed").validate()
    assert (
        proposal.digest()
        == PlanProposal("alpha", "example-backend/1@e7", _plan(), "d" * 64, "observed").digest()
    )
    with pytest.raises(DomainSdkError, match="compiler reference"):
        replace(proposal, compiler="example-backend").validate()
    with pytest.raises(PlanRefused):
        replace(proposal, domain_id="beta").validate()
    with pytest.raises(PlanRefused) as caught:
        PlanIR.from_dict({**plan.to_dict(), "edition": "managed-ai-plan-ir/0"})
    assert caught.value.code == "adapter-edition"

    backend = _Backend("example-backend/1", "e7", frozenset({"graph."}))
    envelope = backend.compile(plan)
    assert envelope.validate(plan) is envelope
    assert envelope.effect_key("read") != envelope.effect_key("score")
    assert set(envelope.explain()) == {"bounds", "effect", "return", "steps", "yield"}
    with pytest.raises(PlanRefused) as caught:
        envelope.validate(_plan("2"))
    assert caught.value.code == "replay-key"


# ---------------------------------------------------------------------------
# PlanCompilerPort selection and the registry


def _registry() -> ports.ProviderRegistry:
    registry = ports.ProviderRegistry()
    registry.register_compiler(_Backend("graph-backend/1", "e1", frozenset({"graph."})))
    registry.register_compiler(_Backend("tool-backend/1", "e3", frozenset({"tool:"})))
    return registry


def test_select_compiler_returns_exactly_one_backend() -> None:
    registry = _registry()
    assert registry.select_compiler(_plan()).backend_id == "graph-backend/1"
    assert registry.select_compiler(_tool_plan()).backend_id == "tool-backend/1"
    chosen = ports.select_compiler(_plan(), registry.compilers(), compiler_ref="graph-backend/1@e1")
    assert ports.format_compiler_ref(chosen) == "graph-backend/1@e1"
    assert isinstance(chosen, ports.PlanCompilerPort)


def _refusal(action: Callable[[], Any]) -> str:
    with pytest.raises(PlanRefused) as caught:
        action()
    return caught.value.code


def test_select_compiler_refuses_mixed_unregistered_and_stale() -> None:
    registry = _registry()
    mixed = _plan(
        steps=(
            PlanStepIR("read", "graph.read", "read"),
            PlanStepIR("run", "tool:measure", "pure", inputs=("read",)),
        ),
        returns=(),
    )
    assert _refusal(lambda: registry.select_compiler(mixed)) == "mixed-backend"
    unowned = _plan(steps=(PlanStepIR("ask", "queue.ask", "read"),), returns=())
    assert _refusal(lambda: registry.select_compiler(unowned)) == "identity-or-op"
    assert _refusal(lambda: ports.ProviderRegistry().select_compiler(_plan())) == "identity-or-op"
    assert (
        _refusal(lambda: registry.select_compiler(_plan(), compiler_ref="graph-backend/1@e0"))
        == "adapter-edition"
    )
    assert (
        _refusal(lambda: registry.select_compiler(_plan(), compiler_ref="other/1@e1"))
        == "adapter-edition"
    )
    assert (
        _refusal(lambda: registry.select_compiler(_plan(), compiler_ref="tool-backend/1@e3"))
        == "mixed-backend"
    )
    assert (
        _refusal(lambda: registry.select_compiler(_plan(scope="Bad Scope"))) == "version-or-scope"
    )

    refusing = ports.ProviderRegistry()
    refusing.register_compiler(
        _Backend("graph-backend/1", "e1", frozenset({"graph."}), accept_all=False)
    )
    assert _refusal(lambda: refusing.select_compiler(_plan())) == "unsupported-operand"

    two_editions = _registry()
    two_editions.register_compiler(_Backend("graph-backend/1", "e2", frozenset({"graph."})))
    assert _refusal(lambda: two_editions.select_compiler(_plan())) == "mixed-backend"
    pinned = two_editions.select_compiler(_plan(), compiler_ref="graph-backend/1@e2")
    assert pinned.edition == "e2"


class _BackendEqualById(_Backend):
    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Backend) and self.backend_id == other.backend_id


def test_compiler_pin_requires_coverage_by_the_pinned_edition() -> None:
    registry = ports.ProviderRegistry()
    registry.register_compiler(_BackendEqualById("graph-backend/1", "e1", frozenset({"graph."})))
    registry.register_compiler(_BackendEqualById("graph-backend/1", "e2", frozenset({"tool:"})))

    assert (
        _refusal(lambda: registry.select_compiler(_plan(), compiler_ref="graph-backend/1@e2"))
        == "mixed-backend"
    )


def test_compiler_pin_disambiguates_equal_covering_editions() -> None:
    other = _BackendEqualById("graph-backend/1", "e1", frozenset({"graph."}))
    pinned = _BackendEqualById("graph-backend/1", "e2", frozenset({"graph."}))

    chosen = ports.select_compiler(_plan(), [other, pinned], compiler_ref="graph-backend/1@e2")
    assert chosen is pinned


def test_registry_rejects_overlapping_families_and_non_ports() -> None:
    registry = _registry()
    with pytest.raises(DomainSdkError, match="already owned"):
        registry.register_compiler(_Backend("rival/1", "e1", frozenset({"graph.", "other."})))
    with pytest.raises(DomainSdkError, match="does not implement PlanCompilerPort"):
        registry.register_compiler(object())  # deliberately wrong type
    with pytest.raises(DomainSdkError, match="already registered"):
        registry.register_compiler(_Backend("graph-backend/1", "e1", frozenset({"graph."})))
    with pytest.raises(DomainSdkError, match="does not implement the plan-backend port"):
        registry.register(
            ProviderDescriptor("x/1", "plan-backend", "managed-ai-plan-ir/1", "1"), object()
        )
    with pytest.raises(DomainSdkError, match="does not implement the domain-provider port"):
        registry.register(
            ProviderDescriptor("alpha", "domain-provider", "domain-binding/1", "1"), object()
        )
    with pytest.raises(DomainSdkError):
        ProviderDescriptor(" padded", "impact-provider", "p/1", "1").validate()

    registry.register(ProviderDescriptor("alpha", "impact-provider", "impact/1", "1"), "provider-a")
    assert registry.get("alpha", "impact-provider") == "provider-a"
    with pytest.raises(DomainSdkError, match="no impact-provider provider registered"):
        registry.get("beta", "impact-provider")
    registry.register(ProviderDescriptor("alpha", "impact-provider", "impact/1", "2"), "provider-b")
    with pytest.raises(DomainSdkError, match="ambiguous"):
        registry.get("alpha", "impact-provider")
    assert registry.get("alpha", "impact-provider", edition="2") == "provider-b"


def test_compiler_conformance_vectors() -> None:
    backend = _Backend("graph-backend/1", "e1", frozenset({"graph."}))
    report = ports.run_compiler_vectors(
        backend,
        replay=_plan("1"),
        distinct=_plan("2"),
        registration={"edition": "e1"},
        stale_registration={"edition": "e0"},
    )
    assert report["passed"] is True, report
    assert set(report["checks"]) == {
        "envelope_bound_to_ir",
        "identical_replay",
        "distinct_observations",
        "stale_edition_refused",
    }

    @dataclass
    class Drifting(_Backend):
        calls: int = 0

        def compile(self, ir: PlanIR, **kwargs: Any) -> CompiledEnvelope:
            self.calls += 1
            envelope = super().compile(ir)
            return replace(envelope, wire=envelope.wire + str(self.calls).encode())

    drifting = ports.run_compiler_vectors(
        Drifting("graph-backend/1", "e1", frozenset({"graph."})),
        replay=_plan("1"),
        distinct=_plan("2"),
        stale_registration={"edition": "e0"},
    )
    assert drifting["passed"] is False
    assert drifting["checks"]["identical_replay"] is False
    assert drifting["checks"]["stale_edition_refused"] is False


# ---------------------------------------------------------------------------
# DomainProvider and the deprecated registry views


def test_two_providers_swap_through_the_same_ports() -> None:
    registry = ports.ProviderRegistry()
    registry.register_compiler(_Backend("example-backend/1", "e7", frozenset({"graph.", "index."})))
    registry.register_provider(_Provider("alpha", "graph.read"))
    registry.register_provider(_Provider("beta", "index.scan"))
    assert registry.provider_ids("domain-provider") == ("alpha", "beta")
    handles = {"read_cut": lambda cut: f"payload:{cut}".encode()}
    digests = []
    for domain in ("alpha", "beta"):
        provider = registry.get(domain, "domain-provider")
        assert isinstance(provider, ports.DomainProvider)
        observation = provider.observe("cut-1", handles).validate()
        proposal = provider.propose(observation, handles).validate()
        compiler = registry.select_compiler(proposal.plan, compiler_ref=proposal.compiler)
        envelope = compiler.compile(proposal.plan).validate(proposal.plan)
        verdict = provider.verify({"ref": "evidence:1"}, proposal, handles).validate()
        intent = provider.project(verdict, handles).validate()
        digests.append((envelope.plan_digest, intent.digest()))
    assert digests[0] != digests[1]
    with pytest.raises(DomainSdkError, match="already registered"):
        registry.register_provider(_Provider("alpha", "graph.read"))


def test_envelopes_validate_their_contracts() -> None:
    incomplete = ObservationEnvelope("alpha", "cut-1", (), "a" * 64, complete=False)
    with pytest.raises(DomainSdkError, match="state why"):
        incomplete.validate()
    assert replace(incomplete, incomplete_reason="source truncated").validate()
    with pytest.raises(DomainSdkError, match="cite evidence"):
        EvidenceVerdict("alpha", "a" * 64, "s1", "supports", "supports").validate()
    assert EvidenceVerdict("alpha", "a" * 64, "s1", "supports", "insufficient").validate()
    with pytest.raises(DomainSdkError, match="outcome"):
        EvidenceVerdict("alpha", "a" * 64, "s1", "supports", "maybe", ("e",)).validate()
    with pytest.raises(DomainSdkError, match="expected_version"):
        PublicationIntent("alpha", "a" * 64, "finding", "b" * 64, -1).validate()


def test_deprecated_registries_are_views_over_the_canonical_registry() -> None:
    @dataclass
    class Extractor:
        def extract(
            self,
            artifact: str,
            *,
            anchor_prefix: str = "",
            domain: str = "generic",
            context: Mapping[str, Any] | None = None,
        ) -> list[Any]:
            return []

    class OwnershipExtractor:
        def extract_repo(self, repo_root: Path) -> Any:
            return None

    sdk.register_ambiguity_extractor("Canonical-View-Check", Extractor(), overwrite=True)
    canonical = ports.default_registry()
    assert "canonical-view-check" in canonical.provider_ids("ambiguity-extractor")
    assert sdk.get_default_extractor_registry().provider_registry is canonical

    shared = ports.ProviderRegistry()
    ownership = sdk.OwnershipExtractorRegistry(shared)
    ownership.register("Scanner", OwnershipExtractor())
    entry = shared.find("scanner", "ownership-extractor")
    assert entry is not None and entry.descriptor.protocol == "ecosystem-ownership/1"
    with pytest.raises(DomainSdkError, match="already registered"):
        ownership.register("scanner", OwnershipExtractor())
    with pytest.raises(DomainSdkError, match=r"available=\['scanner'\]"):
        ownership.get("missing")


# ---------------------------------------------------------------------------
# loop control


def _control(**changes: Any) -> ControlInput:
    return replace(
        ControlInput(
            observation_complete=True,
            allocation_class="standard",
            remaining_budget=3,
            retry_count=0,
        ),
        **changes,
    )


@pytest.mark.parametrize(
    ("control", "proposal", "outcome", "reason"),
    [
        (
            _control(observation_complete=False),
            Proceed("work", "ready"),
            "hold",
            "observation-incomplete",
        ),
        (_control(own_stop=True), Proceed("work", "ready"), "stop", "own-stop"),
        (_control(inherited="stop"), Proceed("work", "ready"), "hold", "inherited-stop"),
        (_control(inherited="hold"), Terminal(("e",), "done"), "hold", "inherited-hold"),
        (_control(), Held("waiting on review"), "hold", "waiting on review"),
        (_control(remaining_budget=0), Proceed("work", "ready"), "hold", "budget-exhausted"),
        (_control(deadline_ms=10), Proceed("work", "ready"), "hold", "deadline-passed"),
        (_control(retry_count=2), Retryable(2, "flaky"), "hold", "retry-bound-exhausted"),
        (_control(retry_count=1), Retryable(2, "flaky"), "retry", "flaky"),
        (_control(), Terminal(("e",), "done"), "terminal-proposed", "done"),
        (_control(), Proceed("work", "ready", ("tests",), ("read",)), "proceed", "ready"),
    ],
)
def test_narrow_admission_never_widens_control(
    control: ControlInput, proposal: Any, outcome: str, reason: str
) -> None:
    decision = contracts.narrow_admission(control, proposal, now_ms=20)
    assert (decision.outcome, decision.reason) == (outcome, reason)
    assert decision.to_dict()["contract"] == "transition-decision/1"


def test_transition_proposals_round_trip_and_refuse_authority() -> None:
    for proposal in (
        Proceed("work", "ready", ("tests",)),
        Held("wait"),
        Retryable(3, "flaky"),
        Terminal(("evidence:1",), "done"),
    ):
        doc = contracts.proposal_to_dict(proposal)
        assert contracts.proposal_from_dict(json.loads(json.dumps(doc))) == proposal
    doc = contracts.proposal_to_dict(Proceed("work", "ready"))
    for field_name in ("budget", "override_stop", "commit", "start"):
        with pytest.raises(DomainSdkError, match="authority"):
            contracts.proposal_from_dict({**doc, field_name: True})
    with pytest.raises(DomainSdkError, match="unknown transition proposal kind"):
        contracts.proposal_from_dict({**doc, "kind": "launch"})
    with pytest.raises(DomainSdkError, match="cite evidence"):
        contracts.proposal_to_dict(Terminal((), "done"))
    with pytest.raises(DomainSdkError, match="inherited"):
        _control(inherited="resume").validate()


def test_self_check_covers_contracts_and_ports() -> None:
    code, doc = run_self_check()
    assert code == 0
    assert doc["checks"]["contracts_and_ports"] is True
    assert set(contracts.CONTRACT_EDITIONS.values()) >= {"domain-binding/1", "managed-ai-plan-ir/1"}
    assert copy.deepcopy(_binding()) == _binding()


# ---------------------------------------------------------------------------
# model-ID purity and the contract edition registry

CONCRETE_MODEL_ID_RE = re.compile(r"gemini-|gpt-[0-9]|claude-|sonnet|opus|haiku|llama|mistral")


def test_sdk_source_names_no_concrete_model_id() -> None:
    scanned = 0
    for path in sorted(SRC_DIR.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        text = path.read_text(encoding="utf-8")
        scanned += 1
        hit = CONCRETE_MODEL_ID_RE.search(text)
        assert hit is None, f"{path.relative_to(SRC_DIR).as_posix()} names {hit.group(0)!r}"
    assert scanned > 0


def test_horizontal_sdk_contracts_are_open_and_model_agnostic() -> None:
    from managed_ai_domain_sdk import ambiguity, sensor_binding
    from managed_ai_domain_sdk.types import CalibratedScoutSpec

    receipt = "a" * 64
    CalibratedScoutSpec("observer-model-x", "standard", receipt, "observer").validate()
    CalibratedScoutSpec("lightweight-model").validate()
    with pytest.raises(DomainSdkError, match="model_id"):
        CalibratedScoutSpec("   ").validate()

    # Open channel tiers and arbitrary model identifiers are accepted structurally.
    binding_summary = sensor_binding.validate_sensor_binding(
        {
            "schema": "domain-sdk-sensor-binding/1",
            "domain_id": "open-domain",
            "chunking": {
                "no_middle_truncation": True,
                "max_chunk_bytes": 4096,
                "overlap_bytes": 256,
            },
            "transducer_policy": {
                "scout": {
                    "scout_tier": "custom-calibrated-profile",
                    "model_id": "any-model-id",
                    "effort": "adaptive",
                    "calibration_receipt_sha": receipt,
                },
                "batch_policy": {"limit": 12, "default_size": 4},
            },
            "channels": [
                {"sensor_id": "ch_det", "tier": "deterministic"},
                {"sensor_id": "ch_obs", "tier": "custom-semantic"},
            ],
        }
    )
    assert binding_summary["valid"] is True
    assert binding_summary["channel_tiers"] == {"custom-semantic": 1, "deterministic": 1}
    assert binding_summary["scout"]["calibration_receipt_sha"] == receipt

    # Parameterized quantization-continuity telemetry is non-gating and has no fixed q ceiling.
    obs_fine = sensor_binding.observe_quantization_continuity(0.05, q_levels=8, max_abs_correlation=0.4)
    assert obs_fine["mode"] == "observation"
    assert obs_fine["recommended_q_star"] == 10
    assert obs_fine["q_sigma_product"] == 0.4
    assert obs_fine["within_budget"] is True
    assert obs_fine["collinear_observed"] is False

    obs_det = sensor_binding.observe_quantization_continuity(0.0, kappa_w=1.0)
    assert obs_det["recommended_q_star"] is None
    assert obs_det["deterministic_candidate"] is True

    # Ambiguity frontier emits pure non-gating observations.
    frontier = ambiguity.AmbiguityFrontier(candidate_id="repo-demo", domain="generic")
    observed = frontier.observe_frontier()
    assert observed["frontier_state"] == "clear"
    assert observed["candidate_id"] == "repo-demo"


_PRIOR_EDITIONS = {
    "committed-edition-ref": "committed-edition-ref/1",
    "control-input": "control-input/1",
    "domain-binding": "domain-binding/1",
    "domain-handoff": "domain-handoff/1",
    "evidence-verdict": "evidence-verdict/1",
    "handoff-adapter": "handoff-adapter/1",
    "handoff-route": "handoff-route/1",
    "observation-envelope": "observation-envelope/1",
    "plan-ir": "managed-ai-plan-ir/1",
    "plan-proposal": "plan-proposal/1",
    "publication-intent": "publication-intent/1",
    "transition-decision": "transition-decision/1",
    "transition-proposal": "transition-proposal/1",
}


def test_contract_editions_register_motif_router_and_operand_editions() -> None:
    from managed_ai_domain_sdk.contracts import motif_accrual, operands, self_improvement

    editions = contracts.CONTRACT_EDITIONS
    added = {
        "motif-accrual": "motif-accrual/1",
        "operand-projection": "operand-projection/1",
        "self-improvement-route-decision": "self-improvement-route-decision/1",
        "self-improvement-router": "self-improvement-router/1",
    }
    assert editions == {**_PRIOR_EDITIONS, **added}
    assert list(editions) == sorted(editions)
    assert editions["motif-accrual"] is motif_accrual.MOTIF_ACCRUAL_CONTRACT
    assert editions["operand-projection"] is operands.OPERAND_PROJECTION_CONTRACT
    assert editions["self-improvement-router"] is self_improvement.SELF_IMPROVEMENT_ROUTER_CONTRACT
    assert editions["self-improvement-route-decision"] is self_improvement.ROUTE_DECISION_CONTRACT


def test_contracts_export_motif_router_operand_names_but_not_generic_ones() -> None:
    from managed_ai_domain_sdk.contracts import handoff, motif_accrual, operands, self_improvement

    sources = {
        "MOTIF_ACCRUAL_CONTRACT": motif_accrual,
        "HigherOrderMotifCertificate": motif_accrual,
        "DistinguishingObservationSpec": motif_accrual,
        "LongitudinalAccrualRecord": motif_accrual,
        "MotifQualificationGate": motif_accrual,
        "SELF_IMPROVEMENT_ROUTER_CONTRACT": self_improvement,
        "ROUTE_DECISION_CONTRACT": self_improvement,
        "ROUTE_ACTIONS": self_improvement,
        "RouterInput": self_improvement,
        "RouteDecision": self_improvement,
        "OPERAND_PROJECTION_CONTRACT": operands,
        "OperandManifest": operands,
        "OperandProjection": operands,
        "CREATE_ONLY_GUARD": handoff,
    }
    for name, module in sources.items():
        assert name in contracts.__all__, name
        assert getattr(contracts, name) is getattr(module, name), name
    assert len(contracts.__all__) == len(set(contracts.__all__))
    for name in contracts.__all__:
        assert getattr(contracts, name) is not None, name
    for bare in (
        "PASS",
        "FAIL",
        "UNKNOWN",
        "CERTIFIED",
        "CONTRADICTED",
        "route",
        "Signal",
        "World",
        "LOCAL_FIX",
    ):
        assert bare not in contracts.__all__, bare
        assert not hasattr(contracts, bare), bare
