"""The inquiry wire shapes live in contracts/inquiry; inquiry_wire stays a re-export shim."""

import ast
import json
import os
import subprocess
import sys
import typing
from importlib.resources import files
from pathlib import Path

import managed_ai_domain_sdk
from managed_ai_domain_sdk import inquiry_wire
from managed_ai_domain_sdk.contracts import inquiry

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src" / "managed_ai_domain_sdk"
INQUIRY_DIR = SRC_DIR / "contracts" / "inquiry"
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) if os.name == "nt" else 0

# Pinned public surface of inquiry_wire before the split. Callers import these names.
PUBLIC_NAMES = (
    "AnchorAck", "AnchorEvent", "AnchorReceipt", "AskResearch", "AttentionAnchor",
    "AttentionDirective", "AttentionEvent", "AttentionPriority", "Authorization", "Branch",
    "BranchJudgment", "CandidatePage", "Closure", "Continue", "Cost", "DecisionValue", "Defer",
    "Direction", "Disposition", "DutyRead", "DutyState", "EdgePageWrite", "EdgeWitness",
    "EffectReceipt", "EffectState", "EvidenceGrade", "EvidenceOffer", "EvidencePolarity",
    "EvidenceReturn", "ExternalEvidence", "ExternalInquiry", "Fence", "FindingDelivery",
    "FindingDisposition", "FindingPublish", "FrontierPage", "FrontierRead", "FuelLink",
    "GateInput", "GitSpan", "GradedClaim", "GraphRefV2", "InquiryKind", "Investigate", "Joint",
    "LocalSearch", "Locator", "Mode", "ModelCall", "NativeCommand", "Nominate",
    "OverlapJudgment", "OverlapKind", "PageState", "PerspectiveBasis", "PerspectiveCandidate",
    "PortFailure", "PrepareTurn", "PriorityEvent", "ProbeOutcome", "ProbeRoster", "Question",
    "ReceiveState", "ReceiverPage", "ReceiverQuery", "ReceiverReceipt", "RegisterAck",
    "Registration", "ReorgKind", "Reorganize", "ResearchAck", "ResearchFindingV1",
    "ResearchInquiryRequestV1", "ResearchOrigin", "ResearchReceiptV1", "Residual", "ResumeWake",
    "ReturnSubmission", "ReviewHandle", "ReviewRequest", "RipplePage", "RippleRequest",
    "Selection", "Send", "Settle", "SettlementProposal", "SliceReceipt", "SliceRequest",
    "SliceState", "SourceCut", "Subscriber", "Ticket", "ToolEffect", "TurnAddress",
    "TurnAdmission", "ValueRank", "Wait", "WaitKind", "WakeState", "WatchState", "WorkDuty",
)
NEUTRAL_ALIASES = {
    "AskExternalInquiry": "AskResearch",
    "InquiryAck": "ResearchAck",
    "InquiryFindingV1": "ResearchFindingV1",
    "InquiryOrigin": "ResearchOrigin",
    "InquiryReceiptV1": "ResearchReceiptV1",
    "InquiryRequestV1": "ResearchInquiryRequestV1",
}
SUBMODULES = (
    "anchors", "duties", "effects", "findings", "frontier", "receipts", "refs", "registration",
    "settlement",
)


def _submodule(name: str) -> object:
    return __import__(f"managed_ai_domain_sdk.contracts.inquiry.{name}", fromlist=["__all__"])


def test_shim_all_matches_pinned_surface_and_package() -> None:
    assert len(PUBLIC_NAMES) == len(set(PUBLIC_NAMES)) == 101
    assert list(inquiry_wire.__all__) == list(PUBLIC_NAMES)
    assert sorted(inquiry.__all__) == sorted((*PUBLIC_NAMES, *NEUTRAL_ALIASES))
    schema = json.loads(files("managed_ai_domain_sdk").joinpath("inquiry_schema.json").read_bytes())
    assert set(schema["$defs"]) == set(PUBLIC_NAMES)


def test_shim_and_package_root_resolve_to_the_same_objects() -> None:
    for name in PUBLIC_NAMES:
        shape = getattr(inquiry, name)
        assert getattr(inquiry_wire, name) is shape, name
        assert getattr(managed_ai_domain_sdk, name) is shape, name
    for neutral, legacy in NEUTRAL_ALIASES.items():
        shape = getattr(inquiry, legacy)
        assert getattr(inquiry, neutral) is shape, neutral
        assert getattr(managed_ai_domain_sdk, neutral) is shape, neutral
    assert (
        managed_ai_domain_sdk.prepare_inquiry_request
        is managed_ai_domain_sdk.prepare_research_request
    )
    for i in range(1, 11):
        assert getattr(inquiry_wire, f"_NativeCommand{i}") is getattr(
            _submodule("settlement"), f"_NativeCommand{i}"
        )


def test_submodules_partition_the_surface() -> None:
    owners: dict[str, str] = {}
    for name in SUBMODULES:
        for symbol in _submodule(name).__all__:
            assert symbol not in owners, f"{symbol} in {owners.get(symbol)} and {name}"
            owners[symbol] = name
    assert set(owners) == set((*PUBLIC_NAMES, *NEUTRAL_ALIASES))
    on_disk = {p.stem for p in INQUIRY_DIR.glob("*.py")} - {"__init__"}
    assert on_disk == set(SUBMODULES)


def test_every_forward_reference_resolves_in_its_defining_module() -> None:
    for name in PUBLIC_NAMES:
        shape = getattr(inquiry, name)
        if isinstance(shape, typing.TypeAliasType):
            assert shape.__value__ is not None
        else:
            assert typing.get_type_hints(shape), name


def test_inquiry_modules_are_small_pure_and_import_only_typing_or_siblings() -> None:
    for path in sorted(INQUIRY_DIR.glob("*.py")):
        text = path.read_text(encoding="utf-8")
        assert len(text.splitlines()) < 300, path.name
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                raise AssertionError(f"{path.name} imports {[a.name for a in node.names]}")
            if isinstance(node, ast.ImportFrom):
                if node.level == 0:
                    assert node.module == "typing", f"{path.name} imports {node.module}"
                else:
                    assert node.level == 1, f"{path.name} reaches outside contracts/inquiry"
            assert not isinstance(node, ast.Call) or getattr(node.func, "id", "") == "TypedDict", (
                f"{path.name} calls something other than TypedDict"
            )


def test_shim_holds_no_shapes_of_its_own() -> None:
    tree = ast.parse((SRC_DIR / "inquiry_wire.py").read_text(encoding="utf-8"))
    for node in tree.body:
        assert isinstance(node, ast.Expr | ast.ImportFrom | ast.Assign), ast.dump(node)
        if isinstance(node, ast.Assign):
            assert [t.id for t in node.targets if isinstance(t, ast.Name)] == ["__all__"]


def test_inquiry_package_imports_without_process_or_network() -> None:
    probe = (
        "import sys\n"
        "import managed_ai_domain_sdk.contracts.inquiry\n"
        "print(sorted(m for m in ('subprocess', 'socket', '_socket', 'http.client',\n"
        "      'urllib.request') if m in sys.modules))\n"
    )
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
    assert result.stdout.strip().splitlines()[-1] == "[]"
