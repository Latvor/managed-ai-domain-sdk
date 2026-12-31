"""Tests for domain-neutral ambiguity.py (`open-unknown/1`), promotion gate, and open registry."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from managed_ai_domain_sdk import (
    BOUNDED_UNCERTAINTY_TAG,
    OPEN_UNKNOWN_SCHEMA,
    AmbiguityExtractor,
    AmbiguityExtractorRegistry,
    AmbiguityFrontier,
    DomainSdkError,
    EpistemicTier,
    OpenUnknown,
    Resolvability,
    UnknownKind,
    UnknownStatus,
    get_default_extractor_registry,
    register_ambiguity_extractor,
)
from managed_ai_domain_sdk.cli import run_self_check
from managed_ai_domain_sdk.ambiguity import VerifiedLocalResolution, QualifiedLocalResolution, apply_qualified_return
from test_inquiry_wire import fixture
from dataclasses import replace

REPO_ROOT = Path(__file__).resolve().parents[1]
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) if os.name == "nt" else 0


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    return subprocess.run(
        [sys.executable, "-B", "-m", "managed_ai_domain_sdk", *args],
        capture_output=True,
        text=True,
        check=False,
        env=env,
        creationflags=CREATE_NO_WINDOW,
    )


def test_all_unknown_kinds_and_resolvability_levels_across_domains() -> None:
    assert len(list(UnknownKind)) == 6
    assert len(list(Resolvability)) == 3
    domains = ("domain_a", "domain_b", "domain_c", "domain_d", "domain_e", "domain_f")
    frontier = AmbiguityFrontier(candidate_id="cross-domain-claim", domain="domain_a")

    for idx, kind in enumerate(UnknownKind):
        res = list(Resolvability)[idx % len(Resolvability)]
        u = OpenUnknown(
            unknown_id=f"u_{idx}",
            kind=kind,
            resolvability=res,
            question=f"Verify {kind.value} for {domains[idx]}?",
            anchor=f"{domains[idx]}/artifact:{idx + 1}",
            domain=domains[idx],
        )
        frontier.add(u)

    assert len(frontier.all_unknowns()) == 6
    assert len(frontier.open_blockers()) == 2
    assert len(frontier.probe_unknowns()) == 2
    assert len(frontier.irreducible_unknowns()) == 2

    rebuilt = AmbiguityFrontier.from_dict(frontier.to_dict())
    assert rebuilt.to_dict() == frontier.to_dict()


def test_resolvable_in_repo_reports_unresolved_local_until_qualified_evidence() -> None:
    frontier = AmbiguityFrontier(candidate_id="cand-guard-bypass", domain="generic", basis=fixture("PerspectiveBasis"))
    frontier.add(
        OpenUnknown(
            unknown_id="u_guard",
            kind=UnknownKind.hidden_guard_or_middleware,
            resolvability=Resolvability.resolvable_in_repo,
            question="Does the guard cover all entry points?",
            anchor="routes:42",
        )
    )

    obs_initial = frontier.observe_frontier(requested_tier=EpistemicTier.E1)
    assert obs_initial["schema"] == OPEN_UNKNOWN_SCHEMA
    assert obs_initial["frontier_state"] == "unresolved_local"
    assert obs_initial["e1_supported"] is False
    assert obs_initial["max_supported_epistemic_tier"] is None
    assert obs_initial["effective_tier"] is None
    assert len(obs_initial["open_local_unknowns"]) == 1
    assert "verdict" not in obs_initial
    assert "allowed_to_promote" not in obs_initial

    obs_e3 = frontier.observe_frontier(requested_tier=EpistemicTier.E3)
    assert obs_e3["frontier_state"] == "unresolved_local"

    with pytest.raises(DomainSdkError, match="resolvable_in_repo"):
        frontier.mark_bounded_uncertainty("u_guard", note="skipping check")

    with pytest.raises(DomainSdkError, match="verbatim evidence"):
        frontier.resolve("u_guard", status=UnknownStatus.resolved_confirmed, evidence="   ")

    frontier.resolve(
        "u_guard",
        status=UnknownStatus.resolved_confirmed,
        evidence="entry table line 19 registers endpoint outside guarded group",
        evidence_anchor="routes:19",
        hop_index=1,
    )
    assert not frontier.observe_frontier()["e1_supported"]
    current = frontier.get("u_guard")
    proof, _ = _qualified_fixture(frontier, current)
    apply_qualified_return(frontier, "u_guard", acceptance=proof)
    obs_clear = frontier.observe_frontier(requested_tier=EpistemicTier.E1)
    assert obs_clear["frontier_state"] == "clear"
    assert obs_clear["e1_supported"] is True
    assert obs_clear["max_supported_epistemic_tier"] == EpistemicTier.E1.value
    assert obs_clear["effective_tier"] == EpistemicTier.E1.value
    assert obs_clear["counts"]["resolved_confirmed"] == 1
    assert obs_clear["premature_stop_hop"]["detected"] is False


def test_irreducible_and_probe_unknowns_cap_epistemic_tier_below_e1() -> None:
    frontier = AmbiguityFrontier(candidate_id="cand-timeout", domain="generic")
    frontier.add(
        OpenUnknown(
            unknown_id="u_edge",
            kind=UnknownKind.cross_repo_or_runtime_boundary,
            resolvability=Resolvability.irreducible_static_boundary,
            question="Does upstream edge proxy enforce a 10s idle timeout?",
            anchor="client:88",
        )
    )
    frontier.mark_bounded_uncertainty(
        "u_edge",
        note="Edge proxy config lives outside this repository.",
    )

    obs_e2 = frontier.observe_frontier(requested_tier=EpistemicTier.E1)
    assert obs_e2["frontier_state"] == "bounded_uncertainty"
    assert obs_e2["e1_supported"] is False
    assert obs_e2["max_supported_epistemic_tier"] == EpistemicTier.E2.value
    assert obs_e2["effective_tier"] == EpistemicTier.E2.value
    assert len(obs_e2["bounded_uncertainty_attachments"]) == 1
    att = obs_e2["bounded_uncertainty_attachments"][0]
    assert att["tag"] == BOUNDED_UNCERTAINTY_TAG
    assert att["tier_cap"] == EpistemicTier.E2.value

    frontier.add(
        OpenUnknown(
            unknown_id="u_live",
            kind=UnknownKind.unobserved_runtime_behavior,
            resolvability=Resolvability.resolvable_by_probe_or_test,
            question="Does live traffic exercise the fallback branch?",
            anchor="runner:15",
        )
    )
    obs_e3 = frontier.observe_frontier(requested_tier=EpistemicTier.E1)
    assert obs_e3["frontier_state"] == "bounded_uncertainty"
    assert obs_e3["max_supported_epistemic_tier"] == EpistemicTier.E3.value
    assert obs_e3["effective_tier"] == EpistemicTier.E3.value
    assert obs_e3["requires_repro_or_downgrade"] is True
    assert len(obs_e3["bounded_uncertainty_attachments"]) == 2

    with pytest.raises(DomainSdkError, match="cannot allow epistemic tier E1"):
        frontier.mark_bounded_uncertainty("u_live", note="bad cap", max_tier_cap=EpistemicTier.E1)


def test_premature_stop_hop_diagnostics_on_refuted_and_reframed_unknowns() -> None:
    frontier = AmbiguityFrontier(candidate_id="cand-unbounded-scan", domain="generic")
    frontier.add(
        OpenUnknown(
            unknown_id="u_caller_cap",
            kind=UnknownKind.unresolved_caller_or_dispatch,
            resolvability=Resolvability.resolvable_in_repo,
            question="Do all callers cap input length?",
            anchor="service:101",
            hop_index=1,
        )
    )
    frontier.add(
        OpenUnknown(
            unknown_id="u_flag",
            kind=UnknownKind.external_config_or_env,
            resolvability=Resolvability.resolvable_in_repo,
            question="Is legacy fast-path disabled by default?",
            anchor="config:22",
            hop_index=2,
        )
    )

    frontier.resolve(
        "u_caller_cap",
        status=UnknownStatus.resolved_refuted,
        evidence="handler:55 rejects inputs > 16 before dispatch",
        evidence_anchor="handler:55",
        hop_index=2,
    )
    frontier.resolve(
        "u_flag",
        status=UnknownStatus.resolved_reframed,
        evidence="config:22 defaults fast-path to false; only active under opt-in",
        evidence_anchor="config:22",
        hop_index=4,
    )

    obs = frontier.observe_frontier()
    assert obs["frontier_state"] == "refuted_or_reframed"
    assert obs["max_supported_epistemic_tier"] is None
    psh = obs["premature_stop_hop"]
    assert psh["detected"] is True
    assert psh["flipping_unknown_count"] == 2
    assert psh["min_flip_hop"] == 2
    assert psh["max_flip_hop"] == 4

    f2 = AmbiguityFrontier(candidate_id="c2")
    f2.add(
        OpenUnknown(
            unknown_id="u1",
            kind=UnknownKind.data_scale_or_cardinality,
            resolvability=Resolvability.resolvable_in_repo,
            question="Is input bounded?",
        )
    )
    with pytest.raises(DomainSdkError, match="necessarily flips"):
        f2.resolve(
            "u1",
            status=UnknownStatus.resolved_refuted,
            evidence="bounded to 10 items",
            flips_candidate=False,
        )


def test_open_ambiguity_extractor_registry_plugin_contract() -> None:
    class SampleDomainExtractor:
        def extract(
            self,
            artifact: str,
            *,
            anchor_prefix: str = "",
            domain: str = "generic",
            context: Mapping[str, Any] | None = None,
        ) -> Sequence[OpenUnknown]:
            found: list[OpenUnknown] = []
            for idx, line in enumerate(artifact.splitlines(), start=1):
                if "TBD" in line:
                    found.append(
                        OpenUnknown(
                            unknown_id=f"u_{idx}",
                            kind=UnknownKind.external_config_or_env,
                            resolvability=Resolvability.resolvable_in_repo,
                            question=f"Resolve placeholder on line {idx}",
                            anchor=f"{anchor_prefix}:{idx}" if anchor_prefix else f"L{idx}",
                            domain=domain,
                            line=idx,
                        )
                    )
            return found

    extractor = SampleDomainExtractor()
    assert isinstance(extractor, AmbiguityExtractor)

    reg = AmbiguityExtractorRegistry()
    reg.register("sample-domain", extractor)
    assert reg.registered_keys() == ("sample-domain",)

    with pytest.raises(DomainSdkError, match="already registered"):
        reg.register("sample-domain", extractor)

    frontier = reg.extract_to_frontier(
        "sample-domain",
        "line 1\nvalue = TBD\n",
        candidate_id="doc-1",
        anchor_prefix="spec.txt",
        domain="sample-domain",
    )
    obs = frontier.observe_frontier()
    assert obs["frontier_state"] == "unresolved_local"
    assert obs["counts"]["open_resolvable_in_repo"] == 1

    with pytest.raises(DomainSdkError, match="no ambiguity extractor registered"):
        reg.get("missing-domain")

    register_ambiguity_extractor("test-plugin-check", extractor, overwrite=True)
    assert "test-plugin-check" in get_default_extractor_registry().registered_keys()


def test_cli_requires_explicit_unknowns_before_reporting_e1(tmp_path: Path) -> None:
    frontier = AmbiguityFrontier(candidate_id="cli-cand", domain="generic")
    spec = frontier.to_dict()
    path = tmp_path / "frontier.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    empty = _run_cli("ambiguity-frontier", str(path), "--requested-tier", "E1")
    assert empty.returncode == 0, empty.stderr
    assert json.loads(empty.stdout)["e1_supported"] is True

    del spec["unknowns"]
    for fields in ({}, {"unknown": [{"unknown_id": "u1"}]}, {"unknowns": None}):
        path.write_text(json.dumps({**spec, **fields}), encoding="utf-8")
        result = _run_cli("ambiguity-frontier", str(path), "--requested-tier", "E1")
        assert result.returncode == 2
        assert "unknowns" in result.stderr
        assert not result.stdout


def test_cli_ambiguity_frontier_and_self_check(tmp_path: Path) -> None:
    code, self_doc = run_self_check()
    assert code == 0
    assert self_doc["checks"]["ambiguity_frontier"] is True

    unresolved_file = tmp_path / "unresolved.json"
    unresolved_file.write_text(
        json.dumps(
            {
                "schema": OPEN_UNKNOWN_SCHEMA,
                "candidate_id": "cli-cand",
                "domain": "generic",
                "unknowns": [
                    {
                        "unknown_id": "u1",
                        "kind": "hidden_guard_or_middleware",
                        "resolvability": "resolvable_in_repo",
                        "question": "Is guard applied to all routes?",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    p_obs = _run_cli("ambiguity-frontier", str(unresolved_file))
    assert p_obs.returncode == 0, p_obs.stderr
    obs = json.loads(p_obs.stdout)
    assert obs["frontier_state"] == "unresolved_local"
    assert obs["e1_supported"] is False

    pass_file = tmp_path / "pass.json"
    pass_file.write_text(
        json.dumps(
            {
                "schema": OPEN_UNKNOWN_SCHEMA,
                "candidate_id": "cli-cand",
                "domain": "generic",
                "unknowns": [
                    {
                        "unknown_id": "u1",
                        "kind": "hidden_guard_or_middleware",
                        "resolvability": "resolvable_in_repo",
                        "question": "Is guard applied to all routes?",
                        "status": "resolved_confirmed",
                        "resolution_evidence": "entry registry line 12 covers every route",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    p_ok = _run_cli("ambiguity-frontier", str(pass_file), "--requested-tier", "E1")
    assert p_ok.returncode == 0, p_ok.stderr
    assert json.loads(p_ok.stdout)["frontier_state"] == "unresolved_local"

    bad_file = tmp_path / "bad.json"
    bad_file.write_text(
        '{"unknowns": [{"unknown_id": "x", "kind": "invalid"}]}\n', encoding="utf-8"
    )
    p_bad = _run_cli("ambiguity-frontier", str(bad_file))
    assert p_bad.returncode == 2
    assert "Traceback" not in p_bad.stderr


def test_ambiguity_module_tenant_and_host_path_hygiene() -> None:
    forbidden = tuple(
        "".join(parts)
        for parts in (
            ("Wea", "ve"),
            ("Ou", "lipoly"),
            ("Lat", "vor"),
            ("Counter", "poise"),
        )
    )
    tenant_re = re.compile("|".join(forbidden), re.IGNORECASE)
    drive_re = re.compile(r"\b[CD]:[/\\]", re.IGNORECASE)
    for rel in (
        "src/managed_ai_domain_sdk/ambiguity.py",
        "src/managed_ai_domain_sdk/ecosystem_ownership.py",
        "src/managed_ai_domain_sdk/cli.py",
        "src/managed_ai_domain_sdk/__init__.py",
        "src/managed_ai_domain_sdk/types.py",
        "README.md",
    ):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert tenant_re.search(text) is None, f"tenant name leaked in {rel}"
        assert drive_re.search(text) is None, f"host path leaked in {rel}"


def _qualified_fixture(frontier, current):
    ref = fixture("GraphRefV2")
    rec = VerifiedLocalResolution(current.unknown_id, frontier.candidate_id, "claim", current.question,
                                  "read complete record", frontier.basis, frontier.basis, ref,
                                  current.resolution_evidence, "SOURCE_VERIFIED_LOCAL", ref, ref, current.status)
    records = {ref['body_digest']: rec}
    def resolve(pin, basis):
        record = records[pin['body_digest']]
        if basis != record.expected_basis:
            raise PermissionError('different basis')
        return record
    return QualifiedLocalResolution(rec, resolve), records


def test_open_unknown_legacy_and_guarded_return():
    basis = fixture('PerspectiveBasis')
    frontier = AmbiguityFrontier(candidate_id='sample', basis=basis)
    unknown = OpenUnknown('u', UnknownKind.data_scale_or_cardinality, Resolvability.resolvable_in_repo,
                          'Is the complete record available?')
    frontier.add(unknown)
    for evidence in ('waiting for reply', 'plausible but unsupported', 'complete record read at row 1'):
        current = frontier.resolve('u', status=UnknownStatus.resolved_confirmed, evidence=evidence)
        assert frontier.open_blockers() == (current,)
        assert frontier.max_allowed_epistemic_tier() is None
        assert not frontier.observe_frontier()['e1_supported']
        reopened = AmbiguityFrontier.from_dict(frontier.to_dict())
        assert reopened.to_dict() == frontier.to_dict()
        assert not reopened.observe_frontier()['e1_supported']
    proof, records = _qualified_fixture(frontier, current)
    wrong = QualifiedLocalResolution(replace(proof.record, proposition='other'), proof.resolve)
    with pytest.raises(DomainSdkError):
        apply_qualified_return(frontier, 'u', acceptance=wrong)
    apply_qualified_return(frontier, 'u', acceptance=proof)
    assert frontier.observe_frontier()['e1_supported']
    records.clear()
    assert not frontier.observe_frontier()['e1_supported']
