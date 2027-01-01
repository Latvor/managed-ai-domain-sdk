"""Tests for in-process sensor_discovery, metric_studio, and forbidden assertion guards."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile

import pytest

from managed_ai_domain_sdk import invoke_profiling_sensor_discovery
from managed_ai_domain_sdk.incidence.model import is_forbidden_assertion_target
from managed_ai_domain_sdk.metric_studio import FORMAT as STUDIO_FORMAT
from managed_ai_domain_sdk.metric_studio import StudioError, build_from_manifest
from managed_ai_domain_sdk.sensor_discovery import cli as sd_cli
from managed_ai_domain_sdk.sensor_discovery.attestation import (
    AttestationTarget,
    chunk_blob,
    plan_delta_batches,
    verify_chunk_coverage,
)
from managed_ai_domain_sdk.sensor_discovery.collisions import (
    EvaluatedUnit,
    SensorSpec,
    default_builtin_registry,
    harvest_fiber_collisions,
    plan_incremental_extension,
)
from managed_ai_domain_sdk.sensor_discovery.cross_stack_sensors import (
    U3_SENSOR_ID,
    detect_u3,
)
from managed_ai_domain_sdk.sensor_discovery.nyquist_gate import (
    evaluate_nyquist_orthogonality_gate,
)
from managed_ai_domain_sdk.types import DomainSdkError

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "metric_studio"


def test_in_process_sensor_discovery_self_check_no_subprocess() -> None:
    res = invoke_profiling_sensor_discovery("self-check")
    assert res["format"] == "sensor-discovery-self-check/1"
    assert res["all_passed"] is True
    assert res["checks"]["u3_cross_stack_sensor"]["passed"] is True


def test_in_process_sensor_discovery_invalid_operation_rejected() -> None:
    with pytest.raises(DomainSdkError):
        invoke_profiling_sensor_discovery("unknown-op")


def test_sensor_discovery_chunk_coverage_and_delta_plan() -> None:
    blob = "\n".join(f"fn item_{i}() -> u32 {{ {i} }}" for i in range(600))
    chunks = chunk_blob(blob, max_chunk_bytes=4096, overlap_bytes=256)
    assert len(chunks) > 1
    assert verify_chunk_coverage(chunks, len(blob.encode("utf-8"))) is True

    targets = [
        AttestationTarget(anchor_id="a.rs", content="pub fn alpha() -> i32 { 1 }", domain="code"),
        AttestationTarget(anchor_id="b.rs", content="pub fn beta() -> i32 { 2 }", domain="code"),
    ]
    plan = plan_delta_batches(
        targets,
        cached_key_digests=set(),
        sensor_version="v1",
        policy_context_sha="0" * 64,
        domain="code",
        model="flash",
        mechanism="A_direct_triad_with_repo_invariants",
        batch_size=5,
    )
    assert plan["summary"]["delta_chunks"] == 2
    assert len(plan["batches"]) == 1


def test_sensor_discovery_nyquist_collisions_and_u3() -> None:
    replicates = {
        "ch_clean": {"run1": [1.0, 2.0, 3.0, 4.0], "run2": [1.0, 2.0, 3.0, 4.0]},
        "ch_noisy": {"run1": [1.0, 4.0, 2.0, 3.0], "run2": [4.0, 1.0, 4.0, 1.0]},
    }
    report = evaluate_nyquist_orthogonality_gate(replicates)
    assert "channels" in report

    units = [
        EvaluatedUnit(
            unit_id="u1",
            domain="code",
            feature_vector={"s1": 0.9},
            outcome=1,
            c_fidelity=0.95,
            suspicion_score=0.05,
        ),
        EvaluatedUnit(
            unit_id="u2",
            domain="code",
            feature_vector={"s1": 0.9},
            outcome=0,
            c_fidelity=0.95,
            suspicion_score=0.05,
        ),
    ]
    harvest = harvest_fiber_collisions(units, delta_f=0.05)
    assert harvest["summary"]["collision_count"] == 1

    reg = default_builtin_registry()
    assert any(s.sensor_id == U3_SENSOR_ID for s in reg.sensors)
    extra = SensorSpec(
        sensor_id="custom_tier0_probe",
        version="1.0.0",
        tier="tier0_deterministic",
        domains=("code",),
    )
    ext, plan = plan_incremental_extension(reg, extra, ["t1"], {})
    assert any(s.sensor_id == "custom_tier0_probe" for s in ext.sensors)
    assert plan["new_sensor"]["sensor_id"] == "custom_tier0_probe"

    hits = detect_u3(
        "export interface RouterConfig {\n  provider_name: string;\n  max_tokens: number;\n  ghost_only_flag: boolean;\n}\n",
        "src/cfg.tsx",
        {"provider_name", "max_tokens"},
    )
    assert [h["sub"] for h in hits] == ["U3a_ghost_backend_json_field"]


def test_sensor_discovery_dispatch_plan_delta_file() -> None:
    payload = {
        "sensor_version": "v1",
        "policy_context_sha": "a" * 64,
        "domain": "code",
        "targets": [{"anchor_id": "x.py", "content": "def f():\n    return 1\n"}],
    }
    with tempfile.TemporaryDirectory() as tmp:
        inp = Path(tmp) / "in.json"
        inp.write_text(json.dumps(payload), encoding="utf-8")
        code, doc = sd_cli.dispatch_operation("plan-delta", [str(inp)])
        assert code == 0
        assert doc["summary"]["delta_chunks"] == 1


def test_metric_studio_deterministic_and_federated() -> None:
    manifest = FIXTURES / "manifest_3bdb33b.json"
    doc1 = build_from_manifest(manifest)
    doc2 = build_from_manifest(manifest)
    assert doc1["format"] == STUDIO_FORMAT
    assert doc1["sha256"] == doc2["sha256"]
    assert json.dumps(doc1, sort_keys=True) == json.dumps(doc2, sort_keys=True)

    fed = build_from_manifest(FIXTURES / "manifest_3bdb33b_federated.json")
    assert fed["format"] == STUDIO_FORMAT
    assert "metrics" in fed and len(fed["metrics"]) >= 4


def test_metric_studio_rejects_broken_pin() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        bad = Path(tmp) / "bad.json"
        data = json.loads((FIXTURES / "manifest_3bdb33b.json").read_text(encoding="utf-8"))
        data["discovery"]["sha256"] = "0" * 64
        bad.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(StudioError):
            build_from_manifest(bad)


@pytest.mark.parametrize(
    "target",
    [
        "infra-ops-witness",
        "repo-managed-ai-platform-infra:records/infra-ops-witness",
        "study-health",
        "research-study-health",
        "repo-managed-ai-domain-research:records/research-study-health",
        "codegraph-main-manifest",
        "mv-main-manifest",
        "products-claim-health-v2",
        "aisb-discovery-residual-witness",
        "media-rendered-readback",
    ],
)
def test_forbidden_assertion_targets_all_domains_blocked(target: str) -> None:
    assert is_forbidden_assertion_target(target) is True
    assert is_forbidden_assertion_target("legitimate-claim-record", target) is True


def test_forbidden_assertion_targets_allows_substantive_records() -> None:
    assert is_forbidden_assertion_target("qualified-claim-register", "claim-register") is False
    assert is_forbidden_assertion_target("mod-signals-products-py", "code-module") is False
