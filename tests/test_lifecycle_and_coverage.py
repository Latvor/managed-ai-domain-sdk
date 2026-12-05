"""Tests for lifecycle.py and coverage.py: 4-stage lifecycle, seams, chunking, scout policy."""

from __future__ import annotations

import pytest

from managed_ai_domain_sdk import (
    CoverageBatchPolicy, GENERAL_BATCH_POLICY,
    CALIBRATED_SCOUT_TIER,
    LIFECYCLE_STAGES,
    AttestationKey,
    CalibratedScoutSpec,
    CoverageTarget,
    DomainSdkError,
    FocusedLensSpec,
    SeamOwnershipSpec,
    chunk_blob,
    compute_coverage_meters,
    decide_compass_composition_mode,
    plan_incremental_coverage,
    sha256_text,
    validate_lifecycle_plan,
    validate_tier1_policy,
    verify_chunk_coverage,
)


def _calibrated_scout(model_id: str = "gpt-6.2-sol", effort: str = "low") -> CalibratedScoutSpec:
    return CalibratedScoutSpec(
        scout_tier=CALIBRATED_SCOUT_TIER,
        model_id=model_id,
        effort=effort,
        calibration_receipt_sha="a" * 64,
    )


def test_lifecycle_4stage_exact_order_and_single_domain() -> None:
    res = validate_lifecycle_plan(
        domain_id="writing",
        stages=LIFECYCLE_STAGES,
        lenses=[
            FocusedLensSpec("l1", "ingest", ("cadence",), "writing"),
            FocusedLensSpec("l2", "probe-and-enrich", ("claim_honesty", "register"), "writing"),
        ],
    )
    assert res["valid"] is True
    assert res["stages"] == list(LIFECYCLE_STAGES)
    assert res["composition"]["composition_mode"] == "single_cluster_orientation"
    assert res["composition"]["branch_and_rejoin"] is False


def test_lifecycle_rejects_wrong_stage_order() -> None:
    with pytest.raises(DomainSdkError, match="exact 4-stage order"):
        validate_lifecycle_plan(
            domain_id="writing",
            stages=("ingest", "validate-and-settle", "probe-and-enrich", "predict-and-recompose"),
            lenses=[FocusedLensSpec("l1", "ingest", ("a",), "writing")],
        )


def test_focused_lens_refuses_monolithic_checklist_over_10_axes() -> None:
    axes = tuple(f"axis_{i}" for i in range(11))
    with pytest.raises(DomainSdkError, match="monolithic checklists"):
        validate_lifecycle_plan(
            domain_id="writing",
            stages=LIFECYCLE_STAGES,
            lenses=[FocusedLensSpec("mono", "probe-and-enrich", axes, "writing")],
        )


def test_focused_lens_rejects_duplicate_dimensions_and_unknown_stage() -> None:
    with pytest.raises(DomainSdkError, match="duplicate dimensions"):
        FocusedLensSpec("l1", "ingest", ("a", "a"), "writing").validate()
    with pytest.raises(DomainSdkError, match="stage"):
        FocusedLensSpec("l1", "bad-stage", ("a",), "writing").validate()


@pytest.mark.parametrize(
    "domains,entry_bytes,phi_g,expected_mode,expected_branch",
    [
        ([], 0, 0.0, "none_within_cluster", False),
        (["writing"], 12_000, 0.10, "single_cluster_orientation", False),
        (["writing", "products"], 24_000, 0.20, "mode_1_single_agent_composed_orientation", False),
        (["writing", "products"], 52_000, 0.20, "mode_2_compass_branch_and_rejoin", True),
        (["writing", "products"], 20_000, 0.40, "mode_2_compass_branch_and_rejoin", True),
        (
            ["writing", "products", "business"],
            10_000,
            0.10,
            "mode_2_compass_branch_and_rejoin",
            True,
        ),
    ],
)
def test_compass_composition_mode_selection(
    domains: list[str],
    entry_bytes: int,
    phi_g: float,
    expected_mode: str,
    expected_branch: bool,
) -> None:
    out = decide_compass_composition_mode(
        crossed_domains=domains,
        composed_entry_bytes=entry_bytes,
        max_phi_g=phi_g,
    )
    assert out["composition_mode"] == expected_mode
    assert out["branch_and_rejoin"] is expected_branch


def test_seam_ownership_enforces_one_owner_per_variable_and_requires_seam_on_overlap() -> None:
    lenses = [FocusedLensSpec("l1", "probe-and-enrich", ("access_mode",), "products")]
    with pytest.raises(DomainSdkError, match="explicit SeamOwnershipSpec"):
        validate_lifecycle_plan(
            domain_id="products",
            stages=LIFECYCLE_STAGES,
            lenses=lenses,
            seams=[],
            crossed_domains=("products", "writing"),
        )

    dup_seams = [
        SeamOwnershipSpec("access_mode", "products", ("writing",), "policy/1"),
        SeamOwnershipSpec("access_mode", "business", ("writing",), "policy/2"),
    ]
    with pytest.raises(DomainSdkError, match="already owned"):
        validate_lifecycle_plan(
            domain_id="products",
            stages=LIFECYCLE_STAGES,
            lenses=lenses,
            seams=dup_seams,
            crossed_domains=("products", "writing"),
        )

    with pytest.raises(DomainSdkError, match="cannot also be a consumer"):
        SeamOwnershipSpec("x", "products", ("products",), "c/1").validate()


def test_chunk_blob_no_middle_truncation_over_12kb_and_utf8_safety() -> None:
    lines = [f"line_{i:04d} padding_text_0123456789abcdef\n" for i in range(900)]
    lines[450] = "line_0450 CRITICAL_MIDDLE_SPAN_WITNESS\n"
    blob = "".join(lines)
    raw = blob.encode("utf-8")
    assert len(raw) > 30_000

    chunks = chunk_blob(blob, max_chunk_bytes=12288, overlap_bytes=1024)
    assert len(chunks) >= 3
    assert verify_chunk_coverage(chunks, len(raw)) is True
    assert any("CRITICAL_MIDDLE_SPAN_WITNESS" in c.text for c in chunks)
    for prev, cur in zip(chunks, chunks[1:], strict=False):
        assert cur.start_byte < prev.end_byte

    unicode_blob = "section \u2014 detail \u2063 end\n" * 500
    u_chunks = chunk_blob(unicode_blob, max_chunk_bytes=4096, overlap_bytes=512)
    assert verify_chunk_coverage(u_chunks, len(unicode_blob.encode("utf-8"))) is True
    assert all("\ufffd" not in c.text for c in u_chunks)


def _multiline_ascii(lines: int = 40) -> str:
    return "".join(f"line {i} some multiline ascii text here\n" for i in range(lines))


def test_chunk_blob_large_overlap_on_multiline_advances_end_and_plans() -> None:
    # Regression: with overlap 34 on a 64-byte window, the newline-preferred end used to repeat
    # (chunks (0, 38) and (4, 38)), so verify_chunk_coverage rejected a valid policy.
    content = _multiline_ascii()
    raw_len = len(content.encode("utf-8"))
    chunks = chunk_blob(content, max_chunk_bytes=64, overlap_bytes=34)
    assert verify_chunk_coverage(chunks, raw_len) is True
    ends = [c.end_byte for c in chunks]
    assert all(later > earlier for earlier, later in zip(ends, ends[1:], strict=False))
    plan = plan_incremental_coverage(
        [CoverageTarget("anchor-multiline", content, "products")],
        cached_key_digests=set(),
        sensor_version="sensor/1",
        policy_context_sha="a" * 64,
        domain="products",
        scout=_calibrated_scout(),
        policy=GENERAL_BATCH_POLICY,
        max_chunk_bytes=64,
        overlap_bytes=34,
    )
    assert plan["total_chunks"] == len(chunks)
    assert plan["delta_chunks"] == len(chunks)


@pytest.mark.parametrize("max_chunk_bytes", [64, 65, 96, 128, 300])
def test_chunk_blob_strict_progress_over_overlap_grid(max_chunk_bytes: int) -> None:
    # Control: every valid overlap in [0, max) still yields a verified contiguous cover.
    content = _multiline_ascii(120)
    raw_len = len(content.encode("utf-8"))
    for overlap in sorted({0, 1, max_chunk_bytes // 4, max_chunk_bytes // 2,
                           max_chunk_bytes - 2, max_chunk_bytes - 1}):
        chunks = chunk_blob(content, max_chunk_bytes=max_chunk_bytes, overlap_bytes=overlap)
        assert verify_chunk_coverage(chunks, raw_len) is True, (max_chunk_bytes, overlap)
        ends = [c.end_byte for c in chunks]
        assert all(later > earlier for earlier, later in zip(ends, ends[1:], strict=False))
        assert all(c.end_byte > c.start_byte for c in chunks)


def test_chunk_blob_keeps_caller_overlap_policy_on_ascii() -> None:
    # Control for the caller's overlap policy: the realized overlap never exceeds overlap_bytes
    # unless strict progress forces the next start to advance by a single byte.
    content = _multiline_ascii(80)
    for overlap in (0, 8, 16, 32):
        chunks = chunk_blob(content, max_chunk_bytes=128, overlap_bytes=overlap)
        assert verify_chunk_coverage(chunks, len(content)) is True
        for prev, cur in zip(chunks, chunks[1:], strict=False):
            realized = prev.end_byte - cur.start_byte
            assert realized <= overlap or cur.start_byte == prev.start_byte + 1


def test_chunk_blob_no_newline_fallback_still_progresses() -> None:
    # Control: with no newline anywhere, the fallback cut must still move past the previous end.
    blob = "x" * 1000
    chunks = chunk_blob(blob, max_chunk_bytes=64, overlap_bytes=60)
    assert verify_chunk_coverage(chunks, len(blob)) is True
    ends = [c.end_byte for c in chunks]
    assert all(later > earlier for earlier, later in zip(ends, ends[1:], strict=False))


@pytest.mark.parametrize(
    "model_id,effort",
    [
        ("gpt-6.2-sol", "low"),
        ("terra", "medium"),
        ("terra-medium", "medium"),
        ("gpt-6.2-sol", "medium"),
    ],
)
def test_runtime_launchable_calibrated_scouts_accepted(model_id: str, effort: str) -> None:
    scout = _calibrated_scout(model_id=model_id, effort=effort)
    validate_tier1_policy(
        domain="code",
        policy=CoverageBatchPolicy(5, 5),
        scout=scout,
        mechanism="A_direct_triad_with_repo_invariants",
        batch_size=5,
    )


@pytest.mark.parametrize(
    "bad_model",
    ["flash_lite", "flash-lite", "gemini-2.0-flash-lite", "gemini-2.5-flash-lite", ""],
)
def test_calibrated_scout_rejects_prohibited_solo_models(bad_model: str) -> None:
    with pytest.raises(DomainSdkError, match="prohibited"):
        _calibrated_scout(model_id=bad_model).validate()


def test_calibrated_scout_rejects_wrong_tier_bad_effort_and_missing_receipt() -> None:
    with pytest.raises(DomainSdkError, match="scout_tier"):
        CalibratedScoutSpec(
            scout_tier="uncalibrated_tier",
            model_id="gpt-6.2-sol",
            effort="low",
            calibration_receipt_sha="a" * 64,
        ).validate()

    with pytest.raises(DomainSdkError, match="effort"):
        CalibratedScoutSpec(
            scout_tier=CALIBRATED_SCOUT_TIER,
            model_id="gpt-6.2-sol",
            effort="extreme",
            calibration_receipt_sha="a" * 64,
        ).validate()

    with pytest.raises(DomainSdkError, match="calibration_receipt_sha"):
        CalibratedScoutSpec(
            scout_tier=CALIBRATED_SCOUT_TIER,
            model_id="gpt-6.2-sol",
            effort="low",
            calibration_receipt_sha="not-a-sha",
        ).validate()

    with pytest.raises(DomainSdkError, match="batch_size"):
        validate_tier1_policy(
            domain="code",
            policy=CoverageBatchPolicy(5, 5),
            scout=_calibrated_scout(),
            mechanism="A_direct_triad",
            batch_size=6,
        )

    with pytest.raises(DomainSdkError, match="Mechanism A"):
        validate_tier1_policy(
            domain="writing",
            policy=GENERAL_BATCH_POLICY,
            scout=_calibrated_scout(),
            mechanism="summary_compressed_b",
            batch_size=5,
        )


def test_incremental_coverage_o_delta_and_five_ingestion_done_meters() -> None:
    targets = [
        CoverageTarget(f"m{i}.go", f"package p\nfunc F{i}() {{}}\n", "code", "slice1")
        for i in range(10)
    ]
    cached = {
        AttestationKey(t.anchor_id, 0, sha256_text(t.content), "slice1", "v1", "pol1").digest()
        for t in targets[:9]
    }
    plan = plan_incremental_coverage(
        targets,
        cached,
        sensor_version="v1",
        policy_context_sha="pol1",
        domain="code",
        policy=CoverageBatchPolicy(5, 5),
        scout=_calibrated_scout("terra-medium", "medium"),
    )
    assert plan["delta_chunks"] == 1
    assert plan["total_chunks"] == 10
    assert plan["meters"]["anchors_pct"] == 100.0
    assert plan["meters"]["attestations_fresh_pct"] == 90.0
    assert plan["meters"]["ingestion_done"] is False
    assert plan["policy"]["scout"]["model_id"] == "terra-medium"

    blocked = compute_coverage_meters(
        total_anchors=10,
        indexed_anchors=10,
        static_flags_open=0,
        stage5_hits=1,
        total_chunks=20,
        fresh_chunks=20,
        escalations_open=0,
    )
    assert blocked["meters"]["ingestion_done"] is False


@pytest.mark.parametrize("fresh_chunks", [19, 20])
def test_coverage_meters_accept_freshness_threshold(fresh_chunks: int) -> None:
    done_doc = compute_coverage_meters(
        total_anchors=10,
        indexed_anchors=10,
        static_flags_open=0,
        stage5_hits=0,
        total_chunks=20,
        fresh_chunks=fresh_chunks,
        escalations_open=0,
    )
    assert done_doc["meters"]["ingestion_done"] is True
    assert done_doc["meters"]["anchors_pct"] == 100.0
    assert done_doc["meters"]["attestations_fresh_pct"] == fresh_chunks * 5.0
    assert "incomplete_reason" not in done_doc
    assert set(done_doc["meters"].keys()) == {
        "anchors_pct",
        "static_flags_open",
        "stage5_hits",
        "attestations_fresh_pct",
        "escalations_open",
        "ingestion_done",
    }


@pytest.mark.parametrize(
    ("total_anchors", "total_chunks", "expected_anchors_pct", "expected_fresh_pct"),
    [(0, 0, 0.0, 0.0), (10, 0, 100.0, 0.0), (0, 10, 0.0, 100.0)],
)
@pytest.mark.parametrize(("min_anchors_pct", "min_fresh_pct"), [(100.0, 95.0), (0.0, 0.0)])
def test_coverage_meters_require_anchors_and_chunks(
    total_anchors: int,
    total_chunks: int,
    expected_anchors_pct: float,
    expected_fresh_pct: float,
    min_anchors_pct: float,
    min_fresh_pct: float,
) -> None:
    report = compute_coverage_meters(
        total_anchors=total_anchors,
        indexed_anchors=total_anchors,
        static_flags_open=0,
        stage5_hits=0,
        total_chunks=total_chunks,
        fresh_chunks=total_chunks,
        escalations_open=0,
        min_anchors_pct=min_anchors_pct,
        min_fresh_pct=min_fresh_pct,
    )
    assert report["meters"]["anchors_pct"] == expected_anchors_pct
    assert report["meters"]["attestations_fresh_pct"] == expected_fresh_pct
    assert report["meters"]["ingestion_done"] is False
    assert report["incomplete_reason"] == "no_eligible_units"


def test_incremental_coverage_with_no_targets_schedules_no_work() -> None:
    plan = plan_incremental_coverage(
        [],
        {"previous-attestation"},
        sensor_version="v1",
        policy_context_sha="pol1",
        domain="generic",
        policy=GENERAL_BATCH_POLICY,
        scout=_calibrated_scout(),
    )
    assert plan["batches"] == []
    assert plan["delta_chunks"] == plan["total_chunks"] == 0
    assert plan["meters"]["anchors_pct"] == 0.0
    assert plan["meters"]["attestations_fresh_pct"] == 0.0
    assert plan["meters"]["ingestion_done"] is False
    assert plan["incomplete_reason"] == "no_eligible_units"


def test_empty_byte_span_never_reports_ingestion_done_even_when_cached() -> None:
    empty_target = CoverageTarget("empty-media.png", "", "media", "slice-empty")
    cached_empty = {
        AttestationKey(
            empty_target.anchor_id, 0, sha256_text(""), "slice-empty", "v1", "pol1"
        ).digest()
    }
    plan = plan_incremental_coverage(
        [empty_target],
        cached_empty,
        sensor_version="v1",
        policy_context_sha="pol1",
        domain="media",
        policy=GENERAL_BATCH_POLICY,
        scout=_calibrated_scout(),
    )
    assert plan["total_chunks"] == 1
    assert plan["delta_chunks"] == 1
    assert plan["meters"]["ingestion_done"] is False
    assert plan["incomplete_reason"] == "empty_byte_span"
    assert plan["meters"]["anchors_pct"] == 0.0
    assert plan["meters"]["attestations_fresh_pct"] == 0.0
    assert plan["totals"]["empty_span_chunks"] == 1


def _probe_evidence(**overrides: object) -> dict[str, object]:
    return {
        "status": "succeeded",
        "sensor_id": "target-size",
        "sensor_layer": "rendered_geometry",
        "predicate_owner": "surface-contract",
        "scope_ref": "fixture-roster@1",
        "evidence_ref": "fixture-run@2",
        "eligible": 2,
        "inspected": 2,
        "not_applicable": 1,
        "violation_count": 0,
        **overrides,
    }


@pytest.mark.parametrize(
    ("evidence", "reason", "coverage_pct", "unknown"),
    [
        ({}, "missing_probe_evidence", 0.0, None),
        (_probe_evidence(eligible=0, inspected=0), "no_probe_subjects", 0.0, 0),
        (_probe_evidence(inspected=0), "incomplete_probe_coverage", 0.0, 2),
        (_probe_evidence(inspected=1), "incomplete_probe_coverage", 50.0, 1),
        (
            _probe_evidence(status="failed", violation_count=None),
            "probe_failed",
            0.0,
            2,
        ),
        (
            _probe_evidence(status="not_run", inspected=0, violation_count=None),
            "probe_not_run",
            0.0,
            2,
        ),
        (_probe_evidence(violation_count=1), "probe_violations", 100.0, 0),
        (_probe_evidence(), None, 100.0, 0),
    ],
)
def test_cached_coverage_requires_qualified_probe_when_supplied(
    evidence: dict[str, object], reason: str | None, coverage_pct: float, unknown: int | None,
) -> None:
    target = CoverageTarget("surface", "layout", "generic")
    cached = {AttestationKey("surface", 0, sha256_text("layout"), "", "v1", "pol1").digest()}
    plan = plan_incremental_coverage(
        [target],
        cached,
        sensor_version="v1",
        policy_context_sha="pol1",
        domain="generic",
        policy=GENERAL_BATCH_POLICY,
        scout=_calibrated_scout(),
        probe_evidence=evidence,
    )
    assert plan["sensor_layer"] == "sdk_coverage"
    assert plan["delta_chunks"] == 0
    assert plan["meters"]["ingestion_done"] is (reason is None)
    assert plan.get("incomplete_reason") == reason
    probe = plan["probe_evidence"]
    assert probe["coverage_pct"] == coverage_pct
    assert probe.get("coverage_unknown") == unknown
    if evidence:
        assert probe["sensor_layer"] == "rendered_geometry"
        assert probe["predicate_owner"] == "surface-contract"
        assert probe["scope_ref"] == "fixture-roster@1"
        assert probe["not_applicable"] == 1
        if coverage_pct == 0.0:
            assert probe["violation_count"] is None


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"sensor_layer": ""}, "sensor_layer"),
        ({"evidence_ref": ""}, "evidence_ref"),
        ({"inspected": 3}, "exceeds eligible"),
        ({"eligible": True}, "non-negative integers"),
        ({"status": "failed"}, "cannot report a violation_count"),
    ],
)
def test_invalid_probe_evidence_is_rejected(overrides: dict[str, object], message: str) -> None:
    with pytest.raises(DomainSdkError, match=message):
        compute_coverage_meters(
            total_anchors=1,
            indexed_anchors=1,
            static_flags_open=0,
            stage5_hits=0,
            total_chunks=1,
            fresh_chunks=1,
            escalations_open=0,
            probe_evidence=_probe_evidence(**overrides),
        )


def test_registered_policy_is_independent_of_domain_name():
    for name in ('opaque-one', 'opaque-two', 'code', 'code-workflows'):
        for limit in (5, 10):
            policy = CoverageBatchPolicy(limit, limit)
            plan = plan_incremental_coverage([], set(), sensor_version='1', policy_context_sha='policy',
                                             domain=name, scout=_calibrated_scout(), policy=policy)
            assert plan['policy']['batch_size'] == limit
            validate_tier1_policy(domain=name, scout=_calibrated_scout(), mechanism='mechanism_a',
                                  batch_size=limit, policy=policy)
            with pytest.raises(DomainSdkError):
                validate_tier1_policy(domain=name, scout=_calibrated_scout(), mechanism='mechanism_a',
                                      batch_size=limit+1, policy=policy)
    with pytest.raises(DomainSdkError):
        CoverageBatchPolicy(True, 1)
    with pytest.raises(DomainSdkError, match='unbound'):
        plan_incremental_coverage([], set(), sensor_version='1', policy_context_sha='p',
                                  domain='opaque', scout=_calibrated_scout())
