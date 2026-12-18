"""Tests for lifecycle.py and coverage.py: 4-stage lifecycle, seams, chunking, scout policy."""

from __future__ import annotations

import pytest

from managed_ai_domain_sdk import (
    CoverageBatchPolicy, GENERAL_BATCH_POLICY,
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


def _calibrated_scout(model_id: str = "synthetic-observer", effort: str = "standard") -> CalibratedScoutSpec:
    return CalibratedScoutSpec(
        scout_tier="observer",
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


@pytest.mark.parametrize(
    "model_id,effort",
    [
        ("observer-a", "low"),
        ("observer-b", "medium"),
        ("custom-lightweight-model", ""),
        ("observer-c", "high"),
    ],
)
def test_observer_specs_accepted_without_model_or_tier_bans(model_id: str, effort: str) -> None:
    scout = _calibrated_scout(model_id=model_id, effort=effort)
    validate_tier1_policy(
        domain="alpha",
        policy=CoverageBatchPolicy(5, 5),
        scout=scout,
        mechanism="direct",
        batch_size=5,
    )


def test_observer_spec_validates_structural_fields_only() -> None:
    with pytest.raises(DomainSdkError, match="model_id"):
        _calibrated_scout(model_id="   ").validate()

    with pytest.raises(DomainSdkError, match="calibration_receipt_sha"):
        CalibratedScoutSpec(
            scout_tier="observer",
            model_id="observer-a",
            effort="low",
            calibration_receipt_sha="not-a-sha",
        ).validate()

    # Empty calibration_receipt_sha and arbitrary scout_tier are permitted structurally
    CalibratedScoutSpec(model_id="observer-a").validate()

    with pytest.raises(DomainSdkError, match="batch_size"):
        validate_tier1_policy(
            domain="alpha",
            policy=CoverageBatchPolicy(5, 5),
            scout=_calibrated_scout(),
            mechanism="direct",
            batch_size=6,
        )

    with pytest.raises(DomainSdkError, match="mechanism"):
        validate_tier1_policy(
            domain="beta",
            policy=GENERAL_BATCH_POLICY,
            scout=_calibrated_scout(),
            mechanism="   ",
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


_ASCII_MULTILINE_40 = "".join(f"line {i:03d} of the multiline ascii body\n" for i in range(40))
_PROGRESS_GRID_CORPORA = {
    "ascii_multiline": "".join(f"line {i} some multiline ascii text here\n" for i in range(120)),
    "cli_rows": "".join(f"row_{i:04d} content_payload_mid_{i}\n" for i in range(850)),
    "mixed_utf8_multiline": "".join(
        f"été {i} \U0001F600 résumé\n" for i in range(150)
    ),
    "cjk_no_newline": "中文" * 600,
    "emoji_no_newline": "\U0001F600" * 400,
    "ascii_no_newline": "x" * 2000,
}


def _forward_aligned_limit(raw: bytes, offset: int) -> int:
    pos = min(len(raw), offset)
    while pos < len(raw) and (raw[pos] & 0xC0) == 0x80:
        pos += 1
    return pos


def _assert_strict_progress_cover(chunks: list, raw: bytes, max_chunk_bytes: int) -> None:
    assert verify_chunk_coverage(chunks, len(raw)) is True
    assert len(chunks) <= len(raw)
    for prev, cur in zip(chunks, chunks[1:], strict=False):
        assert cur.start_byte <= prev.end_byte
        assert cur.end_byte > prev.end_byte
    for chunk in chunks:
        assert chunk.end_byte <= _forward_aligned_limit(raw, chunk.start_byte + max_chunk_bytes)
        assert "�" not in chunk.text
        assert chunk.text.encode("utf-8") == raw[chunk.start_byte:chunk.end_byte]


def test_chunk_blob_end_progress_when_overlap_exceeds_half_on_multiline() -> None:
    raw = _ASCII_MULTILINE_40.encode("utf-8")
    chunks = chunk_blob(_ASCII_MULTILINE_40, max_chunk_bytes=64, overlap_bytes=34)
    _assert_strict_progress_cover(chunks, raw, 64)
    assert [(c.start_byte, c.end_byte) for c in chunks[:3]] == [(0, 37), (3, 67), (33, 74)]


@pytest.mark.parametrize("corpus", sorted(_PROGRESS_GRID_CORPORA))
def test_chunk_blob_strict_end_progress_for_every_admitted_overlap(corpus: str) -> None:
    content = _PROGRESS_GRID_CORPORA[corpus]
    raw = content.encode("utf-8")
    for max_chunk_bytes in (64, 65, 96, 128, 300, 1024):
        for overlap_bytes in range(max_chunk_bytes):
            chunks = chunk_blob(
                content, max_chunk_bytes=max_chunk_bytes, overlap_bytes=overlap_bytes
            )
            _assert_strict_progress_cover(chunks, raw, max_chunk_bytes)


def test_chunk_blob_end_progress_when_next_start_sits_inside_previous_wide_chars() -> None:
    content = (
        "aaaéa\U0001F600aaaa\U0001F600aaaaaaéaéaaaaaéé中éaa\n"
        "a\né中a\U0001F600aaaéaaéa"
    )
    raw = content.encode("utf-8")
    assert len(raw) == 68
    chunks = chunk_blob(content, max_chunk_bytes=64, overlap_bytes=63)
    _assert_strict_progress_cover(chunks, raw, 64)


def test_verify_chunk_coverage_still_rejects_repeated_end_and_gap() -> None:
    from managed_ai_domain_sdk import BlobChunk, sha256_bytes

    raw = _ASCII_MULTILINE_40.encode("utf-8")
    total = len(raw)

    def chunk(index: int, start: int, end: int) -> BlobChunk:
        return BlobChunk(index, start, end, sha256_bytes(raw[start:end]), "")

    repeated_end = [chunk(0, 0, 37), chunk(1, 3, 37), chunk(2, 30, total)]
    gap = [chunk(0, 0, 37), chunk(1, 40, total)]
    assert verify_chunk_coverage(repeated_end, total) is False
    assert verify_chunk_coverage(gap, total) is False
    assert verify_chunk_coverage([chunk(0, 0, 37), chunk(1, 30, total)], total) is True


def test_chunk_blob_keeps_base_verified_boundaries() -> None:
    from managed_ai_domain_sdk import sha256_bytes

    within_half = chunk_blob(_ASCII_MULTILINE_40, max_chunk_bytes=64, overlap_bytes=16)
    expected_within_half = [(0, 37)] + [(37 * k - 16, 37 * k + 37) for k in range(1, 40)]
    assert [(c.start_byte, c.end_byte) for c in within_half] == expected_within_half

    no_newline = chunk_blob("x" * 300, max_chunk_bytes=64, overlap_bytes=50)
    expected_no_newline = [(14 * k, 14 * k + 64) for k in range(17)] + [(238, 300)]
    assert [(c.start_byte, c.end_byte) for c in no_newline] == expected_no_newline
    assert [c.chunk_index for c in no_newline] == list(range(18))

    rows = "".join(f"row_{i:04d} content_payload_mid_{i}\n" for i in range(850))
    default_chunks = chunk_blob(rows)
    assert [(c.start_byte, c.end_byte) for c in default_chunks] == [
        (0, 12265),
        (11241, 23518),
        (22494, 27940),
    ]
    raw_rows = rows.encode("utf-8")
    assert [c.chunk_blob_hash for c in default_chunks] == [
        sha256_bytes(raw_rows[c.start_byte:c.end_byte]) for c in default_chunks
    ]


def test_incremental_coverage_plans_every_admitted_overlap_on_multiline_content() -> None:
    target = CoverageTarget("notes.md", _ASCII_MULTILINE_40, "generic", "slice1")
    plan = plan_incremental_coverage(
        [target],
        set(),
        sensor_version="v1",
        policy_context_sha="pol1",
        domain="generic",
        policy=GENERAL_BATCH_POLICY,
        scout=_calibrated_scout(),
        max_chunk_bytes=64,
        overlap_bytes=34,
    )
    expected = chunk_blob(_ASCII_MULTILINE_40, max_chunk_bytes=64, overlap_bytes=34)
    assert plan["total_chunks"] == len(expected)

    with pytest.raises(DomainSdkError):
        plan_incremental_coverage(
            [target],
            set(),
            sensor_version="v1",
            policy_context_sha="pol1",
            domain="generic",
            policy=GENERAL_BATCH_POLICY,
            scout=_calibrated_scout(),
            max_chunk_bytes=64,
            overlap_bytes=64,
        )


@pytest.mark.parametrize("with_scout", [True, False])
def test_incremental_coverage_batches_stale_delta_in_order(with_scout: bool) -> None:
    targets = [CoverageTarget(f"a{i}", f"body {i}\n", "code", "slice1") for i in range(5)]
    cached = {
        AttestationKey("a1", 0, sha256_text("body 1\n"), "slice1", "v1", "pol1").digest(),
    }
    scout = _calibrated_scout() if with_scout else None
    plan = plan_incremental_coverage(
        targets,
        cached,
        sensor_version="v1",
        policy_context_sha="pol1",
        domain="code",
        policy=CoverageBatchPolicy(2, 2),
        scout=scout,
        mechanism="direct",
        batch_size=2,
    )
    assert plan["delta_chunks"] == 4
    assert [b["batch_index"] for b in plan["batches"]] == [0, 1]
    assert [b["item_count"] for b in plan["batches"]] == [2, 2]
    items = [i for b in plan["batches"] for i in b["items"]]
    assert [i["attestation_key"]["anchor_id"] for i in items] == ["a0", "a2", "a3", "a4"]
    for batch in plan["batches"]:
        assert batch["mechanism"] == "direct"
        assert ("scout" in batch) is with_scout
        assert ("scout" in plan["policy"]) is with_scout
