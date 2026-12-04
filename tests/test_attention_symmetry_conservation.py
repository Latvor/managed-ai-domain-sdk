"""Tests for attention.py: orthogonal queues, Jaccard symmetry, T->T conservation, cost-flow."""

from __future__ import annotations

import pytest

from managed_ai_domain_sdk import (
    AttentionCandidate,
    CostFlowStep,
    DomainSdkError,
    audit_conservation,
    audit_peer_symmetry,
    build_attention_queues,
    compute_compounding_cost,
)


def test_orthogonal_r_known_and_u_graph_queues_strictly_separate() -> None:
    doc = build_attention_queues(
        [
            AttentionCandidate("connected_hub", i_pot=0.85, c_graph=0.92, dominant_axis="state"),
            AttentionCandidate("stealth_deg0_seam", i_pot=0.85, c_graph=0.04, dominant_axis="wire"),
            AttentionCandidate("mid_module", i_pot=0.50, c_graph=0.50, dominant_axis="pred"),
        ]
    )
    assert doc["queues_strictly_separate"] is True
    assert doc["known_graph_risk_queue"][0]["entity_id"] == "connected_hub"
    assert doc["graph_underrepresentation_queue"][0]["entity_id"] == "stealth_deg0_seam"
    assert doc["known_graph_risk_queue"][0]["r_known"] > 0.75
    assert doc["graph_underrepresentation_queue"][0]["u_graph"] > 0.80


def test_attention_queues_reject_out_of_range_and_duplicates() -> None:
    with pytest.raises(DomainSdkError, match="i_pot"):
        build_attention_queues([AttentionCandidate("a", i_pot=1.5, c_graph=0.5)])
    with pytest.raises(DomainSdkError, match="duplicate"):
        build_attention_queues(
            [
                AttentionCandidate("a", i_pot=0.5, c_graph=0.5),
                AttentionCandidate("a", i_pot=0.6, c_graph=0.4),
            ]
        )


def test_peer_symmetry_across_code_handlers_and_sql_queries() -> None:
    # Two unrelated peer groups: HTTP handlers AND SQL repositories (zero domain hardcoding!)
    incidence = {
        "handler_users": ["auth_middleware", "rate_limit", "audit_log", "ctx_timeout"],
        "handler_orders": ["auth_middleware", "rate_limit", "audit_log", "ctx_timeout"],
        "handler_billing": ["auth_middleware", "rate_limit", "audit_log", "ctx_timeout"],
        "handler_admin": ["auth_middleware", "rate_limit", "ctx_timeout"],  # missing audit_log!
        "query_accounts": ["tenant_scope", "prepared_stmt", "row_limit"],
        "query_invoices": ["tenant_scope", "prepared_stmt", "row_limit"],
        "query_tokens": ["tenant_scope", "prepared_stmt", "row_limit"],
        "query_audit": ["prepared_stmt", "row_limit"],  # missing tenant_scope!
    }
    res = audit_peer_symmetry(incidence, jaccard_threshold=0.50, min_column_density=0.75)
    assert len(res["peer_groups"]) == 2
    assert res["hole_count"] == 2
    found = {(h["entity_id"], h["column"]) for h in res["holes"]}
    assert found == {("handler_admin", "audit_log"), ("query_audit", "tenant_scope")}


def test_peer_symmetry_across_web_pages_and_writing_sections() -> None:
    incidence = {
        "page_pricing": ["canonical_cta", "evidence_anchor", "footer_legal", "brand_lockup"],
        "page_security": ["canonical_cta", "evidence_anchor", "footer_legal", "brand_lockup"],
        "page_domains": ["canonical_cta", "evidence_anchor", "footer_legal", "brand_lockup"],
        "page_onboarding": [
            "canonical_cta",
            "footer_legal",
            "brand_lockup",
        ],  # missing evidence_anchor!
        "singleton_404": ["minimal_header"],
    }
    res = audit_peer_symmetry(
        incidence, jaccard_threshold=0.50, min_column_density=0.75, min_peer_group_size=3
    )
    assert res["hole_count"] == 1
    assert res["holes"][0]["entity_id"] == "page_onboarding"
    assert res["holes"][0]["column"] == "evidence_anchor"
    assert res["holes"][0]["column_density"] == 0.75


def test_peer_symmetry_clean_group_reports_zero_holes() -> None:
    res = audit_peer_symmetry(
        {
            "sec_1": ["claim_pin", "audience_scope", "modality_tag"],
            "sec_2": ["claim_pin", "audience_scope", "modality_tag"],
            "sec_3": ["claim_pin", "audience_scope", "modality_tag"],
        }
    )
    assert res["hole_count"] == 0


def test_conservation_catches_rotate_api_key_regression_and_clean_rotation() -> None:
    broken = audit_conservation(
        transformation_id="RotateAPIKey",
        before_fields={
            "key_hash": "old_h",
            "expires_at": "2027-01-01",
            "scopes": ["read", "write"],
            "tenant_id": "t1",
        },
        after_fields={"key_hash": "new_h", "expires_at": None, "tenant_id": "t1"},
        protected_keys=["expires_at", "scopes", "tenant_id"],
        allowed_mutations=["key_hash"],
    )
    assert broken["conserved"] is False
    assert broken["violation_count"] == 2
    by_field = {v["field"]: v["kind"] for v in broken["violations"]}
    assert by_field == {
        "expires_at": "mutated_protected_field",
        "scopes": "dropped_protected_field",
    }

    clean = audit_conservation(
        transformation_id="RotateAPIKey",
        before_fields={
            "key_hash": "old_h",
            "expires_at": "2027-01-01",
            "scopes": ["read"],
            "tenant_id": "t1",
        },
        after_fields={
            "key_hash": "new_h",
            "expires_at": "2027-01-01",
            "scopes": ["read"],
            "tenant_id": "t1",
        },
        protected_keys=["expires_at", "scopes", "tenant_id"],
        allowed_mutations=["key_hash"],
    )
    assert clean["conserved"] is True
    assert clean["violation_count"] == 0


def test_conservation_catches_copy_summary_claim_drift() -> None:
    drift = audit_conservation(
        transformation_id="LandingSummaryRewrite",
        before_fields={
            "access_mode": "invite_only",
            "price_unit": "per workspace/month",
            "headline": "Old",
        },
        after_fields={
            "access_mode": "self_serve_free_trial",
            "price_unit": "per workspace/month",
            "headline": "New",
        },
        protected_keys=["access_mode", "price_unit"],
        allowed_mutations=["headline"],
    )
    assert drift["conserved"] is False
    assert drift["violations"][0]["field"] == "access_mode"


def test_compounding_cost_ranks_highest_daily_leverage() -> None:
    doc = compute_compounding_cost(
        [
            CostFlowStep("boot_init", daily_frequency=2.0, unit_cost=10.0),
            CostFlowStep(
                "hot_json_reencode", daily_frequency=50_000.0, unit_cost=0.004, loop_multiplier=2.0
            ),
            CostFlowStep("auth_hop_friction", daily_frequency=500.0, unit_cost=0.10),
        ],
        horizon_days=30,
    )
    assert doc["top_leverage_step"] == "hot_json_reencode"
    assert doc["total_daily_cost"] == pytest.approx(470.0)
    assert doc["horizon_compounding_cost"] == pytest.approx(14_100.0)
    assert doc["annual_compounding_cost"] == pytest.approx(470.0 * 365.0)
    assert doc["ranked_steps"][0]["daily_cost_share"] > 0.85


def test_compounding_cost_rejects_invalid_inputs() -> None:
    with pytest.raises(DomainSdkError, match="at least one"):
        compute_compounding_cost([])
    with pytest.raises(DomainSdkError, match="loop_multiplier"):
        compute_compounding_cost(
            [CostFlowStep("s1", daily_frequency=1.0, unit_cost=1.0, loop_multiplier=0.0)]
        )
    with pytest.raises(DomainSdkError, match="duplicate step_id"):
        compute_compounding_cost(
            [
                CostFlowStep("dup", daily_frequency=1.0, unit_cost=1.0),
                CostFlowStep("dup", daily_frequency=2.0, unit_cost=2.0),
            ]
        )


@pytest.mark.parametrize(
    "domain_label,entities,expected_hole",
    [
        (
            "user_journeys",
            {
                "j_signup": ["a11y_focus", "error_recovery", "progress_cue", "exit_link"],
                "j_billing": ["a11y_focus", "error_recovery", "progress_cue", "exit_link"],
                "j_invite": ["a11y_focus", "error_recovery", "progress_cue", "exit_link"],
                "j_oauth": ["a11y_focus", "progress_cue", "exit_link"],
            },
            ("j_oauth", "error_recovery"),
        ),
        (
            "api_endpoints",
            {
                "ep_list": ["etag", "pagination", "schema_pin"],
                "ep_search": ["etag", "pagination", "schema_pin"],
                "ep_export": ["etag", "pagination", "schema_pin"],
                "ep_feed": ["etag", "schema_pin"],
            },
            ("ep_feed", "pagination"),
        ),
        (
            "prose_chapters",
            {
                "ch_1": ["motif_anchor", "evidence_cite", "cadence_ok"],
                "ch_2": ["motif_anchor", "evidence_cite", "cadence_ok"],
                "ch_3": ["motif_anchor", "evidence_cite", "cadence_ok"],
                "ch_4": ["motif_anchor", "cadence_ok"],
            },
            ("ch_4", "evidence_cite"),
        ),
    ],
)
def test_peer_symmetry_zero_domain_hardcoding_matrix(
    domain_label: str,
    entities: dict[str, list[str]],
    expected_hole: tuple[str, str],
) -> None:
    res = audit_peer_symmetry(entities, jaccard_threshold=0.50, min_column_density=0.75)
    assert res["hole_count"] == 1, domain_label
    assert (res["holes"][0]["entity_id"], res["holes"][0]["column"]) == expected_hole


@pytest.mark.parametrize(
    "i_pot,c_graph,exp_r,exp_u",
    [
        (1.0, 1.0, 1.0, 0.0),
        (1.0, 0.0, 0.0, 1.0),
        (0.8, 0.25, 0.2, 0.6),
        (0.6, 0.5, 0.3, 0.3),
    ],
)
def test_attention_r_known_u_graph_exact_decomposition(
    i_pot: float, c_graph: float, exp_r: float, exp_u: float
) -> None:
    doc = build_attention_queues([AttentionCandidate("node", i_pot=i_pot, c_graph=c_graph)])
    row = doc["known_graph_risk_queue"][0]
    assert row["r_known"] == pytest.approx(exp_r)
    assert row["u_graph"] == pytest.approx(exp_u)
    assert row["r_known"] + row["u_graph"] == pytest.approx(i_pot)


def test_local_recue_requires_current_group_and_native_orientation():
    import hashlib
    import json
    from copy import deepcopy
    from dataclasses import replace
    import pytest
    from managed_ai_domain_sdk import DomainSdkError, check_recue
    from managed_ai_domain_sdk.attention import VerifiedAnchorIssuance, VerifiedOrientation
    from test_inquiry import turn_fixture
    from test_inquiry_wire import fixture

    prepared, admission, ack = turn_fixture()
    proof = VerifiedAnchorIssuance(prepared, admission, ack, 'initial')
    check_recue(prepared, admission, ack, resolve_issuance=lambda p,a:proof,
                resolve_orientation=lambda c,r:None)
    changed = deepcopy(prepared);changed['anchor']['anchor_id']='fresh'
    with pytest.raises(DomainSdkError):
        check_recue(changed, admission, ack, resolve_issuance=lambda p,a:proof,
                    resolve_orientation=lambda c,r:None)
    cue = {'schema':'cluster-orientation-cue/1','cue_digest':'a'*64,'entered_clusters':['new'],
           'entry_sources':{'new':[{'ref':'entry'}]}, 'seam_contract':None}
    receipt = {'schema':'orientation-receipt/1','cue_digest':'a'*64,'oriented_clusters':['new'],
               'consulted_sources':['entry'],'prior_defaults_overridden':[],'seam_ownership':{}}
    cue_raw,receipt_raw=json.dumps(cue).encode(),json.dumps(receipt).encode()
    cue_pin,receipt_pin=fixture('GraphRefV2'),fixture('GraphRefV2')
    cue_pin['body_digest']=hashlib.sha256(cue_raw).hexdigest()
    receipt_pin['body_digest']=hashlib.sha256(receipt_raw).hexdigest()
    prepared['crossing_context_ref']=cue_pin;ack['orientation_receipt_ref']=receipt_pin
    proof=VerifiedAnchorIssuance(prepared,admission,ack,'crossing')
    orientation=VerifiedOrientation(cue_pin,receipt_pin,'native-owner',cue_raw,receipt_raw,'a'*64)
    check_recue(prepared,admission,ack,resolve_issuance=lambda p,a:proof,resolve_orientation=lambda c,r:orientation)
    with pytest.raises(DomainSdkError):
        check_recue(prepared,admission,ack,resolve_issuance=lambda p,a:proof,
                    resolve_orientation=lambda c,r:replace(orientation,receipt_bytes=b'{}'))
