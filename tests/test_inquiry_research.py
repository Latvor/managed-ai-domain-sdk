"""Claim-specific local boundary and transfer digest controls."""
from dataclasses import replace

import pytest

from managed_ai_domain_sdk import DomainSdkError, evaluate_local_boundary, assess_finding_delivery
from managed_ai_domain_sdk.inquiry import VerifiedLocalBoundary
from managed_ai_domain_sdk.inquiry_codec import finding_transfer_digest
from test_inquiry_wire import fixture


def test_local_boundary_retains_reachable_work():
    question=fixture('Question'); search=fixture('LocalSearch'); proposal=fixture('SettlementProposal')
    proposal.update(local_search=search,criterion=question['answer_criterion'],open_work=[])
    ref=fixture('GraphRefV2')
    proof=VerifiedLocalBoundary(question,search,proposal['basis'],(ref,),(),search['external_need'])
    assert evaluate_local_boundary(question,search,proposal,resolve_boundary=lambda s,q:proof)=='pending'
    external=replace(proof,reachable_discriminators=())
    assert evaluate_local_boundary(question,search,proposal,resolve_boundary=lambda s,q:external)=='local_boundary'
    assert evaluate_local_boundary(question,search,proposal,resolve_boundary=lambda s,q:replace(external,withheld=(ref,)))=='partial'


def test_finding_delivery_does_not_grant_wake():
    finding=fixture('ResearchFindingV1'); finding['transfer_digest']=finding_transfer_digest(finding)
    delivery=fixture('FindingDelivery');delivery.update(inquiry_id=finding['inquiry_id'],generation=finding['generation'],transfer_digest=finding['transfer_digest'])
    assessment=assess_finding_delivery(delivery,finding,current_subscriber=delivery['receiver'],current_basis=delivery['expected_basis'],evidence=[])
    assert not assessment.qualified_claim_ids
    assert assessment.withheld_claim_ids
    assert 'receiver commit required' in assessment.reason
    with pytest.raises(DomainSdkError):
        assess_finding_delivery({**delivery,'generation':delivery['generation']+1},finding,current_subscriber=delivery['receiver'],current_basis=delivery['expected_basis'],evidence=[])
