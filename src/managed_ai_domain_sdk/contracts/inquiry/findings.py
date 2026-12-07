"""Outbound inquiry requests, graded findings, deliveries and external watches.

Shapes do not confer authority. Pure data: no I/O, no effects.
"""
from typing import Literal, TypedDict

from .frontier import LocalSearch
from .receipts import EffectState
from .refs import Fence, GraphRefV2, PerspectiveBasis, Residual, SourceCut, Subscriber


Authorization = TypedDict('Authorization', {
    'confidentiality': 'str',
    'disclosure_policy': 'GraphRefV2',
    'egress_limits_ref': 'GraphRefV2',
    'execution_policy': 'GraphRefV2',
    'read_grants': 'list[GraphRefV2]',
    'retrieval_policy': 'GraphRefV2',
    'slice_grants': 'list[GraphRefV2]',
})

type EvidenceGrade = Literal['SOURCE_VERIFIED_LOCAL', 'SOURCE_VERIFIED_CROSS_REPO', 'PARTIAL_SLICE_INGESTED', 'EMPIRICALLY_OBSERVED', 'OFFICIAL_DOC_CITED', 'MAINTAINER_ANSWER_CITED']

type EvidencePolarity = Literal['supports', 'opposes', 'limits']

ExternalEvidence = TypedDict('ExternalEvidence', {
    'acquired_at': 'str',
    'authority_receipt': 'GraphRefV2',
    'content_digest': 'str',
    'limits': 'list[str]',
    'locator': 'str',
    'pin': 'GraphRefV2',
    'selector': 'str',
    'source_kind': 'str',
    'version_scope': 'str',
})

ExternalInquiry = TypedDict('ExternalInquiry', {
    'aliases': 'list[str]',
    'answer_ref': 'GraphRefV2 | None',
    'canonical_url': 'str | None',
    'cursor': 'str | None',
    'dedup_receipt': 'GraphRefV2',
    'external_id': 'str',
    'generation': 'int',
    'intent_digest': 'str | None',
    'last_check_at': 'str | None',
    'next_check_at': 'str | None',
    'object_id': 'str | None',
    'owner': 'str',
    'policy': 'GraphRefV2',
    'provider': 'str',
    'question': 'Question',
    'schema': "Literal['ExternalInquiry/1']",
    'state': 'WatchState',
    'subscribers_ref': 'GraphRefV2',
    'upstream_id': 'str',
})

FindingDelivery = TypedDict('FindingDelivery', {
    'expected_basis': 'PerspectiveBasis',
    'finding': 'GraphRefV2',
    'generation': 'int',
    'inquiry_id': 'str',
    'receiver': 'Subscriber',
    'schema': "Literal['FindingDelivery/1']",
    'transfer_digest': 'str',
})

type FindingDisposition = Literal['answered', 'partial', 'awaiting', 'contradicted', 'withdrawn']

FindingPublish = TypedDict('FindingPublish', {
    'expected_revision': 'int',
    'finding': 'ResearchFindingV1',
    'schema': "Literal['FindingPublish/1']",
})

GradedClaim = TypedDict('GradedClaim', {
    'answer_criterion': 'str',
    'claim_id': 'str',
    'claim_kind': 'InquiryKind',
    'counterevidence': 'list[GraphRefV2]',
    'environment_ref': 'GraphRefV2 | None',
    'evidence': 'list[ExternalEvidence]',
    'grade': 'EvidenceGrade',
    'next_discriminator': 'str | None',
    'polarity': 'EvidencePolarity',
    'proposition': 'str',
    'research_register': 'str',
    'uncertainty': 'str',
    'version_scope': 'str',
})

type InquiryKind = Literal['behavioral', 'normative', 'other']

Question = TypedDict('Question', {
    'answer_criterion': 'str',
    'claim_kind': 'InquiryKind',
    'controls': 'list[str]',
    'decision_ref': 'GraphRefV2',
    'proposition': 'str',
    'purpose': 'str',
    'rivals': 'list[str]',
    'version_scope': 'str',
})

ResearchAck = TypedDict('ResearchAck', {
    'generation': 'int',
    'idempotency_key': 'str',
    'inquiry_id': 'str',
    'intake_ref': 'GraphRefV2 | None',
    'owner': 'str',
    'residuals': 'list[Residual]',
    'schema': "Literal['ResearchAck/1']",
    'state': 'EffectState',
})

ResearchFindingV1 = TypedDict('ResearchFindingV1', {
    'claims': 'list[GradedClaim]',
    'disposition': 'FindingDisposition',
    'eligible_subscribers_ref': 'GraphRefV2',
    'fence': 'Fence',
    'finding_id': 'str',
    'generation': 'int',
    'inquiry_id': 'str',
    'issuer': 'str',
    'previous': 'GraphRefV2 | None',
    'revision': 'int',
    'schema': "Literal['ResearchFindingV1/1']",
    'transfer_digest': 'str',
    'waits': 'list[Wait]',
})

ResearchInquiryRequestV1 = TypedDict('ResearchInquiryRequestV1', {
    'authorization': 'Authorization',
    'basis': 'PerspectiveBasis',
    'generation': 'int',
    'idempotency_key': 'str',
    'inquiry_id': 'str',
    'local_search': 'LocalSearch',
    'origin': 'ResearchOrigin',
    'question': 'Question',
    'reply': 'Subscriber',
    'request_created_at': 'str',
    'schema': "Literal['ResearchInquiryRequestV1/1']",
})

ResearchOrigin = TypedDict('ResearchOrigin', {
    'artifact_cut': 'SourceCut',
    'decision_owner': 'str',
    'domain_id': 'str',
    'namespace': 'str',
    'tenant': 'str',
    'unknown_ref': 'GraphRefV2',
})

ResearchReceiptV1 = TypedDict('ResearchReceiptV1', {
    'acknowledgement': 'GraphRefV2 | None',
    'actual_cut': 'GraphRefV2 | None',
    'expected_cut': 'GraphRefV2',
    'finding': 'GraphRefV2',
    'generation': 'int',
    'inquiry_id': 'str',
    'local_observation': 'GraphRefV2 | None',
    'retry': 'Residual | None',
    'schema': "Literal['ResearchReceiptV1/1']",
    'status': 'WakeState',
    'subscriber': 'Subscriber',
    'transfer_digest': 'str',
    'wake_id': 'str',
    'work_id': 'str',
})

Wait = TypedDict('Wait', {
    'next_check_at': 'str',
    'obligation_ref': 'GraphRefV2',
    'owner': 'str',
    'reason': 'str',
    'status': 'WaitKind',
})

type WaitKind = Literal['AWAITING_EXTERNAL_INQUIRY', 'AWAITING_OWNER_INQUIRY']

type WakeState = Literal['queued', 'resumed', 'rejected_stale', 'needs_reframe', 'cancelled', 'already_received']

type WatchState = Literal['dedupe', 'ready_to_post', 'post_pending', 'post_outcome_unknown', 'watching', 'assess_reply', 'answered', 'awaiting_owner', 'cancelled', 'transferred']

# Domain-neutral canonical aliases over frozen generation-1 inquiry wire shapes.
InquiryAck = ResearchAck
InquiryFindingV1 = ResearchFindingV1
InquiryOrigin = ResearchOrigin
InquiryReceiptV1 = ResearchReceiptV1
InquiryRequestV1 = ResearchInquiryRequestV1

__all__ = [
    'Authorization',
    'EvidenceGrade',
    'EvidencePolarity',
    'ExternalEvidence',
    'ExternalInquiry',
    'FindingDelivery',
    'FindingDisposition',
    'FindingPublish',
    'GradedClaim',
    'InquiryAck',
    'InquiryFindingV1',
    'InquiryKind',
    'InquiryOrigin',
    'InquiryReceiptV1',
    'InquiryRequestV1',
    'Question',
    'ResearchAck',
    'ResearchFindingV1',
    'ResearchInquiryRequestV1',
    'ResearchOrigin',
    'ResearchReceiptV1',
    'Wait',
    'WaitKind',
    'WakeState',
    'WatchState',
]
