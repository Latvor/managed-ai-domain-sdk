"""Closed inquiry wire values. Shapes do not confer authority."""
from typing import Literal, TypedDict


AnchorAck = TypedDict('AnchorAck', {
    'address': 'TurnAddress',
    'basis': 'PerspectiveBasis',
    'fence': 'Fence',
    'orientation_receipt_ref': 'GraphRefV2 | None',
    'receipt': 'AnchorReceipt',
    'schema': "Literal['AnchorAck/1']",
})

type AnchorEvent = Literal['turn_start', 'tool_group_resume', 'retry', 'transfer', 'changed_basis', 'inbound_evidence', 'drift']

AnchorReceipt = TypedDict('AnchorReceipt', {
    'anchor_id': 'str',
    'context_digest': 'str',
    'generation': 'str',
    'provider_call': 'ModelCall',
    'reorientation': 'str',
    'schema': "Literal['AnchorReceipt/1']",
    'turn_id': 'str',
    'unresolved': 'list[str]',
})

AskResearch = TypedDict('AskResearch', {
    'request': 'ResearchInquiryRequestV1',
})

AttentionAnchor = TypedDict('AttentionAnchor', {
    'anchor_id': 'str',
    'authority_ref': 'GraphRefV2',
    'basis': 'PerspectiveBasis',
    'context_digest': 'str',
    'disconfirming_check': 'str',
    'event': 'AnchorEvent',
    'generation': 'str',
    'immediate_question': 'str',
    'last_material_delta': 'GraphRefV2 | None',
    'lens_ref': 'GraphRefV2',
    'open_obligation_refs': 'list[GraphRefV2]',
    'receiver_id': 'str',
    'schema': "Literal['AttentionAnchor/1']",
    'turn_id': 'str',
})

AttentionDirective = TypedDict('AttentionDirective', {
    'delivery_id': 'str',
    'event': 'AttentionEvent',
    'expected_receiver_head': 'int',
    'schema': "Literal['AttentionDirective/1']",
})

AttentionEvent = TypedDict('AttentionEvent', {
    'action': 'PriorityEvent',
    'affected_predicate': 'str',
    'convention_ref': 'GraphRefV2',
    'current_basis': 'PerspectiveBasis',
    'event': 'str',
    'event_id': 'str',
    'facet': 'str',
    'first_due_at': 'str',
    'latest_safe_wake': 'str | None',
    'occurrence_id': 'str',
    'prior_basis': 'PerspectiveBasis',
    'priority': 'AttentionPriority',
    'producer': 'GraphRefV2',
    'protected_roles': 'list[str]',
    'purpose': 'str',
    'receiver': 'Subscriber',
    'receiver_duty_id': 'str',
    'residuals': 'list[Residual]',
    'schema': "Literal['AttentionEvent/1']",
})

type AttentionPriority = Literal['P0', 'P1', 'P2', 'P3']

Authorization = TypedDict('Authorization', {
    'confidentiality': 'str',
    'disclosure_policy': 'GraphRefV2',
    'egress_limits_ref': 'GraphRefV2',
    'execution_policy': 'GraphRefV2',
    'read_grants': 'list[GraphRefV2]',
    'retrieval_policy': 'GraphRefV2',
    'slice_grants': 'list[GraphRefV2]',
})

Branch = TypedDict('Branch', {
    'candidate_ids': 'list[str]',
    'judgment': 'BranchJudgment',
})

BranchJudgment = TypedDict('BranchJudgment', {
    'basis': 'PerspectiveBasis',
    'judgments': 'list[DecisionValue]',
    'mode': 'Mode',
    'overlap': 'OverlapJudgment',
})

CandidatePage = TypedDict('CandidatePage', {
    'candidates': 'list[PerspectiveCandidate]',
    'next_cursor': 'str | None',
    'residuals': 'list[Residual]',
    'schema': "Literal['CandidatePage/1']",
    'state': 'PageState',
})

type Closure = Literal['sufficient', 'local_boundary', 'partial', 'pending', 'cancelled']

Continue = TypedDict('Continue', {
    'candidate_id': 'str',
    'judgment': 'DecisionValue',
})

Cost = TypedDict('Cost', {
    'context_bytes': 'int',
    'latency_ms': 'int',
    'tokens': 'int',
})

DecisionValue = TypedDict('DecisionValue', {
    'alternatives': 'list[str]',
    'basis': 'PerspectiveBasis',
    'beneficiaries': 'list[Subscriber]',
    'candidate_id': 'str',
    'decision_ref': 'GraphRefV2',
    'discriminator': 'str',
    'expected_cost': 'Cost',
    'expected_decision_delta': 'str',
    'expected_return': 'ValueRank',
    'uncertainty': 'str',
    'why_now': 'str',
})

Defer = TypedDict('Defer', {
    'disposition': 'Disposition',
    'work_id': 'str',
})

type Direction = Literal['in', 'out']

Disposition = TypedDict('Disposition', {
    'basis': 'PerspectiveBasis',
    'cursor': 'str | None',
    'owner': 'str',
    'reason': 'str',
    'wake_condition': 'str',
    'work_id': 'str',
})

DutyRead = TypedDict('DutyRead', {
    'basis': 'PerspectiveBasis',
    'grant': 'GraphRefV2',
    'schema': "Literal['DutyRead/1']",
    'work_id': 'str',
})

type DutyState = Literal['pending', 'runnable', 'leased', 'waiting', 'returned', 'invalidated', 'cancelled']

EdgePageWrite = TypedDict('EdgePageWrite', {
    'basis': 'PerspectiveBasis',
    'batch_id': 'str',
    'coverage_ref': 'GraphRefV2',
    'expected_head': 'int',
    'grant': 'GraphRefV2',
    'residuals': 'list[Residual]',
    'schema': "Literal['EdgePageWrite/1']",
    'witnesses': 'list[EdgeWitness]',
})

EdgeWitness = TypedDict('EdgeWitness', {
    'access_scope': 'GraphRefV2',
    'asserted_by': 'str',
    'basis': 'list[GraphRefV2]',
    'direction': 'Direction',
    'discovered_at_cut': 'SourceCut',
    'effective_version': 'str',
    'extraction_method': 'str',
    'extraction_version': 'str',
    'from': 'GraphRefV2',
    'relation': 'str',
    'schema': "Literal['EdgeWitness/1']",
    'to': 'GraphRefV2 | Locator',
    'witness_id': 'str',
})

EffectReceipt = TypedDict('EffectReceipt', {
    'action_id': 'str',
    'basis': 'PerspectiveBasis',
    'effect_ref': 'GraphRefV2 | None',
    'fence': 'Fence',
    'payload_sha256': 'str',
    'pending': 'list[Residual]',
    'reason': 'str | None',
    'schema': "Literal['EffectReceipt/1']",
    'state': 'EffectState',
})

type EffectState = Literal['committed', 'pending', 'duplicate', 'stale', 'refused', 'unknown']

type EvidenceGrade = Literal['SOURCE_VERIFIED_LOCAL', 'SOURCE_VERIFIED_CROSS_REPO', 'PARTIAL_SLICE_INGESTED', 'EMPIRICALLY_OBSERVED', 'OFFICIAL_DOC_CITED', 'MAINTAINER_ANSWER_CITED']

EvidenceOffer = TypedDict('EvidenceOffer', {
    'expected_head': 'int',
    'link': 'FuelLink',
    'schema': "Literal['EvidenceOffer/1']",
})

type EvidencePolarity = Literal['supports', 'opposes', 'limits']

EvidenceReturn = TypedDict('EvidenceReturn', {
    'anchors': 'list[GraphRefV2]',
    'basis': 'PerspectiveBasis',
    'counterevidence': 'list[GraphRefV2]',
    'disclosures': 'list[str]',
    'leads': 'list[GraphRefV2]',
    'lens_ref': 'GraphRefV2',
    'observations': 'list[str]',
    'occurrence_id': 'str',
    'outcome': 'ProbeOutcome',
    'schema': "Literal['EvidenceReturn/1']",
    'unknowns': 'list[GraphRefV2]',
    'work_id': 'str',
})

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

Fence = TypedDict('Fence', {
    'actor_id': 'str',
    'anchor_id': 'str',
    'attempt_id': 'str',
    'generation': 'str',
    'registry_revision': 'str',
    'wave_revision': 'int',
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

FrontierPage = TypedDict('FrontierPage', {
    'basis': 'PerspectiveBasis',
    'enumerator_id': 'str',
    'generation': 'str',
    'input_cursor': 'str | None',
    'next_cursor': 'str | None',
    'nodes': 'list[GraphRefV2]',
    'page_receipt': 'GraphRefV2',
    'query_id': 'str',
    'residuals': 'list[Residual]',
    'schema': "Literal['FrontierPage/1']",
    'state': 'PageState',
    'witnesses': 'list[EdgeWitness]',
})

FrontierRead = TypedDict('FrontierRead', {
    'basis': 'PerspectiveBasis',
    'cursor': 'str | None',
    'directions': 'list[Direction]',
    'generation': 'str',
    'grant': 'GraphRefV2',
    'obligation_id': 'str',
    'page_bytes': 'int',
    'page_rows': 'int',
    'purpose': 'str',
    'query_id': 'str',
    'relations': 'list[str]',
    'roots': 'list[GraphRefV2]',
    'schema': "Literal['FrontierRead/1']",
    'selector': 'str',
})

FuelLink = TypedDict('FuelLink', {
    'access_scope': 'GraphRefV2',
    'affected_predicate': 'str',
    'edge_kind': 'str',
    'evidence_ref': 'GraphRefV2',
    'occurrence_id': 'str',
    'purpose': 'str',
    'receiver': 'Subscriber',
    'receiver_basis': 'PerspectiveBasis',
    'receiver_duty_id': 'str',
    'schema': "Literal['FuelLink/1']",
    'source_cut': 'SourceCut',
})

GateInput = TypedDict('GateInput', {
    'candidate': 'GraphRefV2',
    'expected_basis': 'PerspectiveBasis',
    'issued_duties_ref': 'GraphRefV2',
    'research_receipts_ref': 'GraphRefV2',
    'review_returns_ref': 'GraphRefV2',
    'schema': "Literal['GateInput/1']",
    'selector_ref': 'GraphRefV2',
})

GitSpan = TypedDict('GitSpan', {
    'blob': 'str',
    'commit': 'str',
    'content_sha256': 'str',
    'end_byte_exclusive': 'int',
    'path': 'str',
    'repo': 'str',
    'start_byte': 'int',
    'tree': 'str',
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

GraphRefV2 = TypedDict('GraphRefV2', {
    'body_digest': 'str',
    'cut': 'SourceCut',
    'locator': 'Locator',
    'revision': 'str',
    'source_edition': 'GitSpan | None',
})

type InquiryKind = Literal['behavioral', 'normative', 'other']

Investigate = TypedDict('Investigate', {
    'request': 'FrontierRead',
})

Joint = TypedDict('Joint', {
    'judgment': 'OverlapJudgment',
    'work_ids': 'list[str]',
})

LocalSearch = TypedDict('LocalSearch', {
    'cut_vector': 'list[SourceCut]',
    'enumerator_coverage': 'GraphRefV2',
    'evidence': 'list[GraphRefV2]',
    'exclusions': 'list[GraphRefV2]',
    'external_need': 'str | None',
    'residuals': 'list[Residual]',
    'slice_coverage': 'GraphRefV2',
    'visited_index': 'GraphRefV2',
})

Locator = TypedDict('Locator', {
    'graph': 'str',
    'instance': 'str',
    'key': 'str',
    'namespace': 'str',
    'tenant': 'str',
    'workspace': 'str',
})

type Mode = Literal['composed', 'branch_rejoin']

ModelCall = TypedDict('ModelCall', {
    'actor': 'str',
    'provider_receipt': 'GraphRefV2',
    'tool_call_id': 'str',
})

_NativeCommand1 = TypedDict('_NativeCommand1', {
    'arguments': 'Nominate',
    'tool': "Literal['nominate_probe']",
})

_NativeCommand2 = TypedDict('_NativeCommand2', {
    'arguments': 'Continue',
    'tool': "Literal['continue_probe']",
})

_NativeCommand3 = TypedDict('_NativeCommand3', {
    'arguments': 'Branch',
    'tool': "Literal['branch_probe']",
})

_NativeCommand4 = TypedDict('_NativeCommand4', {
    'arguments': 'Joint',
    'tool': "Literal['request_joint_probe']",
})

_NativeCommand5 = TypedDict('_NativeCommand5', {
    'arguments': 'Send',
    'tool': "Literal['send_evidence']",
})

_NativeCommand6 = TypedDict('_NativeCommand6', {
    'arguments': 'Defer',
    'tool': "Literal['defer_with_owner']",
})

_NativeCommand7 = TypedDict('_NativeCommand7', {
    'arguments': 'Settle',
    'tool': "Literal['propose_settlement']",
})

_NativeCommand8 = TypedDict('_NativeCommand8', {
    'arguments': 'Investigate',
    'tool': "Literal['read_frontier']",
})

_NativeCommand9 = TypedDict('_NativeCommand9', {
    'arguments': 'AskResearch',
    'tool': "Literal['request_research']",
})

_NativeCommand10 = TypedDict('_NativeCommand10', {
    'arguments': 'Reorganize',
    'tool': "Literal['reorganize']",
})

type NativeCommand = _NativeCommand1 | _NativeCommand2 | _NativeCommand3 | _NativeCommand4 | _NativeCommand5 | _NativeCommand6 | _NativeCommand7 | _NativeCommand8 | _NativeCommand9 | _NativeCommand10

Nominate = TypedDict('Nominate', {
    'candidate': 'PerspectiveCandidate',
})

OverlapJudgment = TypedDict('OverlapJudgment', {
    'counterevidence': 'list[GraphRefV2]',
    'independence': 'str',
    'kind': 'OverlapKind',
    'recipients': 'list[Subscriber]',
    'residuals': 'list[Residual]',
    'shared_basis': 'list[GraphRefV2]',
    'shared_predicate': 'str',
    'warrant': 'str',
})

type OverlapKind = Literal['equivalent', 'shared_evidence', 'partial', 'disjoint', 'conflicting', 'independent', 'unknown']

type PageState = Literal['more', 'exhausted', 'wait_capacity', 'withheld', 'unavailable', 'stale_cut', 'cancelled']

PerspectiveBasis = TypedDict('PerspectiveBasis', {
    'authority_revision': 'str',
    'catalog_digest': 'str',
    'cut_vector': 'list[SourceCut]',
    'episode_id': 'str',
    'purpose_revision': 'str',
    'roster_revision': 'str',
    'schema': "Literal['PerspectiveBasis/1']",
    'trajectory_edition': 'int',
    'trajectory_id': 'str',
})

PerspectiveCandidate = TypedDict('PerspectiveCandidate', {
    'basis': 'PerspectiveBasis',
    'candidate_id': 'str',
    'cost_estimate': 'Cost',
    'discriminator': 'str',
    'expected_decision_delta': 'str',
    'independence': 'str',
    'lens_ref': 'GraphRefV2',
    'question_ref': 'GraphRefV2',
    'receiver_ref': 'GraphRefV2',
    'rival': 'str',
    'schema': "Literal['PerspectiveCandidate/1']",
    'why_now': 'str',
})

PortFailure = TypedDict('PortFailure', {
    'correlation_id': 'str',
    'reason': 'str',
    'retry_condition': 'str',
    'retry_owner': 'str',
    'safe_receipt': 'str | None',
    'schema': "Literal['PortFailure/1']",
    'state': "Literal['pending', 'stale', 'refused', 'unknown']",
})

PrepareTurn = TypedDict('PrepareTurn', {
    'address': 'TurnAddress',
    'anchor': 'AttentionAnchor',
    'basis': 'PerspectiveBasis',
    'crossing_context_ref': 'GraphRefV2 | None',
    'fence': 'Fence',
    'schema': "Literal['PrepareTurn/1']",
})

type PriorityEvent = Literal['reopen', 'study', 'defer', 'retain']

type ProbeOutcome = Literal['supported', 'refuted', 'narrowed', 'unresolved', 'inaccessible']

ProbeRoster = TypedDict('ProbeRoster', {
    'after': 'str | None',
    'page_rows': 'int',
    'request': 'ReviewRequest',
    'schema': "Literal['ProbeRoster/1']",
})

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

type ReceiveState = Literal['owed', 'offered', 'acknowledged', 'applied', 'declined', 'deferred', 'rejected_stale', 'needs_reframe', 'cancelled']

ReceiverPage = TypedDict('ReceiverPage', {
    'next_cursor': 'str | None',
    'receipts': 'list[ReceiverReceipt]',
    'residuals': 'list[Residual]',
    'schema': "Literal['ReceiverPage/1']",
    'state': 'PageState',
})

ReceiverQuery = TypedDict('ReceiverQuery', {
    'after': 'str | None',
    'basis': 'PerspectiveBasis',
    'page_rows': 'int',
    'receiver': 'Subscriber',
    'schema': "Literal['ReceiverQuery/1']",
})

ReceiverReceipt = TypedDict('ReceiverReceipt', {
    'account_ref': 'GraphRefV2 | None',
    'actual_basis': 'PerspectiveBasis | None',
    'decision_use': 'GraphRefV2 | None',
    'expected_basis': 'PerspectiveBasis',
    'link_ref': 'GraphRefV2',
    'local_observation': 'GraphRefV2 | None',
    'reason': 'str | None',
    'receipt_id': 'str',
    'residuals': 'list[Residual]',
    'schema': "Literal['ReceiverReceipt/1']",
    'state': 'ReceiveState',
    'subscriber': 'Subscriber',
})

RegisterAck = TypedDict('RegisterAck', {
    'binding_ref': 'GraphRefV2',
    'capability': 'str',
    'domain_id': 'str',
    'registry_revision': 'str',
    'schema': "Literal['RegisterAck/1']",
})

Registration = TypedDict('Registration', {
    'authority_ref': 'GraphRefV2',
    'capability': 'str',
    'domain_id': 'str',
    'entry_ref': 'GraphRefV2',
    'protocol': 'str',
    'schema': "Literal['Registration/1']",
})

type ReorgKind = Literal['retain', 'split', 'merge', 'retire', 'revise']

Reorganize = TypedDict('Reorganize', {
    'disconfirmers': 'list[GraphRefV2]',
    'dispositions': 'list[GraphRefV2]',
    'membership_cut': 'GraphRefV2',
    'operation': 'ReorgKind',
    'predecessor': 'GraphRefV2',
    'successors': 'list[GraphRefV2]',
    'warrant': 'str',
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

Residual = TypedDict('Residual', {
    'basis': 'PerspectiveBasis',
    'cursor': 'str | None',
    'obligation_id': 'str',
    'owner': 'str',
    'reason': 'str',
    'wake_condition': 'str',
})

ResumeWake = TypedDict('ResumeWake', {
    'basis': 'PerspectiveBasis',
    'receipt_ref': 'GraphRefV2',
    'receiver': 'Subscriber',
    'schema': "Literal['ResumeWake/1']",
    'wake_id': 'str',
    'work_id': 'str',
})

ReturnSubmission = TypedDict('ReturnSubmission', {
    'action_id': 'str',
    'fence': 'Fence',
    'provider_call': 'ModelCall',
    'return': 'EvidenceReturn',
    'schema': "Literal['ReturnSubmission/1']",
})

ReviewHandle = TypedDict('ReviewHandle', {
    'basis': 'PerspectiveBasis',
    'episode_id': 'str',
    'root_work_id': 'str',
    'schema': "Literal['ReviewHandle/1']",
    'state_ref': 'GraphRefV2',
})

ReviewRequest = TypedDict('ReviewRequest', {
    'basis': 'PerspectiveBasis',
    'coverage_selector': 'GraphRefV2 | None',
    'episode_id': 'str',
    'grant': 'GraphRefV2',
    'origin_domain': 'str',
    'receiver': 'Subscriber',
    'schema': "Literal['ReviewRequest/1']",
    'seeds': 'list[GraphRefV2]',
    'selection_ref': 'GraphRefV2',
})

RipplePage = TypedDict('RipplePage', {
    'frontier': 'FrontierPage',
    'offered': 'list[AttentionEvent]',
    'schema': "Literal['RipplePage/1']",
})

RippleRequest = TypedDict('RippleRequest', {
    'change': 'GraphRefV2',
    'frontier': 'FrontierRead',
    'prior': 'GraphRefV2 | None',
    'schema': "Literal['RippleRequest/1']",
})

type Selection = Literal['ordinary', 'selected']

Send = TypedDict('Send', {
    'occurrence_id': 'str',
    'purpose': 'str',
    'receiver_duty_id': 'str',
})

Settle = TypedDict('Settle', {
    'proposal': 'SettlementProposal',
})

SettlementProposal = TypedDict('SettlementProposal', {
    'actual_returns': 'list[GraphRefV2]',
    'alternatives_addressed': 'list[str]',
    'author': 'str',
    'basis': 'PerspectiveBasis',
    'criterion': 'str',
    'evidence': 'list[GraphRefV2]',
    'local_search': 'LocalSearch',
    'open_work': 'list[Residual]',
    'receiving_receipts': 'list[GraphRefV2]',
    'required_returns': 'list[GraphRefV2]',
    'schema': "Literal['SettlementProposal/1']",
    'scope': 'str',
    'verdict': 'Closure',
})

SliceReceipt = TypedDict('SliceReceipt', {
    'basis': 'PerspectiveBasis',
    'coverage_ref': 'GraphRefV2',
    'omissions': 'list[Residual]',
    'provenance': 'list[GraphRefV2]',
    'request_digest': 'str',
    'schema': "Literal['SliceReceipt/1']",
    'slice_id': 'str',
    'spans': 'list[GitSpan]',
    'state': 'SliceState',
})

SliceRequest = TypedDict('SliceRequest', {
    'basis': 'PerspectiveBasis',
    'commit': 'str',
    'end_byte_exclusive': 'int',
    'grant': 'GraphRefV2',
    'path': 'str',
    'purpose': 'str',
    'repo': 'str',
    'schema': "Literal['SliceRequest/1']",
    'slice_id': 'str',
    'start_byte': 'int',
    'tree': 'str',
})

type SliceState = Literal['received', 'partial', 'withheld', 'unavailable', 'stale_cut', 'wait_capacity', 'cancelled']

SourceCut = TypedDict('SourceCut', {
    'edition': 'str',
    'graph': 'str',
    'instance': 'str',
    'namespace': 'str',
    'policy_revision': 'str',
    'schema': "Literal['SourceCut/1']",
    'snapshot_seq': 'int',
    'source_digest': 'str',
    'storage_epoch': 'str',
    'tenant': 'str',
    'workspace': 'str',
})

Subscriber = TypedDict('Subscriber', {
    'assurance_criterion': 'str',
    'continuation_generation': 'str',
    'continuation_id': 'str',
    'decision_ref': 'GraphRefV2',
    'domain_id': 'str',
    'grant_ref': 'GraphRefV2',
    'principal': 'str',
    'receiver_id': 'str',
    'unknown_ref': 'GraphRefV2',
})

Ticket = TypedDict('Ticket', {
    'action_id': 'str',
    'basis': 'PerspectiveBasis',
    'owner': 'str',
    'residuals': 'list[Residual]',
    'schema': "Literal['Ticket/1']",
    'state': 'EffectState',
    'transfer_ref': 'GraphRefV2 | None',
})

ToolEffect = TypedDict('ToolEffect', {
    'action_id': 'str',
    'basis': 'PerspectiveBasis',
    'command': 'NativeCommand',
    'fence': 'Fence',
    'native_call': 'ModelCall',
    'schema': "Literal['ToolEffect/1']",
})

TurnAddress = TypedDict('TurnAddress', {
    'actor': 'str',
    'scope': 'str',
    'turn': 'str',
})

TurnAdmission = TypedDict('TurnAdmission', {
    'address': 'TurnAddress',
    'anchor': 'AttentionAnchor',
    'basis': 'PerspectiveBasis',
    'fence': 'Fence',
    'pending': 'list[Residual]',
    'schema': "Literal['TurnAdmission/1']",
    'state': 'EffectState',
})

type ValueRank = Literal['low', 'medium', 'high', 'uncertain']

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

WorkDuty = TypedDict('WorkDuty', {
    'agent_id': 'str',
    'basis': 'PerspectiveBasis',
    'candidate': 'PerspectiveCandidate',
    'capability': 'str',
    'dependencies': 'list[GraphRefV2]',
    'independence': 'str',
    'protected_selector': 'GraphRefV2 | None',
    'receiver': 'Subscriber',
    'schema': "Literal['WorkDuty/1']",
    'state': 'DutyState',
    'work_id': 'str',
})

__all__ = [
    'AnchorAck',
    'AnchorEvent',
    'AnchorReceipt',
    'AskResearch',
    'AttentionAnchor',
    'AttentionDirective',
    'AttentionEvent',
    'AttentionPriority',
    'Authorization',
    'Branch',
    'BranchJudgment',
    'CandidatePage',
    'Closure',
    'Continue',
    'Cost',
    'DecisionValue',
    'Defer',
    'Direction',
    'Disposition',
    'DutyRead',
    'DutyState',
    'EdgePageWrite',
    'EdgeWitness',
    'EffectReceipt',
    'EffectState',
    'EvidenceGrade',
    'EvidenceOffer',
    'EvidencePolarity',
    'EvidenceReturn',
    'ExternalEvidence',
    'ExternalInquiry',
    'Fence',
    'FindingDelivery',
    'FindingDisposition',
    'FindingPublish',
    'FrontierPage',
    'FrontierRead',
    'FuelLink',
    'GateInput',
    'GitSpan',
    'GradedClaim',
    'GraphRefV2',
    'InquiryKind',
    'Investigate',
    'Joint',
    'LocalSearch',
    'Locator',
    'Mode',
    'ModelCall',
    'NativeCommand',
    'Nominate',
    'OverlapJudgment',
    'OverlapKind',
    'PageState',
    'PerspectiveBasis',
    'PerspectiveCandidate',
    'PortFailure',
    'PrepareTurn',
    'PriorityEvent',
    'ProbeOutcome',
    'ProbeRoster',
    'Question',
    'ReceiveState',
    'ReceiverPage',
    'ReceiverQuery',
    'ReceiverReceipt',
    'RegisterAck',
    'Registration',
    'ReorgKind',
    'Reorganize',
    'ResearchAck',
    'ResearchFindingV1',
    'ResearchInquiryRequestV1',
    'ResearchOrigin',
    'ResearchReceiptV1',
    'Residual',
    'ResumeWake',
    'ReturnSubmission',
    'ReviewHandle',
    'ReviewRequest',
    'RipplePage',
    'RippleRequest',
    'Selection',
    'Send',
    'Settle',
    'SettlementProposal',
    'SliceReceipt',
    'SliceRequest',
    'SliceState',
    'SourceCut',
    'Subscriber',
    'Ticket',
    'ToolEffect',
    'TurnAddress',
    'TurnAdmission',
    'ValueRank',
    'Wait',
    'WaitKind',
    'WakeState',
    'WatchState',
    'WorkDuty',
]
