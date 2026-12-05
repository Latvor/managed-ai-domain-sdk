"""Work duties, review requests, probe rosters, candidates and returned evidence.

Shapes do not confer authority. Pure data: no I/O, no effects.
"""
from typing import Literal, TypedDict

from .frontier import PageState
from .refs import GraphRefV2, PerspectiveBasis, Residual, Subscriber


CandidatePage = TypedDict('CandidatePage', {
    'candidates': 'list[PerspectiveCandidate]',
    'next_cursor': 'str | None',
    'residuals': 'list[Residual]',
    'schema': "Literal['CandidatePage/1']",
    'state': 'PageState',
})

Cost = TypedDict('Cost', {
    'context_bytes': 'int',
    'latency_ms': 'int',
    'tokens': 'int',
})

DutyRead = TypedDict('DutyRead', {
    'basis': 'PerspectiveBasis',
    'grant': 'GraphRefV2',
    'schema': "Literal['DutyRead/1']",
    'work_id': 'str',
})

type DutyState = Literal['pending', 'runnable', 'leased', 'waiting', 'returned', 'invalidated', 'cancelled']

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

GateInput = TypedDict('GateInput', {
    'candidate': 'GraphRefV2',
    'expected_basis': 'PerspectiveBasis',
    'issued_duties_ref': 'GraphRefV2',
    'research_receipts_ref': 'GraphRefV2',
    'review_returns_ref': 'GraphRefV2',
    'schema': "Literal['GateInput/1']",
    'selector_ref': 'GraphRefV2',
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

type ProbeOutcome = Literal['supported', 'refuted', 'narrowed', 'unresolved', 'inaccessible']

ProbeRoster = TypedDict('ProbeRoster', {
    'after': 'str | None',
    'page_rows': 'int',
    'request': 'ReviewRequest',
    'schema': "Literal['ProbeRoster/1']",
})

ResumeWake = TypedDict('ResumeWake', {
    'basis': 'PerspectiveBasis',
    'receipt_ref': 'GraphRefV2',
    'receiver': 'Subscriber',
    'schema': "Literal['ResumeWake/1']",
    'wake_id': 'str',
    'work_id': 'str',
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
    'CandidatePage',
    'Cost',
    'DutyRead',
    'DutyState',
    'EvidenceReturn',
    'GateInput',
    'PerspectiveCandidate',
    'ProbeOutcome',
    'ProbeRoster',
    'ResumeWake',
    'ReviewHandle',
    'ReviewRequest',
    'WorkDuty',
]
