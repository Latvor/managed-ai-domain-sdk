"""Decision values, overlap judgments and the closed native command vocabulary
(nominate, continue, branch, joint, send, defer, settle, investigate, ask,
reorganize).

Shapes do not confer authority. Pure data: no I/O, no effects.
"""
from typing import Literal, TypedDict

from .duties import Cost, PerspectiveCandidate
from .findings import ResearchInquiryRequestV1
from .frontier import FrontierRead, LocalSearch
from .refs import GraphRefV2, PerspectiveBasis, Residual, Subscriber


AskResearch = TypedDict('AskResearch', {
    'request': 'ResearchInquiryRequestV1',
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

type Closure = Literal['sufficient', 'local_boundary', 'partial', 'pending', 'cancelled']

Continue = TypedDict('Continue', {
    'candidate_id': 'str',
    'judgment': 'DecisionValue',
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

Disposition = TypedDict('Disposition', {
    'basis': 'PerspectiveBasis',
    'cursor': 'str | None',
    'owner': 'str',
    'reason': 'str',
    'wake_condition': 'str',
    'work_id': 'str',
})

Investigate = TypedDict('Investigate', {
    'request': 'FrontierRead',
})

Joint = TypedDict('Joint', {
    'judgment': 'OverlapJudgment',
    'work_ids': 'list[str]',
})

type Mode = Literal['composed', 'branch_rejoin']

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

type ValueRank = Literal['low', 'medium', 'high', 'uncertain']

# Domain-neutral canonical alias over the frozen generation-1 command shape.
AskExternalInquiry = AskResearch

__all__ = [
    'AskExternalInquiry',
    'AskResearch',
    'Branch',
    'BranchJudgment',
    'Closure',
    'Continue',
    'DecisionValue',
    'Defer',
    'Disposition',
    'Investigate',
    'Joint',
    'Mode',
    'NativeCommand',
    'Nominate',
    'OverlapJudgment',
    'OverlapKind',
    'ReorgKind',
    'Reorganize',
    'Selection',
    'Send',
    'Settle',
    'SettlementProposal',
    'ValueRank',
]
