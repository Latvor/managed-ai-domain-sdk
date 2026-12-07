"""Pure projections and validation at the inquiry boundary.

No function in this module dispatches, schedules, or persists effects. Owner
resolvers reopen immutable evidence under current grants, and the owner still
checks all fences in its destination transaction.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .ambiguity import AmbiguityFrontier, OpenUnknown, QualifiedLocalResolution, apply_qualified_return
from .attention import AttentionConvention, check_attention_event, check_recue, VerifiedAnchorIssuance, VerifiedOrientation
from .inquiry_codec import canonical_bytes, encode_wire, finding_transfer_digest
from .inquiry_wire import (
    AnchorAck, BranchJudgment, Closure, FindingDelivery, FrontierPage, FrontierRead,
    GraphRefV2, LocalSearch, ModelCall, PerspectiveBasis, PrepareTurn, Question,
    ReceiverPage, ResearchFindingV1, ResearchInquiryRequestV1, SettlementProposal,
    Subscriber, ToolEffect, TurnAdmission,
)
from .lifecycle import CapabilityBinding, FocusedLensSpec, SeamOwnershipSpec, bind_capability
from .types import require, sha256_bytes


@dataclass(frozen=True)
class CandidateContext:
    basis: PerspectiveBasis
    lenses: tuple[FocusedLensSpec, ...]
    seams: tuple[SeamOwnershipSpec, ...]
    unknowns: tuple[OpenUnknown, ...]
    attention_queues: Mapping
    receipts: ReceiverPage


def project_candidate_context(basis: PerspectiveBasis, lenses: Sequence[FocusedLensSpec],
                              seams: Sequence[SeamOwnershipSpec], frontier: AmbiguityFrontier,
                              attention_queues: Mapping, receipts: ReceiverPage) -> CandidateContext:
    return CandidateContext(basis, tuple(lenses), tuple(seams), frontier.all_unknowns(),
                            attention_queues, receipts)


@dataclass(frozen=True)
class VerifiedModelCall:
    """Owner-authenticated native call and exact model-returned command."""
    call: ModelCall
    effect: ToolEffect
    prepared: PrepareTurn
    ack: AnchorAck
    binding_ref: GraphRefV2


def validate_model_effect(effect: ToolEffect, *, prepared: PrepareTurn, admission: TurnAdmission,
                          ack: AnchorAck, verified_call: VerifiedModelCall, binding: CapabilityBinding,
                          resolve_call: Callable[[ModelCall, CapabilityBinding], VerifiedModelCall],
                          resolve_issuance: Callable[[PrepareTurn, AnchorAck], VerifiedAnchorIssuance],
                          resolve_orientation: Callable[[GraphRefV2, GraphRefV2], VerifiedOrientation]) -> None:
    encode_wire('ToolEffect', effect)
    check_recue(prepared, admission, ack, resolve_issuance=resolve_issuance,
                resolve_orientation=resolve_orientation)
    record = binding.reopen(prepared['basis'])
    require(isinstance(verified_call, VerifiedModelCall) and
            resolve_call(effect['native_call'], binding) == verified_call, 'unverified provider event')
    require(verified_call.effect == effect and verified_call.call == effect['native_call'],
            'model event or arguments differ')
    require(verified_call.prepared == prepared and verified_call.ack == ack and
            verified_call.binding_ref == record.ack['binding_ref'], 'wrong call binding')
    require(effect['basis'] == prepared['basis'] and effect['fence'] == prepared['fence'], 'stale effect')
    require(effect['native_call']['actor'] == prepared['address']['actor'], 'wrong actor')
    require(effect['native_call'] != ack['receipt']['provider_call'], 'ACK is not an effect')
    require(effect['fence']['actor_id'] == prepared['address']['actor'], 'wrong fence actor')
    arguments = effect['command']['arguments']
    for name in ('candidate', 'judgment', 'disposition', 'proposal', 'request'):
        value = arguments.get(name)
        if isinstance(value, dict) and 'basis' in value:
            require(value['basis'] == effect['basis'], 'foreign command basis')
    require(effect['fence']['registry_revision'] == record.ack['registry_revision'], 'stale registry')


@dataclass(frozen=True)
class VerifiedFrontierTransition:
    """Exact committed transition reopened by Info, with native positions and deltas."""
    request: FrontierRead
    page: FrontierPage
    predecessor: str | None
    before_position: int
    after_position: int
    consumed_pending: tuple[str, ...]
    remaining: tuple[str, ...]
    cursor_history: frozenset[str] = frozenset()


@dataclass(frozen=True)
class FrontierProgress:
    position: int
    seen_cursors: frozenset[str]
    consumed_pending: frozenset[str]


def check_frontier_step(request: FrontierRead, page: FrontierPage, *, committed_progress: FrontierProgress,
                        resolve_transition: Callable[[GraphRefV2], VerifiedFrontierTransition]) -> None:
    encode_wire('FrontierRead', request)
    encode_wire('FrontierPage', page)
    proof = resolve_transition(page['page_receipt'])
    require(isinstance(proof, VerifiedFrontierTransition) and proof.request == request and proof.page == page,
            'page not the committed transition')
    require(proof.predecessor == request['cursor'] == page['input_cursor'], 'wrong predecessor')
    require(proof.before_position == committed_progress.position, 'wrong native position')
    require(proof.after_position >= proof.before_position, 'regressive position')
    require(proof.cursor_history == committed_progress.seen_cursors, 'cursor history mismatch')
    require(page['query_id'] == request['query_id'] and page['generation'] == request['generation'], 'wrong query')
    novel = set(proof.consumed_pending) - committed_progress.consumed_pending
    if page['state'] == 'more':
        cursor = page['next_cursor']
        require(cursor is not None and cursor != request['cursor'] and cursor not in committed_progress.seen_cursors,
                'cursor loop')
        require(proof.after_position > proof.before_position or bool(novel), 'no native progress')
    elif page['state'] == 'exhausted':
        require(not proof.remaining and not page['residuals'], 'unresolved selected work')
    else:
        require(bool(page['residuals']) and proof.after_position == proof.before_position and not novel,
                'paused page has no residual or advances')


@dataclass(frozen=True)
class VerifiedLocalBoundary:
    question: Question
    search: LocalSearch
    basis: PerspectiveBasis
    reachable_discriminators: tuple[GraphRefV2, ...]
    withheld: tuple[GraphRefV2, ...]
    external_need: str | None


def evaluate_local_boundary(question: Question, local_search: LocalSearch, proposal: SettlementProposal, *,
                            resolve_boundary: Callable[[LocalSearch, Question], VerifiedLocalBoundary]) -> Closure:
    proof = resolve_boundary(local_search, question)
    require(isinstance(proof, VerifiedLocalBoundary) and proof.question == question and proof.search == local_search
            and proof.basis == proposal['basis'] and proposal['local_search'] == local_search,
            'unverified local coverage')
    require(proposal['criterion'] == question['answer_criterion'], 'criterion mismatch')
    if proof.reachable_discriminators or local_search['residuals'] or proposal['open_work']:
        return 'pending'
    if proof.withheld:
        return 'partial'
    if proof.external_need and proof.external_need == local_search['external_need']:
        return 'local_boundary'
    return 'partial'


def prepare_inquiry_request(request: ResearchInquiryRequestV1, *, binding: CapabilityBinding,
                            boundary: SettlementProposal,
                            resolve_boundary: Callable[[LocalSearch, Question], VerifiedLocalBoundary]) -> ResearchInquiryRequestV1:
    encode_wire('InquiryRequestV1', request)
    binding.reopen(request['basis'])
    require(boundary['basis'] == request['basis'], 'inquiry basis mismatch')
    require(evaluate_local_boundary(request['question'], request['local_search'], boundary,
                                    resolve_boundary=resolve_boundary) == 'local_boundary',
            'external need not established')
    require(request['origin']['domain_id'] == request['reply']['domain_id'], 'origin/subscriber mismatch')
    require(request['origin']['unknown_ref'] == request['reply']['unknown_ref'], 'unknown mismatch')
    require(request['reply']['assurance_criterion'] == request['question']['answer_criterion'], 'criterion mismatch')
    return request


prepare_research_request = prepare_inquiry_request


@dataclass(frozen=True)
class VerifiedClaimRead:
    claim_id: str
    finding_ref: GraphRefV2
    subscriber: Subscriber
    basis: PerspectiveBasis
    evidence: tuple[GraphRefV2, ...]
    proposition: str
    criterion: str
    version_scope: str
    grade: str


@dataclass(frozen=True)
class LocalFindingAssessment:
    qualified_claim_ids: tuple[str, ...]
    withheld_claim_ids: tuple[str, ...]
    waiting_obligations: tuple[GraphRefV2, ...]
    disconfirmers: tuple[GraphRefV2, ...]
    reason: str


def assess_finding_delivery(delivery: FindingDelivery, finding: ResearchFindingV1, *,
                            current_subscriber: Subscriber, current_basis: PerspectiveBasis,
                            evidence: Sequence[VerifiedClaimRead]) -> LocalFindingAssessment:
    encode_wire('FindingDelivery', delivery)
    require(delivery['receiver'] == current_subscriber and delivery['expected_basis'] == current_basis,
            'stale subscriber or basis')
    require(delivery['inquiry_id'] == finding['inquiry_id'] and delivery['generation'] == finding['generation'],
            'wrong inquiry generation')
    require(delivery['transfer_digest'] == finding['transfer_digest'] == finding_transfer_digest(finding),
            'finding transfer mismatch')
    qualified, withheld, contrary = [], [], []
    for claim in finding['claims']:
        verified = any(isinstance(r, VerifiedClaimRead) and r.claim_id == claim['claim_id']
                       and r.finding_ref == delivery['finding'] and r.subscriber == current_subscriber
                       and r.basis == current_basis and r.proposition == claim['proposition']
                       and r.criterion == claim['answer_criterion'] and r.version_scope == claim['version_scope']
                       and r.grade == claim['grade'] and bool(r.evidence) for r in evidence)
        normative_ok = claim['claim_kind'] != 'normative' or claim['grade'] not in (
            'EMPIRICALLY_OBSERVED', 'PARTIAL_SLICE_INGESTED')
        if verified and normative_ok and claim['grade'] != 'PARTIAL_SLICE_INGESTED':
            qualified.append(claim['claim_id'])
            contrary.extend(claim['counterevidence'])
        else:
            withheld.append(claim['claim_id'])
    return LocalFindingAssessment(tuple(qualified), tuple(withheld),
                                  tuple(w['obligation_ref'] for w in finding['waits']),
                                  tuple(contrary), 'assessment only; receiver commit required')


@dataclass(frozen=True)
class VerifiedSettlementRow:
    duty: GraphRefV2
    basis: PerspectiveBasis
    returned: GraphRefV2
    receipt: GraphRefV2
    local_observation: GraphRefV2
    decision_use: GraphRefV2
    verdict: str


def _pin_key(pin: GraphRefV2) -> bytes:
    return canonical_bytes(pin)


def check_settlement(proposal: SettlementProposal, *, issued_duties: Iterable[GraphRefV2],
                     returns: Iterable[GraphRefV2], receiver_receipts: Iterable[GraphRefV2],
                     resolve_evidence: Callable[[GraphRefV2], VerifiedSettlementRow]) -> None:
    """Require every issued duty to have independent reopened receiver evidence."""
    require(proposal['verdict'] == 'sufficient' and not proposal['open_work'] and
            not proposal['local_search']['residuals'], 'settlement has pending work')
    duties = tuple(issued_duties)
    returned = {_pin_key(p) for p in returns}
    receipts = {_pin_key(p) for p in receiver_receipts}
    require(bool(duties) and bool(returned) and bool(receipts), 'empty settlement')
    require({_pin_key(p) for p in proposal['required_returns']} == {_pin_key(p) for p in duties},
            'issued set mismatch')
    require({_pin_key(p) for p in proposal['actual_returns']} == returned and
            {_pin_key(p) for p in proposal['receiving_receipts']} == receipts, 'receipt set mismatch')
    used_returns, used_receipts = set(), set()
    for duty in duties:
        row = resolve_evidence(duty)
        require(isinstance(row, VerifiedSettlementRow) and row.duty == duty and row.basis == proposal['basis']
                and row.verdict == 'applied', 'unqualified duty return')
        ret, rec = _pin_key(row.returned), _pin_key(row.receipt)
        require(ret in returned and rec in receipts and ret not in used_returns and rec not in used_receipts,
                'missing or reused receipt')
        used_returns.add(ret)
        used_receipts.add(rec)
    require(used_returns == returned and used_receipts == receipts, 'unevaluated receipt')


@dataclass(frozen=True)
class VerifiedActualUse:
    decision_use: GraphRefV2
    candidate: GraphRefV2
    action_id: str
    attempt_id: str
    receiver_duty_id: str
    basis: PerspectiveBasis
    tokens: int | None
    latency_ms: int | None
    context_bytes: int | None
    price_amount: float | None = None
    price_unit: str | None = None


def read_actual_use(decision_use: GraphRefV2, *, candidate: GraphRefV2, action_id: str,
                    attempt_id: str, receiver_duty_id: str, basis: PerspectiveBasis,
                    resolve_use: Callable[[GraphRefV2], VerifiedActualUse]) -> VerifiedActualUse:
    result = resolve_use(decision_use)
    require(isinstance(result, VerifiedActualUse), 'missing actual-use evidence')
    require((result.decision_use, result.candidate, result.action_id, result.attempt_id,
             result.receiver_duty_id, result.basis) == (decision_use, candidate, action_id,
             attempt_id, receiver_duty_id, basis), 'unrelated measurement')
    for value in (result.tokens, result.latency_ms, result.context_bytes):
        require(value is None or (type(value) is int and value >= 0), 'invalid measured dimension')
    require((result.price_amount is None) == (result.price_unit is None), 'incomplete price units')
    return result
