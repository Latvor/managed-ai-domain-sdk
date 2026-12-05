"""Frontier, slice and ripple paging plus receiver delivery reads.

Shapes do not confer authority. Pure data: no I/O, no effects.
"""
from typing import Literal, TypedDict

from .anchors import AttentionEvent
from .refs import GitSpan, GraphRefV2, Locator, PerspectiveBasis, Residual, SourceCut, Subscriber


type Direction = Literal['in', 'out']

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

EvidenceOffer = TypedDict('EvidenceOffer', {
    'expected_head': 'int',
    'link': 'FuelLink',
    'schema': "Literal['EvidenceOffer/1']",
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

type PageState = Literal['more', 'exhausted', 'wait_capacity', 'withheld', 'unavailable', 'stale_cut', 'cancelled']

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

__all__ = [
    'Direction',
    'EdgePageWrite',
    'EdgeWitness',
    'EvidenceOffer',
    'FrontierPage',
    'FrontierRead',
    'FuelLink',
    'LocalSearch',
    'PageState',
    'ReceiveState',
    'ReceiverPage',
    'ReceiverQuery',
    'ReceiverReceipt',
    'RipplePage',
    'RippleRequest',
    'SliceReceipt',
    'SliceRequest',
    'SliceState',
]
