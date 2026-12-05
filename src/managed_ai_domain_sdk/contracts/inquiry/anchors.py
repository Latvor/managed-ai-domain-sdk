"""Turn preparation, attention anchors and attention events.

Shapes do not confer authority. Pure data: no I/O, no effects.
"""
from typing import Literal, TypedDict

from .receipts import EffectState, ModelCall
from .refs import Fence, GraphRefV2, PerspectiveBasis, Residual, Subscriber, TurnAddress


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

PrepareTurn = TypedDict('PrepareTurn', {
    'address': 'TurnAddress',
    'anchor': 'AttentionAnchor',
    'basis': 'PerspectiveBasis',
    'crossing_context_ref': 'GraphRefV2 | None',
    'fence': 'Fence',
    'schema': "Literal['PrepareTurn/1']",
})

type PriorityEvent = Literal['reopen', 'study', 'defer', 'retain']

TurnAdmission = TypedDict('TurnAdmission', {
    'address': 'TurnAddress',
    'anchor': 'AttentionAnchor',
    'basis': 'PerspectiveBasis',
    'fence': 'Fence',
    'pending': 'list[Residual]',
    'schema': "Literal['TurnAdmission/1']",
    'state': 'EffectState',
})

__all__ = [
    'AnchorAck',
    'AnchorEvent',
    'AnchorReceipt',
    'AttentionAnchor',
    'AttentionDirective',
    'AttentionEvent',
    'AttentionPriority',
    'PrepareTurn',
    'PriorityEvent',
    'TurnAdmission',
]
