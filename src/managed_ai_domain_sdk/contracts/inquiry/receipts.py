"""Port-generic acknowledgements: tickets, effect receipts, failures and the
model-call record a receipt cites.

Shapes do not confer authority. Pure data: no I/O, no effects.
"""
from typing import Literal, TypedDict

from .refs import Fence, GraphRefV2, PerspectiveBasis, Residual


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

ModelCall = TypedDict('ModelCall', {
    'actor': 'str',
    'provider_receipt': 'GraphRefV2',
    'tool_call_id': 'str',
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

Ticket = TypedDict('Ticket', {
    'action_id': 'str',
    'basis': 'PerspectiveBasis',
    'owner': 'str',
    'residuals': 'list[Residual]',
    'schema': "Literal['Ticket/1']",
    'state': 'EffectState',
    'transfer_ref': 'GraphRefV2 | None',
})

__all__ = [
    'EffectReceipt',
    'EffectState',
    'ModelCall',
    'PortFailure',
    'Ticket',
]
