"""Tool effects and return submissions: the shapes that carry a model's
proposed action back to the receiving platform.

Shapes do not confer authority. Pure data: no I/O, no effects.
"""
from typing import Literal, TypedDict

from .duties import EvidenceReturn
from .receipts import ModelCall
from .refs import Fence, PerspectiveBasis
from .settlement import NativeCommand


ReturnSubmission = TypedDict('ReturnSubmission', {
    'action_id': 'str',
    'fence': 'Fence',
    'provider_call': 'ModelCall',
    'return': 'EvidenceReturn',
    'schema': "Literal['ReturnSubmission/1']",
})

ToolEffect = TypedDict('ToolEffect', {
    'action_id': 'str',
    'basis': 'PerspectiveBasis',
    'command': 'NativeCommand',
    'fence': 'Fence',
    'native_call': 'ModelCall',
    'schema': "Literal['ToolEffect/1']",
})

__all__ = [
    'ReturnSubmission',
    'ToolEffect',
]
