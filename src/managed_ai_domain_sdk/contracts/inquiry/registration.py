"""Capability registration request and its acknowledgement.

Shapes do not confer authority. Pure data: no I/O, no effects.
"""
from typing import Literal, TypedDict

from .refs import GraphRefV2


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

__all__ = [
    'RegisterAck',
    'Registration',
]
