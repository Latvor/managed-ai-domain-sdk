"""Shared identity primitives of the inquiry wire.

Graph references, source cuts, perspective bases, fences, turn addresses,
residuals and subscribers. Every other inquiry shape is built from these.

Shapes do not confer authority. Pure data: no I/O, no effects.
"""
from typing import Literal, TypedDict


Fence = TypedDict('Fence', {
    'actor_id': 'str',
    'anchor_id': 'str',
    'attempt_id': 'str',
    'generation': 'str',
    'registry_revision': 'str',
    'wave_revision': 'int',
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

GraphRefV2 = TypedDict('GraphRefV2', {
    'body_digest': 'str',
    'cut': 'SourceCut',
    'locator': 'Locator',
    'revision': 'str',
    'source_edition': 'GitSpan | None',
})

Locator = TypedDict('Locator', {
    'graph': 'str',
    'instance': 'str',
    'key': 'str',
    'namespace': 'str',
    'tenant': 'str',
    'workspace': 'str',
})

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

Residual = TypedDict('Residual', {
    'basis': 'PerspectiveBasis',
    'cursor': 'str | None',
    'obligation_id': 'str',
    'owner': 'str',
    'reason': 'str',
    'wake_condition': 'str',
})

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

TurnAddress = TypedDict('TurnAddress', {
    'actor': 'str',
    'scope': 'str',
    'turn': 'str',
})

__all__ = [
    'Fence',
    'GitSpan',
    'GraphRefV2',
    'Locator',
    'PerspectiveBasis',
    'Residual',
    'SourceCut',
    'Subscriber',
    'TurnAddress',
]
