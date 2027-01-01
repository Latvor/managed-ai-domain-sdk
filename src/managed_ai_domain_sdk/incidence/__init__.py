"""Bipartite incidence for pack-defined groups over guarded native record editions.

Supply a Pack and a publication adapter exposing native_record, GraphEdge,
BackendRecord and ReadVersion. Provision the encoded registry as a derived
owner at pack.prefix + "registry/" + digest(registry). Use a dedicated prefix
per independent receiver. Fence source changes before rebuilding. Receivers
must guard their full inventory and permissions, including absent sources.
"""

from .model import (
    EDITION,
    Pack,
    catalog_index_specs,
    digest,
    encode,
    ensure_catalog_indexes,
    forbidden_assertion_targets,
    is_forbidden_assertion_target,
    occurrence,
    registry_indexes,
    require_non_circular_assertion,
    stream,
)
from .projection import Mount, Projection, inbound

__all__ = [
    "EDITION",
    "Mount",
    "Pack",
    "Projection",
    "catalog_index_specs",
    "digest",
    "encode",
    "ensure_catalog_indexes",
    "forbidden_assertion_targets",
    "inbound",
    "is_forbidden_assertion_target",
    "occurrence",
    "registry_indexes",
    "require_non_circular_assertion",
    "stream",
]
