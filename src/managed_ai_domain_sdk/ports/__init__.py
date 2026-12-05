"""Cross-repository plug-in ports: protocols, the one registry, and conformance checks.

Vertical domains implement `DomainProvider`; plan backends implement `PlanCompilerPort`
in their own repositories. Both register in `ProviderRegistry`. The SDK holds no plan
compiler implementation.
"""

from __future__ import annotations

from .conformance import run_compiler_vectors, validate_binding
from .plan_compiler import PlanCompilerPort, format_compiler_ref, select_compiler
from .provider import DomainProvider
from .registry import DEPRECATED_REGISTRIES, ProviderRegistry, RegistryEntry, default_registry

__all__ = [
    "DEPRECATED_REGISTRIES",
    "DomainProvider",
    "PlanCompilerPort",
    "ProviderRegistry",
    "RegistryEntry",
    "default_registry",
    "format_compiler_ref",
    "run_compiler_vectors",
    "select_compiler",
    "validate_binding",
]
