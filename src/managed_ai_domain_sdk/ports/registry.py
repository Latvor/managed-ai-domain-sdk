"""The one open provider registry for the SDK.

Every pluggable capability (domain providers, plan backends, ambiguity and ownership
extractors, impact providers, or any owner-defined capability) is registered under a
`ProviderDescriptor` key `(provider_id, capability, protocol, edition)`.

`ambiguity.AmbiguityExtractorRegistry` and `ecosystem_ownership.OwnershipExtractorRegistry`
are deprecated views over `ProviderRegistry`. Pass `default_registry()` (or use
`get_default_extractor_registry()` / `get_default_ownership_extractor_registry()`) so
registrations through the deprecated views are visible in the process-wide canonical registry;
constructing a view with no argument wraps a fresh isolated `ProviderRegistry`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ..contracts.plan import PLAN_IR_EDITION, PlanIR
from ..contracts.registration import DOMAIN_PROVIDER, PLAN_BACKEND, ProviderDescriptor
from ..types import DomainSdkError, require
from .plan_compiler import PlanCompilerPort, select_compiler
from .provider import DomainProvider

# Deprecated name -> replacement. The deprecated names keep working.
DEPRECATED_REGISTRIES: dict[str, str] = {
    "AmbiguityExtractorRegistry": "ProviderRegistry, capability 'ambiguity-extractor'",
    "OwnershipExtractorRegistry": "ProviderRegistry, capability 'ownership-extractor'",
    "get_default_extractor_registry": "default_registry()",
}


@dataclass(frozen=True)
class RegistryEntry:
    descriptor: ProviderDescriptor
    provider: Any


class ProviderRegistry:
    """Open registry keyed by `(provider_id, capability, protocol, edition)`."""

    def __init__(self) -> None:
        self._entries: dict[tuple[str, str, str, str], RegistryEntry] = {}
        self._checks: dict[str, Callable[[Any], bool]] = {
            DOMAIN_PROVIDER: lambda provider: isinstance(provider, DomainProvider),
            PLAN_BACKEND: lambda provider: isinstance(provider, PlanCompilerPort),
        }

    def register(
        self, descriptor: ProviderDescriptor, provider: Any, *, overwrite: bool = False
    ) -> RegistryEntry:
        descriptor.validate()
        check = self._checks.get(descriptor.capability)
        require(
            check is None or check(provider),
            f"provider for {descriptor.key} does not implement the {descriptor.capability} port",
        )
        if descriptor.capability == PLAN_BACKEND:
            self._check_backend(descriptor, provider)
        if not overwrite:
            require(
                descriptor.key not in self._entries,
                f"provider already registered for {descriptor.key}",
            )
        registration = RegistryEntry(descriptor, provider)
        self._entries[descriptor.key] = registration
        return registration

    def _check_backend(self, descriptor: ProviderDescriptor, compiler: Any) -> None:
        require(
            descriptor.provider_id == compiler.backend_id
            and descriptor.edition == compiler.edition,
            "plan backend descriptor must match the backend's id and edition",
        )
        require(
            descriptor.protocol == PLAN_IR_EDITION, f"plan backends implement {PLAN_IR_EDITION!r}"
        )
        require(
            isinstance(compiler.families, frozenset) and bool(compiler.families),
            "plan backend must declare its operation families",
        )
        for other in self.compilers():
            if other.backend_id == compiler.backend_id:
                continue
            shared = sorted(other.families & compiler.families)
            require(
                not shared, f"operation families {shared} are already owned by {other.backend_id!r}"
            )

    def unregister(self, descriptor: ProviderDescriptor) -> None:
        self._entries.pop(descriptor.key, None)

    def entries(self, capability: str | None = None) -> tuple[RegistryEntry, ...]:
        return tuple(
            entry
            for key, entry in sorted(self._entries.items())
            if capability is None or entry.descriptor.capability == capability
        )

    def find(
        self,
        provider_id: str,
        capability: str,
        *,
        protocol: str | None = None,
        edition: str | None = None,
    ) -> RegistryEntry | None:
        matches = [
            entry
            for entry in self.entries(capability)
            if entry.descriptor.provider_id == provider_id
            and (protocol is None or entry.descriptor.protocol == protocol)
            and (edition is None or entry.descriptor.edition == edition)
        ]
        if len(matches) > 1:
            keys = [entry.descriptor.key for entry in matches]
            raise DomainSdkError(f"ambiguous {capability} provider {provider_id!r}: {keys}")
        return matches[0] if matches else None

    def get(
        self,
        provider_id: str,
        capability: str,
        *,
        protocol: str | None = None,
        edition: str | None = None,
    ) -> Any:
        entry = self.find(provider_id, capability, protocol=protocol, edition=edition)
        if entry is None:
            available = sorted(e.descriptor.provider_id for e in self.entries(capability))
            raise DomainSdkError(
                f"no {capability} provider registered for {provider_id!r}; available={available}"
            )
        return entry.provider

    def provider_ids(self, capability: str) -> tuple[str, ...]:
        return tuple(sorted({entry.descriptor.provider_id for entry in self.entries(capability)}))

    def register_provider(
        self, provider: DomainProvider, *, overwrite: bool = False
    ) -> RegistryEntry:
        require(isinstance(provider, DomainProvider), "provider does not implement DomainProvider")
        descriptor = provider.descriptor()
        require(
            descriptor.capability == DOMAIN_PROVIDER,
            f"descriptor capability must be {DOMAIN_PROVIDER!r}",
        )
        return self.register(descriptor, provider, overwrite=overwrite)

    def register_compiler(
        self, compiler: PlanCompilerPort, *, overwrite: bool = False
    ) -> RegistryEntry:
        require(
            isinstance(compiler, PlanCompilerPort), "backend does not implement PlanCompilerPort"
        )
        descriptor = ProviderDescriptor(
            compiler.backend_id, PLAN_BACKEND, PLAN_IR_EDITION, compiler.edition
        )
        return self.register(descriptor, compiler, overwrite=overwrite)

    def compilers(self) -> tuple[PlanCompilerPort, ...]:
        return tuple(entry.provider for entry in self.entries(PLAN_BACKEND))

    def select_compiler(self, ir: PlanIR, *, compiler_ref: str | None = None) -> PlanCompilerPort:
        return select_compiler(ir, self.compilers(), compiler_ref=compiler_ref)


_DEFAULT_REGISTRY = ProviderRegistry()


def default_registry() -> ProviderRegistry:
    """The process-wide registry that the deprecated default extractor registries write to."""
    return _DEFAULT_REGISTRY
