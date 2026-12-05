"""Provider descriptors: the one selection key for every pluggable SDK capability."""

from __future__ import annotations

from dataclasses import dataclass

from ..types import require

# Well-known capabilities. The registry is open: owners may register other tokens.
DOMAIN_PROVIDER = "domain-provider"
PLAN_BACKEND = "plan-backend"
AMBIGUITY_EXTRACTOR = "ambiguity-extractor"
OWNERSHIP_EXTRACTOR = "ownership-extractor"
IMPACT_PROVIDER = "impact-provider"
WELL_KNOWN_CAPABILITIES: tuple[str, ...] = (
    DOMAIN_PROVIDER,
    PLAN_BACKEND,
    AMBIGUITY_EXTRACTOR,
    OWNERSHIP_EXTRACTOR,
    IMPACT_PROVIDER,
)


@dataclass(frozen=True)
class ProviderDescriptor:
    """Selection key `(provider_id, capability, protocol, edition)`.

    `provider_id` is the domain id for domain providers, the backend id for plan backends,
    and the registration key for extractors.
    """

    provider_id: str
    capability: str
    protocol: str
    edition: str

    def validate(self) -> ProviderDescriptor:
        for name in ("provider_id", "capability", "protocol", "edition"):
            value = getattr(self, name)
            require(
                isinstance(value, str)
                and bool(value)
                and value == value.strip()
                and value.isprintable(),
                f"provider {name} {value!r} must be a non-empty printable string without padding",
            )
        return self

    @property
    def key(self) -> tuple[str, str, str, str]:
        return (self.provider_id, self.capability, self.protocol, self.edition)

    def to_dict(self) -> dict[str, str]:
        return {
            "capability": self.capability,
            "edition": self.edition,
            "protocol": self.protocol,
            "provider_id": self.provider_id,
        }
