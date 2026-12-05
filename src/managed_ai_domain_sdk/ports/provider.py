"""`DomainProvider`: the four pure ports a vertical domain implements.

A platform calls these with capability handles it injects (`ports`). The provider never
imports platform internals and never performs the effects it proposes.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol, runtime_checkable

from ..contracts.envelopes import EvidenceVerdict, ObservationEnvelope, PublicationIntent
from ..contracts.plan import PlanProposal
from ..contracts.registration import ProviderDescriptor

PortHandles = Mapping[str, Any]


@runtime_checkable
class DomainProvider(Protocol):
    def descriptor(self) -> ProviderDescriptor:
        """Selection key; `capability` is `domain-provider` and `provider_id` the domain id."""
        ...

    def observe(self, source_cut: str, ports: PortHandles) -> ObservationEnvelope:
        """intake: pin what was read. An incomplete observation says so instead of guessing."""
        ...

    def propose(self, observation: ObservationEnvelope, ports: PortHandles) -> PlanProposal:
        """propose: lower an observation to a plan proposal. Never compiles."""
        ...

    def verify(
        self, step_result: Mapping[str, Any], proposal: PlanProposal, ports: PortHandles
    ) -> EvidenceVerdict:
        """evidence: judge one step result against the proposal that requested it."""
        ...

    def project(self, verdict: EvidenceVerdict, ports: PortHandles) -> PublicationIntent:
        """publish: describe what to publish. The platform performs the guarded commit."""
        ...
