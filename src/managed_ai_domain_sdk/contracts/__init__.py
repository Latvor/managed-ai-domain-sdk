"""Pure, I/O-free contract shapes shared by vertical domains and platforms.

Nothing here reads files, starts processes, opens sockets, names a vertical domain or
names a model. Effects belong to the receiving platform.
"""

from __future__ import annotations

from .binding import (
    BINDING_FORMAT,
    DEFAULT_BINDING_PATH,
    PORT_CONTRACTS,
    PORT_EFFECTS,
    PORT_NAMES,
    UNSUPPORTED,
    binding_errors,
    parse_entry,
    supported_ports,
    validate_binding_document,
)
from .envelopes import (
    EVIDENCE_VERDICT_CONTRACT,
    OBSERVATION_ENVELOPE_CONTRACT,
    PUBLICATION_INTENT_CONTRACT,
    EvidenceVerdict,
    ObservationEnvelope,
    PublicationIntent,
)
from .loop_control import (
    CONTROL_INPUT_CONTRACT,
    TRANSITION_DECISION_CONTRACT,
    TRANSITION_PROPOSAL_CONTRACT,
    ControlInput,
    EscapeRequest,
    Held,
    Proceed,
    Retryable,
    Terminal,
    TransitionDecision,
    TransitionProposal,
    narrow_admission,
    proposal_from_dict,
    proposal_to_dict,
)
from .plan import (
    PLAN_IR_EDITION,
    PLAN_PROPOSAL_CONTRACT,
    REFUSAL_CODES,
    CompiledEnvelope,
    ObservationPin,
    PlanIR,
    PlanLimits,
    PlanProposal,
    PlanRefused,
    PlanStepIR,
    operation_family,
    parse_compiler_ref,
)
from .registration import WELL_KNOWN_CAPABILITIES, ProviderDescriptor

CONTRACT_EDITIONS: dict[str, str] = {
    "control-input": CONTROL_INPUT_CONTRACT,
    "domain-binding": BINDING_FORMAT,
    "evidence-verdict": EVIDENCE_VERDICT_CONTRACT,
    "observation-envelope": OBSERVATION_ENVELOPE_CONTRACT,
    "plan-ir": PLAN_IR_EDITION,
    "plan-proposal": PLAN_PROPOSAL_CONTRACT,
    "publication-intent": PUBLICATION_INTENT_CONTRACT,
    "transition-decision": TRANSITION_DECISION_CONTRACT,
    "transition-proposal": TRANSITION_PROPOSAL_CONTRACT,
}

__all__ = [
    "BINDING_FORMAT",
    "CONTRACT_EDITIONS",
    "DEFAULT_BINDING_PATH",
    "PLAN_IR_EDITION",
    "PLAN_PROPOSAL_CONTRACT",
    "PORT_CONTRACTS",
    "PORT_EFFECTS",
    "PORT_NAMES",
    "REFUSAL_CODES",
    "UNSUPPORTED",
    "WELL_KNOWN_CAPABILITIES",
    "CompiledEnvelope",
    "ControlInput",
    "EscapeRequest",
    "EvidenceVerdict",
    "Held",
    "ObservationEnvelope",
    "ObservationPin",
    "PlanIR",
    "PlanLimits",
    "PlanProposal",
    "PlanRefused",
    "PlanStepIR",
    "Proceed",
    "ProviderDescriptor",
    "PublicationIntent",
    "Retryable",
    "Terminal",
    "TransitionDecision",
    "TransitionProposal",
    "binding_errors",
    "narrow_admission",
    "operation_family",
    "parse_compiler_ref",
    "parse_entry",
    "proposal_from_dict",
    "proposal_to_dict",
    "supported_ports",
    "validate_binding_document",
]
