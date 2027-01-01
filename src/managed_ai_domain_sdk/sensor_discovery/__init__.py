"""Pure-stdlib Cross-Domain Recursive Sensor-Discovery Engine."""

from . import attestation, cli, collisions, cross_stack_sensors, nyquist_gate
from .cli import dispatch_operation, run_self_check

__all__ = [
    "attestation",
    "cli",
    "collisions",
    "cross_stack_sensors",
    "dispatch_operation",
    "nyquist_gate",
    "run_self_check",
]
