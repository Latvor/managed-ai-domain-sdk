"""Effectful adapters kept outside the pure contracts and ports surface.

Importing this package starts no process; calling an adapter may.
"""

from __future__ import annotations

from . import profiling_sensor

__all__ = ["profiling_sensor"]
