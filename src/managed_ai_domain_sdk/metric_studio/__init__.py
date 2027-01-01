"""Pure-stdlib metric-studio/1 deterministic view-model generator."""

from . import studio
from .studio import FORMAT, StudioError, build_from_manifest, main

__all__ = ["FORMAT", "StudioError", "build_from_manifest", "main", "studio"]
