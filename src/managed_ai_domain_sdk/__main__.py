"""Module entrypoint for `python -m managed_ai_domain_sdk`."""

from __future__ import annotations

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
