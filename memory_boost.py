#!/usr/bin/env python3
"""CLI wrapper for memory-boost (supports `python memory_boost.py ...`)."""
from __future__ import annotations

import sys
from pathlib import Path

_BASE = str(Path(__file__).resolve().parent)
if _BASE not in sys.path:
    sys.path.insert(0, _BASE)

from mboost.cli import main

if __name__ == "__main__":
    main()
