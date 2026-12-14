#!/usr/bin/env python3
"""CLI entry when running from clone without ``pip install`` (adds ``src/`` to path)."""
from __future__ import annotations

import sys
from pathlib import Path

_root = Path(__file__).resolve().parent
_src = _root / "src"
if _src.is_dir() and str(_src) not in sys.path:
    sys.path.insert(0, str(_src))

from mempoison.cli import main

if __name__ == "__main__":
    main()
