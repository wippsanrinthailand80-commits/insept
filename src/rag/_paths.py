"""Path bootstrap for the `rag` package.

The project is not an installed package: scripts run from the repo root and put
`src/` on ``sys.path`` (same convention as ``src/insept_chat.py``). This module
makes `src/rag/*` importable both as ``rag.<mod>`` and when executed directly.
"""
from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = SRC_DIR.parent

for _p in (str(SRC_DIR), str(ROOT_DIR / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
