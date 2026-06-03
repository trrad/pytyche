# tools/ lives outside src/pytyche/ so it is not picked up by setuptools'
# src-layout. Tests that import the doc tooling need the repo root on
# sys.path. We do this here rather than via an editable install so the
# install topology of pytyche stays unchanged.
from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
