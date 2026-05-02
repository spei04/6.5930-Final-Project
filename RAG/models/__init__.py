"""Add hwcomponents to sys.path before importing models (mirrors notebook setup)."""
import sys
from pathlib import Path

# The repo has hwcomponents/hwcomponents/__init__.py, so we need to add
# the outer hwcomponents/ directory to sys.path.  Walk up until we find it.
_here = Path(__file__).resolve()
for _base in _here.parents:
    _candidate = _base / 'hwcomponents' / 'hwcomponents' / '__init__.py'
    if _candidate.exists():
        _hw_root = str(_base / 'hwcomponents')
        if _hw_root not in sys.path:
            sys.path.insert(0, _hw_root)
        break

from .memory import LPDDR4, LPDDR5X, LPDDR6
from .storage import HardDisk

__all__ = ["LPDDR4", "LPDDR5X", "LPDDR6", "HardDisk"]
