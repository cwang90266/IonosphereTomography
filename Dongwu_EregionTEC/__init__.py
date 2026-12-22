"""Dong Wu E-region TEC validation using native tomography subroutines."""
from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parent.parent
for _name in ("EDPSamples", "IRI_Sample_Inputs"):
    _path = str(_REPO_ROOT / _name)
    if _path not in sys.path:
        sys.path.insert(0, _path)
