"""Make the repository's top-level packages importable (they are not installed as a distribution)."""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for _p in (REPO, REPO / "Parameterization", REPO / "EDPSamples", REPO / "IRI_Sample_Inputs",
           REPO / "Spline_Basis", REPO / "Run_Scoring"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
