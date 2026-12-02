"""Acceptance tests on real run outputs (plan Section 14.4). Skipped unless these are set:

    RUN_EVAL_RUN          a staged run folder, e.g. .../MIL_aug2529_2025_ROI2000kmRadius_Op3Boost_Log10Spline
    RUN_EVAL_VALIDATION   a validation.yaml listing the ISR and ionosonde files
    RUN_EVAL_HOURS        optional, space-separated hour folders (default 2025-08-27_14001500)

    pytest -m realdata Postprocessing/run_evaluation/tests
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from Postprocessing.run_evaluation import engine
from Postprocessing.run_evaluation.config.validation import load_validation_file, with_hashes

RUN = os.environ.get("RUN_EVAL_RUN")
VAL = os.environ.get("RUN_EVAL_VALIDATION")
HOURS = os.environ.get("RUN_EVAL_HOURS", "2025-08-27_14001500").split()

pytestmark = [pytest.mark.realdata,
              pytest.mark.skipif(not (RUN and VAL), reason="RUN_EVAL_RUN / RUN_EVAL_VALIDATION not set")]

# Values of the server's nmf2_hmf2_table (tabulate_nmf2_hmf2.py) for the Log10 spline run, 27 Aug 14 UT:
# the forecast/analysis F2 peak must be reproduced exactly (daytime: the 450 vs 700 km search top agrees).
KNOWN = {("MIL_aug2529_2025_ROI2000kmRadius_Op3Boost_Log10Spline", "2025-08-27_14001500", "boosted"): (9.466188e11, 279.83),
         ("MIL_aug2529_2025_ROI2000kmRadius_Op3Boost_Log10Spline", "2025-08-27_14001500", "no_boost"): (8.787702e11, 271.62)}


def test_extract_real_hours(tmp_path):
    db = engine.Database.init(tmp_path / "db")
    with db.lock("test"):
        db.config.put("validation", with_hashes(load_validation_file(VAL)), "test", db.session_id)
    db = engine.Database.open(db.root)
    c = engine.extract(db, [Path(RUN)], ["status", "peaks"], hours=HOURS, log=lambda *a: None)
    assert c["status"].get("ok") == len(HOURS) and c["peaks"].get("ok") == len(HOURS), c
    pk = db.tables.read("peaks")
    assert pk["validation_ids"].str.contains("MIL_ISR@").all()
    for (run, hour, cond), (nm, hm) in KNOWN.items():
        sel = pk[(pk.run_label == run) & (pk.hour == hour) & (pk.condition == cond)]
        if len(sel):
            assert sel["NmF2_analysis"].iloc[0] == pytest.approx(nm, rel=1e-6)
            assert sel["hmF2_analysis"].iloc[0] == pytest.approx(hm, abs=0.01)
    again = engine.extract(engine.Database.open(db.root), [Path(RUN)], ["status", "peaks"], hours=HOURS,
                           log=lambda *a: None)
    assert again == {"status": {}, "peaks": {}}
