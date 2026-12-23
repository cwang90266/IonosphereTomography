"""Parallel extraction (engine.extract with workers > 1): same rows as the sequential driver, parts of an hour
(units/extract_unit) run as separate tasks and are merged, failures and skips behave as before."""
from __future__ import annotations

import pandas as pd

import fx_parallel
from Postprocessing.run_evaluation import engine

QUIET = dict(log=lambda *a, **k: None)
DATA = ["run_label", "hour", "extractor", "extractor_version", "status", "error", "condition", "style", "value",
        "n_state", "validation_ids"]


def _data(db, table):
    df = db.tables.read(table)
    cols = [c for c in DATA if c in df.columns]
    return df[cols].sort_values(cols[:2] + [c for c in ("condition", "style") if c in cols]).reset_index(drop=True)


def test_parallel_matches_sequential(tmp_path, staged, monkeypatch):
    names = fx_parallel.install(monkeypatch) + ["status"]
    seq = engine.Database.init(tmp_path / "seq")
    par = engine.Database.init(tmp_path / "par")
    c_seq = engine.extract(seq, [staged], names, workers=1, **QUIET)
    c_par = engine.extract(par, [staged], names, workers=3, **QUIET)
    assert c_seq == c_par == {"status": {"ok": 4}, "fx_plain": {"ok": 4}, "fx_none": {"unavailable": 4},
                              "fx_parts": {"ok": 4}}
    for t in ("status", "fx_plain", "fx_none", "fx_parts", "fx_parts_detail"):
        pd.testing.assert_frame_equal(_data(seq, t), _data(par, t), check_dtype=False)
    parts = par.tables.read("fx_parts")
    assert len(parts) == 16                                      # 4 hours x 2 conditions x 2 styles
    assert parts.groupby(["run_label", "hour"])["extracted_utc"].nunique().eq(1).all()   # one extraction per hour
    # the work really ran in other processes, and the second session has nothing to do
    import os
    assert os.getpid() not in set(par.tables.read("fx_plain")["pid"])
    again = engine.extract(engine.Database.open(par.root), [staged], names, workers=3, **QUIET)
    assert again == {n: {} for n in names}


def test_parallel_part_failure_fails_the_hour(tmp_path, staged, monkeypatch):
    names = fx_parallel.install(monkeypatch)
    monkeypatch.setenv("FX_PARALLEL_FAIL", "1")
    db = engine.Database.init(tmp_path / "db")
    c = engine.extract(db, [staged], ["fx_parts"], workers=4, **QUIET)
    assert c == {"fx_parts": {"ok": 2, "error": 2}}
    df = db.tables.read("fx_parts")
    bad = df[df.run_label.str.endswith("RunB")]
    assert len(bad) == 2 and (bad.status == "error").all() and bad.error.str.contains("unit boom").all()
    assert db.tables.read("fx_parts_detail").run_label.str.endswith("RunA").all()
    monkeypatch.delenv("FX_PARALLEL_FAIL")
    c = engine.extract(engine.Database.open(db.root), [staged], ["fx_parts"], workers=4, retry_failed=True, **QUIET)
    assert c == {"fx_parts": {"ok": 2}}
    assert names


def test_threads_per_worker():
    import os
    n = os.cpu_count() or 1
    assert engine.threads_per_worker(10) == max(1, n // 10)
    assert engine.threads_per_worker(10 * n) == 1
