"""Extraction cycle on a synthetic staged tree: skip logic, staleness, failures, parameters, report, table."""
from __future__ import annotations

import os
import types

import pandas as pd
import pytest

from Postprocessing.run_evaluation import engine
from Postprocessing.run_evaluation.config import params as P
from Postprocessing.run_evaluation.extractors import ALL, status
from Postprocessing.run_evaluation.extractors.base import Unavailable, check_module, version_key

QUIET = dict(log=lambda *a, **k: None)


def _fake(name, params=(), behaviour=None):
    """A minimal extractor module for testing the driver."""
    def extract(ctx):
        if behaviour == "error":
            raise ValueError("boom")
        if behaviour == "unavailable":
            raise Unavailable("no input")
        return [dict(condition="no_boost", style="SPLINE", value=float(len(ctx.hour)))]
    return types.SimpleNamespace(NAME=name, DESCRIPTION="test", LEVEL="L3", TIER="raw", VERSION=1, PARAMS=params,
                                 VALIDATION=(), NEEDS_DECODE=False, extract=extract,
                                 COLUMNS={"condition": ("", ""), "style": ("", ""), "value": ("", "")},
                                 __name__=name)


@pytest.fixture
def fakes(monkeypatch):
    def install(*mods):
        for m in mods:
            monkeypatch.setitem(ALL, m.NAME, m)
        return [m.NAME for m in mods]
    return install


def test_init_refuses_existing(tmp_path, db):
    with pytest.raises(FileExistsError):
        engine.Database.init(db.root)
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "x").write_text("x")
    with pytest.raises(FileExistsError):
        engine.Database.init(tmp_path / "other")
    with pytest.raises(engine.NotADatabase):
        engine.Database.open(tmp_path / "other")
    assert db.params == P.defaults()


def test_status_extract_and_rerun_skips(db, staged):
    c = engine.extract(db, [staged], ["status"], **QUIET)
    assert c == {"status": {"ok": 4}}
    df = db.tables.read("status")
    assert len(df) == 8                                       # 4 hours x 2 conditions x 1 style
    assert set(df["n_state"]) == {8806} and df["outputs_complete"].all()
    assert set(df["code_commit"]) and set(df["params_hash"]) == {db.params_hash}
    # declared columns cover the output
    extra = set(df.columns) - set(engine.KEY) - set(engine.META) - set(status.COLUMNS)
    assert not extra, extra
    # second run: nothing to do
    again = engine.Database.open(db.root)
    assert engine.extract(again, [staged], ["status"], **QUIET) == {"status": {}}
    p = engine.plan(again, [staged], ["status"])
    assert set(p["action"]) == {"skip:done"}


def test_changed_hour_folder_is_stale(db, staged):
    engine.extract(db, [staged], ["status"], **QUIET)
    hs = staged / "MIL_test_ROI2000km_RunA" / "2025-08-27_14001500" / "hourly_summary.csv"
    hs.write_text(hs.read_text() + "\n")
    os.utime(hs, (1, 1))
    p = engine.plan(engine.Database.open(db.root), [staged], ["status"])
    assert (p["action"] == "compute:stale-input").sum() == 1
    c = engine.extract(engine.Database.open(db.root), [staged], ["status"], **QUIET)
    assert c == {"status": {"ok": 1}}


def test_errors_unavailable_and_retry(db, staged, fakes):
    names = fakes(_fake("fx_err", behaviour="error"), _fake("fx_na", behaviour="unavailable"))
    c = engine.extract(db, [staged], names, **QUIET)
    assert c == {"fx_err": {"error": 4}, "fx_na": {"unavailable": 4}}
    err = db.tables.read("fx_err")
    assert (err["status"] == "error").all() and err["error"].str.contains("boom").all()
    d2 = engine.Database.open(db.root)
    assert engine.extract(d2, [staged], names, **QUIET) == {"fx_err": {}, "fx_na": {}}     # not retried
    c = engine.extract(engine.Database.open(db.root), [staged], names, retry_failed=True, **QUIET)
    assert c == {"fx_err": {"error": 4}, "fx_na": {}}


def test_parameter_change_restales_only_dependents(db, staged, fakes):
    names = fakes(_fake("fx_dep", params=("peaks.f_top_km",)), _fake("fx_indep"))
    engine.extract(db, [staged], names + ["status"], **QUIET)
    with db.lock("test"):
        db.config.put("params", dict(db.params, **{"peaks.f_top_km": 500.0}), "test change", db.session_id)
    p = engine.plan(engine.Database.open(db.root), [staged], names + ["status"])
    acts = p.groupby("extractor")["action"].agg(set).to_dict()
    assert acts == {"fx_dep": {"compute:stale-version"}, "fx_indep": {"skip:done"}, "status": {"skip:done"}}
    c = engine.extract(engine.Database.open(db.root), [staged], names + ["status"], **QUIET)
    assert c == {"fx_dep": {"ok": 4}, "fx_indep": {}, "status": {}}
    # history kept: both definitions are in the files, only the current one is "latest"
    full = engine.Database.open(db.root).tables.read("fx_dep", latest=False)
    assert full["extractor_version"].nunique() == 2


def test_version_key_and_validation(fakes):
    m = _fake("fx_v", params=("peaks.f_top_km",))
    m.VALIDATION = ("isr",)
    pr = P.defaults()
    v0 = version_key(m, pr, {"stations": [dict(id="MIL_ISR", type="isr", content_hash="a" * 64)]})
    v1 = version_key(m, pr, {"stations": [dict(id="MIL_ISR", type="isr", content_hash="b" * 64)]})
    v2 = version_key(m, pr, {"stations": [dict(id="MIL_ISR", type="isr", content_hash="a" * 64),
                                          dict(id="MIL_IONO", type="ionosonde", content_hash="c" * 64)]})
    assert v0 != v1                     # ISR file content changed
    assert v0 == v2                     # an ionosonde file does not concern an ISR-only extractor


def test_report_and_table(db, staged, fakes):
    names = fakes(_fake("fx_t"))
    engine.extract(db, [staged], names + ["status"], **QUIET)
    with db.lock("test"):
        db.config.put("registry", {"MIL_test_ROI2000km_RunA": {"roi_radius_km": 2000,
                                                              "hours": ["2025-08-27_14001500", "2025-08-27_15001600",
                                                                        "2025-08-27_16001700"]}},
                      "test registry", db.session_id)
    d = engine.Database.open(db.root)
    rep = d.tables and engine.report(d, ["status"])
    a = rep.set_index("run_label").loc["MIL_test_ROI2000km_RunA"]
    assert (a["ok"], a["hours_expected"], a["missing"]) == (2, 3, 1)
    assert not rep.set_index("run_label").loc["MIL_test_ROI3000km_RunB", "in_registry"]
    wide, excluded = engine.table(d, names + ["status"])
    assert len(wide) == 8 and "fx_t.value" in wide and "status.n_state" in wide
    ra = wide[wide.run_label == "MIL_test_ROI2000km_RunA"]
    assert (ra["config_source"] == "registry").all() and (ra["roi_radius_km"] == 2000).all()
    assert (wide[wide.run_label == "MIL_test_ROI3000km_RunB"]["config_source"] == "label-parse").all()


def test_all_registered_extractors_are_valid():
    schema = P.load_schema()
    for m in ALL.values():
        check_module(m, schema)


def test_params_validation():
    schema = P.load_schema()
    with pytest.raises(KeyError):
        P.validate({"no.such": 1}, schema)
    assert P.coerce("peaks.f_top_km", "500", schema) == 500.0
    assert P.subset_hash(P.defaults(schema), []) == "-"


def test_datadict_renders():
    from Postprocessing.run_evaluation.datadict import render
    text = render()
    for m in ALL.values():
        assert f"## Table `{m.NAME}`" in text
        for col in m.COLUMNS:
            assert f"`{col}`" in text


def test_cli_end_to_end(tmp_path, staged, capsys):
    from Postprocessing.run_evaluation.cli import main
    store = str(tmp_path / "clidb")
    main(["init", "--store", store])
    main(["params", "set", "peaks.f_top_km=500", "--reason", "test", "--store", store])
    main(["params", "show", "--store", store])
    assert "(default 450.0)" in capsys.readouterr().out
    main(["extract", "--store", store, "--results-root", str(staged), "--extractors", "status"])
    main(["plan", "--store", store, "--results-root", str(staged), "--extractors", "status"])
    out = capsys.readouterr().out
    assert "skip:done" in out
    main(["table", "--store", store, "--extractors", "status", "--out", str(tmp_path / "t.csv")])
    assert len(pd.read_csv(tmp_path / "t.csv")) == 8
    main(["compact", "--store", store])
