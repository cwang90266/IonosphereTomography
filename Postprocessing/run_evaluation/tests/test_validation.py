"""Milestone M2: validation data (filled gates, ISR uncertainty, S9 F2 peak, ionosonde matching, H8)."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

from Postprocessing.run_evaluation import engine
from Postprocessing.run_evaluation import validation_data as V
from Postprocessing.run_evaluation.config import params as P

LAT, LON = 42.6195, -71.4917


# ---- synthetic files ----------------------------------------------------------------------------
def chapman(z, nm, hm, H):
    y = (np.asarray(z, dtype=float) - hm) / H
    return nm * np.exp(0.5 * (1 - y - np.exp(-y)))


def write_isr(path, times, alt, ne, sigma=None, dev=None, **attrs):
    import netCDF4
    G, T = ne.shape
    with netCDF4.Dataset(path, "w") as nc:
        nc.createDimension("altitude_gate", G)
        nc.createDimension("time", T)
        nc.station_name, nc.station_latitude, nc.station_longitude = "test ISR", LAT, LON
        for k, v in attrs.items():
            nc.setncattr(k, v)
        nc.createVariable("altitude", "f8", ("altitude_gate",))[:] = alt
        tv = nc.createVariable("time_utc", str, ("time",))
        for i, t in enumerate(times):
            tv[i] = pd.Timestamp(t).strftime("%Y-%m-%dT%H:%M:%S")
        for name, a in (("Ne", ne), ("Ne_standard_deviation", sigma if sigma is not None else 0.1 * ne),
                        ("deviation_percent", dev if dev is not None else np.arange(G * T).reshape(G, T) % 97 + 1.0)):
            nc.createVariable(name, "f4", ("altitude_gate", "time"), fill_value=np.nan)[:] = a


def write_iono(path, times, alt, ne):
    import netCDF4
    G, T = ne.shape
    with netCDF4.Dataset(path, "w") as nc:
        nc.createDimension("altitude_gate", G)
        nc.createDimension("time", T)
        nc.station_name, nc.station_latitude, nc.station_longitude = "test ionosonde", LAT, LON
        nc.createVariable("altitude", "f4", ("altitude_gate",))[:] = alt
        tv = nc.createVariable("time_utc", str, ("time",))
        for i, t in enumerate(times):
            tv[i] = pd.Timestamp(t).strftime("%Y-%m-%dT%H:%M:%S")
        nc.createVariable("Ne", "f4", ("altitude_gate", "time"), fill_value=np.nan)[:] = ne


PARAMS = P.defaults()


# ---- filled gates ---------------------------------------------------------------------------------
def test_detect_fills_edges_and_interior():
    ne = np.array([[5., 5., 5., 6., 7., 7., 8., 9., 9., 9.]]).T * 1e10           # one profile, 10 gates
    sig = ne * 0.1
    dev = np.ones_like(ne)
    filled, amb, st = V.detect_fills(ne, sig, dev, "drop_all")
    # bottom run 0-2 (source 2), interior run 4-5 (ambiguous), top run 7-9 (source 7)
    assert st["n_filled"] == 2 + 1 + 2 and st["n_runs"] == 3 and st["n_interior_runs"] == 1
    assert filled[:, 0].tolist() == [True, True, False, False, False, True, False, False, True, True]
    assert amb[:, 0].tolist() == [False] * 4 + [True] + [False] * 5
    f_lo, a_lo, _ = V.detect_fills(ne, sig, dev, "keep_lower")
    assert f_lo[4, 0] == False and f_lo[5, 0] == True and not a_lo.any()      # noqa: E712
    f_up, _, _ = V.detect_fills(ne, sig, dev, "keep_upper")
    assert f_up[4, 0] == True and f_up[5, 0] == False                          # noqa: E712


def test_identical_density_alone_is_not_a_fill():
    ne = np.array([[5., 5., 6.]]).T * 1e10
    filled, _, st = V.detect_fills(ne, np.array([[1., 2., 3.]]).T * 1e9, np.ones_like(ne))
    assert st["n_filled"] == 0 and not filled.any()


def test_uncertainty_floor_and_unknown_sigma():
    alt = np.array([100., 120., 200., 250., 300.])
    ne = np.full((5, 1), 1e11)
    sigma = np.array([[0.2e11, 0.0, 0.01e11, 0.3e11, 0.1e11]]).T
    valid = np.ones_like(ne, dtype=bool)
    u, unknown = V.isr_uncertainty(ne, sigma, valid, alt, 0.05, [150.0, 450.0])
    ln10 = np.log(10)
    assert unknown[:, 0].tolist() == [False, True, False, False, False]
    assert u[0, 0] == pytest.approx(0.2 / ln10)
    assert u[1, 0] == pytest.approx(0.2 / ln10)            # sigma = 0 -> median of its band (E: only gate 0 known)
    assert u[2, 0] == pytest.approx(0.05 / ln10)           # floor
    assert u[3, 0] == pytest.approx(0.3 / ln10)


# ---- S9 F2 peak -----------------------------------------------------------------------------------
def test_f2_peak_refinement_and_edge_cases():
    z = np.arange(100.0, 500.0, 4.5)
    n = 10 ** (12 - ((z - 301.3) / 80.0) ** 2)                # exact parabola in log10 -> exact vertex
    nm, hm, typ = V.f2_peak(z, n, 150.0, 450.0)
    assert typ == "peak" and hm == pytest.approx(301.3, abs=1e-6) and nm == pytest.approx(1e12, rel=1e-9)
    assert V.f2_peak(z, 10 ** (12 + z / 1000), 150.0, 450.0)[2] == "edge"          # monotonic: no peak
    assert V.f2_peak(z[:3], n[:3], 150.0, 450.0)[2] == "insufficient"


# ---- H8 -------------------------------------------------------------------------------------------
def _files(tmp_path, c_true=1.3, hm_shift=0.0, scatter=0.0, n_hours=48, gap_days=0):
    t_isr = pd.date_range("2025-08-25 00:30", periods=n_hours, freq="h")
    if gap_days:
        t_isr = t_isr.append(pd.date_range(t_isr[-1] + pd.Timedelta(days=gap_days), periods=n_hours, freq="h"))
    z = np.arange(92.0, 650.0, 4.5)
    rng = np.random.default_rng(0)
    nm = 1e12 * (1 + 0.2 * np.sin(np.arange(len(t_isr)) / 5))
    cs = c_true * 10 ** (scatter * rng.standard_normal(len(t_isr)))
    isr = np.stack([chapman(z, nm[i] / cs[i], 300.0 + hm_shift, 50.0) for i in range(len(t_isr))], axis=1)
    write_isr(tmp_path / "isr.nc", t_isr, z, isr)
    t_io = t_isr - pd.Timedelta(minutes=7)
    za = np.arange(90.0, 1000.0, 1.0)
    io = np.stack([np.where(za <= 300.0, chapman(za, nm[i], 300.0, 50.0), np.nan) for i in range(len(t_isr))], axis=1)
    write_iono(tmp_path / "iono.nc", t_io, za, io)
    from Postprocessing.run_evaluation.config.validation import with_hashes
    return with_hashes({"stations": [
        dict(id="X_ISR", type="isr", code="X", path=str(tmp_path / "isr.nc"), isr_calibration="suspect"),
        dict(id="X_IONO", type="ionosonde", code="X", path=str(tmp_path / "iono.nc"))]})


def test_h8_recovers_known_calibration(tmp_path):
    tabs = V.derive(_files(tmp_path, c_true=1.3), PARAMS, log=lambda *a: None)
    per, period = tabs["validation_h8"], tabs["validation_h8_period"]
    assert len(per) == 48 and (per["iono_dt_min"] == 7).all()
    assert per["c_h"].to_numpy() == pytest.approx(1.3, rel=2e-3)        # peak refinement on 4.5 km gates
    assert period.loc[0, "c"] == pytest.approx(1.3, rel=2e-3) and not period.loc[0, "calibration_unstable"]
    assert per["ref_shape_rms_dex"].max() < 0.01 and per["dhmF2_km"].abs().max() < 1.0
    assert not per["ref_disagree"].any() and (per["n_shape_gates"] >= 3).all()


def test_h8_flags_unstable_calibration_and_hmf2_offset(tmp_path):
    tabs = V.derive(_files(tmp_path, c_true=1.3, scatter=0.15, hm_shift=30.0), PARAMS, log=lambda *a: None)
    per, period = tabs["validation_h8"], tabs["validation_h8_period"]
    assert period.loc[0, "calibration_unstable"]                         # IQR of log10 c_h > 0.1 dex
    assert (per["dhmF2_km"] > 25).all() and per["ref_disagree"].all()


def test_h8_periods_and_modes(tmp_path):
    doc = _files(tmp_path, n_hours=24, gap_days=10)
    tabs = V.derive(doc, PARAMS, log=lambda *a: None)
    assert len(tabs["validation_h8_period"]) == 2                     # split at the 10-day gap
    per_day = V.derive(doc, dict(PARAMS, **{"validation.isr_calibration_mode": "per_day"}), log=lambda *a: None)
    assert per_day["validation_h8"]["log10_c_applied"].nunique() >= 2


def test_iono_on_gates_never_extrapolates(tmp_path):
    doc = _files(tmp_path, n_hours=2)
    io = V.load_iono(doc["stations"][1])
    z = np.array([80.0, 90.0, 150.5, 300.0, 300.5, 400.0])
    out = V.iono_on_gates(io, 0, z)
    assert np.isnan(out[0]) and np.isfinite(out[1]) and np.isfinite(out[2]) and np.isfinite(out[3])
    assert np.isnan(out[4]) and np.isnan(out[5])                       # above hmF2 / top of profile


# ---- database integration -------------------------------------------------------------------------
def test_derive_in_database_and_staleness(tmp_path):
    doc = _files(tmp_path)
    db = engine.Database.init(tmp_path / "db")
    with db.lock("test"):
        db.config.put("validation", doc, "test", db.session_id)
    q = dict(log=lambda *a: None)
    assert engine.derive_validation(db, **q) == "derived"
    assert engine.derive_validation(db, **q) == "up to date"
    t = engine.validation_tables(db)
    assert len(t["validation_h8"]) == 48 and len(t["validation_isr"]) == 4
    with db.lock("test"):                                     # a parameter it uses -> stale
        db.config.put("params", dict(db.params, **{"h8.ref_disagree_dex": 0.2}), "test", db.session_id)
    assert engine.derive_validation(db, **q) == "derived"
    with db.lock("test"):                                     # calibration attribute -> stale too
        st = [dict(s, isr_calibration="ok") if s["type"] == "isr" else s for s in doc["stations"]]
        db.config.put("validation", {"stations": st}, "test", db.session_id)
    assert engine.derive_validation(db, **q) == "derived"
    t = engine.validation_tables(db)
    assert not t["validation_h8"]["calibration_applied"].any()
    assert len(t["validation_h8"]) == 48                      # only the current derivation is returned


# ---- real data --------------------------------------------------------------------------------------
@pytest.mark.realdata
def test_millstone_hill_product():
    path = os.environ.get("RUN_EVAL_MIL_ISR")
    if not path or not os.path.exists(path):
        pytest.skip("set RUN_EVAL_MIL_ISR to MILISR2025_nonan.nc")
    from Postprocessing.run_evaluation.config.validation import with_hashes
    entry = with_hashes({"stations": [dict(id="MIL_ISR", type="isr", code="MIL", path=path)]})["stations"][0]
    isr = V.load_isr(entry, PARAMS)
    assert isr.fill_stats["n_filled"] == isr.file_filled_cells == 1346
    tab = V.rel_sigma_table(isr).set_index("band")                      # the table of plan 8.0d.1
    expected = {"92-150 km": (0.27, 0.98, 0.139), "150-300 km": (0.15, 0.61, 0.064),
                "300-450 km": (0.12, 0.26, 0.019), "450-650 km": (0.32, 0.75, 0.049)}
    for band, (med, p90, zero) in expected.items():
        r = tab.loc[band]
        assert r["rel_sigma_median_file"] == pytest.approx(med, abs=0.005)
        assert r["rel_sigma_p90_file"] == pytest.approx(p90, abs=0.005)
        assert r["sigma_zero_share_file"] == pytest.approx(zero, abs=0.0005)


def test_every_column_is_documented(tmp_path):
    tabs = V.derive(_files(tmp_path), PARAMS, log=lambda *a: None)
    for name, df in tabs.items():
        undocumented = set(df.columns) - set(V.TABLES[name][2])
        assert not undocumented, (name, undocumented)
