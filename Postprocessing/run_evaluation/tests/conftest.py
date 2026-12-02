"""Shared fixtures: a synthetic staged run tree (no real data needed) and a fresh database."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


def pytest_configure(config):
    config.addinivalue_line("markers", "realdata: needs staged real run outputs (set RUN_EVAL_* variables)")


def write_nc(path: Path, **attrs) -> None:
    """A tiny netCDF file holding only global attributes (what the inventory reads)."""
    import netCDF4
    with netCDF4.Dataset(path, "w") as nc:
        for k, v in attrs.items():
            nc.setncattr(k, v)


ROI = dict(roi_center_lat=42.6195, roi_center_lon=-71.4917, roi_radius_km=2000.0, roi_mode="full_los",
           roi_alt_limit_mode="auto_leo_mean_per_occultation", roi_fraction_required=0.65)


def make_hour(tree: Path, hour: str, styles=("SPLINE",), conditions=("no_boost", "boosted"), status="success",
              complete=True, roi=None, fit_space="pow", alpha=2.0) -> Path:
    """One hour folder with the files the status extractor and the inventory read. netCDF files carry only
    global attributes."""
    h = tree / hour
    day, t = hour.split("_")
    prefix_t = f"{day.replace('-', '')}_{t[:4]}_{t[4:]}"
    hs, mt = [], []
    for c in conditions:
        d = h / c
        d.mkdir(parents=True, exist_ok=True)
        pre = f"mil_allstyles_{c}_{prefix_t}"
        write_nc(d / f"{pre}_edp_samples.nc", nSample=2000, hour_sample_range=3, dLat=2.5, radius=27.0,
                 Lat=42.6195, Lon=-71.4917)
        for s in styles:
            write_nc(d / f"{pre}_{s}_parameterized.nc", Parameterization_style=s,
                     Parameterization_Spline_fit_space=fit_space, Parameterization_Spline_alpha=alpha)
            if complete:
                (d / f"{pre}_{s}_ensembles").mkdir(exist_ok=True)
                (d / f"{pre}_{s}_ensembles" / "ensemble_batch_0000.nc").write_bytes(b"")
            mt.append(dict(window_start_utc=day, window_end_utc=day, condition=c, style=s, n_state=8806,
                           n_ro_profiles=65, n_tec_rays=10699, assimilation_wall_time_seconds=600.0,
                           assimilation_wall_time_minutes=10.0))
        hs.append(dict(window_start_utc=day, window_end_utc=day, condition=c, status=status, n_styles=len(styles),
                       n_ro_profiles=65, n_tec_rays=10699, elapsed_seconds=1200.0, initial_edp_source="fresh_iri2020",
                       boost_amplitude=0.3 if c == "boosted" else float("nan"), boost_log_space=True,
                       message=float("nan")))
    write_nc(h / "accepted_ro_observations.nc", **(roi or ROI))
    pd.DataFrame(hs).to_csv(h / "hourly_summary.csv", index=False)
    pd.DataFrame(mt).to_csv(h / "mode_timing.csv", index=False)
    return h


@pytest.fixture
def staged(tmp_path) -> Path:
    root = tmp_path / "staging"
    for run in ("MIL_test_ROI2000km_RunA", "MIL_test_ROI3000km_RunB"):
        for hour in ("2025-08-27_14001500", "2025-08-27_15001600"):
            make_hour(root / run, hour)
    return root


@pytest.fixture
def db(tmp_path):
    from Postprocessing.run_evaluation.engine import Database
    return Database.init(tmp_path / "db")
