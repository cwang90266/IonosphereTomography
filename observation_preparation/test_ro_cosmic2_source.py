#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tests for COSMIC-2 RO ingestion (plan: "Adding COSMIC-2 as a second RO
data source", 2026-12).

Two kinds of fixtures are used, deliberately:

- The real example files checked in under Data/Tomography_data/ (a
  COSMIC-2 file and a PlanetiQ "piq" file) -- for everything that only
  needs real attribute/variable names and real geometry. These are used
  for the attribute-substitution/geometry-equivalence regression test and
  for scan_ro_metadata's mission-aware attribute lookup.
- A synthetic, from-scratch COSMIC-2-format file with hand-constructed
  LEO/GNSS geometry -- for the full parser QC path and the absolute-TEC
  correction, because the one real COSMIC-2 example file available is a
  short, high-altitude arc (tangent point coincides with the LEO itself
  for every sample: a boundary case the existing, unmodified per-file QC
  -- mirrored unchanged from the piq parser -- correctly rejects, not a
  bug). The synthetic geometry below is a genuine descending occultation
  (tangent altitude running from ~490 km down through ~75 km) built by
  solving for a GNSS position at GPS altitude giving each target impact
  parameter, verified against rayTangent while constructing this file.

Run from the tomography project root:
    python -m pytest observation_preparation/test_ro_cosmic2_source.py
"""
from __future__ import annotations

import shutil
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd
import pytest

from TEC_model.podTc_file_processing import parse_podTc2_nc_file_cosmic2, rayTangent
from observation_preparation.ro_source import (
    scan_ro_metadata,
    prepare_ro_observations,
)

_DATA_DIR = Path("/Users/cwang/Documents/Consulting/PlanetIQ/Data/Tomography_data")
_COSMIC2_FILE = _DATA_DIR / "podTc2_C2E4.2025.237.20.31.0020.G26.01_0001.0001_nc"
_PIQ_FILE = _DATA_DIR / "podTc2_GN04.2025.237.20.31.0018.G25.01_0000.0001_nc"

pytestmark = pytest.mark.skipif(
    not (_COSMIC2_FILE.exists() and _PIQ_FILE.exists()),
    reason="real example podTc2 files not present on this machine",
)


def _synthetic_leo_gnss(thetas: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """LEO fixed at 500 km altitude on the x-axis; GNSS at GPS altitude
    (20200 km), solved per-theta so the LEO-GNSS line's impact parameter
    (closest approach to Earth's center) decreases as theta increases --
    a genuine descending occultation geometry, not a degenerate one."""
    r_leo = 6371.0 + 500.0
    r_gnss = 6371.0 + 20200.0
    leo = np.array([r_leo, 0.0, 0.0])
    leo_arr = np.tile(leo, (len(thetas), 1)).T

    gnss_cols = []
    for theta in thetas:
        d = np.array([-np.sin(theta), np.cos(theta), 0.0])
        a = float(np.dot(d, d))
        b = float(2 * np.dot(leo, d))
        c = float(np.dot(leo, leo) - r_gnss**2)
        s = (-b + np.sqrt(b * b - 4 * a * c)) / (2 * a)
        gnss_cols.append(leo + s * d)
    gnss_arr = np.array(gnss_cols).T
    return leo_arr, gnss_arr


def _write_synthetic_cosmic2_file(
    path: Path,
    *,
    tec: np.ndarray,
    indicator: np.ndarray,
    leveling_offset: float,
    gpsdcb: float,
    leodcb: float,
) -> None:
    thetas = np.linspace(0.02, 0.38, len(tec))
    leo, gnss = _synthetic_leo_gnss(thetas)
    _, _, alt_m = rayTangent(leo, gnss)
    lat_tecmax = -7.0  # plausible placeholder; not geometry-checked here
    lon_tecmax = -15.0
    alt_tecmax = float(np.min(alt_m) * 1e-3)

    n = len(tec)
    with netCDF4.Dataset(path, "w", format="NETCDF3_CLASSIC") as nc:
        nc.createDimension("time", n)
        nc.createDimension("attribute_dimension", 1)

        v = nc.createVariable("time", "f8", ("time",))
        v[:] = np.arange(n, dtype=float)
        v = nc.createVariable("TEC", "f8", ("time",))
        v[:] = tec
        v = nc.createVariable("elevation", "f8", ("time",))
        v[:] = np.linspace(10.0, 80.0, n)
        v = nc.createVariable("caL1_SNR", "f4", ("time",))
        v[:] = np.full(n, 200.0)
        v = nc.createVariable("pL2_SNR", "f4", ("time",))
        v[:] = np.full(n, 150.0)
        v = nc.createVariable("absolute_tec_indicator", "i1", ("time",))
        v[:] = indicator
        v = nc.createVariable("x_LEO", "f8", ("time",)); v[:] = leo[0]
        v = nc.createVariable("y_LEO", "f8", ("time",)); v[:] = leo[1]
        v = nc.createVariable("z_LEO", "f8", ("time",)); v[:] = leo[2]
        v = nc.createVariable("x_GPS", "f8", ("time",)); v[:] = gnss[0]
        v = nc.createVariable("y_GPS", "f8", ("time",)); v[:] = gnss[1]
        v = nc.createVariable("z_GPS", "f8", ("time",)); v[:] = gnss[2]
        v = nc.createVariable("leveling_offset", "f8", ("attribute_dimension",))
        v[:] = [leveling_offset]

        nc.setncatts(dict(
            start_time=0.0, conid="G", prn_id=26, leo_id=4,
            lat_tecmax=lat_tecmax, lon_tecmax=lon_tecmax, alt_tecmax=alt_tecmax,
            leveling_err=0.1,
            leodcb_flag=1, leodcb=leodcb, gpsdcb_flag=1, gpsdcb=gpsdcb,
            year=2025, month=8, day=25, hour=20, minute=31, second=34,
        ))


class TestCosmic2Parser:
    def test_tangent_point_matches_file_attrs(self):
        """The regression test the plan calls for: the parser's
        lat_tecmax_tangent/lon_tecmax_tangent/slta_tecmax_tangent
        substitutes (from lat_tecmax/lon_tecmax/alt_tecmax) are the real
        geometric tangent point -- confirmed by hand during planning to
        match exactly (-7.007, -15.683, 574.716 km). Checked here against
        the raw file directly (not through the full parser): this one
        real example file's tangent point coincides with the LEO itself
        for every sample (see module docstring), so it's correctly
        rejected by the unmodified per-file QC before reaching this
        attribute substitution -- a fact about this one sample file, not
        about the attribute mapping being tested here."""
        with netCDF4.Dataset(_COSMIC2_FILE) as nc:
            expected_lat = float(nc.lat_tecmax)
            expected_lon = float(nc.lon_tecmax)
            expected_alt = float(nc.alt_tecmax)
            leo = np.array([nc.variables[v][:] for v in ("x_LEO", "y_LEO", "z_LEO")])
            gnss = np.array([nc.variables[v][:] for v in ("x_GPS", "y_GPS", "z_GPS")])

        _, _, alt_m = rayTangent(leo, gnss)
        alt_km = alt_m * 1e-3
        idx = int(np.argmin(alt_km))
        tangent_point, _, _ = rayTangent(leo[:, idx : idx + 1], gnss[:, idx : idx + 1])
        from TEC_model.podTc_file_processing import ECEFtolla
        lat, lon, _ = ECEFtolla(tangent_point[:, 0])

        assert lat == pytest.approx(expected_lat, abs=1e-3)
        assert lon == pytest.approx(expected_lon, abs=1e-3)
        assert float(alt_km[idx]) == pytest.approx(expected_alt, abs=1e-3)

    def test_real_file_is_rejected_by_unmodified_per_file_qc(self):
        # Documents the known limitation (module docstring) rather than
        # silently tolerating a None return.
        assert parse_podTc2_nc_file_cosmic2(str(_COSMIC2_FILE)) is None

    def test_returns_same_keys_build_clean_entry_needs(self, tmp_path):
        path = tmp_path / "podTc2_SYN0.synthetic.0001.0001_nc"
        _write_synthetic_cosmic2_file(
            path, tec=np.full(12, 15.0), indicator=np.ones(12, dtype=np.int8),
            leveling_offset=0.0, gpsdcb=0.0, leodcb=0.0,
        )
        data = parse_podTc2_nc_file_cosmic2(str(path))
        assert data is not None
        for key in (
            "LEO", "GNSS", "TEC_podTc2", "leo_id", "conid", "prn_id", "date",
            "occ_type", "lat_tecmax_tangent", "lon_tecmax_tangent",
            "caL1_SNR", "pL2_SNR",
        ):
            assert key in data
        assert isinstance(data["date"], pd.Timestamp)

    def test_absolute_tec_passthrough_when_indicator_one(self, tmp_path):
        path = tmp_path / "podTc2_SYN1.synthetic.0001.0001_nc"
        _write_synthetic_cosmic2_file(
            path, tec=np.full(12, 15.0), indicator=np.ones(12, dtype=np.int8),
            leveling_offset=999.0, gpsdcb=999.0, leodcb=999.0,
        )
        data = parse_podTc2_nc_file_cosmic2(str(path))
        assert data is not None
        assert np.allclose(data["TEC_podTc2"], 15.0)

    def test_absolute_tec_correction_applied_when_indicator_zero(self, tmp_path):
        path = tmp_path / "podTc2_SYN2.synthetic.0001.0001_nc"
        leveling_offset, gpsdcb, leodcb = 100.0, 5.0, 2.0
        _write_synthetic_cosmic2_file(
            path, tec=np.full(12, 10.0), indicator=np.zeros(12, dtype=np.int8),
            leveling_offset=leveling_offset, gpsdcb=gpsdcb, leodcb=leodcb,
        )
        data = parse_podTc2_nc_file_cosmic2(str(path))
        assert data is not None
        assert np.allclose(data["TEC_podTc2"], 10.0 + leveling_offset + gpsdcb + leodcb)

    def test_piq_file_is_not_parsed_by_cosmic2_parser(self):
        # piq files lack absolute_tec_indicator/leveling_offset entirely --
        # the cosmic2 parser must fail loudly, not silently misread them.
        with pytest.raises(Exception):
            parse_podTc2_nc_file_cosmic2(str(_PIQ_FILE))


class TestScanRoMetadataMissionAware:
    def test_cosmic2_file_is_found_under_cosmic2_mission(self, tmp_path):
        shutil.copy(_COSMIC2_FILE, tmp_path / _COSMIC2_FILE.name)
        df = scan_ro_metadata(tmp_path, mission="cosmic2")
        assert len(df) == 1

    def test_cosmic2_file_is_silently_skipped_under_piq_mission(self, tmp_path):
        # This is the bug the plan found: piq's scan hard-requires
        # lat_tecmax_tangent, which COSMIC-2 files don't have. A
        # COSMIC-2 file handed to mission="piq" must be skipped, not
        # crash the whole scan.
        shutil.copy(_COSMIC2_FILE, tmp_path / _COSMIC2_FILE.name)
        df = scan_ro_metadata(tmp_path, mission="piq")
        assert len(df) == 0

    def test_piq_file_is_found_under_piq_mission(self, tmp_path):
        shutil.copy(_PIQ_FILE, tmp_path / _PIQ_FILE.name)
        df = scan_ro_metadata(tmp_path, mission="piq")
        assert len(df) == 1


class TestPrepareRoObservationsCosmic2EndToEnd:
    def test_cosmic2_end_to_end_produces_tagged_entry(self, tmp_path):
        path = tmp_path / "podTc2_SYN3.synthetic.0001.0001_nc"
        _write_synthetic_cosmic2_file(
            path, tec=np.full(12, 15.0), indicator=np.ones(12, dtype=np.int8),
            leveling_offset=0.0, gpsdcb=0.0, leodcb=0.0,
        )
        with netCDF4.Dataset(path) as nc:
            lat, lon = float(nc.lat_tecmax), float(nc.lon_tecmax)

        obs, report = prepare_ro_observations(
            tmp_path,
            mission="cosmic2",
            center_lat=lat, center_lon=lon, radius_km=5000.0,
            roi_mode="tangent_point",
            min_valid_rays=1,
            require_dcb_flags=False,
            include_abel=False,
            return_report=True,
        )
        assert report["source"] == "RO_podTc2_cosmic2"
        assert len(obs) == 1
        assert obs[0]["obs_source"] == "RO_podTc2_cosmic2"
        assert obs[0]["rec_ecef_km"].shape[0] == 3
        assert obs[0]["gnss_ecef_km"].shape[0] == 3

    def test_piq_mission_default_keeps_legacy_obs_source_literal(self, tmp_path):
        shutil.copy(_PIQ_FILE, tmp_path / _PIQ_FILE.name)
        with netCDF4.Dataset(_PIQ_FILE) as nc:
            lat, lon = float(nc.lat_tecmax_tangent), float(nc.lon_tecmax_tangent)

        obs, report = prepare_ro_observations(
            tmp_path,
            center_lat=lat, center_lon=lon, radius_km=100.0,
            roi_mode="tangent_point",
            min_valid_rays=1,
            max_lowest_tangent_alt_km=None,
            require_dcb_flags=False,
            include_abel=False,
            return_report=True,
        )
        assert report["source"] == "RO_podTc2"
        assert len(obs) == 1
        assert obs[0]["obs_source"] == "RO_podTc2"
