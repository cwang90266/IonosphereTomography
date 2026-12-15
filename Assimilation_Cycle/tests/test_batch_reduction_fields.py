# -*- coding: utf-8 -*-
"""Tests for batch_reduction_fields.py (refactoring plan Phase 3, narrowed
scope -- 2026-12-09): the shared pure computation layer for the
per-station/convergence reduction product, used identically whether fed
live (inside on_batch) or reconstructed inputs."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from Assimilation_Cycle import batch_reduction_fields as brf


def _make_synthetic_edp_samples(n_height=5, n_geo=6, seed=0):
    """A small real EDPSamples via the Regional geo_type (same real grid
    generator every production run uses) -- mirrors test_diagonal_boost.py's
    own fixture builder, so _interpolate_field_at_latlon has a real mesh
    to locate points against."""
    import edp_samples as E

    rng = np.random.default_rng(seed)
    altitude = np.linspace(100.0, 500.0, n_height)
    import pandas as pd
    sampling_parameters = pd.DataFrame({"f107": rng.uniform(100, 150, 3)})

    edp = E.EDPSamples(
        DateTime="2024-06-15T00:00:00",
        geo_type="Regional",
        altitude=altitude,
        sampling_parameters=sampling_parameters,
        Lon=19.0, Lat=69.6, radius=5.0, dLat=1.5,
    )
    n_geo_actual = edp.geolocation.shape[0]
    assert n_geo_actual >= 3, f"need several geo points, got {n_geo_actual}"
    return edp


@dataclass
class _FakeDiagnostics:
    converged: bool
    n_iterations: int
    residual_norm_history: np.ndarray | None


class TestStationProfileStats:
    def test_returns_expected_keys_and_shapes(self):
        edp = _make_synthetic_edp_samples(n_height=5)
        n_geo = edp.geolocation.shape[0]
        n_members = 50
        rng = np.random.default_rng(1)
        forecast = rng.uniform(1e9, 1e11, size=(5, n_geo, n_members))
        analysis = rng.uniform(1e9, 1e11, size=(5, n_geo, n_members))

        lat, lon = edp.geolocation[0, 1], edp.geolocation[0, 0]
        stats = brf.station_profile_stats(edp, forecast, analysis, lat, lon)

        for key in ("forecast_mean", "forecast_std", "forecast_logstd",
                     "analysis_mean", "analysis_std", "analysis_logstd"):
            assert stats[key].shape == (5,)
        for key in ("forecast_quantile", "analysis_quantile"):
            assert stats[key].shape == (len(brf.DEFAULT_QUANTILES), 5)

    def test_mean_matches_hand_computation_at_a_mesh_vertex(self):
        """At a mesh vertex exactly, interpolation should reduce to that
        vertex's own column -- a simple, checkable special case."""
        edp = _make_synthetic_edp_samples(n_height=4)
        n_geo = edp.geolocation.shape[0]
        n_members = 30
        rng = np.random.default_rng(2)
        forecast = rng.uniform(1e9, 1e11, size=(4, n_geo, n_members))
        analysis = forecast.copy()

        lon0, lat0 = edp.geolocation[0]
        stats = brf.station_profile_stats(edp, forecast, analysis, float(lat0), float(lon0))
        np.testing.assert_allclose(stats["forecast_mean"], forecast[:, 0, :].mean(axis=-1), rtol=1e-6)

    def test_custom_quantiles_respected(self):
        edp = _make_synthetic_edp_samples(n_height=3)
        n_geo = edp.geolocation.shape[0]
        rng = np.random.default_rng(3)
        forecast = rng.uniform(1e9, 1e11, size=(3, n_geo, 20))
        lon0, lat0 = edp.geolocation[0]
        stats = brf.station_profile_stats(
            edp, forecast, forecast, float(lat0), float(lon0), quantiles=(10.0, 50.0, 90.0),
        )
        assert stats["forecast_quantile"].shape == (3, 3)


class TestBatchConvergenceSummary:
    def test_converged_case(self):
        diag = _FakeDiagnostics(converged=True, n_iterations=4, residual_norm_history=np.array([10.0, 2.0, 0.5, 0.01]))
        summary = brf.batch_convergence_summary(diag)
        assert summary == {"converged": True, "n_iterations": 4, "final_residual_norm": 0.01}

    def test_no_residual_history_gives_nan(self):
        diag = _FakeDiagnostics(converged=False, n_iterations=0, residual_norm_history=None)
        summary = brf.batch_convergence_summary(diag)
        assert summary["converged"] is False
        assert summary["n_iterations"] == 0
        assert np.isnan(summary["final_residual_norm"])


class TestBuildDatasetAndRoundTrip:
    def _fake_stats(self, n_height=3, n_batch=2, tags=("", "svl")):
        rng = np.random.default_rng(4)
        per_batch = []
        for _ in range(n_batch):
            batch_stats = {}
            for tag in tags:
                batch_stats[tag] = {
                    "forecast_mean": rng.uniform(1e9, 1e11, n_height),
                    "forecast_std": rng.uniform(1e7, 1e9, n_height),
                    "forecast_logstd": rng.uniform(0.01, 0.5, n_height),
                    "forecast_quantile": rng.uniform(1e9, 1e11, (len(brf.DEFAULT_QUANTILES), n_height)),
                    "analysis_mean": rng.uniform(1e9, 1e11, n_height),
                    "analysis_std": rng.uniform(1e7, 1e9, n_height),
                    "analysis_logstd": rng.uniform(0.01, 0.5, n_height),
                    "analysis_quantile": rng.uniform(1e9, 1e11, (len(brf.DEFAULT_QUANTILES), n_height)),
                }
            per_batch.append(batch_stats)
        convergence = [
            {"converged": True, "n_iterations": i + 1, "final_residual_norm": 0.1 / (i + 1)}
            for i in range(n_batch)
        ]
        return per_batch, convergence

    def test_dataset_has_expected_dims_and_version(self):
        altitude = np.linspace(100.0, 300.0, 3)
        stations = {"": (69.6, 19.2), "svl": (78.2, 15.4)}
        per_batch, convergence = self._fake_stats(n_height=3, n_batch=2, tags=("", "svl"))
        ds = brf.build_dataset(altitude, stations, per_batch, convergence)

        assert ds.attrs["version"] == brf.VERSION
        assert ds["ref_forecast_mean"].dims == ("batch", "station", "height")
        assert ds["ref_forecast_mean"].shape == (2, 2, 3)
        assert ds["ref_forecast_quantile"].shape == (2, 2, len(brf.DEFAULT_QUANTILES), 3)
        assert list(ds["station"].values) == ["", "svl"]
        np.testing.assert_allclose(ds["station_lat"].values, [69.6, 78.2])
        assert ds["converged"].shape == (2,)
        assert ds["n_iterations"].values.tolist() == [1, 2]

    def test_write_then_read_round_trips(self, tmp_path):
        altitude = np.linspace(100.0, 300.0, 3)
        stations = {"": (69.6, 19.2)}
        per_batch, convergence = self._fake_stats(n_height=3, n_batch=2, tags=("",))
        ds = brf.build_dataset(altitude, stations, per_batch, convergence)

        path = tmp_path / "reductions.nc"
        brf.write_dataset(ds, path)
        assert path.exists()

        reloaded = brf.read_dataset_if_current(path)
        assert reloaded is not None
        np.testing.assert_allclose(reloaded["ref_forecast_mean"].values, ds["ref_forecast_mean"].values)
        reloaded.close()

    def test_read_returns_none_for_missing_file(self, tmp_path):
        assert brf.read_dataset_if_current(tmp_path / "nope.nc") is None

    def test_read_returns_none_for_stale_version(self, tmp_path, monkeypatch):
        altitude = np.linspace(100.0, 300.0, 3)
        stations = {"": (69.6, 19.2)}
        per_batch, convergence = self._fake_stats(n_height=3, n_batch=1, tags=("",))
        ds = brf.build_dataset(altitude, stations, per_batch, convergence)
        path = tmp_path / "reductions.nc"
        brf.write_dataset(ds, path)

        monkeypatch.setattr(brf, "VERSION", brf.VERSION + 1)
        assert brf.read_dataset_if_current(path) is None

    def test_extra_attrs_are_saved(self, tmp_path):
        altitude = np.linspace(100.0, 300.0, 3)
        stations = {"": (69.6, 19.2)}
        per_batch, convergence = self._fake_stats(n_height=3, n_batch=1, tags=("",))
        ds = brf.build_dataset(altitude, stations, per_batch, convergence)
        path = tmp_path / "reductions.nc"
        brf.write_dataset(ds, path, extra_attrs={"git_commit": "deadbeef"})

        import xarray as xr
        with xr.open_dataset(path) as reloaded:
            assert reloaded.attrs["git_commit"] == "deadbeef"

    def test_extra_attrs_sanitizes_bool_and_none_for_netcdf(self, tmp_path):
        """netCDF attributes don't support bool/None directly -- a real
        bug caught by the first real run_package() smoke test: writing
        git_provenance()'s git_dirty (a real bool) and git_diff_hash
        (None when not dirty) raised TypeError before this sanitization
        was added."""
        altitude = np.linspace(100.0, 300.0, 3)
        stations = {"": (69.6, 19.2)}
        per_batch, convergence = self._fake_stats(n_height=3, n_batch=1, tags=("",))
        ds = brf.build_dataset(altitude, stations, per_batch, convergence)
        path = tmp_path / "reductions.nc"
        brf.write_dataset(ds, path, extra_attrs={"git_dirty": True, "git_diff_hash": None})

        import xarray as xr
        with xr.open_dataset(path) as reloaded:
            assert reloaded.attrs["git_dirty"] == 1
            assert reloaded.attrs["git_diff_hash"] == "None"

    def test_empty_stations_still_writes_convergence_only(self, tmp_path):
        altitude = np.linspace(100.0, 300.0, 3)
        per_batch, convergence = self._fake_stats(n_height=3, n_batch=1, tags=())
        ds = brf.build_dataset(altitude, {}, per_batch, convergence)
        assert "ref_forecast_mean" not in ds.data_vars
        assert "converged" in ds.data_vars
