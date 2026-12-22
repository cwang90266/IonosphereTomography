# -*- coding: utf-8 -*-
"""Tests for cycle_config.py's grid-margin math (grid_margin_km ->
effective_grid_radius_deg) -- the rest of CycleConfig is exercised
implicitly throughout the other test modules."""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from Assimilation_Cycle.cycle_config import CycleConfig, git_provenance


def _make_cfg(**overrides):
    defaults = dict(
        start_time="2025-11-18T10:00:00", end_time="2025-11-18T11:00:00",
        center_lat=69.6, center_lon=19.2, radius_km=2000.0,
    )
    defaults.update(overrides)
    return CycleConfig(**defaults)


class TestEffectiveGridRadiusDeg:
    def test_zero_margin_matches_resolved_grid_radius(self):
        cfg = _make_cfg(grid_radius_deg=18.0, grid_margin_km=0.0)
        assert cfg.effective_grid_radius_deg == cfg.resolved_grid_radius_deg == 18.0

    def test_margin_adds_degrees_on_top(self):
        cfg = _make_cfg(grid_radius_deg=18.0, grid_margin_km=500.0)
        expected_margin_deg = np.degrees(500.0 / 6371.0)
        assert cfg.effective_grid_radius_deg == pytest.approx(18.0 + expected_margin_deg)

    def test_margin_applies_on_top_of_the_radius_km_fallback_too(self):
        # grid_radius_deg unset -> resolved_grid_radius_deg falls back to
        # radius_km's bare number; margin still adds on top of that.
        cfg = _make_cfg(radius_km=5.0, grid_radius_deg=None, grid_margin_km=500.0)
        expected_margin_deg = np.degrees(500.0 / 6371.0)
        assert cfg.effective_grid_radius_deg == pytest.approx(5.0 + expected_margin_deg)

    def test_default_margin_is_zero(self):
        cfg = _make_cfg(grid_radius_deg=10.0)
        assert cfg.grid_margin_km == 0.0
        assert cfg.effective_grid_radius_deg == 10.0


class TestInterBatchInflationFactorDefault:
    def test_defaults_to_none_no_behavior_change(self):
        cfg = _make_cfg()
        assert cfg.inter_batch_inflation_factor is None


class TestDiagonalBoostValidation:
    def test_defaults_to_none_no_behavior_change(self):
        cfg = _make_cfg()
        assert cfg.diagonal_boost_amplitude is None
        assert cfg.diagonal_boost_log_space is False
        assert cfg.diagonal_boost_vertical_scale_km == 30.0
        assert cfg.diagonal_boost_horizontal_scale_km == 500.0
        assert cfg.diagonal_boost_taper_start_km == 400.0
        assert cfg.diagonal_boost_taper_end_km == 700.0
        assert cfg.diagonal_boost_taper_floor == 0.1

    def test_negative_amplitude_rejected(self):
        with pytest.raises(ValueError, match="diagonal_boost_amplitude"):
            _make_cfg(diagonal_boost_amplitude=-0.1)

    def test_taper_end_not_after_start_rejected(self):
        with pytest.raises(ValueError, match="diagonal_boost_taper_end_km"):
            _make_cfg(diagonal_boost_taper_start_km=700.0, diagonal_boost_taper_end_km=400.0)

    def test_taper_floor_out_of_range_rejected(self):
        with pytest.raises(ValueError, match="diagonal_boost_taper_floor"):
            _make_cfg(diagonal_boost_taper_floor=1.5)
        with pytest.raises(ValueError, match="diagonal_boost_taper_floor"):
            _make_cfg(diagonal_boost_taper_floor=-0.1)

    def test_zero_amplitude_allowed_as_explicit_noop(self):
        cfg = _make_cfg(diagonal_boost_amplitude=0.0)
        assert cfg.diagonal_boost_amplitude == 0.0

    def test_nonpositive_vertical_scale_rejected(self):
        with pytest.raises(ValueError, match="diagonal_boost_vertical_scale_km"):
            _make_cfg(diagonal_boost_vertical_scale_km=0.0)

    def test_nonpositive_horizontal_scale_rejected(self):
        with pytest.raises(ValueError, match="diagonal_boost_horizontal_scale_km"):
            _make_cfg(diagonal_boost_horizontal_scale_km=-5.0)


class TestAltitudeProfileFields:
    """2026-12-09 generalization: obs_sigma/diagonal_boost_vertical_scale_km/
    diagonal_boost_horizontal_scale_km each accept either a flat scalar
    (unchanged behavior -- stays a plain float, not force-broadcast into
    an array) or an explicit 1-D array, one value per altitude level of
    whatever grid the consuming code actually uses (which, for the
    diagonal-boost scales, is the ensemble's own altitude array, not
    necessarily CycleConfig.altitude_grid -- see diagonal_boost.py)."""

    def test_scalar_obs_sigma_stays_a_plain_float(self):
        cfg = _make_cfg(obs_sigma=2.0)
        assert cfg.obs_sigma == 2.0
        assert isinstance(cfg.obs_sigma, float)

    def test_vector_obs_sigma_preserved(self):
        grid = np.array([90.0, 200.0, 400.0])
        profile = np.array([1.0, 2.0, 3.0])
        cfg = _make_cfg(altitude_grid=grid, obs_sigma=profile)
        np.testing.assert_array_equal(cfg.obs_sigma, profile)

    def test_nonpositive_obs_sigma_rejected(self):
        with pytest.raises(ValueError, match="obs_sigma"):
            _make_cfg(obs_sigma=0.0)

    def test_vector_diagonal_boost_scales_preserved(self):
        grid = np.array([90.0, 200.0, 400.0])
        vertical = np.array([10.0, 20.0, 30.0])
        horizontal = np.array([100.0, 300.0, 600.0])
        cfg = _make_cfg(
            altitude_grid=grid,
            diagonal_boost_vertical_scale_km=vertical,
            diagonal_boost_horizontal_scale_km=horizontal,
        )
        np.testing.assert_array_equal(cfg.diagonal_boost_vertical_scale_km, vertical)
        np.testing.assert_array_equal(cfg.diagonal_boost_horizontal_scale_km, horizontal)

    def test_vector_with_a_nonpositive_entry_rejected(self):
        with pytest.raises(ValueError, match="diagonal_boost_horizontal_scale_km"):
            _make_cfg(diagonal_boost_horizontal_scale_km=[100.0, 0.0, 600.0])


class TestAdditionalIonosondeFilePaths:
    """2026-12-09 refactoring plan Phase 2: ionosonde multi-station
    parity with ISR's additional_isr_file_paths -- same tag convention,
    same validation."""

    def test_defaults_to_empty_dict(self):
        cfg = _make_cfg()
        assert cfg.additional_ionosonde_file_paths == {}

    def test_accepts_a_tag_to_path_dict(self):
        cfg = _make_cfg(additional_ionosonde_file_paths={"svl": "/tmp/svl_iono.nc"})
        assert cfg.additional_ionosonde_file_paths == {"svl": "/tmp/svl_iono.nc"}

    def test_non_dict_rejected(self):
        with pytest.raises(ValueError, match="additional_ionosonde_file_paths"):
            _make_cfg(additional_ionosonde_file_paths=["svl"])

    def test_empty_tag_rejected(self):
        with pytest.raises(ValueError, match="additional_ionosonde_file_paths"):
            _make_cfg(additional_ionosonde_file_paths={"": "/tmp/x.nc"})

    def test_tag_with_path_separator_rejected(self):
        with pytest.raises(ValueError, match="additional_ionosonde_file_paths"):
            _make_cfg(additional_ionosonde_file_paths={"a/b": "/tmp/x.nc"})

    def test_round_trips_through_json(self, tmp_path):
        cfg = _make_cfg(additional_ionosonde_file_paths={"svl": "/tmp/svl_iono.nc"})
        path = tmp_path / "config.json"
        cfg.to_json(path)
        reloaded = CycleConfig.from_json(path)
        assert reloaded.additional_ionosonde_file_paths == cfg.additional_ionosonde_file_paths


class TestRoMissionSources:
    """Adding COSMIC-2 as a second RO data source: ro_mission_sources
    defaults to 'piq' (today's only behavior), same Literal+__post_init__
    validation style as obs_sources. cosmic2_kwargs is ro_kwargs' sibling
    for the COSMIC-2 source."""

    def test_defaults_to_piq_only(self):
        cfg = _make_cfg()
        assert cfg.ro_mission_sources == "piq"
        assert cfg.cosmic2_kwargs == {}

    def test_accepts_cosmic2_and_both(self):
        assert _make_cfg(ro_mission_sources="cosmic2").ro_mission_sources == "cosmic2"
        assert _make_cfg(ro_mission_sources="both").ro_mission_sources == "both"

    def test_invalid_value_rejected(self):
        with pytest.raises(ValueError, match="ro_mission_sources"):
            _make_cfg(ro_mission_sources="bogus")

    def test_cosmic2_kwargs_is_independent_of_ro_kwargs(self):
        cfg = _make_cfg(
            ro_kwargs={"podtc_dir": "/tmp/piq"},
            cosmic2_kwargs={"podtc_dir": "/tmp/cosmic2"},
        )
        assert cfg.ro_kwargs == {"podtc_dir": "/tmp/piq"}
        assert cfg.cosmic2_kwargs == {"podtc_dir": "/tmp/cosmic2"}

    def test_round_trips_through_json(self, tmp_path):
        cfg = _make_cfg(
            ro_mission_sources="both",
            cosmic2_kwargs={"podtc_dir": "/tmp/cosmic2"},
        )
        path = tmp_path / "config.json"
        cfg.to_json(path)
        reloaded = CycleConfig.from_json(path)
        assert reloaded.ro_mission_sources == "both"
        assert reloaded.cosmic2_kwargs == {"podtc_dir": "/tmp/cosmic2"}


class TestConfigSerialization:
    """2026-12-09 refactoring request: a single, comprehensive, saved
    parameter record per run -- CycleConfig.to_dict/to_json/from_dict/
    from_json round-trip every field, including Path and np.ndarray ones
    that plain json.dumps can't handle on its own."""

    def test_to_dict_covers_every_field(self):
        cfg = _make_cfg()
        d = cfg.to_dict()
        field_names = {f.name for f in dataclasses.fields(cfg)}
        assert set(d) == field_names

    def test_to_dict_converts_path_and_ndarray_to_json_safe_types(self):
        cfg = _make_cfg(
            output_dir=Path("/tmp/somewhere"),
            isr_file_path=Path("/tmp/isr.nc"),
        )
        d = cfg.to_dict()
        assert d["output_dir"] == "/tmp/somewhere"
        assert d["isr_file_path"] == "/tmp/isr.nc"
        assert isinstance(d["altitude_grid"], list)
        json.dumps(d)  # must not raise

    def test_json_round_trip_preserves_every_field(self, tmp_path):
        cfg = _make_cfg(
            diagonal_boost_amplitude=0.3,
            diagonal_boost_log_space=True,
            additional_isr_file_paths={"svl": "/tmp/svl.nc"},
            impact_vector_query_points=[("TRO", 69.6, 19.2)],
            output_dir=Path("/tmp/out"),
        )
        path = tmp_path / "config.json"
        cfg.to_json(path)
        reloaded = CycleConfig.from_json(path)

        assert reloaded.start_time == cfg.start_time
        assert reloaded.center_lat == cfg.center_lat
        assert reloaded.diagonal_boost_amplitude == cfg.diagonal_boost_amplitude
        assert reloaded.diagonal_boost_log_space == cfg.diagonal_boost_log_space
        assert reloaded.additional_isr_file_paths == cfg.additional_isr_file_paths
        assert reloaded.output_dir == str(cfg.output_dir)
        np.testing.assert_allclose(reloaded.altitude_grid, cfg.altitude_grid)

    def test_from_dict_applies_defaults_for_omitted_optional_fields(self):
        cfg = _make_cfg()
        d = cfg.to_dict()
        del d["diagonal_boost_horizontal_scale_km"]
        reloaded = CycleConfig.from_dict(d)
        assert reloaded.diagonal_boost_horizontal_scale_km == 500.0

    def test_to_json_creates_parent_directories(self, tmp_path):
        cfg = _make_cfg()
        path = tmp_path / "nested" / "dir" / "config.json"
        cfg.to_json(path)
        assert path.exists()

    def test_to_json_extra_is_merged_into_the_file(self, tmp_path):
        cfg = _make_cfg()
        path = tmp_path / "config.json"
        cfg.to_json(path, extra={"git_commit": "deadbeef", "git_dirty": True})
        with open(path) as fh:
            saved = json.load(fh)
        assert saved["git_commit"] == "deadbeef"
        assert saved["git_dirty"] is True
        assert saved["center_lat"] == cfg.center_lat   # ordinary fields still present

    def test_from_dict_ignores_non_field_keys(self):
        cfg = _make_cfg()
        d = cfg.to_dict()
        d["git_commit"] = "deadbeef"
        d["git_dirty"] = True
        reloaded = CycleConfig.from_dict(d)
        assert reloaded.center_lat == cfg.center_lat
        assert not hasattr(reloaded, "git_commit")

    def test_json_round_trip_with_extra_provenance_reconstructs_cleanly(self, tmp_path):
        cfg = _make_cfg()
        path = tmp_path / "config.json"
        cfg.to_json(path, extra=git_provenance())
        reloaded = CycleConfig.from_json(path)
        assert reloaded.center_lat == cfg.center_lat
        assert reloaded.start_time == cfg.start_time


class TestGitProvenance:
    """2026-12-09: an unambiguous code-version reference alongside each
    run's saved config (Documentation/Run_Evaluation_Database_Plan.md
    Section 12) -- this repo is a real git checkout in CI/dev, so these
    assert the happy path directly rather than mocking subprocess."""

    def test_returns_exactly_the_four_expected_keys(self):
        info = git_provenance()
        assert set(info) == {"git_commit", "git_branch", "git_dirty", "git_diff_hash"}

    def test_commit_looks_like_a_full_sha_when_available(self):
        info = git_provenance()
        if info["git_commit"] is not None:
            assert len(info["git_commit"]) == 40
            assert all(c in "0123456789abcdef" for c in info["git_commit"])

    def test_diff_hash_is_none_when_not_dirty(self):
        info = git_provenance()
        if info["git_dirty"] is False:
            assert info["git_diff_hash"] is None

    def test_is_json_serializable(self):
        json.dumps(git_provenance())

    def test_missing_git_executable_yields_all_none(self, monkeypatch):
        import subprocess as _subprocess
        from Assimilation_Cycle import cycle_config as cc

        def _boom(*a, **k):
            raise FileNotFoundError("git not found")
        monkeypatch.setattr(_subprocess, "run", _boom)

        info = cc.git_provenance()
        assert info == {
            "git_commit": None, "git_branch": None, "git_dirty": None, "git_diff_hash": None,
        }


class TestIriSpreadKwargsDefault:
    """Confirmed with the user 2026-09-29 after directly inspecting the
    underlying IRI2020 input files' real cadences -- previously defaulted
    to `{}` (no spread at all), a real bug: a fresh-build ensemble with
    that default is 2000 identical IRI2020 runs."""

    def test_defaults_to_real_windows_not_empty(self):
        cfg = _make_cfg()
        assert cfg.iri_spread_kwargs == {
            "hour_sample_range": 3,
            "f107_sample_range": 30,
            "ap_sample_range": 30,
            "ig_sample_range": 12,
            "rz_sample_range": 12,
        }

    def test_explicit_empty_override_still_means_no_spread(self):
        """An explicit {} must still work as "no spread" (existing
        precomputed-file-mode tests rely on this) -- the new default only
        applies when the field is left unset entirely."""
        cfg = _make_cfg(iri_spread_kwargs={})
        assert cfg.iri_spread_kwargs == {}

    def test_two_separately_constructed_configs_dont_share_the_dict(self):
        """default_factory, not a bare mutable default -- mutating one
        config's dict must not leak into another's."""
        cfg1 = _make_cfg()
        cfg2 = _make_cfg()
        cfg1.iri_spread_kwargs["hour_sample_range"] = 999
        assert cfg2.iri_spread_kwargs["hour_sample_range"] == 3
