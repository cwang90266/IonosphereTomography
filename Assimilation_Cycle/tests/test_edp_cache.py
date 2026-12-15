# -*- coding: utf-8 -*-
"""Tests for edp_cache.py (refactoring plan Phase 4, 2026-12-09):
cross-run cache registry for the unboosted base EDP ensemble, keyed on
geometry/time/sampling, with its own fixed-location registry file
(deliberately outside any run's output_dir) and stale-entry pruning
when a cached path no longer exists on disk."""
from __future__ import annotations

import json

import pytest

from Assimilation_Cycle import edp_cache
from Assimilation_Cycle.cycle_config import CycleConfig


def _make_cfg(**overrides) -> CycleConfig:
    defaults = dict(
        start_time="2025-11-18T10:00:00", end_time="2025-11-18T11:00:00",
        center_lat=69.6, center_lon=19.2, radius_km=2000.0,
    )
    defaults.update(overrides)
    return CycleConfig(**defaults)


class TestCacheKey:
    def test_identical_configs_give_identical_keys(self):
        cfg1 = _make_cfg()
        cfg2 = _make_cfg()
        assert edp_cache.cache_key(cfg1) == edp_cache.cache_key(cfg2)

    def test_different_center_lat_gives_different_key(self):
        cfg1 = _make_cfg(center_lat=69.6)
        cfg2 = _make_cfg(center_lat=60.0)
        assert edp_cache.cache_key(cfg1) != edp_cache.cache_key(cfg2)

    def test_different_time_window_gives_different_key(self):
        cfg1 = _make_cfg(start_time="2025-11-18T10:00:00", end_time="2025-11-18T11:00:00")
        cfg2 = _make_cfg(start_time="2025-11-18T12:00:00", end_time="2025-11-18T13:00:00")
        assert edp_cache.cache_key(cfg1) != edp_cache.cache_key(cfg2)

    def test_different_iri_spread_kwargs_gives_different_key(self):
        cfg1 = _make_cfg()
        cfg2 = _make_cfg(iri_spread_kwargs={"hour_sample_range": 1})
        assert edp_cache.cache_key(cfg1) != edp_cache.cache_key(cfg2)

    def test_different_n_ensemble_gives_different_key(self):
        cfg1 = _make_cfg(n_ensemble=100)
        cfg2 = _make_cfg(n_ensemble=200)
        assert edp_cache.cache_key(cfg1) != edp_cache.cache_key(cfg2)

    def test_different_iri_rng_seed_gives_different_key(self):
        cfg1 = _make_cfg(iri_rng_seed=1)
        cfg2 = _make_cfg(iri_rng_seed=2)
        assert edp_cache.cache_key(cfg1) != edp_cache.cache_key(cfg2)

    def test_edp_samples_path_itself_does_not_affect_the_key(self):
        """The key is about what WOULD be built, not about an unrelated
        precomputed-file override -- two otherwise-identical configs
        should still collide even if one happens to set edp_samples_path
        (lookup() itself never even calls cache_key when that's set)."""
        cfg1 = _make_cfg()
        cfg2 = _make_cfg(edp_samples_path="/tmp/whatever.nc")
        assert edp_cache.cache_key(cfg1) == edp_cache.cache_key(cfg2)


class TestLookup:
    def test_returns_none_when_cache_dir_unset(self):
        cfg = _make_cfg(edp_cache_dir=None)
        assert edp_cache.lookup(cfg) is None

    def test_returns_none_on_empty_registry(self, tmp_path):
        cfg = _make_cfg(edp_cache_dir=tmp_path)
        assert edp_cache.lookup(cfg) is None

    def test_hit_after_register(self, tmp_path):
        cfg = _make_cfg(edp_cache_dir=tmp_path)
        fake_edp = tmp_path / "edp_samples.nc"
        fake_edp.write_bytes(b"not a real netcdf, just existence-checked")

        edp_cache.register(cfg, fake_edp)
        found = edp_cache.lookup(cfg)
        assert found == fake_edp.resolve()

    def test_miss_when_registered_file_is_gone_and_entry_is_pruned(self, tmp_path):
        cfg = _make_cfg(edp_cache_dir=tmp_path)
        fake_edp = tmp_path / "edp_samples.nc"
        fake_edp.write_bytes(b"x")
        edp_cache.register(cfg, fake_edp)
        fake_edp.unlink()

        assert edp_cache.lookup(cfg) is None

        registry_path = tmp_path / "edp_cache_registry.json"
        with open(registry_path) as fh:
            registry = json.load(fh)
        assert edp_cache.cache_key(cfg) not in registry

    def test_different_geometry_is_a_miss(self, tmp_path):
        cfg1 = _make_cfg(edp_cache_dir=tmp_path, center_lat=69.6)
        fake_edp = tmp_path / "edp_samples.nc"
        fake_edp.write_bytes(b"x")
        edp_cache.register(cfg1, fake_edp)

        cfg2 = _make_cfg(edp_cache_dir=tmp_path, center_lat=60.0)
        assert edp_cache.lookup(cfg2) is None

    def test_mismatched_git_commit_warns_but_still_returns_the_path(self, tmp_path, monkeypatch):
        cfg = _make_cfg(edp_cache_dir=tmp_path)
        fake_edp = tmp_path / "edp_samples.nc"
        fake_edp.write_bytes(b"x")

        registry_path = tmp_path / "edp_cache_registry.json"
        registry_path.parent.mkdir(parents=True, exist_ok=True)
        key = edp_cache.cache_key(cfg)
        with open(registry_path, "w") as fh:
            json.dump({key: {"path": str(fake_edp.resolve()), "git_commit": "deadbeef"}}, fh)

        monkeypatch.setattr(
            edp_cache, "git_provenance",
            lambda: {"git_commit": "somethingelse", "git_branch": None, "git_dirty": None, "git_diff_hash": None},
        )
        with pytest.warns(UserWarning, match="different from the current"):
            found = edp_cache.lookup(cfg)
        assert found == fake_edp.resolve()


class TestRegister:
    def test_noop_when_cache_dir_unset(self, tmp_path):
        cfg = _make_cfg(edp_cache_dir=None)
        fake_edp = tmp_path / "edp_samples.nc"
        fake_edp.write_bytes(b"x")
        edp_cache.register(cfg, fake_edp)   # must not raise, must not create anything
        assert not (tmp_path / "edp_cache_registry.json").exists()

    def test_registry_file_lives_at_edp_cache_dir_not_output_dir(self, tmp_path):
        cache_dir = tmp_path / "cache"
        output_dir = tmp_path / "run_output"
        output_dir.mkdir()
        cfg = _make_cfg(edp_cache_dir=cache_dir, output_dir=output_dir)
        fake_edp = output_dir / "edp_samples.nc"
        fake_edp.write_bytes(b"x")

        edp_cache.register(cfg, fake_edp)
        assert (cache_dir / "edp_cache_registry.json").exists()
        assert not (output_dir / "edp_cache_registry.json").exists()

    def test_registering_twice_overwrites_not_duplicates(self, tmp_path):
        cfg = _make_cfg(edp_cache_dir=tmp_path)
        fake_edp = tmp_path / "edp_samples.nc"
        fake_edp.write_bytes(b"x")
        edp_cache.register(cfg, fake_edp)
        edp_cache.register(cfg, fake_edp)

        with open(tmp_path / "edp_cache_registry.json") as fh:
            registry = json.load(fh)
        assert len(registry) == 1
