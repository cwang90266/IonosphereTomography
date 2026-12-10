#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Cross-run EDP ensemble reuse/cache registry (refactoring plan Phase 4,
2026-12-09) -- lets a multi-run trade study skip a fresh, expensive
IRI2020 build when an earlier run already built the exact same
(geometry, time, sampling) ensemble, instead of relying on hand-copying
``edp_samples_path`` between configs.

Fitted to this project's existing staging/archive discipline
(``Documentation/Run_Evaluation_Database_Plan.md``): a run folder's
local disk presence is temporary (staged, then archived off and
cleared), so the registry itself must live in its own fixed location
**outside** any run's output directory (``cfg.edp_cache_dir``) to
survive staging cleanups, and every lookup verifies its target file
still physically exists before treating it as a hit -- a missing file
(already archived off per the existing manual workflow) is silently
treated as a cache miss, with the stale registry entry pruned, not a
dangling-path error. Auto-pulling an archived ensemble back down from
network storage on a miss is explicitly out of scope: that would mean
silently re-downloading up to 250+ GB with unpredictable latency/cost,
undercutting the reason local disk was freed up in the first place.

Opt-in via ``cfg.reuse_cached_edp_samples`` (default ``False``): the
ensemble-generation RNG is unseeded by default, so reuse changes the
semantics from "fresh random draw every run" to "fixed draw shared
across a trade study" -- desirable for fair comparisons, but a
conscious choice, not a silent behavior change. The same flag gates
both reading the cache and registering a freshly-built ensemble into
it, so turning caching on for one run is enough to both benefit from
and contribute to it.

Only the **unboosted** base ensemble is ever cached/reused (same
convention as the production driver scripts' own
``save_canonical_hour_edp``) -- the boosted ensemble is a different
random draw every time, not a deterministic function of the base, so
caching it under a geometry/time/sampling key would silently reuse the
wrong boost draw.
"""

from __future__ import annotations

import hashlib
import json
import warnings
from pathlib import Path

import numpy as np

from .cycle_config import git_provenance

_REGISTRY_FILENAME = "edp_cache_registry.json"


def cache_key(cfg) -> str:
    """Deterministic key from exactly the fields that determine a fresh
    ``EDPSamples`` build's content (plan Phase 4): geometry
    (``center_lat``/``center_lon``/``effective_grid_radius_deg``/
    ``horizontal_resolution_deg``/``altitude_grid``), time
    (``center_time_str``), and sampling (``iri_spread_kwargs``/
    ``n_ensemble``/``iri_rng_seed``). Rounded to 6 decimal places so
    float round-off from unrelated code paths can't create spurious
    cache misses."""
    payload = dict(
        center_lat=round(float(cfg.center_lat), 6),
        center_lon=round(float(cfg.center_lon), 6),
        effective_grid_radius_deg=round(float(cfg.effective_grid_radius_deg), 6),
        horizontal_resolution_deg=round(float(cfg.horizontal_resolution_deg), 6),
        altitude_grid=[round(float(a), 6) for a in np.asarray(cfg.altitude_grid, dtype=float).tolist()],
        center_time_str=cfg.center_time_str,
        iri_spread_kwargs=cfg.iri_spread_kwargs,
        n_ensemble=int(cfg.n_ensemble),
        iri_rng_seed=cfg.iri_rng_seed,
    )
    blob = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _registry_path(cfg) -> Path:
    return Path(cfg.edp_cache_dir) / _REGISTRY_FILENAME


def _load_registry(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        with open(path) as fh:
            return json.load(fh)
    except (json.JSONDecodeError, OSError):
        return {}


def _save_registry(path: Path, registry: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(registry, fh, indent=2)


def lookup(cfg) -> Path | None:
    """``None`` if ``cfg.edp_cache_dir`` is unset, no entry matches this
    ``cfg``'s key, or the matching entry's file no longer exists on
    disk (pruned from the registry when found missing). Otherwise the
    cached ensemble's path. Warns (does not block) when the entry was
    registered under a different git commit than the current one --
    the ensemble-generation code may have changed since."""
    if cfg.edp_cache_dir is None:
        return None
    registry_path = _registry_path(cfg)
    registry = _load_registry(registry_path)
    key = cache_key(cfg)
    entry = registry.get(key)
    if entry is None:
        return None

    path = Path(entry["path"])
    if not path.exists():
        del registry[key]
        _save_registry(registry_path, registry)
        return None

    current_commit = git_provenance()["git_commit"]
    cached_commit = entry.get("git_commit")
    if cached_commit and current_commit and cached_commit != current_commit:
        warnings.warn(
            f"edp_cache: reusing an ensemble cached under git commit {cached_commit!r}, "
            f"different from the current {current_commit!r} -- verify ensemble-generation "
            "code (genRegionalArea/get_IRI2020_EDP) hasn't changed in a way that matters.",
            stacklevel=2,
        )
    return path


def register(cfg, path) -> None:
    """Record ``path`` (the just-saved unboosted base ensemble) under
    this ``cfg``'s cache key, so a later run with the identical
    geometry/time/sampling can reuse it. No-op if
    ``cfg.edp_cache_dir`` is unset."""
    if cfg.edp_cache_dir is None:
        return
    registry_path = _registry_path(cfg)
    registry = _load_registry(registry_path)
    key = cache_key(cfg)
    registry[key] = {
        "path": str(Path(path).resolve()),
        "git_commit": git_provenance()["git_commit"],
    }
    _save_registry(registry_path, registry)
