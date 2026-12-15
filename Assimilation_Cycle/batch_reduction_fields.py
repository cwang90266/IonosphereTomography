#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
One shared, versioned, pure computation layer for a "live-write OR
recompute-on-demand" reduction product (refactoring plan Phase 3,
narrowed scope -- 2026-12-09, after discovering the full Tier R
product's real shape mid-implementation; see scope note below).

**Scope note (a real finding, not an oversight).** The full Tier R
product (``Postprocessing/run_evaluation/reductions.py``'s
``build_raw()``) is far richer than this module covers: grid-wide
mean/logstd fields, impact-vector arrays, S13 member-sampled peak-count
statistics, tangent-point profiles, and per-batch ray-to-batch TEC
predictions. Covering all of that live would need either (a) knowing
which batch is "final" before the cycle ends, or (b) a "reference
points = ROI centre + every validation station inside the ROI" concept
that today lives only in ``Postprocessing/run_evaluation/geometry.py``.
Duplicating (b) into ``Assimilation_Cycle`` would create a second,
driftable definition of "reference points" -- and the refactoring plan
deliberately keeps ``Assimilation_Cycle`` free of any new dependency on
``Postprocessing``. So this module covers only what's genuinely
self-contained per batch, from values already in hand during a run:
forecast/analysis density statistics at each already-configured
ISR/ionosonde validation station (not the ROI centre), and the real
convergence diagnostics the analysis engine already computes every
batch. Extending this to the rest of Tier R's fields is real follow-on
work, not assumed done here.

**The pattern.** Each function below takes only plain, already-decoded
arrays/objects -- never anything about *how* they were obtained -- so
the identical function works whether its inputs were just computed
live (inside ``cycle_driver.run_batch_loop``'s ``on_batch`` callback,
see ``package_run.py``) or reconstructed post-hoc from saved raw
outputs. ``VERSION`` bumps whenever a function's output changes
shape/meaning -- a saved product stamped with an older version is
stale and should be recomputed, the same semantics
``Postprocessing/run_evaluation/engine.py``'s own per-extractor
versioning already uses.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import xarray as xr

from .output import _interpolate_field_at_latlon

VERSION = 1

DEFAULT_QUANTILES = (5.0, 25.0, 50.0, 75.0, 95.0)


def station_profile_stats(
    edp_samples, decoded_forecast: np.ndarray, decoded_analysis: np.ndarray,
    lat: float, lon: float, quantiles=DEFAULT_QUANTILES,
) -> dict:
    """Forecast/analysis density mean/std/log10-std/quantiles at one
    ``(lat, lon)`` validation station, for one batch.

    Parameters
    ----------
    edp_samples : EDPSamples
        Supplies the horizontal mesh/grid ``_interpolate_field_at_latlon``
        locates ``(lat, lon)`` against.
    decoded_forecast, decoded_analysis : ndarray, shape (n_height, n_geo, n_members)
        From ``GenericObservationOperator.decode(ensemble.to_param_shape())``
        -- the exact call ``package_run.py``'s ``_on_batch`` callback
        already makes for its own TEC/EDP comparison plots, so no extra
        decode is needed to also compute this.
    quantiles : sequence of float
        Percentiles (0-100) of the per-point ensemble distribution.

    Returns
    -------
    dict
        ``forecast_mean``/``forecast_std``/``forecast_logstd`` and the
        ``analysis_*`` equivalents, each shape ``(n_height,)``, plus
        ``forecast_quantile``/``analysis_quantile`` shape
        ``(n_quantile, n_height)``. Same horizontal-interpolation
        convention (barycentric, nearest-vertex fallback outside the
        mesh) as ``Postprocessing/run_evaluation/reductions.py``'s
        ``point_operator``/``column`` -- via this project's own shared
        ``output._interpolate_field_at_latlon`` -- so values match that
        module's ``ref_*`` fields exactly for a station reference point.
    """
    quantiles = np.asarray(quantiles, dtype=float)
    f_prof = _interpolate_field_at_latlon(edp_samples, decoded_forecast, lat, lon)   # (n_height, n_members)
    a_prof = _interpolate_field_at_latlon(edp_samples, decoded_analysis, lat, lon)
    return {
        "forecast_mean": f_prof.mean(axis=-1),
        "forecast_std": f_prof.std(axis=-1),
        "forecast_logstd": np.log10(np.clip(f_prof, 1.0, None)).std(axis=-1),
        "forecast_quantile": np.percentile(f_prof, quantiles, axis=-1),
        "analysis_mean": a_prof.mean(axis=-1),
        "analysis_std": a_prof.std(axis=-1),
        "analysis_logstd": np.log10(np.clip(a_prof, 1.0, None)).std(axis=-1),
        "analysis_quantile": np.percentile(a_prof, quantiles, axis=-1),
    }


def batch_convergence_summary(diagnostics) -> dict:
    """Plain-typed summary of one batch's ``AnalysisDiagnostics``.

    The analysis engine already computes this every batch
    (``outcome.diagnostics`` in ``cycle_driver.run_batch_loop``'s
    ``on_batch`` callback), but it is otherwise discarded -- the only
    current consumer, ``Postprocessing/run_evaluation/extractors/
    convergence.py``, has to scrape a converged-fraction estimate from a
    PNG's pixel heights instead. Saving this directly is a correctness
    fix, not just a speedup: PNG-scraping can't recover an exact
    iteration count or residual-norm history."""
    residual_history = (
        np.asarray(diagnostics.residual_norm_history, dtype=float)
        if diagnostics.residual_norm_history is not None else np.array([])
    )
    return {
        "converged": bool(diagnostics.converged),
        "n_iterations": int(diagnostics.n_iterations),
        "final_residual_norm": float(residual_history[-1]) if residual_history.size else float("nan"),
    }


def build_dataset(
    altitude: np.ndarray,
    stations: dict[str, tuple[float, float]],
    per_batch_station_stats: list[dict[str, dict]],
    per_batch_convergence: list[dict],
    quantiles=DEFAULT_QUANTILES,
) -> xr.Dataset:
    """Assemble one cycle's collected per-batch results (station stats +
    convergence) into a single ``xr.Dataset``, stamped with this
    module's ``VERSION``.

    Parameters
    ----------
    altitude : ndarray, shape (n_height,)
    stations : dict[tag, (lat, lon)]
        The same tags used for ``isr_by_tag``/``ionosonde_by_tag`` in
        ``package_run.py`` (``""`` for the primary station).
    per_batch_station_stats : list of dict[tag, dict]
        One entry per batch, each ``station_profile_stats()``'s return
        value keyed by station tag.
    per_batch_convergence : list of dict
        One entry per batch, each ``batch_convergence_summary()``'s
        return value.
    """
    quantiles = np.asarray(quantiles, dtype=float)
    n_batch = len(per_batch_convergence)
    tags = list(stations)
    n_height = altitude.size

    def _stack(field: str) -> np.ndarray:
        return np.stack([
            [per_batch_station_stats[b][tag][field] for tag in tags]
            for b in range(n_batch)
        ])   # (batch, station, height)

    def _stack_quantile(field: str) -> np.ndarray:
        return np.stack([
            [per_batch_station_stats[b][tag][field] for tag in tags]
            for b in range(n_batch)
        ])   # (batch, station, quantile, height)

    data_vars = {
        f"ref_{field}": (("batch", "station", "height"), _stack(field))
        for field in ("forecast_mean", "forecast_std", "forecast_logstd",
                       "analysis_mean", "analysis_std", "analysis_logstd")
    } if tags and n_batch else {}
    if tags and n_batch:
        data_vars["ref_forecast_quantile"] = (
            ("batch", "station", "quantile", "height"), _stack_quantile("forecast_quantile"),
        )
        data_vars["ref_analysis_quantile"] = (
            ("batch", "station", "quantile", "height"), _stack_quantile("analysis_quantile"),
        )

    data_vars["converged"] = (
        ("batch",), np.array([c["converged"] for c in per_batch_convergence], dtype=bool),
    )
    data_vars["n_iterations"] = (
        ("batch",), np.array([c["n_iterations"] for c in per_batch_convergence], dtype=np.int32),
    )
    data_vars["final_residual_norm"] = (
        ("batch",), np.array([c["final_residual_norm"] for c in per_batch_convergence], dtype=float),
    )

    coords = dict(
        height=altitude,
        batch=np.arange(n_batch),
        quantile=quantiles,
    )
    if tags:
        coords["station"] = tags
        coords["station_lat"] = ("station", [stations[t][0] for t in tags])
        coords["station_lon"] = ("station", [stations[t][1] for t in tags])

    return xr.Dataset(data_vars, coords=coords, attrs=dict(version=VERSION))


def write_dataset(ds: xr.Dataset, path: str | Path, extra_attrs: dict | None = None) -> None:
    """Write ``ds`` to ``path`` with compression on every float/int
    variable, same convention as
    ``Postprocessing/run_evaluation/reductions.py``'s ``write_dataset``
    (kept independent, not imported, per this module's own
    no-new-Postprocessing-dependency note above).

    ``extra_attrs`` values are sanitized for netCDF attribute storage
    (e.g. ``bool`` -> ``int``, ``None`` -> the string ``"None"``) --
    netCDF attributes support only strings and a fixed set of numeric
    dtypes, unlike ``to_dict()``/``to_json()``'s plain-Python-safe
    convention elsewhere in this project (e.g. ``git_provenance()``'s
    ``git_dirty`` is a real ``bool``, fine for JSON, not for netCDF)."""
    if extra_attrs:
        safe_attrs = {
            k: (int(v) if isinstance(v, bool) else "None" if v is None else v)
            for k, v in extra_attrs.items()
        }
        ds = ds.assign_attrs(**safe_attrs)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoding = {v: {"zlib": True, "complevel": 4} for v in ds.data_vars if ds[v].dtype.kind in "fiu"}
    ds.to_netcdf(path, engine="netcdf4", encoding=encoding, format="NETCDF4")


def read_dataset_if_current(path: str | Path) -> xr.Dataset | None:
    """Read back a dataset written by ``write_dataset``, or return
    ``None`` if the file is absent or stamped with an older
    ``VERSION`` than this module's current one -- the live-write/
    post-hoc-reconstruction boundary this module's docstring describes:
    a caller gets ``None`` exactly when it should fall back to
    recomputing from raw outputs instead of trusting this file."""
    path = Path(path)
    if not path.exists():
        return None
    ds = xr.load_dataset(path)
    if int(ds.attrs.get("version", -1)) != VERSION:
        ds.close()
        return None
    return ds
