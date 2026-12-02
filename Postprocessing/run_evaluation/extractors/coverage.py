"""H4-H4c: data coverage of the ROI-centre column and of each validation-station column (plan 8.0b.2-8.0b.6).

For a reference point p: V_p = vertices with barycentric weight > eps_F, N_p = their entries at every level.
An entry is observed when the accumulated path length of the rays of J through it, (sum_j H_j)/kappa, exceeds
eps_H. Coverage C = 100 |N_p ∩ N_obs| / |N_p|; weighted coverage W uses the interpolation weights g_v(p).
Per-level counts are stored (``coverage_levels``) so band values can be re-aggregated without staging.
"""
from __future__ import annotations

import numpy as np

from ..geometry import KAPPA
from .base import Unavailable

NAME = "coverage"
DESCRIPTION = "H4-H4c: coverage of the ROI-centre and validation-station columns, overall and per band"
LEVEL = "L2"
TIER = "raw"
VERSION = 1
PARAMS = ("operator.num_segments", "coverage.eps_weight", "coverage.eps_path_m", "bands.edges_km")
VALIDATION = ("isr", "ionosonde")          # station locations
NEEDS_DECODE = False
BANDS = ("E", "F", "topside")
COLUMNS = {
    "reference": ("", "center (H4) or a validation station code inside the ROI (H4b)"),
    "obs_set": ("", "ro (RO rays) or all (RO and IGS rays)"),
    "ref_lat": ("deg", ""), "ref_lon": ("deg", ""),
    "n_vertices": ("", "|V_p|: vertices carrying interpolation weight (1 vertex, 2 edge, 3 triangle interior)"),
    "n_entries": ("", "|N_p| = K |V_p|"),
    "coverage_pct": ("%", "H4/H4b: share of the column's grid entries crossed by at least one ray"),
    "weighted_coverage_pct": ("%", "H4c: share of the column's interpolation weight on observed entries"),
    "coverage_<band>_pct": ("%", "H4a: coverage restricted to the band (E, F, topside; bands.edges_km)"),
    "weighted_coverage_<band>_pct": ("%", "H4c per band"),
    "message": ("", "e.g. reference outside the mesh"),
}
TABLES = {
    "coverage_levels": ("H4 per-level counts (re-aggregation of bands without staging)", {
        "reference": ("", ""), "obs_set": ("", ""), "level": ("", "0-based model level k"), "alt_km": ("km", "h_k"),
        "n_entries": ("", "|N_{p,k}|"), "n_observed": ("", "|N_{p,k} ∩ N_obs|"),
        "weight_total": ("", "sum of g_v(p) over N_{p,k}"), "weight_observed": ("", "the same over observed entries"),
    }),
}


def band_masks(alt, edges) -> dict[str, np.ndarray]:
    lo, hi = edges[0], edges[-1]
    return {"E": alt < lo, "F": (alt >= lo) & (alt < hi), "topside": alt >= hi}


def column_coverage(grid, weights: dict[int, float], observed: np.ndarray):
    """Per-level (n_entries, n_observed, weight_total, weight_observed) arrays for one column."""
    K, V = grid.K, grid.V
    verts = np.array(list(weights), dtype=int)
    w = np.array([weights[v] for v in verts])
    obs = observed.reshape(K, V)[:, verts]                      # (K, |V_p|) bool
    return (np.full(K, verts.size), obs.sum(1), np.full(K, w.sum()), (obs * w[None, :]).sum(1))


def extract(ctx):
    geo = ctx.geometry
    grid, rays = geo.grid, geo.rays
    eps_F, eps_H = float(ctx.param("coverage.eps_weight")), float(ctx.param("coverage.eps_path_m"))
    masks = band_masks(grid.alt, ctx.param("bands.edges_km"))
    sets = {"ro": geo.operator("ro")}
    sets["all"] = geo.operator("all") if rays.n_igs else sets["ro"]
    observed = {j: np.asarray(H.sum(axis=0)).ravel() / KAPPA > eps_H for j, H in sets.items()}
    rows, levels = [], []
    for ref in geo.references():
        if ref["reference"] != "center":
            for e in ctx.shared.stations("isr") + ctx.shared.stations("ionosonde"):
                if e["code"] == ref["reference"]:
                    ctx.use_validation(e)
        w = grid.point_weights(ref["lat"], ref["lon"], eps_F)
        for j in sets:
            base = dict(reference=ref["reference"], obs_set=j, ref_lat=ref["lat"], ref_lon=ref["lon"])
            if w is None:
                rows.append(dict(base, message="reference outside the mesh"))
                continue
            n_e, n_o, w_t, w_o = column_coverage(grid, w, observed[j])
            r = dict(base, n_vertices=len(w), n_entries=int(n_e.sum()), message="",
                     coverage_pct=100 * n_o.sum() / n_e.sum(), weighted_coverage_pct=100 * w_o.sum() / w_t.sum())
            for b, m in masks.items():
                r[f"coverage_{b}_pct"] = 100 * n_o[m].sum() / n_e[m].sum() if m.any() else np.nan
                r[f"weighted_coverage_{b}_pct"] = 100 * w_o[m].sum() / w_t[m].sum() if m.any() else np.nan
            rows.append(r)
            levels += [dict(reference=ref["reference"], obs_set=j, level=k, alt_km=float(grid.alt[k]),
                            n_entries=int(n_e[k]), n_observed=int(n_o[k]), weight_total=float(w_t[k]),
                            weight_observed=float(w_o[k])) for k in range(grid.K)]
    if not rows:
        raise Unavailable("no reference point")
    return {NAME: rows, "coverage_levels": levels}
