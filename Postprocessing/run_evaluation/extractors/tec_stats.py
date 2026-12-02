"""S2-S5: TEC residuals per ray (summaries), RMSE and bias per RO profile and pooled, by tangent-altitude region,
relative and normalised errors (plan 8.0c.2-8.0c.4). Reads the Tier R products; per-ray values stay there.

Regions by tangent altitude: E = [peaks.e_bottom_km, bands.edges_km[0]) = [90, 150) km, F = [150, 450) km,
total = all rays. d = predicted - measured TEC (d > 0: model too high). Predicted TEC is that of the ray's own
batch forecast / analysis (``Y_f``/``Y_a``); for npz-based products the prior / final analysis (equal when there is
one batch).
"""
from __future__ import annotations

import numpy as np

from ..geometry import summary
from ._tier_r import products, var

NAME = "tec_stats"
DESCRIPTION = "S2-S5: TEC residual summaries, pooled RMSE/bias/relative errors by tangent-altitude region"
LEVEL = "L3"
TIER = "M"
VERSION = 1
PARAMS = ("bands.edges_km", "peaks.e_bottom_km", "tec.rel_floor_tecu", "summary.percentiles")
VALIDATION = ()
NEEDS_DECODE = False
REGIONS = ("E", "F", "total")
COLUMNS = {
    "condition": ("", ""), "style": ("", ""), "source": ("", "raw | npz"), "n_batches": ("", ""),
    "prediction": ("", "own_batch (Y_f/Y_a) | prior_final (npz: Y_prior/Y_final)"),
    "resid_{f,a}_*": ("TECU", "S2/S3 summary of d over the RO rays (n, min, p10, median, mean, p90, max)"),
    "{n,rmse,bias}_{f,a}_<region>": ("TECU", "S4 pooled over the RO rays of the region (E, F, total)"),
    "rmse_ratio_<region>": ("", "rmse_a / rmse_f"),
    "relrmse_{f,a}_<region>": ("%", "S5 relative RMSE (absolute-TEC rays with y >= tec.rel_floor_tecu)"),
    "relbias_{f,a}_<region>": ("%", "S5 relative bias"),
    "nrmse_{f,a}_<region>": ("%", "S5 normalised RMSE: 100 rmse / rms(y)"),
    "n_below_floor_<region>": ("", "rays excluded from relrmse by the floor"),
    "spread_{f,a}_median": ("TECU", "median ensemble spread of the predicted TEC (raw products only)"),
    "{n,rmse,bias}_{f,a}_igs": ("TECU", "IGS rays, pooled (total only)"),
    "ro_profile_rmse_{f,a}_total_*": ("TECU", "summary over RO profiles of the per-profile total RMSE"),
}
TABLES = {
    "ro_tec_stats": ("S4/S5 per RO profile and region", {
        "condition": ("", ""), "style": ("", ""), "obs_label": ("", ""), "region": ("", "E, F, total"),
        "n": ("", "rays"), "rmse_f": ("TECU", ""), "rmse_a": ("TECU", ""), "bias_f": ("TECU", ""), "bias_a": ("TECU", ""),
        "relrmse_f": ("%", ""), "relrmse_a": ("%", ""), "nrmse_f": ("%", ""), "nrmse_a": ("%", ""),
        "n_below_floor": ("", ""),
    }),
}


def _stats(d, y, absolute, floor):
    """rmse, bias, relrmse, relbias, nrmse, n_below_floor of residuals d for measured y."""
    n = d.size
    if n == 0:
        return dict(n=0)
    rel_ok = absolute & (y >= floor)
    out = dict(n=int(n), rmse=float(np.sqrt(np.mean(d ** 2))), bias=float(d.mean()),
               nrmse=float(100 * np.sqrt(np.mean(d ** 2)) / np.sqrt(np.mean(y ** 2))) if np.any(y) else np.nan,
               n_below_floor=int((absolute & (y < floor)).sum()))
    if rel_ok.any():
        r = d[rel_ok] / y[rel_ok]
        out.update(relrmse=float(100 * np.sqrt(np.mean(r ** 2))), relbias=float(100 * r.mean()))
    else:
        out.update(relrmse=np.nan, relbias=np.nan)
    return out


def extract(ctx):
    e_bot, (e_top, f_top) = ctx.param("peaks.e_bottom_km"), ctx.param("bands.edges_km")[:2]
    floor = ctx.param("tec.rel_floor_tecu")
    pct = tuple(ctx.param("summary.percentiles"))
    rows, detail = [], []
    for cond, style, ds in products(ctx):
        own = "Y_f" in ds and "Y_a" in ds
        Yf, Ya = (var(ds, "Y_f"), var(ds, "Y_a")) if own else (var(ds, "Y_prior"), var(ds, "Y_final"))
        y, tang, obs = var(ds, "y"), var(ds, "ray_tangent_km"), var(ds, "ray_obs").astype(int)
        is_ro = var(ds, "obs_is_ro")[obs] == 1
        absolute = np.array([str(t).lower() == "absolute" for t in var(ds, "obs_tec_type")])[obs]
        labels = var(ds, "obs_label")
        regions = {"E": is_ro & (tang >= e_bot) & (tang < e_top), "F": is_ro & (tang >= e_top) & (tang < f_top),
                   "total": is_ro}
        row = dict(condition=cond, style=style, source=ds.attrs.get("source"), n_batches=int(ds.attrs.get("n_batches", 1)),
                   prediction="own_batch" if own else "prior_final")
        d = {"f": Yf - y, "a": Ya - y}
        for t in ("f", "a"):
            row.update(summary(d[t][is_ro], f"resid_{t}", pct))
        for reg, m in regions.items():
            for t in ("f", "a"):
                st = _stats(d[t][m], y[m], absolute[m], floor)
                for k in ("n", "rmse", "bias", "relrmse", "relbias", "nrmse"):
                    row[f"{k}_{t}_{reg}"] = st.get(k, np.nan)
                row[f"n_below_floor_{reg}"] = st.get("n_below_floor", 0)
            rf, ra = row[f"rmse_f_{reg}"], row[f"rmse_a_{reg}"]
            row[f"rmse_ratio_{reg}"] = ra / rf if rf and np.isfinite(rf) and rf > 0 else np.nan
        for t, v in (("f", "Ystd_prior"), ("a", "Ystd_final")):
            row[f"spread_{t}_median"] = float(np.median(var(ds, v)[is_ro])) if v in ds else np.nan
        igs = ~is_ro
        for t in ("f", "a"):
            st = _stats(d[t][igs], y[igs], absolute[igs], floor)
            row.update({f"n_{t}_igs": st.get("n", 0), f"rmse_{t}_igs": st.get("rmse", np.nan), f"bias_{t}_igs": st.get("bias", np.nan)})
        prof_rmse = {"f": [], "a": []}
        for o in np.unique(obs[is_ro]):
            mo = obs == o
            for reg, m in regions.items():
                mm = m & mo
                r = dict(condition=cond, style=style, obs_label=str(labels[o]), region=reg)
                for t in ("f", "a"):
                    st = _stats(d[t][mm], y[mm], absolute[mm], floor)
                    r.update({f"rmse_{t}": st.get("rmse", np.nan), f"bias_{t}": st.get("bias", np.nan),
                              f"relrmse_{t}": st.get("relrmse", np.nan), f"nrmse_{t}": st.get("nrmse", np.nan)})
                    if reg == "total":
                        prof_rmse[t].append(st.get("rmse", np.nan))
                r.update(n=int(mm.sum()), n_below_floor=int((absolute[mm] & (y[mm] < floor)).sum()))
                detail.append(r)
        for t in ("f", "a"):
            row.update(summary(prof_rmse[t], f"ro_profile_rmse_{t}_total", pct))
        rows.append(row)
    return {NAME: rows, "ro_tec_stats": detail}
