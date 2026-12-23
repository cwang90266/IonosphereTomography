"""S11b (on demand): best robust fit of the hour's measured TEC within the style, no prior term (plan 8.0d.4).
Huber loss (k = s11b.huber_k, in observation-error units) and least squares, Gauss-Newton with IRLS, warm start at
the final analysis mean. Per RO profile: RMS and mean of the normalised residuals at the best fit, robust z-score of
the RMS among the hour's profiles, flag ro_inconsistent (z > s11b.z_max and RMS > s11b.rms_min,
in observation-error units: a profile fitted within its error is never flagged). Run with ``--extractors s11b``.
"""
from __future__ import annotations

import numpy as np
import xarray as xr

from .. import fitting as F
from ..reductions import observed_tec
from .base import Unavailable

NAME = "s11b"
DESCRIPTION = "S11b (on demand): best robust TEC fit, per-profile misfit, ro_inconsistent flags"
LEVEL = "L3"
TIER = "raw"
VERSION = 2                                # 2: flag also needs rms_resid > s11b.rms_min
ON_DEMAND = True
PARAMS = ("operator.num_segments", "s11b.huber_k", "s11b.z_max", "s11b.rms_min", "s11b.max_iter", "bands.edges_km", "peaks.e_bottom_km")
VALIDATION = ()
NEEDS_DECODE = True
COLUMNS = {"condition": ("", ""), "style": ("", ""), "sigma_tecu": ("TECU", ""), "sigma_source": ("", ""),
           "bestfit_rmse_{ro,igs}": ("TECU", "best-fit (Huber) TEC RMSE"), "bestfit_rmse_ro_<band>": ("TECU", "by tangent band E/F/topside"),
           "bestfit_rmse_ls_ro": ("TECU", "least-squares best fit"), "chi2_per_obs": ("", "mean squared normalised residual (Huber fit)"),
           "analysis_rmse_ro": ("TECU", "final analysis TEC RMSE (Tier R Y_final, else mean state)"),
           "analysis_to_bestfit": ("", "analysis_rmse_ro / bestfit_rmse_ro"), "n_inconsistent": ("", "flagged RO profiles"),
           "n_iter": ("", ""), "message": ("", "")}
TABLES = {"s11b_profiles": ("S11b per RO profile", {
    "condition": ("", ""), "style": ("", ""), "obs_label": ("", ""), "rec_id": ("", ""), "prn_id": ("", ""),
    "occ_type": ("", ""), "n_rays": ("", ""), "rms_resid": ("", "RMS of normalised residuals at the best fit"),
    "mean_resid": ("", "their mean (bias)"), "z": ("", "robust z-score of rms_resid"),
    "ro_inconsistent": ("", "z > s11b.z_max and rms_resid > s11b.rms_min")})}


def robust_z(v: np.ndarray) -> np.ndarray:
    """(v - median) / (1.4826 MAD); NaN when the MAD is zero."""
    med = np.median(v)
    mad = 1.4826 * np.median(np.abs(v - med))
    return (v - med) / mad if mad > 0 else np.full(v.shape, np.nan)


def inconsistent(rms: np.ndarray, z: np.ndarray, z_max: float, rms_min: float) -> np.ndarray:
    """ro_inconsistent: an outlier among the hour's profiles (robust z > z_max) that is also fitted worse than its
    observation error (rms > rms_min); with a near-interpolating fit the z-score alone flags tiny misfits."""
    return np.isfinite(z) & (z > z_max) & (np.asarray(rms) > rms_min)


def _prep(ctx) -> dict:
    """Inputs shared by all (condition, style) parts of the hour, computed once per hour context."""
    if not hasattr(ctx, "_s11b_prep"):
        p = ctx.shared.params
        rays = ctx.geometry.rays
        y = observed_tec(ctx)
        sigma0, src = ctx.shared.obs_sigma(ctx.run_label)
        if sigma0 is None:
            raise Unavailable("observation error unknown (obs_sigma_tecu not in the registry or the folder name)")
        e_bot, e_top, f_top = p["peaks.e_bottom_km"], p["bands.edges_km"][0], p["bands.edges_km"][-1]
        tz, ro = rays.tangent_saved, rays.is_ro
        ctx._s11b_prep = dict(
            rays=rays, H=ctx.geometry.operator("all"), y=y, sig=np.full(y.shape, sigma0), sigma0=sigma0, src=src, ro=ro,
            bands={"E": ro & (tz >= e_bot) & (tz < e_top), "F": ro & (tz >= e_top) & (tz < f_top),
                   "topside": ro & (tz >= f_top)})
    return ctx._s11b_prep


def units(ctx) -> list[tuple[str, str]]:
    """The independent parts of one hour, (condition, style); the parallel driver runs them in separate
    processes (engine.extract with workers > 1)."""
    _prep(ctx)                                   # Unavailable when the observation error is unknown
    return [(cond, style) for cond in ctx.conditions for style in ctx.styles(cond)]


def extract_unit(ctx, unit) -> dict:
    """S11b for one (condition, style) of the hour: {NAME: [row], 's11b_profiles': rows}."""
    cond, style = unit
    p = ctx.shared.params
    q = _prep(ctx)
    rays, H, y, sig, sigma0, ro = q["rays"], q["H"], q["y"], q["sig"], q["sigma0"], q["ro"]
    prof_rows = []
    S = F.load_style(ctx, cond, style)
    x0 = S["xa"][-1]
    hub = F.tec_fit(S["op"], S["param_shape"], H, y, sig, x0, k=float(p["s11b.huber_k"]), max_iter=int(p["s11b.max_iter"]))
    ls = F.tec_fit(S["op"], S["param_shape"], H, y, sig, hub["x"], k=np.inf, max_iter=int(p["s11b.max_iter"]))
    d = hub["resid"] * sig
    rms = lambda m: float(np.sqrt(np.mean(d[m] ** 2))) if m.any() else np.nan  # noqa: E731
    row = dict(condition=cond, style=style, sigma_tecu=sigma0, sigma_source=q["src"], bestfit_rmse_ro=rms(ro),
               bestfit_rmse_igs=rms(~ro), chi2_per_obs=float(np.mean(hub["resid"] ** 2)),
               bestfit_rmse_ls_ro=float(np.sqrt(np.mean((ls["resid"][ro] * sig[ro]) ** 2))), n_iter=hub["n_iter"], message="")
    for bnd, m in q["bands"].items():
        row[f"bestfit_rmse_ro_{bnd}"] = rms(m)
    trp = ctx.hour_dir / "postproc" / "reductions" / f"{cond}_{style}.nc"
    if trp.exists():
        with xr.open_dataset(trp) as dd:
            ya = dd["Y_final"].values
    else:
        from Ensemble_Kalman_Engine.ensemble_state import unflatten_to_param_shape
        ya = H @ np.asarray(S["op"].decode(unflatten_to_param_shape(x0, S["param_shape"]))).reshape(-1)
    row["analysis_rmse_ro"] = float(np.sqrt(np.mean((ya[ro] - y[ro]) ** 2)))
    row["analysis_to_bestfit"] = row["analysis_rmse_ro"] / row["bestfit_rmse_ro"] if row["bestfit_rmse_ro"] else np.nan
    ro_idx = np.where(rays.profiles["source"] == "RO")[0]
    stats = []
    for o in ro_idx:
        m = rays.obs == o
        r = hub["resid"][m]
        stats.append((o, float(np.sqrt(np.mean(r ** 2))), float(np.mean(r)), int(m.sum())))
    zs = robust_z(np.array([s[1] for s in stats]))
    fl = inconsistent(np.array([s[1] for s in stats]), zs, p["s11b.z_max"], p["s11b.rms_min"])
    n_flag = 0
    for (o, rr, mr, n), z, flag in zip(stats, zs, fl):
        pr = rays.profiles.iloc[o]
        flag = bool(flag)
        n_flag += flag
        prof_rows.append(dict(condition=cond, style=style, obs_label=pr.get("label"), rec_id=pr.get("rec_id"),
                              prn_id=pr.get("prn_id"), occ_type=pr.get("occ_type"), n_rays=n, rms_resid=rr,
                              mean_resid=mr, z=z, ro_inconsistent=flag))
    row["n_inconsistent"] = n_flag
    return {NAME: [row], "s11b_profiles": prof_rows}


def extract(ctx):
    parts = units(ctx)
    if not parts:
        raise Unavailable("no style with saved ensembles")
    rows, prof_rows = [], []
    for u in parts:
        out = extract_unit(ctx, u)
        rows += out[NAME]
        prof_rows += out["s11b_profiles"]
    return {NAME: rows, "s11b_profiles": prof_rows}
