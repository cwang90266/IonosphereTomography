"""S11: representation error at each station (plan 8.0d.3). For every batch, station and reference profile (ISR,
calibrated ISR, ionosonde bottomside), the best fit of the station-column profile to the reference within the style's
parameterization: local styles (param_shape (n_coef, V)) free the coefficients of the station triangle's vertices,
global styles all coefficients; the rest of the state stays at the start. Two starts (prior mean, the batch's
analysis mean); the smaller misfit is kept. R (equal gate weights) is comparable with S7 rmse_log; R_u uses
w_g = 1 / u_g^2 (ISR references).
"""
from __future__ import annotations

import numpy as np
import xarray as xr

from .. import fitting as F
from ..profiles import band_masks, interp_log10, references_at
from ..reductions import point_operator
from .base import Unavailable

NAME = "s11"
DESCRIPTION = "S11: best representation of each station reference profile within the style (R, R_u, excess error)"
LEVEL = "L3"
TIER = "raw"
VERSION = 1
PARAMS = ("s11.r_max_dex", "s11.max_iter", "s11.rtol", "bands.edges_km", "edp.isr_max_dt_min",
          "edp.iono_bottomside_only", "isr.fill_interior_policy", "isr.rel_sigma_floor", "peaks.e_top_km",
          "peaks.f_top_km", "validation.iono_match_max_dt_min", "validation.isr_calibration_mode",
          "validation.period_gap_days")
VALIDATION = ("isr", "ionosonde")
NEEDS_DECODE = True
COLUMNS = {"condition": ("", ""), "style": ("", ""), "batch_index": ("", ""), "station": ("", ""),
           "reference": ("", "isr | isr_cal | iono"), "local_style": ("", "fit restricted to the station triangle"),
           "n_params": ("", "fitted coefficients"), "n_gates": ("", ""),
           "R_dex": ("dex", "rms log10 misfit of the best fit (equal weights)"),
           "R_<band>_dex": ("dex", "the same restricted to the band"),
           "R_u_chi": ("", "uncertainty-weighted best fit: rms of (misfit / u_g), ISR references"),
           "start": ("", "start that gave the best fit: prior | analysis"),
           "rmse_log_a": ("dex", "S7 analysis rmse_log on the same gates (from the Tier R product when present)"),
           "excess_error_dex": ("dex", "rmse_log_a - R"), "representable": ("", "R <= s11.r_max_dex"),
           "nfev": ("", "function evaluations"), "message": ("", "")}


def extract(ctx):
    prods = ctx.shared.station_products()
    p = ctx.shared.params
    geo = ctx.geometry
    stations = [r for r in geo.references() if r["reference"] != "center" and r["reference"] in prods]
    if not stations:
        raise Unavailable("no validation station inside the ROI")
    rows = []
    for cond in ctx.conditions:
        for style in ctx.styles(cond):
            S = F.load_style(ctx, cond, style)
            local = F.is_local(S["param_shape"], S["V"])
            tr = None
            trp = ctx.hour_dir / "postproc" / "reductions" / f"{cond}_{style}.nc"
            if trp.exists():
                with xr.open_dataset(trp) as d:
                    tr = d.load()
            for b, meta in enumerate(S["metas"]):
                s0, s1 = meta.get("batch_start_time"), meta.get("batch_end_time")
                t_mid = (np.datetime64(str(s0)) + (np.datetime64(str(s1)) - np.datetime64(str(s0))) / 2).astype("datetime64[s]")
                xf = S["xf"] if b == 0 else S["xa"][b - 1]
                for st in stations:
                    verts, w, _ = point_operator(geo.grid, st["lat"], st["lon"])
                    for ref in references_at(prods[st["reference"]], str(t_mid), p):
                        ctx.used_validation.add(ref["validation_id"])
                        z, obs = ref["z"], ref["ne"]
                        base = dict(condition=cond, style=style, batch_index=b, station=st["reference"],
                                    reference=ref["reference"], local_style=local)
                        fit = F.station_fit(S["op"], S["param_shape"], [xf, S["xa"][b]], verts, w, S["alt"], z, obs,
                                            np.ones(len(z)), int(p["s11.max_iter"]), float(p["s11.rtol"]))
                        if not fit or not fit.get("ok"):
                            rows.append(dict(base, message=(fit or {}).get("message", "fit failed")))
                            continue
                        r = fit["resid_log"]
                        row = dict(base, n_params=fit["n_params"], n_gates=int(r.size), R_dex=float(np.sqrt(np.mean(r ** 2))),
                                   start=("prior", "analysis")[fit["start"]], nfev=fit["nfev"], message="")
                        for band, m in band_masks(fit["z"], p["bands.edges_km"]).items():
                            if band != "all":
                                row[f"R_{band}_dex"] = float(np.sqrt(np.mean(r[m] ** 2))) if m.any() else np.nan
                        if ref["u"] is not None:
                            fu = F.station_fit(S["op"], S["param_shape"], [fit["x"]], verts, w, S["alt"], z, obs,
                                               1.0 / np.asarray(ref["u"]) ** 2, int(p["s11.max_iter"]), float(p["s11.rtol"]))
                            if fu and fu.get("ok"):
                                _, inside = F.gate_interp_matrix(z, S["alt"])
                                row["R_u_chi"] = float(np.sqrt(np.mean((fu["resid_log"] / np.asarray(ref["u"])[inside]) ** 2)))
                        if tr is not None and st["reference"] in set(map(str, tr["reference"].values)):
                            prof = tr["ref_a_mean"].isel(batch=b).sel(reference=st["reference"]).values
                            mod = interp_log10(fit["z"], S["alt"], prof)
                            _, inside = F.gate_interp_matrix(z, S["alt"])
                            d = np.log10(mod) - np.log10(np.asarray(obs)[inside])
                            row["rmse_log_a"] = float(np.sqrt(np.nanmean(d ** 2)))
                            row["excess_error_dex"] = row["rmse_log_a"] - row["R_dex"]
                        row["representable"] = bool(row["R_dex"] <= p["s11.r_max_dex"])
                        rows.append(row)
    if not rows:
        raise Unavailable("no station reference matched in time")
    return rows
