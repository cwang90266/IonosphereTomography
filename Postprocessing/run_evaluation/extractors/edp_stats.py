"""S7, S7u, S8: forecast and analysis EDPs at each validation station against its reference profiles (ISR,
ionosonde-calibrated ISR at sites with suspect calibration, ionosonde bottomside), overall and per altitude band;
uncertainty-aware measures for ISR references; shape errors of peak-normalised profiles (plan 8.0c.6, 8.0c.7,
8.0d.2). Reads the Tier R products and the validation data.

Model column: the ensemble-mean density at the station (Tier R ``ref_{f,a}_mean``), log-linearly interpolated to
the reference gates. Gates: the reference's valid gates within the model heights (ISR: filled gates excluded;
ionosonde: bottomside). One row per (batch, station, reference, band) in ``edp_stats_batch``; the primary table
holds the batch reduction (summary.batch_reduce). S8 normalises the model by its F2 peak on the reference gates; when
those gates end below the model's peak (an ionosonde bottomside below a higher model hmF2), by the peak of the model
column on the model heights.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..profiles import edp_measures, f2_peak, interp_log10, references_at
from ._tier_r import batch_mid_times, products
from .base import Unavailable

NAME = "edp_stats"
DESCRIPTION = "S7/S7u/S8: EDP errors vs ISR, calibrated ISR and ionosonde, per band (batch-reduced)"
LEVEL = "L3"
TIER = "M"
VERSION = 2                    # 2: S8 model peak falls back to the full model column
PARAMS = ("bands.edges_km", "peaks.e_top_km", "peaks.f_top_km", "edp.isr_max_dt_min", "edp.iono_bottomside_only",
          "edp.gate_weighting", "summary.batch_reduce", "isr.reliable_rel_sigma", "isr.rel_sigma_floor",
          "isr.fill_interior_policy", "validation.iono_match_max_dt_min", "validation.isr_calibration_mode",
          "validation.period_gap_days")
VALIDATION = ("isr", "ionosonde")
NEEDS_DECODE = False
MEASURES = ("bias_log", "rmse_log", "rmse_lin", "relrmse", "chi_log", "frac_within_2u", "rmse_log_reliable",
            "shape_bias", "shape_rmse", "shape_rmse_log")
_KEYS = {"condition": ("", ""), "style": ("", ""), "station": ("", "validation station code"),
         "reference": ("", "isr | isr_cal | iono"), "band": ("", "all, E, F, topside"),
         "source": ("", "raw | npz (Tier R source)")}
_M = {f"<measure>_{t}": ("", f"{'forecast' if t == 'f' else 'analysis'}: bias_log, rmse_log (dex), rmse_lin (m-3), "
                              "relrmse (%), chi_log, frac_within_2u, rmse_log_reliable (ISR only), shape_bias, "
                              "shape_rmse, shape_rmse_log (S8)") for t in ("f", "a")}
COLUMNS = {**_KEYS, "n_batches_used": ("", "batches with a matched reference profile"), "n": ("", "gates (mean over batches)"),
           **_M, "d_<measure>": ("", "analysis minus forecast"), "rmse_log_ratio": ("", "rmse_log_a / rmse_log_f")}
TABLES = {"edp_stats_batch": ("S7/S7u/S8 per batch", {
    **_KEYS, "batch_index": ("", ""), "ref_time": ("UTC", "time of the reference profile"),
    "ref_dt_min": ("min", "|reference time - batch midpoint|"), "calibration_factor": ("", "c applied (isr_cal)"),
    "n": ("", "gates"), **_M})}


def extract(ctx):
    prods = ctx.shared.station_products()
    params = ctx.shared.params
    edges = params["bands.edges_km"]
    rows_b = []
    for cond, style, ds in products(ctx):
        z_model = ds["height"].values
        mids = batch_mid_times(ds)
        for code in map(str, ds["reference"].values):
            if code not in prods:
                continue
            for b, t_mid in enumerate(mids):
                for ref in references_at(prods[code], t_mid, params):
                    ctx.used_validation.add(ref["validation_id"])
                    z = ref["z"]
                    inside = (z >= z_model[0]) & (z <= z_model[-1])
                    if not inside.any():
                        continue
                    zz, obs = z[inside], ref["ne"][inside]
                    u = None if ref["u"] is None else ref["u"][inside]
                    rs = None if ref["rel_sigma"] is None else ref["rel_sigma"][inside]
                    base = dict(condition=cond, style=style, station=code, reference=ref["reference"],
                                source=ds.attrs.get("source"), batch_index=b, ref_time=ref["time"],
                                ref_dt_min=ref["dt_min"], calibration_factor=ref.get("c", np.nan))
                    per_t = {}
                    for t in ("f", "a"):
                        prof = ds[f"ref_{t}_mean"].isel(batch=b).sel(reference=code).values
                        model = interp_log10(zz, z_model, prof)
                        pk = f2_peak(zz, model, params["peaks.e_top_km"], params["peaks.f_top_km"])[0]
                        if not np.isfinite(pk):           # gates end below the model peak (ionosonde bottomside):
                            pk = f2_peak(z_model, prof, params["peaks.e_top_km"], params["peaks.f_top_km"])[0]
                        per_t[t] = edp_measures(zz, model, obs, edges, peak_model=pk, peak_obs=ref["peak"], u=u,
                                                rel_sigma=rs, rho_max=params["isr.reliable_rel_sigma"])
                    for band in per_t["f"]:
                        r = dict(base, band=band, n=per_t["f"][band]["n"])
                        for t in ("f", "a"):
                            for m in MEASURES:
                                r[f"{m}_{t}"] = per_t[t][band].get(m, np.nan)
                        rows_b.append(r)
    if not rows_b:
        raise Unavailable("no station reference profile matched in time")
    df = pd.DataFrame(rows_b)
    keys = list(_KEYS)
    num = ["n"] + [f"{m}_{t}" for m in MEASURES for t in ("f", "a")]
    if params["summary.batch_reduce"] == "last":
        red = df.sort_values("batch_index").groupby(keys, dropna=False).last()[num]
    else:
        red = df.groupby(keys, dropna=False)[num].mean()
    red["n_batches_used"] = df.groupby(keys, dropna=False).size()
    red = red.reset_index()
    for m in MEASURES:
        red[f"d_{m}"] = red[f"{m}_a"] - red[f"{m}_f"]
    red["rmse_log_ratio"] = red["rmse_log_a"] / red["rmse_log_f"]
    return {NAME: red.to_dict("records"), "edp_stats_batch": rows_b}
