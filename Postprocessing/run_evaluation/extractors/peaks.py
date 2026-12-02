"""S9 (peaks version 2): F2 and E peak parameters of forecast, analysis and the reference profiles, per condition,
style, batch, station and reference; errors against each reference; grid peaks of the model profiles at every
reference point (plan 8.0c.8). Reads the Tier R products and the validation data.

Version 1 (milestone M0) decoded the ensembles itself and used the valley-ratio E criterion; version 2 uses the
S9 rules (E prominence with a fallback to the maximum in range) on the valid reference gates, the model
interpolated to the same gates.
"""
from __future__ import annotations

import numpy as np

from ..profiles import interp_log10, peaks, references_at
from ._tier_r import batch_mid_times, products
from .base import Unavailable

NAME = "peaks"
DESCRIPTION = "S9: NmF2, hmF2, NmE, hmE of forecast, analysis and references (ISR, calibrated ISR, ionosonde), errors"
LEVEL = "L3"
TIER = "M"
VERSION = 2
PARAMS = ("peaks.e_bottom_km", "peaks.e_top_km", "peaks.f_top_km", "peaks.e_valley_top_km", "peaks.e_min_prominence_dex",
          "edp.isr_max_dt_min", "edp.iono_bottomside_only", "isr.fill_interior_policy", "isr.rel_sigma_floor",
          "validation.iono_match_max_dt_min", "validation.isr_calibration_mode", "validation.period_gap_days")
VALIDATION = ("isr", "ionosonde")
NEEDS_DECODE = False
_P = ("NmF2", "hmF2", "f_peak_type", "NmE", "hmE", "e_peak_type", "e_prominence_dex")
COLUMNS = {"condition": ("", ""), "style": ("", ""), "batch_index": ("", ""), "station": ("", ""),
           "reference": ("", "isr | isr_cal | iono"), "ref_time": ("UTC", ""), "ref_dt_min": ("min", ""),
           "source": ("", "raw | npz"),
           **{f"{p}_{t}": ("m-3 / km / -", f"S9 {p} of the {w}") for p in _P
              for t, w in (("obs", "reference profile"), ("f", "forecast mean on the reference gates"),
                           ("a", "analysis mean on the reference gates"))},
           **{f"{e}_{t}": ("km / dex / %", "error vs the reference") for e in ("dhmF2", "dlogNmF2", "relNmF2", "dhmE",
                                                                              "dlogNmE", "relNmE") for t in ("f", "a")},
           "e_type_match_{f,a}": ("", "e_peak_type of model and reference agree")}
TABLES = {"peaks_grid": ("S9 grid peaks: model profiles on the model heights at each reference point", {
    "condition": ("", ""), "style": ("", ""), "batch_index": ("", ""), "reference": ("", "center or station code"),
    **{f"{p}_{t}": ("", "") for p in _P for t in ("f", "a")}})}


def _errors(m: dict, o: dict) -> dict:
    out = {}
    for pk, nm, hm in (("F2", "NmF2", "hmF2"), ("E", "NmE", "hmE")):
        ok = np.isfinite(m[nm]) and np.isfinite(o[nm]) and o[nm] > 0
        out[f"dhm{pk}"] = m[hm] - o[hm] if ok else np.nan
        out[f"dlogNm{pk}"] = np.log10(m[nm]) - np.log10(o[nm]) if ok else np.nan
        out[f"relNm{pk}"] = 100 * (m[nm] / o[nm] - 1) if ok else np.nan
    out["e_type_match"] = m["e_peak_type"] == o["e_peak_type"]
    return out


def extract(ctx):
    prods = ctx.shared.station_products()
    params = ctx.shared.params
    rows, grid = [], []
    for cond, style, ds in products(ctx):
        z_model = ds["height"].values
        mids = batch_mid_times(ds)
        for b, t_mid in enumerate(mids):
            for code in map(str, ds["reference"].values):
                g = dict(condition=cond, style=style, batch_index=b, reference=code)
                for t in ("f", "a"):
                    pr = peaks(z_model, ds[f"ref_{t}_mean"].isel(batch=b).sel(reference=code).values, params)
                    g.update({f"{k}_{t}": v for k, v in pr.items()})
                grid.append(g)
                if code not in prods:
                    continue
                for ref in references_at(prods[code], t_mid, params):
                    ctx.used_validation.add(ref["validation_id"])
                    z = ref["z"]
                    inside = (z >= z_model[0]) & (z <= z_model[-1])
                    if inside.sum() < 3:
                        continue
                    zz, obs = z[inside], ref["ne"][inside]
                    o = peaks(zz, obs, params)
                    if ref["reference"] == "iono":                  # scaled parameters from the file
                        prods_io = [io for io in prods[code]["iono"] if io.validation_id == ref["validation_id"]][0]
                        j = prods_io.nearest(ref["time"], params["edp.isr_max_dt_min"])
                        o.update(NmF2=float(prods_io.nmf2[j]), hmF2=float(prods_io.hmf2[j]), f_peak_type="ionosonde")
                    r = dict(condition=cond, style=style, batch_index=b, station=code, reference=ref["reference"],
                             ref_time=ref["time"], ref_dt_min=ref["dt_min"], source=ds.attrs.get("source"))
                    r.update({f"{k}_obs": v for k, v in o.items()})
                    for t in ("f", "a"):
                        mp = peaks(zz, interp_log10(zz, z_model, ds[f"ref_{t}_mean"].isel(batch=b).sel(reference=code).values), params)
                        r.update({f"{k}_{t}": v for k, v in mp.items()})
                        r.update({f"{k}_{t}": v for k, v in _errors(mp, o).items()})
                    rows.append(r)
    if not grid:
        raise Unavailable("no Tier R reference profiles")
    return {NAME: rows, "peaks_grid": grid}
