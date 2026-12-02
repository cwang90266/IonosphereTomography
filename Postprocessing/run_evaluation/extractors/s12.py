"""S12: consistency of ensemble spread, errors and references at each station (plan 8.0d.7), in log10 Ne on the model
heights. References: isr* (the calibrated ISR at sites with suspect calibration, else the ISR) and the ionosonde
bottomside, each interpolated to the model heights inside its own coverage.

Per (batch, station, band): the reference disagreement Delta_ref = rms of D = log isr* - log iono on the common
coverage; resolvability Q = rms(e) / Delta_ref; agreement of the two references on whether the analysis improved;
whether the change exceeds Delta_ref; spread ratio SR = rms(e) / sqrt(mean(s^2 + u_r^2)) and the 5-95 % coverage of
the reference by the ensemble. u_isr: the ISR u_g; u_iono: the period estimate of the validation products.
"""
from __future__ import annotations

import numpy as np

from ..profiles import band_masks, on_model_heights, references_at, u_iono_at
from ._tier_r import batch_mid_times, products
from .base import Unavailable

NAME = "s12"
DESCRIPTION = "S12: model errors relative to the ISR-ionosonde disagreement; spread ratio and ensemble coverage"
LEVEL = "L3"
TIER = "M"
VERSION = 1
PARAMS = ("bands.edges_km", "edp.isr_max_dt_min", "edp.iono_bottomside_only", "isr.fill_interior_policy",
          "isr.rel_sigma_floor", "peaks.e_top_km", "peaks.f_top_km", "validation.iono_match_max_dt_min",
          "validation.isr_calibration_mode", "validation.period_gap_days")
VALIDATION = ("isr", "ionosonde")
NEEDS_DECODE = False
COLUMNS = {"condition": ("", ""), "style": ("", ""), "batch_index": ("", ""), "station": ("", ""),
           "band": ("", "all, E, F, topside"), "isr_star": ("", "isr_cal or isr"),
           "n_common": ("", "model heights in both references' coverage"),
           "ref_disagreement": ("dex", "Delta_ref = rms(D) on the common coverage"),
           "resolvability_{f,a}_{isr,iono}": ("", "Q = rms(e) / Delta_ref on the common coverage"),
           "ref_agreement_of_change": ("", "both_improved | both_worse | mixed (rms(e_a) - rms(e_f) for isr* and iono)"),
           "change_resolvable": ("", "|rms(e_a) - rms(e_f)| > Delta_ref for both references"),
           "spread_ratio_{f,a}_{isr,iono}": ("", "rms(e) / sqrt(mean(s^2 + u^2)) on the reference's coverage"),
           "coverage90_{f,a}_{isr,iono}": ("", "share of heights where the reference is inside the ensemble 5-95 % range"),
           "u_iono_dex": ("dex", "ionosonde uncertainty used"), "u_iono_floor": ("", ""),
           "single_reference": ("", "only one reference matched (no Delta_ref, Q, agreement)")}


def _rms(x):
    x = x[np.isfinite(x)]
    return float(np.sqrt(np.mean(x ** 2))) if x.size else np.nan


def extract(ctx):
    prods = ctx.shared.station_products()
    p = ctx.shared.params
    rows = []
    for cond, style, ds in products(ctx):
        z = ds["height"].values
        bands = band_masks(z, p["bands.edges_km"])
        q = list(ds["quantile"].values) if "quantile" in ds.coords else []
        mids = batch_mid_times(ds)
        for code in map(str, ds["reference"].values):
            if code not in prods:
                continue
            for b, t_mid in enumerate(mids):
                refs = {r["reference"]: r for r in references_at(prods[code], t_mid, p)}
                star = "isr_cal" if "isr_cal" in refs else "isr"
                use = {k: refs[k] for k in (star, "iono") if k in refs}
                if not use:
                    continue
                for r in use.values():
                    ctx.used_validation.add(r["validation_id"])
                obs, unc = {}, {}
                for k, r in use.items():
                    v, u = on_model_heights(r, z)
                    obs[k] = np.log10(v)
                    unc[k] = u
                uio, ufl = (u_iono_at(prods[code], use["iono"]["validation_id"], t_mid) if "iono" in use else (np.nan, False))
                L = {t: np.log10(np.clip(ds[f"ref_{t}_mean"].isel(batch=b).sel(reference=code).values, 1.0, None)) for t in "fa"}
                S = {t: ds[f"ref_{t}_logstd"].isel(batch=b).sel(reference=code).values for t in "fa"}
                for band, bm in bands.items():
                    row = dict(condition=cond, style=style, batch_index=b, station=code, band=band, isr_star=star,
                               u_iono_dex=uio, u_iono_floor=ufl, single_reference=len(use) < 2)
                    rk = {"isr": star, "iono": "iono"}
                    for lab, k in rk.items():
                        if k not in obs:
                            continue
                        m = bm & np.isfinite(obs[k])
                        u = unc[k] if k != "iono" else np.full(z.shape, uio)
                        for t in "fa":
                            e = L[t] - obs[k]
                            den = np.sqrt(np.nanmean((S[t][m] ** 2 + np.nan_to_num(u[m], nan=0.0) ** 2))) if m.any() else np.nan
                            row[f"spread_ratio_{t}_{lab}"] = _rms(e[m]) / den if m.any() and den > 0 else np.nan
                            if 5.0 in q and 95.0 in q and f"ref_{t}_quantile" in ds:
                                qa = ds[f"ref_{t}_quantile"].isel(batch=b).sel(reference=code)
                                lo, hi = qa.sel(quantile=5.0).values, qa.sel(quantile=95.0).values
                                ov = 10 ** obs[k]
                                row[f"coverage90_{t}_{lab}"] = float(np.mean((ov[m] >= lo[m]) & (ov[m] <= hi[m]))) if m.any() else np.nan
                    if len(use) == 2:
                        mc = bm & np.isfinite(obs[star]) & np.isfinite(obs["iono"])
                        row["n_common"] = int(mc.sum())
                        dref = _rms((obs[star] - obs["iono"])[mc]) if mc.any() else np.nan
                        row["ref_disagreement"] = dref
                        ch = {}
                        for lab, k in rk.items():
                            ef, ea = _rms((L["f"] - obs[k])[mc]), _rms((L["a"] - obs[k])[mc])
                            row[f"resolvability_f_{lab}"] = ef / dref if dref and dref > 0 else np.nan
                            row[f"resolvability_a_{lab}"] = ea / dref if dref and dref > 0 else np.nan
                            ch[lab] = ea - ef
                        if mc.any():
                            sg = [np.sign(v) for v in ch.values()]
                            row["ref_agreement_of_change"] = ("both_improved" if all(s < 0 for s in sg) else
                                                              "both_worse" if all(s > 0 for s in sg) else "mixed")
                            row["change_resolvable"] = bool(all(abs(v) > dref for v in ch.values()))
                    rows.append(row)
    if not rows:
        raise Unavailable("no station with a matched reference profile")
    return rows
