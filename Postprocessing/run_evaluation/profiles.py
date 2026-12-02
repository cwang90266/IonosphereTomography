"""Profile tools shared by the style-level metrics (milestone M5; plan 8.0c.6-8.0c.8, 8.0d.2).

* ``interp_log10``: model values on observation gates (as ``isr_comparison._interp_log10``: log-linear,
  no extrapolation).
* ``f2_peak`` / ``e_peak``: the S9 peak rules.
* ``edp_measures``: S7 (log and linear errors), S7u (uncertainty-aware) and S8 (peak-normalised shape) per band.
* ``references_at``: the observed reference profiles (ISR, ionosonde-calibrated ISR, ionosonde) of a station at a
  time, from the M2 validation products.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .validation_data import f2_peak, refine  # noqa: F401  (re-exported)

BANDS = ("all", "E", "F", "topside")


def interp_log10(z_new, z, ne) -> np.ndarray:
    log_y = np.log10(np.clip(np.asarray(ne, dtype=float), 1.0, None))
    return 10.0 ** np.interp(np.asarray(z_new, dtype=float), np.asarray(z, dtype=float), log_y,
                             left=np.nan, right=np.nan)


def band_masks(z, edges) -> dict[str, np.ndarray]:
    z = np.asarray(z, dtype=float)
    lo, hi = edges[0], edges[-1]
    return {"all": np.ones(z.shape, dtype=bool), "E": z < lo, "F": (z >= lo) & (z < hi), "topside": z >= hi}


# ---- S9 ---------------------------------------------------------------------------------------------
def e_peak(z, n, e_bot: float, e_top: float, valley_top: float, min_prom: float):
    """(NmE, hmE, e_peak_type, prominence) by the S9 rule.

    Local maxima of the gates in [e_bot, e_top] (n_k > n_{k-1}, n_k >= n_{k+1}) with prominence
    log10 n_k - min log10 n over gates in (z_k, valley_top] of at least ``min_prom`` are clear E layers; the one
    with the largest n is refined (3-point log parabola), type 'layer'. Otherwise the maximum in the range, not
    refined, type 'max_in_range'. Fewer than 3 gates: missing, 'insufficient'."""
    z, n = np.asarray(z, dtype=float), np.asarray(n, dtype=float)
    ok = np.isfinite(n) & (n > 0)
    z, n = z[ok], n[ok]
    w = np.where((z >= e_bot) & (z <= e_top))[0]
    if w.size < 3:
        return np.nan, np.nan, "insufficient", np.nan
    ln = np.log10(n)
    best, best_prom = None, np.nan
    for k in w[1:-1]:
        if n[k] > n[k - 1] and n[k] >= n[k + 1]:
            above = (z > z[k]) & (z <= valley_top)
            if not above.any():
                continue
            prom = ln[k] - ln[above].min()
            if prom >= min_prom and (best is None or n[k] > n[best]):
                best, best_prom = k, prom
    if best is not None:
        nm, hm = refine(z, ln, best)
        return float(nm), float(hm), "layer", float(best_prom)
    k = w[np.argmax(n[w])]
    above = (z > z[k]) & (z <= valley_top)
    prom = float(ln[k] - ln[above].min()) if above.any() else np.nan
    return float(n[k]), float(z[k]), "max_in_range", prom


def peaks(z, n, p: dict) -> dict:
    nm, hm, ft = f2_peak(z, n, p["peaks.e_top_km"], p["peaks.f_top_km"])
    ne, he, et, pr = e_peak(z, n, p["peaks.e_bottom_km"], p["peaks.e_top_km"], p["peaks.e_valley_top_km"],
                            p["peaks.e_min_prominence_dex"])
    return dict(NmF2=nm, hmF2=hm, f_peak_type=ft, NmE=ne, hmE=he, e_peak_type=et, e_prominence_dex=pr)


# ---- S7 / S7u / S8 ---------------------------------------------------------------------------------------
def edp_measures(z, model, obs, edges, peak_model=None, peak_obs=None, u=None, rel_sigma=None,
                 rho_max: float = 0.3) -> dict[str, dict]:
    """{band: measures} of the model profile against the observed one on the given (valid) gates."""
    z, model, obs = (np.asarray(a, dtype=float) for a in (z, model, obs))
    ok = np.isfinite(model) & (model > 0) & np.isfinite(obs) & (obs > 0)
    out = {}
    for b, m in band_masks(z, edges).items():
        g = m & ok
        r = {"n": int(g.sum())}
        if g.any():
            d = np.log10(model[g]) - np.log10(obs[g])
            r.update(bias_log=float(d.mean()), rmse_log=float(np.sqrt(np.mean(d ** 2))),
                     rmse_lin=float(np.sqrt(np.mean((model[g] - obs[g]) ** 2))),
                     relrmse=float(100 * np.sqrt(np.mean((model[g] / obs[g] - 1) ** 2))))
            if u is not None:
                uu = np.asarray(u, dtype=float)[g]
                r.update(chi_log=float(np.sqrt(np.mean((d / uu) ** 2))), frac_within_2u=float(np.mean(np.abs(d) <= 2 * uu)))
            if rel_sigma is not None:
                rs = np.asarray(rel_sigma, dtype=float)[g]
                rel = (rs > 0) & (rs <= rho_max)
                r["n_reliable"] = int(rel.sum())
                r["rmse_log_reliable"] = float(np.sqrt(np.mean(d[rel] ** 2))) if rel.any() else np.nan
            if peak_model is not None and peak_obs is not None and np.isfinite(peak_model) and np.isfinite(peak_obs):
                delta = model[g] / peak_model - obs[g] / peak_obs
                dp = np.log10(peak_model) - np.log10(peak_obs)
                r.update(shape_bias=float(delta.mean()), shape_rmse=float(np.sqrt(np.mean(delta ** 2))),
                         shape_rmse_log=float(np.sqrt(np.mean((d - dp) ** 2))))
        out[b] = r
    return out


# ---- observed references at a station --------------------------------------------------------------------
def references_at(products: dict, t, params: dict) -> list[dict]:
    """Observed profiles of one station code at time t: [{reference, z, ne, u, rel_sigma, peak, time, dt_min,
    validation_id}] for 'isr', 'isr_cal' (suspect calibration, calibration factor known) and 'iono' (profile files;
    bottomside only)."""
    max_dt = params["edp.isr_max_dt_min"]
    out = []
    for isr in products.get("isr", []):
        i = isr.nearest(t, max_dt)
        if i is None:
            continue
        v = isr.valid[:, i]
        z, ne = isr.alt[v], isr.ne[v, i]
        nm = f2_peak(z, ne, params["peaks.e_top_km"], params["peaks.f_top_km"])[0]
        base = dict(time=isr.time[i], dt_min=abs((isr.time[i] - pd.Timestamp(t)).total_seconds()) / 60, z=z,
                    u=isr.u[v, i], rel_sigma=(isr.sigma[v, i] / isr.ne[v, i]), validation_id=isr.validation_id)
        out.append(dict(base, reference="isr", ne=ne, peak=nm))
        c = calibration_factor(products, isr, isr.time[i])
        if isr.calibration == "suspect" and c is not None:
            out.append(dict(base, reference="isr_cal", ne=ne * c, peak=nm * c if np.isfinite(nm) else nm, c=c))
    for io in products.get("iono", []):
        if not io.has_profile:
            continue
        j = io.nearest(t, max_dt)
        if j is None:
            continue
        p = io.ne[:, j]
        m = np.isfinite(p) & (p > 0)
        if params["edp.iono_bottomside_only"] and np.isfinite(io.hmf2[j]):
            m &= io.alt <= io.hmf2[j]
        out.append(dict(reference="iono", time=io.time[j], dt_min=abs((io.time[j] - pd.Timestamp(t)).total_seconds()) / 60,
                        z=io.alt[m], ne=p[m], u=None, rel_sigma=None, peak=float(io.nmf2[j]),
                        validation_id=io.validation_id))
    return out


def calibration_factor(products: dict, isr, t) -> float | None:
    """c applied to the ISR profile at time t: the H8 value for that profile, else the factor of the calibration
    period containing t (within 12 h of its ends), else None."""
    per, period = products.get("h8"), products.get("h8_period")
    if per is not None and len(per):
        hit = per[(per["isr_id"] == isr.id) & (pd.to_datetime(per["isr_time"]) == pd.Timestamp(t))]
        if len(hit) and np.isfinite(hit["c_applied"].iloc[0]):
            return float(hit["c_applied"].iloc[0])
    if period is not None and len(period):
        pad = pd.Timedelta(hours=12)
        p = period[(period["isr_id"] == isr.id) & (pd.to_datetime(period["start_utc"]) - pad <= pd.Timestamp(t))
                   & (pd.to_datetime(period["end_utc"]) + pad >= pd.Timestamp(t))]
        if len(p) and np.isfinite(p["c"].iloc[0]):
            return float(p["c"].iloc[0])
    return None


def station_products(validation: dict, params: dict) -> dict:
    """{code: {'isr': [IsrData], 'iono': [IonoData], 'h8': per-profile table, 'h8_period': table}}."""
    from .validation_data import h8_station, load_station_products
    prods = load_station_products(validation, params)
    for code, d in prods.items():
        per, period = [], []
        for isr in d["isr"]:
            if d["iono"]:
                a, b = h8_station(isr, d["iono"], params)
                per.append(a)
                period.append(b)
        d["h8"] = pd.concat(per, ignore_index=True) if per else pd.DataFrame()
        d["h8_period"] = pd.concat(period, ignore_index=True) if period else pd.DataFrame()
    return prods


# ---- references on the model heights (S10, S12; plan 8.0d.5) -----------------------------------------------
def on_model_heights(ref: dict, z_model) -> tuple[np.ndarray, np.ndarray | None]:
    """The reference profile (and ISR u_g) log-linearly interpolated to the model heights inside the reference's
    own coverage M_r (no extrapolation); NaN outside."""
    z_model = np.asarray(z_model, dtype=float)
    z, ne = np.asarray(ref["z"], dtype=float), np.asarray(ref["ne"], dtype=float)
    ok = np.isfinite(ne) & (ne > 0)
    z, ne = z[ok], ne[ok]
    if z.size < 2:
        return np.full(z_model.shape, np.nan), None
    v = 10 ** np.interp(z_model, z, np.log10(ne), left=np.nan, right=np.nan)
    u = None
    if ref.get("u") is not None:
        uu = np.asarray(ref["u"], dtype=float)[ok]
        u = np.interp(z_model, z, uu, left=np.nan, right=np.nan)
    return v, u


def cos_masked(a, b, m) -> float:
    a, b = np.asarray(a)[m], np.asarray(b)[m]
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else np.nan


def u_iono_at(products: dict, iono_vid: str, t) -> tuple[float, bool]:
    """(u_iono, floor used) of the calibration period containing t for this ionosonde (else the median)."""
    p = products.get("h8_period")
    if p is None or not len(p) or "u_iono_dex" not in p:
        return 0.05, True
    io_id = iono_vid.split("@")[0]
    q = p[p["iono_id"] == io_id]
    if not len(q):
        return float(np.nanmedian(p["u_iono_dex"])), False
    pad = pd.Timedelta(hours=12)
    hit = q[(pd.to_datetime(q["start_utc"]) - pad <= pd.Timestamp(t)) & (pd.to_datetime(q["end_utc"]) + pad >= pd.Timestamp(t))]
    r = hit.iloc[0] if len(hit) else q.iloc[0]
    return float(r["u_iono_dex"]), bool(r.get("u_iono_floor", False))
