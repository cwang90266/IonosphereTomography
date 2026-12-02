"""Context of the hour (plan Section 7): geophysical conditions, solar geometry at each reference point,
prior (IRI sample) spread at each reference point and the sampling ranges.

Observation composition is in ``counts``; wall time and state size per style are in ``status``.
"""
from __future__ import annotations

import warnings

import numpy as np

from ..geometry import read_apf107, solar, prior_log_samples_at

NAME = "context"
DESCRIPTION = "Context: F10.7, ap/Kp, IRI sampling ranges; per reference point solar time, zenith angle and prior spread"
LEVEL = "L2"
TIER = "raw"
VERSION = 1
PARAMS = ("context.sza_day_max_deg", "context.sza_night_min_deg", "bands.edges_km", "coverage.eps_weight")
VALIDATION = ("isr", "ionosonde")          # station locations
NEEDS_DECODE = False
AP_TO_KP = [(0, 0.0), (2, 0.33), (3, 0.67), (4, 1.0), (5, 1.33), (6, 1.67), (7, 2.0), (9, 2.33), (12, 2.67),
            (15, 3.0), (18, 3.33), (22, 3.67), (27, 4.0), (32, 4.33), (39, 4.67), (48, 5.0), (56, 5.33),
            (67, 5.67), (80, 6.0), (94, 6.33), (111, 6.67), (132, 7.0), (154, 7.33), (179, 7.67), (207, 8.0),
            (236, 8.33), (300, 8.67), (400, 9.0)]
COLUMNS = {
    "window_mid_utc": ("UTC", "middle of the assimilation window"),
    "f107": ("sfu", "daily F10.7 (apf107.dat of the run)"), "f107_81": ("sfu", "81-day mean F10.7"),
    "f107_365": ("sfu", "365-day mean F10.7"), "Ap_daily": ("", "daily Ap"),
    "ap_3h": ("", "3-hourly ap of the interval containing the window middle"),
    "kp_3h": ("", "Kp equivalent of ap_3h (standard ap-Kp table, nearest lower step)"),
    "<range>": ("", "IRI sampling ranges (attributes of edp_samples.nc: hour, ap, f107, ig, rz) and nSample"),
}
TABLES = {
    "context_reference": ("Context per reference point (ROI centre, validation stations in the ROI)", {
        "reference": ("", "center or station code"), "ref_lat": ("deg", ""), "ref_lon": ("deg", ""),
        "solar_local_time_h": ("h", "local solar time at the window middle"),
        "sza_deg": ("deg", "solar zenith angle at the window middle"),
        "light_class": ("", "day (SZA <= context.sza_day_max_deg), night (>= context.sza_night_min_deg) or terminator"),
        "prior_log_std_F_median_dex": ("dex", "median over F-band levels of the std (over IRI samples) of log10 Ne"),
        "prior_log_std_E_median_dex": ("dex", "the same over E-band levels"),
        "prior_NmF2_median": ("m-3", "median over samples of the F-band maximum"),
        "prior_log_NmF2_std_dex": ("dex", "std over samples of log10 of the F-band maximum"),
        "prior_hmF2_median_km": ("km", "median over samples of the height of the F-band maximum"),
        "message": ("", ""),
    }),
}


def kp_from_ap(ap: float) -> float:
    kp = 0.0
    for a, k in AP_TO_KP:
        if ap >= a:
            kp = k
    return kp


def extract(ctx):
    geo = ctx.geometry
    start, end = ctx.window
    mid = start + (end - start) / 2
    row = dict(window_mid_utc=mid)
    apf = None
    for c in ctx.conditions:
        apf = read_apf107(ctx.hour_dir / c / "apf107.dat", mid)
        if apf:
            break
    if apf:
        row.update(f107=apf["f107"], f107_81=apf["f107_81"], f107_365=apf["f107_365"], Ap_daily=apf["Ap"],
                   ap_3h=apf["ap3h"][mid.hour // 3])
        row["kp_3h"] = kp_from_ap(row["ap_3h"])
    grid = geo.grid
    for k in ("hour_sample_range", "ap_sample_range", "f107_sample_range", "ig_sample_range", "rz_sample_range",
              "nSample", "dLat", "radius"):
        if k in grid.attrs:
            row[k] = float(grid.attrs[k])
    edges = ctx.param("bands.edges_km")
    fmask = (grid.alt >= edges[0]) & (grid.alt < edges[-1])
    emask = grid.alt < edges[0]
    refs = []
    for ref in geo.references():
        lst, sza = solar(mid, ref["lat"], ref["lon"])
        cls = ("day" if sza <= ctx.param("context.sza_day_max_deg") else
               "night" if sza >= ctx.param("context.sza_night_min_deg") else "terminator")
        r = dict(reference=ref["reference"], ref_lat=ref["lat"], ref_lon=ref["lon"], solar_local_time_h=lst,
                 sza_deg=sza, light_class=cls, message="")
        w = grid.point_weights(ref["lat"], ref["lon"], float(ctx.param("coverage.eps_weight")))
        if w is None:
            r["message"] = "reference outside the mesh"
        else:
            L = prior_log_samples_at(geo.edps, w)                      # (K, n_samples) log10 Ne
            with warnings.catch_warnings():                            # all-NaN levels (no positive density)
                warnings.simplefilter("ignore", RuntimeWarning)
                sd = np.nanstd(L, axis=1, ddof=1)
            r["prior_log_std_F_median_dex"] = float(np.nanmedian(sd[fmask])) if fmask.any() else np.nan
            r["prior_log_std_E_median_dex"] = float(np.nanmedian(sd[emask])) if emask.any() else np.nan
            if fmask.any():
                LF = L[fmask]
                pk = np.nanmax(LF, axis=0)
                r["prior_NmF2_median"] = float(10 ** np.nanmedian(pk))
                r["prior_log_NmF2_std_dex"] = float(np.nanstd(pk, ddof=1))
                hk = grid.alt[fmask][np.nanargmax(np.where(np.isfinite(LF), LF, -np.inf), axis=0)]
                r["prior_hmF2_median_km"] = float(np.median(hk))
        refs.append(r)
    return {NAME: [row], "context_reference": refs}
