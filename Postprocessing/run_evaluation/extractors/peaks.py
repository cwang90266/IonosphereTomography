"""F2 and E peak parameters of forecast, analysis, ISR and ionosonde, per (condition, style, batch).

Version 1: the definitions of ``Postprocessing/tabulate_nmf2_hmf2.py`` (forecast/analysis decoded at the ISR
station from the saved ensembles; the ISR profile nearest the batch midpoint; model profiles log10-interpolated
to the ISR gates; ``Run_Scoring.score_runs.retrieve_peak``), except that the F-peak search top is a parameter
(default 450 km instead of 700 km) and the E peak and ISR match time are added. Version 2 (milestone M5,
plan Section 8.0c.8) replaces the E criterion with a prominence and a fallback to the maximum in range.
"""
import numpy as np
import pandas as pd

from .base import Unavailable

NAME = "peaks"
DESCRIPTION = "NmF2, hmF2, NmE, hmE of forecast, analysis, ISR and ionosonde per condition, style and batch"
LEVEL = "L3"
TIER = "raw"
VERSION = 1
PARAMS = ("peaks.e_bottom_km", "peaks.e_top_km", "peaks.f_top_km", "peaks.e_valley_top_km",
          "peaks.e_valley_ratio")
VALIDATION = ("isr", "ionosonde")
NEEDS_DECODE = True
COLUMNS = {
    "condition": ("", "boosted or no_boost"),
    "style": ("", "parameterization style"),
    "batch_index": ("", "assimilation batch within the hour"),
    "station_code": ("", "validation station code at the run centre ('' if none)"),
    "isr_time": ("UTC", "time of the ISR profile matched to the batch midpoint"),
    "isr_time_delta_min": ("min", "|ISR profile time - batch midpoint|"),
    "ionosonde_time_delta_min": ("min", "|ionosonde time - reference time|"),
    "NmF2_ionosonde": ("m-3", "ionosonde NmF2 nearest in time"),
    "hmF2_ionosonde": ("km", "ionosonde hmF2 nearest in time"),
}
for _tag, _what in (("forecast", "forecast ensemble mean"), ("analysis", "analysis ensemble mean"),
                    ("isr", "ISR profile")):
    COLUMNS[f"NmF2_{_tag}"] = ("m-3", f"F2 peak density of the {_what} (on ISR gates; model grid if no ISR)")
    COLUMNS[f"hmF2_{_tag}"] = ("km", f"F2 peak height of the {_what}")
    COLUMNS[f"NmE_{_tag}"] = ("m-3", f"E peak density of the {_what} (version-1 valley criterion)")
    COLUMNS[f"hmE_{_tag}"] = ("km", f"E peak height of the {_what}")


def _peaks(alt, ne, ctx):
    from score_runs import retrieve_peak
    e_bot, e_top, f_top = ctx.param("peaks.e_bottom_km"), ctx.param("peaks.e_top_km"), ctx.param("peaks.f_top_km")
    nmf2, hmf2 = retrieve_peak(alt, ne, e_top, f_top)
    nme, hme = retrieve_peak(alt, ne, e_bot, e_top, valley_top=ctx.param("peaks.e_valley_top_km"),
                             valley_ratio=ctx.param("peaks.e_valley_ratio"))
    return nmf2, hmf2, nme, hme


def extract(ctx):
    from Assimilation_Cycle.isr_comparison import _interp_log10, nearest_ionosonde_point

    if not any(ctx.styles(c) for c in ctx.conditions):
        raise Unavailable("no style with saved ensemble batches")
    isr_entry, isr = ctx.isr
    iono_entry, iono = ctx.ionosonde
    ctx.use_validation(isr_entry)
    ctx.use_validation(iono_entry)
    code = (isr_entry or iono_entry or {}).get("code", "")
    start, end = ctx.window
    mid = start + (end - start) / 2
    rows = []
    for c in ctx.conditions:
        for s in ctx.styles(c):
            recon = ctx.reconstruction(c, s)
            for m in recon.matches:
                f_mean = np.nanmean(m.forecast_profile, axis=-1)
                a_mean = np.nanmean(m.analysis_profile, axis=-1)
                r = dict(condition=c, style=s, batch_index=m.batch_index, station_code=code)
                if isr is not None and m.isr_density is not None:
                    alt = isr.altitude
                    profs = {"forecast": _interp_log10(alt, recon.model_altitude, f_mean),
                             "analysis": _interp_log10(alt, recon.model_altitude, a_mean),
                             "isr": np.asarray(m.isr_density, dtype=float)}
                    r["isr_time"] = pd.Timestamp(m.isr_time)
                    r["isr_time_delta_min"] = abs((pd.Timestamp(m.isr_time) - mid).total_seconds()) / 60
                else:                                   # no ISR: model peaks on the model grid
                    alt = recon.model_altitude
                    profs = {"forecast": f_mean, "analysis": a_mean}
                for tag, p in profs.items():
                    r[f"NmF2_{tag}"], r[f"hmF2_{tag}"], r[f"NmE_{tag}"], r[f"hmE_{tag}"] = _peaks(alt, p, ctx)
                ref_t = m.isr_time if m.isr_time is not None else mid
                pt = nearest_ionosonde_point(iono, ref_t) if iono is not None else None
                if pt is not None:
                    t_io, r["NmF2_ionosonde"], r["hmF2_ionosonde"] = pt
                    r["ionosonde_time_delta_min"] = abs((pd.Timestamp(t_io) - pd.Timestamp(ref_t)).total_seconds()) / 60
                rows.append(r)
    return rows
