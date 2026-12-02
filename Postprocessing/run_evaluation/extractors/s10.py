"""S10: impact attribution of RO profiles at each station (plan 8.0d.6), from the impact profiles the run wrote
(Tier R ``impact``), the actual analysis change at the station and the references.

Per entry: total impact T, share, alignment and projection with each reference correction d_r = Ne^r - Ne^f (on the
reference's coverage, linear density), alignment with the net change. Per batch and station: concentration
(top shares, dominated), cancellation, conflict share, counts towards/away, net alignment, closure of the
decomposition against the actual change (reliable when closure <= s10.closure_max).
"""
from __future__ import annotations

import numpy as np

from ..profiles import cos_masked, on_model_heights, references_at
from ._tier_r import batch_mid_times, products
from .base import Unavailable

NAME = "s10"
DESCRIPTION = "S10: impact attribution of RO profiles at the stations (per batch and station)"
LEVEL = "L3"
TIER = "M"
VERSION = 1
PARAMS = ("s10.dominance_share", "s10.closure_max", "s10.align_threshold", "edp.isr_max_dt_min",
          "edp.iono_bottomside_only", "isr.fill_interior_policy", "isr.rel_sigma_floor", "peaks.e_top_km",
          "peaks.f_top_km", "validation.iono_match_max_dt_min", "validation.isr_calibration_mode",
          "validation.period_gap_days")
VALIDATION = ("isr", "ionosonde")
NEEDS_DECODE = False
REFS = ("isr", "isr_cal", "iono")
COLUMNS = {"condition": ("", ""), "style": ("", ""), "batch_index": ("", ""), "station": ("", ""),
           "n_entries": ("", "entries with an impact profile"), "top1_share": ("", ""), "top3_share": ("", ""),
           "dominated": ("", "top1_share > s10.dominance_share"),
           "cancellation": ("", "1 - |sum I| / sum |I|"), "conflict_share": ("", "share of influence opposing the net change"),
           "closure": ("", "|sum I - delta| / |delta| (delta = analysis - forecast at the station)"),
           "s10_reliable": ("", "closure <= s10.closure_max"),
           "n_toward_<r>": ("", "entries with align_<r> > s10.align_threshold (r = isr, isr_cal, iono)"),
           "n_away_<r>": ("", "entries with align_<r> < -s10.align_threshold"),
           "net_align_<r>": ("", "cos(sum I, d_r) on the reference's coverage")}
TABLES = {"s10_entries": ("S10 per RO/IGS entry", {
    "condition": ("", ""), "style": ("", ""), "batch_index": ("", ""), "station": ("", ""), "entry": ("", "entry label"),
    "impact_total": ("m-3", "sum_k |I(h_k)|"), "impact_share": ("", ""), "align_net": ("", "cos(I, sum I)"),
    "align_<r>": ("", "cos(I, d_r) on M_r"), "proj_<r>": ("m-3", "<I, d_r> / |d_r| on M_r")})}


def attribution(I: np.ndarray, labels: list, delta: np.ndarray, d: dict, p: dict) -> tuple[dict, list[dict]]:
    """S10 for one batch and station: I (entries, K) impact profiles, delta the actual analysis change,
    d {reference: (d_r, coverage mask)}. Returns (per-batch summary, per-entry rows)."""
    thr = p["s10.align_threshold"]
    dhat = I.sum(axis=0)
    allm = np.ones(I.shape[1], dtype=bool)
    T = np.abs(I).sum(axis=1)
    share = T / T.sum() if T.sum() > 0 else np.full(T.shape, np.nan)
    proj_net = I @ dhat
    ent = []
    for j, l in enumerate(labels):
        e = dict(entry=l, impact_total=float(T[j]), impact_share=float(share[j]), align_net=cos_masked(I[j], dhat, allm))
        for r in REFS:
            if r in d:
                dr, m = d[r]
                nrm = np.linalg.norm(dr[m])
                e[f"align_{r}"] = cos_masked(I[j], dr, m)
                e[f"proj_{r}"] = float(I[j][m] @ dr[m] / nrm) if nrm > 0 else np.nan
        ent.append(e)
    srt = np.sort(share)[::-1]
    norms = np.linalg.norm(I, axis=1)
    out = dict(n_entries=int(len(labels)), top1_share=float(srt[0]), top3_share=float(srt[:3].sum()),
               dominated=bool(srt[0] > p["s10.dominance_share"]),
               cancellation=float(1 - np.linalg.norm(dhat) / norms.sum()) if norms.sum() > 0 else np.nan,
               conflict_share=float(np.abs(proj_net[proj_net < 0]).sum() / np.abs(proj_net).sum())
               if np.abs(proj_net).sum() > 0 else np.nan,
               closure=float(np.linalg.norm(dhat - delta) / np.linalg.norm(delta)) if np.linalg.norm(delta) > 0 else np.nan)
    out["s10_reliable"] = bool(np.isfinite(out["closure"]) and out["closure"] <= p["s10.closure_max"])
    for rr in REFS:
        if rr in d:
            al = np.array([x.get(f"align_{rr}", np.nan) for x in ent])
            out[f"n_toward_{rr}"] = int(np.sum(al > thr))
            out[f"n_away_{rr}"] = int(np.sum(al < -thr))
            out[f"net_align_{rr}"] = cos_masked(dhat, d[rr][0], d[rr][1])
    return out, ent


def extract(ctx):
    prods = ctx.shared.station_products()
    p = ctx.shared.params
    rows, ent = [], []
    for cond, style, ds in products(ctx):
        if "impact" not in ds or ds.sizes.get("impact_point", 0) == 0 or ds.sizes.get("entry", 0) == 0:
            continue
        z = ds["height"].values
        mids = batch_mid_times(ds)
        labels = [str(e) for e in ds["impact_entry"].values]
        for pi, code in enumerate(map(str, ds["impact_point_code"].values)):
            if not code or code not in set(map(str, ds["reference"].values)):
                continue
            for b, t_mid in enumerate(mids):
                I = ds["impact"].values[b, pi]
                keep = np.isfinite(I).all(axis=1)
                if not keep.any():
                    continue
                I, lab = I[keep], [l for l, k in zip(labels, keep) if k]
                f = ds["ref_f_mean"].isel(batch=b).sel(reference=code).values
                a = ds["ref_a_mean"].isel(batch=b).sel(reference=code).values
                delta, dhat = a - f, I.sum(axis=0)
                d = {}
                if code in prods:
                    for ref in references_at(prods[code], t_mid, p):
                        ctx.used_validation.add(ref["validation_id"])
                        v, _ = on_model_heights(ref, z)
                        d[ref["reference"]] = (v - f, np.isfinite(v))
                r, e_rows = attribution(I, lab, delta, d, p)
                base = dict(condition=cond, style=style, batch_index=b, station=code)
                ent += [dict(base, **e) for e in e_rows]
                r = dict(base, **r)
                rows.append(r)
    if not rows:
        raise Unavailable("no impact profiles (runs before 2026-11-05 did not write them) at a validation station")
    return {NAME: rows, "s10_entries": ent}
