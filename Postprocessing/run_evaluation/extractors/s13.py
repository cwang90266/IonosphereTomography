"""S13: physicality of the prior and final analysed fields (plan 8.0d.8), over the whole grid and the columns within
s13.centre_radius_km of the ROI centre. Mean-field quantities from the Tier R grid fields; member quantities from the
per-column counts and sampled-member peak counts stored in Tier R (version 3).
"""
from __future__ import annotations

import numpy as np

from ..geometry import haversine_km
from ..reductions import count_peaks
from ._tier_r import products
from .base import Unavailable

NAME = "s13"
DESCRIPTION = "S13: non-finite, non-positive and extreme densities, wavy columns, physical_ok (whole grid, centre)"
LEVEL = "L3"
TIER = "M"
VERSION = 2                                # 2: bottom level left out of the non-positive test
PARAMS = ("s13.wavy_peaks", "s13.centre_radius_km", "s13.wavy_ok_frac", "s13.skip_bottom_level")
VALIDATION = ()
NEEDS_DECODE = False
COLUMNS = {"condition": ("", ""), "style": ("", ""), "field": ("", "f (prior) or a (final analysis)"),
           "domain": ("", "grid or centre"), "n_columns": ("", ""),
           "nonfinite_frac": ("", "share of member values not finite"),
           "nonpositive_mean_frac": ("", "share of mean values <= 0 (above the bottom level when s13.skip_bottom_level)"), "nonpositive_member_frac": ("", ""),
           "extreme_mean_frac": ("", "share of mean values > s13.extreme_ne (Tier R attribute)"),
           "extreme_member_frac": ("", ""), "max_mean": ("m-3", ""),
           "p999_member": ("m-3", "largest per-column 99.9th percentile of the member values"),
           "wavy_mean_frac": ("", "share of mean columns with >= s13.wavy_peaks log10 peaks"),
           "wavy_member_frac": ("", "the same over sampled member columns"),
           "physical_ok": ("", "centre domain: no non-finite, non-positive or extreme mean values and wavy share < s13.wavy_ok_frac")}


def extract(ctx):
    p = ctx.shared.params
    rows = []
    for cond, style, ds in products(ctx):
        if "s13_final_nonpositive" not in ds:
            continue
        k_np = 1 if p["s13.skip_bottom_level"] else 0
        if bool(ds.attrs.get("s13_skip_bottom_level", False)) != bool(k_np):
            raise Unavailable("Tier R product counted non-positive values with another s13.skip_bottom_level")
        lat0 = float(ds["ref_lat"].sel(reference="center")) if "center" in ds["reference"].values else None
        lon0 = float(ds["ref_lon"].sel(reference="center")) if lat0 is not None else None
        geo_lat, geo_lon = ds["geo_lat"].values, ds["geo_lon"].values
        K = ds.sizes["height"]
        M = int(ds.attrs.get("n_members", 0)) or np.nan
        prom = float(ds.attrs.get("s13_waviness_prominence", 0.1))
        ext = float(ds.attrs.get("s13_extreme_ne", 2e12))
        doms = {"grid": np.ones(geo_lat.shape, dtype=bool)}
        if lat0 is not None:
            doms["centre"] = haversine_km(lat0, lon0, geo_lat, geo_lon) <= p["s13.centre_radius_km"]
        for t, name in (("f", "prior"), ("a", "final")):
            mean = ds[f"grid_{name}_mean"].values.astype(float)
            pk_mean = count_peaks(mean, prom)
            pk_mem = ds[f"s13_{name}_npeaks_members"].values
            for dom, m in doms.items():
                if not m.any():
                    continue
                nvals = K * M * m.sum()
                mm = mean[:, m]
                r = dict(condition=cond, style=style, field=t, domain=dom, n_columns=int(m.sum()),
                         nonfinite_frac=float(ds[f"s13_{name}_nonfinite"].values[m].sum() / nvals),
                         nonpositive_member_frac=float(ds[f"s13_{name}_nonpositive"].values[m].sum() * K / (K - k_np) / nvals),
                         extreme_member_frac=float(ds[f"s13_{name}_extreme"].values[m].sum() / nvals),
                         nonpositive_mean_frac=float(np.mean(mm[k_np:] <= 0)), extreme_mean_frac=float(np.mean(mm > ext)),
                         max_mean=float(np.nanmax(mm)), p999_member=float(np.nanmax(ds[f"s13_{name}_p999"].values[m])),
                         wavy_mean_frac=float(np.mean(pk_mean[m] >= p["s13.wavy_peaks"])),
                         wavy_member_frac=float(np.mean(pk_mem[:, m] >= p["s13.wavy_peaks"])))
                rows.append(r)
            cen = [r for r in rows[-len(doms):] if r["domain"] == "centre"]
            for r in rows[-len(doms):]:
                c = cen[0] if cen else r
                r["physical_ok"] = bool(c["nonfinite_frac"] == 0 and c["nonpositive_mean_frac"] == 0
                                        and c["extreme_mean_frac"] == 0 and c["wavy_mean_frac"] < p["s13.wavy_ok_frac"])
    if not rows:
        raise Unavailable("no Tier R product with S13 statistics (version 3 from raw outputs)")
    return rows
