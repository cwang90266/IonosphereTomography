"""H5-H7: ROI path fraction per ray, lowest tangent altitude per RO profile, closest tangent-point distance to
each reference point (plan 8.0b.7-8.0b.10). Needs only the saved ray geometry (no grid, no ensembles).

Tables: ``ray_geometry`` (one row per hour), ``ray_geometry_reference`` (per hour and reference point),
``ro_geometry`` (per RO profile), ``ro_reference_distance`` (per RO profile and reference point) and
``igs_geometry`` (per IGS arc, when IGS was assimilated).
"""
from __future__ import annotations

import json

import numpy as np

from ..geometry import ecef_to_lla, haversine_km, summary

NAME = "ray_geometry"
DESCRIPTION = "H5-H7 hour summaries: ROI path fraction, lowest tangent altitude, tangent check"
LEVEL = "L2"
TIER = "raw"
VERSION = 1
PARAMS = ("geometry.los_num_segments", "geometry.ray_endpoint_tol_km", "h5.profile_mean_cut",
          "h6.tangent_thresholds_km", "h7.distance_thresholds_km", "h7.bin_km", "bands.edges_km",
          "summary.percentiles")
VALIDATION = ()
NEEDS_DECODE = False

_S = "n, min, p10, median, mean, p90, max"
COLUMNS = {
    "roi_path_fraction_ro_*": ("", f"H5 over all RO rays ({_S})"),
    "roi_path_fraction_all_*": ("", f"H5 over RO and IGS rays ({_S}); equal to _ro when no IGS"),
    "roi_path_fraction_ro_full_share": ("", "share of RO rays whose path below the LEO lies entirely in the ROI"),
    "ro_profiles_mean_fraction_ge_cut_share": ("", "share of RO profiles whose mean path fraction >= h5.profile_mean_cut"),
    "lowest_tangent_alt_km_*": ("km", f"H6 over the RO profiles ({_S})"),
    "n_profiles_tangent_le_<z>km": ("", "RO profiles whose lowest tangent altitude <= z (h6.tangent_thresholds_km)"),
    "tangent_check_max_abs_km": ("km", "max |recomputed - saved tangent_alt_km| over the RO rays"),
}
TABLES = {
    "ray_geometry_reference": ("H7 hour summaries per reference point (ROI centre, validation stations in the ROI)", {
        "reference": ("", "center or station code"), "ref_lat": ("deg", ""), "ref_lon": ("deg", ""),
        "tangent_distance_km_*": ("km", f"H7 D_o(q) over the RO profiles ({_S}); the min is the nearest profile"),
        "n_profiles_within_<d>km": ("", "RO profiles with D_o(q) <= d (h7.distance_thresholds_km)"),
        "tangent_distance_F_km_*": ("km", f"D^F_o(q): tangent points in the F band only ({_S})"),
    }),
    "ro_geometry": ("H5-H6 per RO profile", {
        "obs_label": ("", "RO profile label"), "rec_id": ("", ""), "occ_type": ("", ""), "obs_source": ("", ""),
        "n_rays": ("", "assimilated rays"),
        "roi_path_fraction_*": ("", f"H5 over the profile's rays ({_S})"),
        "lowest_tangent_alt_km": ("km", "H6 z_min over the assimilated rays"),
        "tangent_check_max_abs_km": ("km", "max |recomputed - saved tangent altitude| of the profile"),
    }),
    "ro_reference_distance": ("H7 per RO profile and reference point", {
        "obs_label": ("", "RO profile label"), "reference": ("", "center or station code"),
        "tangent_distance_km": ("km", "D_o(q): closest great-circle distance of the profile's tangent points"),
        "tangent_alt_at_min_km": ("km", "tangent altitude of the closest ray"),
        "tangent_distance_F_km": ("km", "the same over rays with tangent altitude in the F band"),
        "tecmax_tangent_distance_km": ("km", "distance of the product's TEC-maximum tangent point (extra_lat/lon_tecmax_tangent)"),
        "min_distance_by_bin_km": ("", "JSON {bin bottom km: min distance km} per h7.bin_km tangent-altitude bin (bins at multiples of h7.bin_km)"),
    }),
    "igs_geometry": ("H5 per IGS receiver-satellite arc", {
        "obs_label": ("", "arc label"), "rec_id": ("", ""), "n_rays": ("", ""),
        "roi_path_fraction_*": ("", f"H5 over the arc's rays ({_S})"),
    }),
}


def path_fractions(rays, roi: dict, n_pts: int, tol_km: float) -> np.ndarray:
    """H5: rho_j = share of the N chord points below the limiting altitude that are inside the ROI."""
    lat0, lon0, R = float(roi["roi_center_lat"]), float(roi["roi_center_lon"]), float(roi["roi_radius_km"])
    t = np.linspace(0.0, 1.0, n_pts)
    _, _, z_rec = ecef_to_lla(rays.rec)
    lim = np.where(rays.is_ro, z_rec, rays.igs_alt_limit_km if rays.igs_alt_limit_km is not None else np.nan)
    rho = np.full(len(rays.gnss), np.nan)
    for a in range(0, len(rays.gnss), 2000):                           # chunks keep memory small
        g, r = rays.gnss[a:a + 2000], rays.rec[a:a + 2000]
        x = g[:, None, :] + t[None, :, None] * (r - g)[:, None, :]
        la, lo, z = ecef_to_lla(x)
        lm = lim[a:a + 2000, None] + np.where(t == 1.0, tol_km, 0.0)[None, :]
        below = z <= lm
        inside = haversine_km(lat0, lon0, la, lo) <= R
        nb = below.sum(1)
        rho[a:a + 2000] = np.where(nb > 0, (below & inside).sum(1) / np.maximum(nb, 1), np.nan)
    return rho


def tangent_points(rays):
    """(lat, lon, alt km) of the chord point closest to the Earth's centre (rayTangent), per ray."""
    d = rays.rec - rays.gnss
    ts = np.clip(-(d * rays.gnss).sum(1) / (d * d).sum(1), 0.0, 1.0)
    return ecef_to_lla(rays.gnss + ts[:, None] * d)


def extract(ctx):
    geo = ctx.geometry
    rays = geo.rays
    pct = tuple(ctx.param("summary.percentiles"))
    rho = path_fractions(rays, rays.roi, int(ctx.param("geometry.los_num_segments")),
                         float(ctx.param("geometry.ray_endpoint_tol_km")))
    tlat, tlon, tz = tangent_points(rays)
    ro = rays.is_ro
    chk = np.abs(tz - rays.tangent_saved)
    prof = rays.profiles
    ro_idx = np.where(prof["source"] == "RO")[0]

    row = {}
    row.update(summary(rho[ro], "roi_path_fraction_ro", pct))
    row.update(summary(rho, "roi_path_fraction_all", pct))
    row["roi_path_fraction_ro_full_share"] = float(np.mean(rho[ro] >= 1.0 - 1e-12)) if ro.any() else np.nan
    row["tangent_check_max_abs_km"] = float(np.nanmax(chk[ro])) if ro.any() else np.nan

    ro_rows, zmin, means = [], [], []
    for o in ro_idx:
        m = rays.obs == o
        p = prof.iloc[o]
        z = float(np.min(tz[m])) if m.any() else np.nan
        zmin.append(z)
        means.append(float(np.nanmean(rho[m])) if m.any() else np.nan)
        r = dict(obs_label=p.get("label"), rec_id=p.get("rec_id"), occ_type=p.get("occ_type"),
                 obs_source=p.get("obs_source"), n_rays=int(m.sum()), lowest_tangent_alt_km=z,
                 tangent_check_max_abs_km=float(np.nanmax(chk[m])) if m.any() else np.nan)
        r.update(summary(rho[m], "roi_path_fraction", pct))
        ro_rows.append(r)
    row["ro_profiles_mean_fraction_ge_cut_share"] = (float(np.mean(np.array(means) >= ctx.param("h5.profile_mean_cut")))
                                                    if means else np.nan)
    row.update(summary(zmin, "lowest_tangent_alt_km", pct))
    for thr in ctx.param("h6.tangent_thresholds_km"):
        row[f"n_profiles_tangent_le_{thr:g}km"] = int(np.sum(np.array(zmin) <= thr))

    # H7 per reference point
    e_top, f_top = ctx.param("bands.edges_km")[0], ctx.param("bands.edges_km")[-1]
    bin_km = float(ctx.param("h7.bin_km"))
    ref_rows, dist_rows = [], []
    for ref in geo.references():
        d_all = haversine_km(ref["lat"], ref["lon"], tlat, tlon)
        Ds, DFs = [], []
        for o in ro_idx:
            m = np.where(rays.obs == o)[0]
            p = prof.iloc[o]
            if m.size == 0:
                continue
            k = m[np.argmin(d_all[m])]
            fm = m[(tz[m] >= e_top) & (tz[m] < f_top)]
            dF = float(d_all[fm].min()) if fm.size else np.nan
            bins = np.floor(tz[m] / bin_km) * bin_km
            by_bin = {f"{b:g}": round(float(d_all[m][bins == b].min()), 3) for b in np.unique(bins)}
            tm = np.nan
            if np.isfinite(p.get("extra_lat_tecmax_tangent", np.nan)):
                tm = float(haversine_km(ref["lat"], ref["lon"], p["extra_lat_tecmax_tangent"], p["extra_lon_tecmax_tangent"]))
            Ds.append(float(d_all[k]))
            DFs.append(dF)
            dist_rows.append(dict(obs_label=p.get("label"), reference=ref["reference"], tangent_distance_km=float(d_all[k]),
                                  tangent_alt_at_min_km=float(tz[k]), tangent_distance_F_km=dF,
                                  tecmax_tangent_distance_km=tm, min_distance_by_bin_km=json.dumps(by_bin)))
        rr = dict(reference=ref["reference"], ref_lat=ref["lat"], ref_lon=ref["lon"])
        rr.update(summary(Ds, "tangent_distance_km", pct))
        for dd in ctx.param("h7.distance_thresholds_km"):
            rr[f"n_profiles_within_{dd:g}km"] = int(np.sum(np.array(Ds) <= dd))
        rr.update(summary(DFs, "tangent_distance_F_km", pct))
        ref_rows.append(rr)

    out = {NAME: [row], "ray_geometry_reference": ref_rows, "ro_geometry": ro_rows, "ro_reference_distance": dist_rows}
    igs_idx = np.where(prof["source"] == "IGS")[0]
    if igs_idx.size:
        ig = []
        for o in igs_idx:
            m = rays.obs == o
            p = prof.iloc[o]
            r = dict(obs_label=p.get("label"), rec_id=p.get("rec_id"), n_rays=int(m.sum()))
            r.update(summary(rho[m], "roi_path_fraction", pct))
            ig.append(r)
        out["igs_geometry"] = ig
    return out
