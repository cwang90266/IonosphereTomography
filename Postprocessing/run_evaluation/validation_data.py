"""Validation data products (milestone M2; plan Section 6, 8.0d.1, 8.0d.9 H8).

Run-independent, computed from the files of ``validation.yaml`` alone:

* ISR profiles with their per-gate uncertainty: filled-gate detection, the log-space uncertainty u_g and the
  ``sigma_unknown`` flag (8.0d.1);
* the F2 peak of the S9 definition (8.0c.8), used here for the ISR NmF2 and hmF2;
* ionosonde records (peak-parameter files or bottomside-profile files) matched to ISR profiles in time;
* H8: the per-profile calibration ratio c_h = NmF2_iono / NmF2_ISR, the calibration factor c per period
  (stable-calibration assumption), its spread, the hmF2 difference, the bottomside shape difference of the
  calibrated ISR and the ionosonde over the common bottomside (optionally only where the ionosonde
  density is at least ``h8.shape_min_peak_fraction`` x NmF2; default 0 = the whole bottomside), and the
  ``ref_disagree`` flag.

``derive(validation, params)`` returns the three tables stored by ``engine.derive_validation``. Run-level
extractors (from M5 on) use ``load_station_products`` for the same, in memory.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .config.validation import calibration_of, validation_id

NAME = "validation"
VERSION = 2                     # 2: u_isr_ms_full per H8 row, u_iono per period (S12)
VALIDATION = ("isr", "ionosonde")
PARAMS = ("bands.edges_km", "isr.rel_sigma_floor", "isr.fill_interior_policy", "peaks.e_top_km",
          "peaks.f_top_km", "validation.iono_match_max_dt_min", "validation.isr_calibration_mode",
          "validation.period_gap_days", "h8.unstable_iqr_dex", "h8.ref_disagree_dex", "h8.ref_disagree_hmf2_km",
          "h8.shape_min_peak_fraction")
REPORT_BANDS_KM = (92.0, 150.0, 300.0, 450.0, 650.0)     # the relative-sigma table of 8.0d.1
MIN_SHAPE_GATES = 3                                       # gates needed for the bottomside shape difference
LN10 = np.log(10.0)


# ---- filled gates ----------------------------------------------------------------------------
def _eq(a, b):
    return (a == b) | (np.isnan(a) & np.isnan(b))


def detect_fills(ne, sigma, dev, interior_policy: str = "drop_all"):
    """Gates filled by copying the nearest valid gate (plan 8.0d.1).

    A *run* is a maximal sequence of adjacent gates (within one profile, i.e. one column) with identical
    (Ne, sigma, deviation) and finite Ne. Every run of length L holds L-1 copies and one source gate:

    * a run touching the bottom gate: the source is its top end (the copies fill downwards);
    * a run touching the top gate: the source is its bottom end;
    * an interior run (between two different gates): the source end cannot be told from the file.
      ``interior_policy`` = ``drop_all`` excludes every gate of the run, ``keep_lower``/``keep_upper`` keep
      one end.

    Returns ``(filled, ambiguous, stats)``: ``filled`` marks the copies (L-1 per run; for interior runs the
    gates not kept), ``ambiguous`` marks the one extra gate excluded per interior run under ``drop_all``.
    ``stats['n_filled']`` = sum of (L-1) is comparable with a product's own count of filled cells.
    """
    if interior_policy not in ("drop_all", "keep_lower", "keep_upper"):
        raise ValueError(f"unknown isr.fill_interior_policy {interior_policy!r}")
    ne, sigma, dev = (np.asarray(a, dtype=float) for a in (ne, sigma, dev))
    G, T = ne.shape
    same = _eq(ne[1:], ne[:-1]) & _eq(sigma[1:], sigma[:-1]) & _eq(dev[1:], dev[:-1]) & np.isfinite(ne[1:])
    filled = np.zeros_like(ne, dtype=bool)
    ambiguous = np.zeros_like(ne, dtype=bool)
    n_runs = n_interior = n_filled = 0
    for t in range(T):
        s = same[:, t]
        g = 0
        while g < G - 1:
            if not s[g]:
                g += 1
                continue
            a = g
            while g < G - 1 and s[g]:
                g += 1
            b = g                                   # run = gates a..b
            n_runs += 1
            n_filled += b - a
            if a == 0 and b < G - 1:                # bottom edge: source b
                filled[a:b, t] = True
            elif b == G - 1 and a > 0:              # top edge: source a
                filled[a + 1:b + 1, t] = True
            else:                                   # interior (or the whole column)
                n_interior += 1
                if interior_policy == "keep_lower":
                    filled[a + 1:b + 1, t] = True
                elif interior_policy == "keep_upper":
                    filled[a:b, t] = True
                else:
                    filled[a + 1:b + 1, t] = True
                    ambiguous[a, t] = True
            g += 1
    stats = dict(n_filled=n_filled, n_runs=n_runs, n_interior_runs=n_interior,
                 n_ambiguous_excluded=int(ambiguous.sum()))
    return filled, ambiguous, stats


# ---- ISR ------------------------------------------------------------------------------------
@dataclass
class IsrData:
    id: str
    code: str
    validation_id: str
    name: str
    lat: float
    lon: float
    calibration: str               # ok | suspect
    nmf2_reference: str            # isr | ionosonde
    time: pd.DatetimeIndex         # (T,)
    alt: np.ndarray                # (G,) km
    ne: np.ndarray                 # (G, T) m^-3
    sigma: np.ndarray              # (G, T) m^-3, NaN where absent
    filled: np.ndarray             # (G, T) bool, copies (8.0d.1)
    ambiguous: np.ndarray          # (G, T) bool, source gate of an interior run, excluded under drop_all
    valid: np.ndarray              # (G, T) bool, G*: finite Ne > 0, not filled, not ambiguous
    sigma_unknown: np.ndarray      # (G, T) bool, sigma = 0 or missing
    u: np.ndarray                  # (G, T) dex
    fill_stats: dict = field(default_factory=dict)
    file_filled_cells: int | None = None

    def nearest(self, t, max_dt_min: float) -> int | None:
        if len(self.time) == 0:
            return None
        i = int(np.argmin(np.abs((self.time - pd.Timestamp(t)).total_seconds())))
        return i if abs((self.time[i] - pd.Timestamp(t)).total_seconds()) <= 60 * max_dt_min else None


def band_index(alt, edges) -> np.ndarray:
    """0 = E (below edges[0]), 1 = F, ..., len(edges) = topside."""
    return np.searchsorted(np.asarray(edges, dtype=float), np.asarray(alt, dtype=float), side="right")


def isr_uncertainty(ne, sigma, valid, alt, rho_min: float, edges):
    """u_g of 8.0d.1 (dex). Where sigma is 0 or missing the gate is ``sigma_unknown`` and takes the median u of
    its band over the file's valid gates with known sigma."""
    with np.errstate(divide="ignore", invalid="ignore"):
        unknown = ~(np.isfinite(sigma) & (sigma > 0))
        u = np.maximum(np.where(unknown, 0.0, sigma), rho_min * ne) / ne / LN10
    band = np.broadcast_to(band_index(alt, edges)[:, None], ne.shape)
    for b in np.unique(band):
        known = valid & ~unknown & (band == b)
        med = float(np.median(u[known])) if known.any() else rho_min / LN10
        u = np.where(unknown & (band == b), med, u)
    return np.where(np.isfinite(ne) & (ne > 0), u, np.nan), unknown


def load_isr(entry: dict, params: dict) -> IsrData:
    import netCDF4
    with netCDF4.Dataset(entry["path"]) as nc:
        nc.set_auto_mask(False)
        alt = np.asarray(nc["altitude"][:], dtype=float)
        ne = np.asarray(nc["Ne"][:], dtype=float)
        sigma = (np.asarray(nc["Ne_standard_deviation"][:], dtype=float) if "Ne_standard_deviation" in nc.variables
                 else np.full_like(ne, np.nan))
        dev = (np.asarray(nc["deviation_percent"][:], dtype=float) if "deviation_percent" in nc.variables
               else np.full_like(ne, np.nan))
        times = pd.to_datetime([str(s) for s in nc["time_utc"][:]])
        attrs = {k: nc.getncattr(k) for k in nc.ncattrs()}
    if ne.shape[0] != alt.size:                       # stored (time, gate)
        ne, sigma, dev = ne.T, sigma.T, dev.T
    ao, to = np.argsort(alt), np.argsort(np.asarray(times))
    alt, times = alt[ao], pd.DatetimeIndex(times)[to]
    ne, sigma, dev = (a[ao][:, to] for a in (ne, sigma, dev))
    filled, ambiguous, stats = detect_fills(ne, sigma, dev, params["isr.fill_interior_policy"])
    valid = np.isfinite(ne) & (ne > 0) & ~filled & ~ambiguous
    u, unknown = isr_uncertainty(ne, sigma, valid, alt, params["isr.rel_sigma_floor"], params["bands.edges_km"])
    cal, ref = calibration_of(entry)
    ffc = attrs.get("total_filled_altitude_cells")
    return IsrData(id=entry["id"], code=entry["code"], validation_id=validation_id(entry),
                   name=str(attrs.get("station_name", entry["id"])), lat=float(attrs["station_latitude"]),
                   lon=float(attrs["station_longitude"]), calibration=cal, nmf2_reference=ref, time=times, alt=alt,
                   ne=ne, sigma=sigma, filled=filled, ambiguous=ambiguous, valid=valid, sigma_unknown=unknown,
                   u=u, fill_stats=stats, file_filled_cells=None if ffc is None else int(ffc))


def rel_sigma_table(isr: IsrData, edges=REPORT_BANDS_KM) -> pd.DataFrame:
    """Relative standard deviation sigma/Ne per band (the table of 8.0d.1), in two versions:

    * ``*_file``: over every gate with finite Ne and sigma, filled and sigma = 0 gates included (the
      definition of the table in the plan);
    * ``*_valid``: over the valid gates G* with known sigma (> 0), the values the comparisons use.
    """
    rel_all = isr.sigma / isr.ne
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (isr.alt >= lo) & (isr.alt < hi) if hi != edges[-1] else (isr.alt >= lo) & (isr.alt <= hi)
        f = rel_all[m]
        f = f[np.isfinite(f)]
        v = isr.valid & m[:, None]
        rel = rel_all[v]
        known = rel[np.isfinite(rel) & (rel > 0)]
        q = lambda a, p: float(np.percentile(a, p)) if a.size else np.nan  # noqa: E731
        rows.append(dict(band=f"{lo:g}-{hi:g} km", band_lo_km=lo, band_hi_km=hi,
                         n_gates_file=int(f.size), rel_sigma_median_file=q(f, 50), rel_sigma_p90_file=q(f, 90),
                         sigma_zero_share_file=float((f == 0).mean()) if f.size else np.nan,
                         n_gates_valid=int(v.sum()), rel_sigma_median_valid=q(known, 50),
                         rel_sigma_p90_valid=q(known, 90),
                         sigma_unknown_share_valid=float(1 - known.size / max(rel.size, 1)),
                         u_median_dex=float(np.nanmedian(isr.u[v])) if v.any() else np.nan))
    return pd.DataFrame(rows)


# ---- peaks (S9, F2 part) ----------------------------------------------------------------------
def refine(z, logn, k):
    """Vertex of the parabola through gates k-1, k, k+1 in (z, log10 n), clipped to [z_{k-1}, z_{k+1}];
    the gate itself if the parabola is not concave (the ``retrieve_peak`` refinement)."""
    z0, z1, z2 = z[k - 1], z[k], z[k + 1]
    y0, y1, y2 = logn[k - 1], logn[k], logn[k + 1]
    den = (z0 - z1) * (z0 - z2) * (z1 - z2)
    a = (z2 * (y1 - y0) + z1 * (y0 - y2) + z0 * (y2 - y1)) / den
    b = (z2 ** 2 * (y0 - y1) + z1 ** 2 * (y2 - y0) + z0 ** 2 * (y1 - y2)) / den
    if not a < 0:
        return 10 ** y1, z1
    zv = float(np.clip(-b / (2 * a), z0, z2))
    c = y1 - a * z1 ** 2 - b * z1
    return 10 ** (a * zv ** 2 + b * zv + c), zv


def f2_peak(z, n, e_top: float, f_top: float):
    """(NmF2, hmF2, f_peak_type) of S9 on the given (valid) gates: the maximum in [e_top, f_top], refined;
    missing when the maximum is at the edge of the range ('edge') or the range has < 3 gates
    ('insufficient')."""
    z, n = np.asarray(z, dtype=float), np.asarray(n, dtype=float)
    ok = np.isfinite(n) & (n > 0)
    z, n = z[ok], n[ok]
    w = np.where((z >= e_top) & (z <= f_top))[0]
    if w.size < 3:
        return np.nan, np.nan, "insufficient"
    k = w[np.argmax(n[w])]
    if k == w[0] or k == w[-1]:
        return np.nan, np.nan, "edge"
    nm, hm = refine(z, np.log10(n), k)
    return float(nm), float(hm), "peak"


# ---- ionosonde --------------------------------------------------------------------------------
@dataclass
class IonoData:
    id: str
    code: str
    validation_id: str
    lat: float
    lon: float
    time: pd.DatetimeIndex
    nmf2: np.ndarray
    hmf2: np.ndarray
    alt: np.ndarray | None          # profile altitude (km) or None for peak-parameter files
    ne: np.ndarray | None           # (n_alt, T) bottomside profile or None

    @property
    def has_profile(self) -> bool:
        return self.ne is not None

    def nearest(self, t, max_dt_min: float) -> int | None:
        ok = np.where(np.isfinite(self.nmf2))[0]
        if ok.size == 0:
            return None
        d = np.abs((self.time[ok] - pd.Timestamp(t)).total_seconds())
        j = int(np.argmin(d))
        return int(ok[j]) if d[j] <= 60 * max_dt_min else None


def load_iono(entry: dict) -> IonoData:
    from Assimilation_Cycle.isr_comparison import load_ionosonde_dataset
    d = load_ionosonde_dataset(entry["path"])
    return IonoData(id=entry["id"], code=entry["code"], validation_id=validation_id(entry), lat=d.station.lat,
                    lon=d.station.lon, time=d.time, nmf2=np.asarray(d.nmF2, dtype=float),
                    hmf2=np.asarray(d.hmF2, dtype=float), alt=d.profile_altitude, ne=d.profile_density)


def iono_on_gates(iono: IonoData, j: int, z) -> np.ndarray:
    """Ionosonde profile j interpolated log-linearly to altitudes z, only between two finite samples and not
    above its hmF2 (nothing extrapolated); NaN elsewhere."""
    z = np.asarray(z, dtype=float)
    out = np.full(z.shape, np.nan)
    if not iono.has_profile:
        return out
    p = iono.ne[:, j]
    ok = np.isfinite(p) & (p > 0)
    if ok.sum() < 2:
        return out
    za, la = iono.alt[ok], np.log10(p[ok])
    top = min(za[-1], iono.hmf2[j]) if np.isfinite(iono.hmf2[j]) else za[-1]
    inside = (z >= za[0]) & (z <= top)
    # only between adjacent finite samples no more than 2 grid steps apart (no interpolation across gaps)
    idx = np.searchsorted(za, z[inside])
    idx = np.clip(idx, 1, za.size - 1)
    step = np.median(np.diff(iono.alt)) if iono.alt.size > 1 else 1.0
    gap_ok = (za[idx] - za[idx - 1]) <= 2 * step + 1e-9
    vals = np.interp(z[inside], za, la)
    exact = np.isin(z[inside], za)
    res = np.where(gap_ok | exact, 10 ** vals, np.nan)
    out[inside] = res
    return out


# ---- H8 -----------------------------------------------------------------------------------------
def _periods(times: pd.Series, gap_days: float) -> np.ndarray:
    t = pd.to_datetime(times).sort_values()
    brk = (t.diff().dt.total_seconds() > gap_days * 86400).cumsum()
    return brk.reindex(times.index).to_numpy()


def h8_station(isr: IsrData, ionos: list[IonoData], params: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """H8 for one ISR and the ionosondes of the same station code: (per-profile rows, per-period rows)."""
    max_dt = params["validation.iono_match_max_dt_min"]
    e_top, f_top = params["peaks.e_top_km"], params["peaks.f_top_km"]
    rows = []
    for io in ionos:
        for i, t in enumerate(isr.time):
            j = io.nearest(t, max_dt)
            if j is None:
                continue
            v = isr.valid[:, i]
            nm, hm, ftype = f2_peak(isr.alt[v], isr.ne[v, i], e_top, f_top)
            r = dict(station_code=isr.code, isr_id=isr.id, iono_id=io.id, isr_time=t, iono_time=io.time[j],
                     iono_dt_min=abs((io.time[j] - t).total_seconds()) / 60, NmF2_isr=nm, hmF2_isr=hm,
                     f_peak_type_isr=ftype, NmF2_iono=float(io.nmf2[j]), hmF2_iono=float(io.hmf2[j]),
                     iono_profile=io.has_profile, _i=i, _j=j)
            r["c_h"] = r["NmF2_iono"] / nm if np.isfinite(nm) and nm > 0 else np.nan
            r["log10_c_h"] = np.log10(r["c_h"]) if np.isfinite(r["c_h"]) and r["c_h"] > 0 else np.nan
            r["dhmF2_km"] = hm - r["hmF2_iono"] if np.isfinite(hm) else np.nan
            rows.append(r)
    per = pd.DataFrame(rows)
    if per.empty:
        return per, pd.DataFrame()
    per["period"] = ""
    for io_id, g in per.groupby("iono_id"):
        per.loc[g.index, "period"] = [f"{io_id}#{int(p)}" for p in _periods(g["isr_time"], params["validation.period_gap_days"])]

    # calibration factor per period / day / profile
    mode = params["validation.isr_calibration_mode"]
    if mode == "per_period":
        grp = per["period"]
    elif mode == "per_day":
        grp = per["period"] + "|" + pd.to_datetime(per["isr_time"]).dt.strftime("%Y-%m-%d")
    elif mode == "per_hour":
        grp = per.index.astype(str)
    else:
        raise ValueError(f"unknown validation.isr_calibration_mode {mode!r}")
    per["log10_c_applied"] = per.groupby(grp)["log10_c_h"].transform("median")
    per["c_applied"] = 10 ** per["log10_c_applied"]
    per["calibration_applied"] = isr.calibration == "suspect"

    # bottomside shape difference of isr* and ionosonde on the valid ISR gates inside the ionosonde coverage
    io_by_id = {io.id: io for io in ionos}
    eta = params["h8.shape_min_peak_fraction"]
    shape, ngates, shape_full, ngates_full, ums = [], [], [], [], []
    for _, r in per.iterrows():
        io = io_by_id[r["iono_id"]]
        i, j = int(r["_i"]), int(r["_j"])
        v = isr.valid[:, i]
        zi = isr.alt[v]
        ref = iono_on_gates(io, j, zi)
        isr_star = isr.ne[v, i] * (r["c_applied"] if r["calibration_applied"] and np.isfinite(r["c_applied"]) else 1.0)
        full = np.isfinite(ref) & (ref > 0)
        uu = isr.u[v, i][full]
        ums.append(float(np.mean(uu ** 2)) if uu.size else np.nan)
        upper = full & (np.where(full, ref, 0) >= eta * r["NmF2_iono"])
        for m, out_rms, out_n in ((upper, shape, ngates), (full, shape_full, ngates_full)):
            out_n.append(int(m.sum()))
            if m.sum() >= MIN_SHAPE_GATES:
                d = np.log10(isr_star[m]) - np.log10(ref[m])
                out_rms.append(float(np.sqrt(np.mean(d ** 2))))
            else:
                out_rms.append(np.nan)
    per["ref_shape_rms_dex"] = shape            # gates where the ionosonde Ne >= eta * NmF2 (eta = 0: all)
    per["n_shape_gates"] = ngates
    per["ref_shape_rms_full_dex"] = shape_full  # the whole common bottomside (diagnostic)
    per["n_shape_gates_full"] = ngates_full
    per["u_isr_ms_full"] = ums                  # mean u_g^2 (dex^2) on those gates, for u_iono (S12)
    per["ref_disagree"] = ((per["ref_shape_rms_dex"] > params["h8.ref_disagree_dex"])
                           | (per["dhmF2_km"].abs() > params["h8.ref_disagree_hmf2_km"]))
    per = per.drop(columns=["_i", "_j"])

    # per period
    prow = []
    for p, g in per.groupby("period"):
        lc = g["log10_c_h"].dropna()
        days = (pd.to_datetime(g.loc[lc.index, "isr_time"]) - pd.Timestamp("1970-01-01")).dt.total_seconds() / 86400
        q75, q25 = (np.percentile(lc, [75, 25]) if lc.size else (np.nan, np.nan))
        iqr = float(q75 - q25) if lc.size else np.nan
        prow.append(dict(
            station_code=isr.code, isr_id=isr.id, iono_id=g["iono_id"].iloc[0], period=p,
            start_utc=g["isr_time"].min(), end_utc=g["isr_time"].max(), n_matched=len(g), n_with_c=int(lc.size),
            log10_c=float(np.median(lc)) if lc.size else np.nan,
            c=float(10 ** np.median(lc)) if lc.size else np.nan, iqr_log10_c_dex=iqr,
            trend_dex_per_day=float(np.polyfit(days, lc, 1)[0]) if lc.size >= 3 and np.ptp(days) > 0 else np.nan,
            calibration_unstable=bool(iqr > params["h8.unstable_iqr_dex"]) if lc.size else False,
            calibration_mode=mode, isr_calibration=isr.calibration, nmf2_reference=isr.nmf2_reference,
            dhmF2_median_km=float(g["dhmF2_km"].median()), ref_shape_rms_median_dex=float(g["ref_shape_rms_dex"].median()),
            n_shape=int(g["ref_shape_rms_dex"].notna().sum()), ref_disagree_share=float(g["ref_disagree"].mean()),
            **_u_iono(g)))
    return per, pd.DataFrame(prow)


def _u_iono(g: pd.DataFrame) -> dict:
    """S12 ionosonde uncertainty of a period, treating ISR and ionosonde errors as independent:
    u_iono^2 = max(0, mean D^2 - mean u_isr^2) over the common bottomside gates of all matched profiles
    (gate-weighted), floor 0.05 dex when not positive."""
    ok = g["ref_shape_rms_full_dex"].notna() & g["u_isr_ms_full"].notna() & (g["n_shape_gates_full"] > 0)
    if not ok.any():
        return dict(u_iono_dex=np.nan, u_iono_floor=False)
    n = g.loc[ok, "n_shape_gates_full"]
    d2 = float((g.loc[ok, "ref_shape_rms_full_dex"] ** 2 * n).sum() / n.sum())
    u2 = float((g.loc[ok, "u_isr_ms_full"] * n).sum() / n.sum())
    v = d2 - u2
    return dict(u_iono_dex=float(np.sqrt(v)) if v > 0 else 0.05, u_iono_floor=bool(v <= 0))


# ---- everything ---------------------------------------------------------------------------------
def load_station_products(validation: dict, params: dict) -> dict:
    """{code: {'isr': [IsrData], 'iono': [IonoData]}} for every station code of the validation list."""
    out: dict = {}
    for e in validation.get("stations", []):
        d = out.setdefault(e["code"], {"isr": [], "iono": []})
        if e["type"] == "isr":
            d["isr"].append(load_isr(e, params))
        else:
            d["iono"].append(load_iono(e))
    return out


def derive(validation: dict, params: dict, log=print) -> dict[str, pd.DataFrame]:
    """The validation-level tables: ``validation_isr`` (per ISR file and band), ``validation_h8`` (per matched
    ISR profile) and ``validation_h8_period`` (per station and calibration period)."""
    isr_rows, h8, h8p = [], [], []
    for code, d in load_station_products(validation, params).items():
        for isr in d["isr"]:
            st = isr.fill_stats
            tab = rel_sigma_table(isr)
            tab = tab.assign(station_code=code, isr_id=isr.id, validation_id_isr=isr.validation_id,
                             n_profiles=len(isr.time), n_gates_per_profile=isr.alt.size,
                             n_filled=st["n_filled"], n_fill_runs=st["n_runs"],
                             n_interior_runs=st["n_interior_runs"], n_ambiguous_excluded=st["n_ambiguous_excluded"],
                             file_filled_cells=isr.file_filled_cells, n_sigma_unknown=int((isr.sigma_unknown & isr.valid).sum()),
                             n_valid=int(isr.valid.sum()))
            isr_rows.append(tab)
            log(f"[validation] {isr.id}: {len(isr.time)} profiles, {st['n_filled']} filled cells detected"
                + (f" (file: {isr.file_filled_cells})" if isr.file_filled_cells is not None else "")
                + f", {st['n_interior_runs']} interior runs, {st['n_ambiguous_excluded']} ambiguous gates excluded")
            if d["iono"]:
                per, period = h8_station(isr, d["iono"], params)
                if not per.empty:
                    h8.append(per)
                    h8p.append(period)
                    for _, r in period.iterrows():
                        log(f"[validation] H8 {code} {r['period']}: {r['n_matched']} matched profiles, "
                            f"c = {r['c']:.3f} (log10 {r['log10_c']:+.3f}), IQR {r['iqr_log10_c_dex']:.3f} dex"
                            + (" UNSTABLE" if r["calibration_unstable"] else ""))
    cat = lambda xs: pd.concat(xs, ignore_index=True) if xs else pd.DataFrame()  # noqa: E731
    return {"validation_isr": cat(isr_rows), "validation_h8": cat(h8), "validation_h8_period": cat(h8p)}


# ---- data dictionary ----------------------------------------------------------------------------
TABLES = {
    "validation_isr": ("per ISR file and reporting band: filled gates and relative standard deviation (plan 8.0d.1)",
                       ["isr_id"], {
        "station_code": ("", "station code"),
        "isr_id": ("", "id of the ISR entry in validation.yaml"),
        "validation_id_isr": ("", "<id>@<content hash> of the ISR file"),
        "band": ("", "reporting band"), "band_lo_km": ("km", "band bottom"), "band_hi_km": ("km", "band top"),
        "n_gates_file": ("", "gates with finite Ne and sigma in the band (filled and sigma = 0 included)"),
        "rel_sigma_median_file": ("", "median sigma/Ne over those gates (the plan's table)"),
        "rel_sigma_p90_file": ("", "90th percentile sigma/Ne over those gates"),
        "sigma_zero_share_file": ("", "share of those gates with sigma = 0 (one raw profile)"),
        "n_gates_valid": ("", "valid gates G* in the band (filled and ambiguous gates excluded)"),
        "rel_sigma_median_valid": ("", "median sigma/Ne over valid gates with sigma > 0"),
        "rel_sigma_p90_valid": ("", "90th percentile sigma/Ne over valid gates with sigma > 0"),
        "sigma_unknown_share_valid": ("", "share of valid gates with sigma = 0 or missing (flag sigma_unknown)"),
        "u_median_dex": ("dex", "median log-space uncertainty u_g over the valid gates"),
        "n_profiles": ("", "profiles in the file"), "n_gates_per_profile": ("", "altitude gates per profile"),
        "n_filled": ("", "filled (copied) cells detected: sum over runs of identical gates of (length - 1)"),
        "n_fill_runs": ("", "runs of identical adjacent gates"),
        "n_interior_runs": ("", "runs between two valid gates, whose source end is unknown"),
        "n_ambiguous_excluded": ("", "additional gates excluded under isr.fill_interior_policy = drop_all"),
        "file_filled_cells": ("", "the file's own count of filled cells (attribute), if present"),
        "n_sigma_unknown": ("", "valid gates with sigma = 0 or missing"),
        "n_valid": ("", "valid gates in the file")}),
    "validation_h8": ("H8 per ISR profile matched to an ionosonde record (plan 8.0d.9)", ["station_code"], {
        "station_code": ("", "station code"), "isr_id": ("", "ISR entry"), "iono_id": ("", "ionosonde entry"),
        "isr_time": ("UTC", "ISR profile time"), "iono_time": ("UTC", "matched ionosonde record time"),
        "iono_dt_min": ("min", "|ionosonde time - ISR time|"),
        "NmF2_isr": ("m-3", "ISR NmF2 (S9 F2 peak on valid gates, before calibration)"),
        "hmF2_isr": ("km", "ISR hmF2 (S9)"), "f_peak_type_isr": ("", "peak | edge | insufficient"),
        "NmF2_iono": ("m-3", "ionosonde NmF2"), "hmF2_iono": ("km", "ionosonde hmF2"),
        "iono_profile": ("", "true if the ionosonde file has bottomside profiles"),
        "c_h": ("", "NmF2_iono / NmF2_isr"), "log10_c_h": ("dex", "log10 c_h"),
        "dhmF2_km": ("km", "hmF2_isr - hmF2_iono"),
        "period": ("", "calibration period: <ionosonde id>#<n> (split at gaps > validation.period_gap_days)"),
        "log10_c_applied": ("dex", "calibration factor for this profile (per validation.isr_calibration_mode)"),
        "c_applied": ("", "10 ** log10_c_applied"),
        "calibration_applied": ("", "true if the ISR is marked isr_calibration: suspect (isr_cal = c x ISR used)"),
        "ref_shape_rms_dex": ("dex", "rms log10(isr*) - log10(ionosonde) on valid ISR gates where the ionosonde Ne >= h8.shape_min_peak_fraction x NmF2"),
        "n_shape_gates": ("", "gates in ref_shape_rms_dex (missing below 3)"),
        "ref_shape_rms_full_dex": ("dex", "the same over the whole common bottomside (equal to ref_shape_rms_dex at the default eta = 0)"),
        "n_shape_gates_full": ("", "gates in ref_shape_rms_full_dex"),
        "u_isr_ms_full": ("dex2", "mean squared ISR log uncertainty u_g^2 on those gates (for u_iono, S12)"),
        "ref_disagree": ("", "ref_shape_rms_dex > h8.ref_disagree_dex or |dhmF2_km| > h8.ref_disagree_hmf2_km")}),
    "validation_h8_period": ("H8 per station and calibration period", ["station_code"], {
        "station_code": ("", "station code"), "isr_id": ("", "ISR entry"), "iono_id": ("", "ionosonde entry"),
        "period": ("", "calibration period"), "start_utc": ("UTC", "first matched ISR profile"),
        "end_utc": ("UTC", "last matched ISR profile"), "n_matched": ("", "matched ISR profiles"),
        "n_with_c": ("", "matched profiles with a c_h"),
        "log10_c": ("dex", "median log10 c_h: the calibration factor of the period"), "c": ("", "10 ** log10_c"),
        "iqr_log10_c_dex": ("dex", "interquartile range of log10 c_h"),
        "trend_dex_per_day": ("dex/day", "least-squares slope of log10 c_h over time"),
        "calibration_unstable": ("", "iqr_log10_c_dex > h8.unstable_iqr_dex"),
        "calibration_mode": ("", "validation.isr_calibration_mode used"),
        "isr_calibration": ("", "ok | suspect (validation.yaml)"), "nmf2_reference": ("", "isr | ionosonde"),
        "dhmF2_median_km": ("km", "median hmF2_isr - hmF2_iono"),
        "ref_shape_rms_median_dex": ("dex", "median ref_shape_rms_dex"),
        "n_shape": ("", "profiles with a shape difference"),
        "ref_disagree_share": ("", "share of matched profiles flagged ref_disagree"),
        "u_iono_dex": ("dex", "S12 ionosonde log uncertainty: sqrt(max(0, mean D^2 - mean u_isr^2)), floor 0.05"),
        "u_iono_floor": ("", "true when the floor was used")}),
}
