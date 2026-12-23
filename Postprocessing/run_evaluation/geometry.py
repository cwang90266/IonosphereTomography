"""Hour geometry shared by the hour-level extractors (milestone M3; plan 8.0b).

Everything here depends only on the saved ray geometry, the grid of ``edp_samples.nc`` and (for H9) the IRI
samples. It is cached per hour on the ``HourContext`` (``ctx.geometry``), so the operator is built once and
shared by H4 and H9, and the rays once for H5-H7.

Conventions follow 8.0b.1: heights h_k, vertices v (geolocation stored as (lon, lat)), state index
s(k, v) = k * V + v (0-based), operator rows H_j in TECU per m^-3 (path length in m times 1e-16).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

R_E_KM = 6371.0
KAPPA = 1e-16


# ---- basic geometry ---------------------------------------------------------------------------
def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = p2 - p1, np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * R_E_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def chord_inside_sphere_km(a: np.ndarray, b: np.ndarray, r: np.ndarray | float) -> np.ndarray:
    """Length (km) of each segment a->b (n, 3 ECEF km) inside the sphere of radius ``r`` (km) about the Earth's
    centre."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    dd = np.einsum("ij,ij->i", d, d)
    half_b = np.einsum("ij,ij->i", a, d)
    c = np.einsum("ij,ij->i", a, a) - np.asarray(r, float) ** 2
    disc = half_b ** 2 - dd * c
    out = np.zeros(len(a))
    ok = (disc > 0) & (dd > 0)
    sq = np.sqrt(disc[ok])
    t1 = np.clip((-half_b[ok] - sq) / dd[ok], 0.0, 1.0)
    t2 = np.clip((-half_b[ok] + sq) / dd[ok], 0.0, 1.0)
    out[ok] = (t2 - t1) * np.sqrt(dd[ok])
    return out


def ecef_to_lla(xyz_km):
    """ECEF (km, last axis xyz) -> geodetic lat (deg), lon (deg), alt (km), WGS84."""
    from EDPSamples.edp_samples import _ecef_to_geodetic
    lat, lon, h = _ecef_to_geodetic(np.asarray(xyz_km, dtype=float) * 1000.0)
    return lat, lon, h / 1000.0


def summary(values, prefix: str, percentiles=(10, 50, 90)) -> dict:
    """The summary operator S of 8.0b.7: n, min, percentiles, mean, max (median = the 50th percentile)."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    out = {f"{prefix}_n": int(v.size)}
    names = {50: "median"}
    for k, f in (("min", np.min), ("mean", np.mean), ("max", np.max)):
        out[f"{prefix}_{k}"] = float(f(v)) if v.size else np.nan
    for p in percentiles:
        out[f"{prefix}_{names.get(p, f'p{p:g}')}"] = float(np.percentile(v, p)) if v.size else np.nan
    return out


# ---- rays ----------------------------------------------------------------------------------------
@dataclass
class Rays:
    """All assimilated rays of the hour: RO first (profile by profile), then IGS."""
    gnss: np.ndarray            # (n, 3) km ECEF
    rec: np.ndarray             # (n, 3) km ECEF
    obs: np.ndarray             # (n,) index into ``profiles``
    is_ro: np.ndarray           # (n,) bool
    tangent_saved: np.ndarray   # (n,) km, NaN for IGS
    profiles: pd.DataFrame      # one row per RO profile / IGS arc: label, rec_id, occ_type, obs_source, ...
    roi: dict                   # roi_center_lat/lon, roi_radius_km, ...
    igs_alt_limit_km: float | None

    @property
    def n_ro(self) -> int:
        return int(self.is_ro.sum())

    @property
    def n_igs(self) -> int:
        return int((~self.is_ro).sum())


def _read_obs_file(path: Path, source: str):
    import netCDF4
    with netCDF4.Dataset(path) as nc:
        nc.set_auto_mask(False)
        attrs = {k: nc.getncattr(k) for k in nc.ncattrs()}
        n_rays = np.asarray(nc["n_rays"][:], dtype=int)
        g = np.asarray(nc["gnss_ecef_km"][:], dtype=float)
        r = np.asarray(nc["rec_ecef_km"][:], dtype=float)
        tan = (np.asarray(nc["tangent_alt_km"][:], dtype=float) if "tangent_alt_km" in nc.variables
               else np.full(g.shape[:2], np.nan))
        meta = {}
        for k in ("label", "rec_id", "prn_id", "occ_type", "obs_source", "obs_type", "tec_type"):
            if k in nc.variables:
                meta[k] = [str(x) for x in nc[k][:]]
        extra = {k: np.asarray(nc[k][:], dtype=float) for k in ("extra_lat_tecmax_tangent", "extra_lon_tecmax_tangent",
                                                                 "date_epoch_s") if k in nc.variables}
    prof = pd.DataFrame(dict(meta, **extra))
    prof["n_rays"] = n_rays
    prof["source"] = source
    idx = [(o, j) for o in range(len(n_rays)) for j in range(n_rays[o])]
    oi = np.array([o for o, _ in idx], dtype=int)
    ri = np.array([j for _, j in idx], dtype=int)
    if source == "RO" and "label" not in prof:
        prof["label"] = [f"ro{o}" for o in range(len(prof))]
    return attrs, prof, g[oi, ri], r[oi, ri], oi, tan[oi, ri]


def load_rays(hour_dir: Path) -> Rays:
    ro_path = hour_dir / "accepted_ro_observations.nc"
    if not ro_path.exists():
        from .extractors.base import Unavailable
        raise Unavailable("accepted_ro_observations.nc not found")
    attrs, prof, g, r, oi, tan = _read_obs_file(ro_path, "RO")
    roi = {k: (float(v) if isinstance(v, (int, float, np.number)) else v) for k, v in attrs.items()
           if k.startswith("roi_")}
    is_ro = np.ones(len(oi), dtype=bool)
    igs_limit = None
    igs = igs_file(hour_dir)
    if igs is not None:
        a2, p2, g2, r2, o2, t2 = _read_obs_file(igs, "IGS")
        igs_limit = float(a2["roi_alt_limit_km"]) if "roi_alt_limit_km" in a2 else None
        o2 = o2 + len(prof)
        prof = pd.concat([prof, p2], ignore_index=True)
        g, r, oi = np.vstack([g, g2]), np.vstack([r, r2]), np.concatenate([oi, o2])
        tan = np.concatenate([tan, np.full(len(o2), np.nan)])
        is_ro = np.concatenate([is_ro, np.zeros(len(o2), dtype=bool)])
    return Rays(gnss=g, rec=r, obs=oi, is_ro=is_ro, tangent_saved=tan, profiles=prof, roi=roi,
                igs_alt_limit_km=igs_limit)


def igs_file(hour_dir: Path) -> Path | None:
    """``<label>_igs_observations.nc`` of the hour (hour folder, or the first condition folder holding one)."""
    for d in (hour_dir, hour_dir / "no_boost", hour_dir / "boosted"):
        if d.is_dir():
            hits = sorted(d.glob("*_igs_observations.nc"))
            if hits:
                return hits[0]
    return None


# ---- grid -----------------------------------------------------------------------------------------
@dataclass
class Grid:
    path: Path
    alt: np.ndarray        # (K,) km
    lonlat: np.ndarray     # (V, 2) degrees, (lon, lat) as stored
    mesh: np.ndarray       # (T, 3)
    attrs: dict

    @property
    def K(self) -> int:
        return self.alt.size

    @property
    def V(self) -> int:
        return self.lonlat.shape[0]

    # duck-typed attributes for EDPSamples.get_observation_operator
    @property
    def altitude(self):
        return self.alt

    @property
    def geolocation(self):
        return self.lonlat

    def point_weights(self, lat: float, lon: float, eps: float) -> dict[int, float] | None:
        """{vertex: g_v(p)} with g_v > eps (planar barycentric weights of the containing triangle), or None
        when p is outside the mesh (no nearest-vertex rule)."""
        from EDPSamples.edp_samples import find_containing_triangles
        tri, bary = find_containing_triangles(np.array([[lon, lat]]), self.lonlat, self.mesh, return_bary=True)
        if tri[0] < 0:
            return None
        return {int(v): float(w) for v, w in zip(self.mesh[tri[0]], bary[0]) if w > eps}

    def vertices_within(self, lat: float, lon: float, radius_km: float) -> np.ndarray:
        d = haversine_km(lat, lon, self.lonlat[:, 1], self.lonlat[:, 0])
        return np.where(d <= radius_km)[0]

    def disk_coverage(self, lat: float, lon: float, radius_km: float, n_r: int = 20, n_az: int = 72) -> float:
        """Fraction of the area of the disk of ``radius_km`` around (lat, lon) that lies inside the mesh."""
        from EDPSamples.edp_samples import find_containing_triangles
        rr = radius_km * np.sqrt((np.arange(n_r) + 0.5) / n_r)           # equal-area rings
        az = np.radians(np.arange(n_az) * 360.0 / n_az)
        d = rr[:, None] / R_E_KM
        la1, lo1 = np.radians(lat), np.radians(lon)
        la2 = np.arcsin(np.sin(la1) * np.cos(d) + np.cos(la1) * np.sin(d) * np.cos(az))
        lo2 = lo1 + np.arctan2(np.sin(az) * np.sin(d) * np.cos(la1), np.cos(d) - np.sin(la1) * np.sin(la2))
        q = np.column_stack([np.degrees(lo2).ravel(), np.degrees(la2).ravel()])
        tri = find_containing_triangles(q, self.lonlat, self.mesh)
        tri = tri[0] if isinstance(tri, tuple) else tri
        return float(np.mean(np.asarray(tri) >= 0))


def grid_path(hour_dir: Path) -> Path | None:
    p = hour_dir / "edp_samples.nc"
    if p.exists():
        return p
    for c in ("no_boost", "boosted"):
        hits = sorted((hour_dir / c).glob("*_edp_samples.nc")) if (hour_dir / c).is_dir() else []
        if hits:
            return hits[0]
    return None


def load_grid(path: Path) -> Grid:
    import netCDF4
    with netCDF4.Dataset(path) as nc:
        nc.set_auto_mask(False)
        alt = np.asarray(nc["altitude"][:], dtype=float)
        lonlat = np.asarray(nc["geolocation"][:], dtype=float)
        mesh = np.asarray(nc["Mesh"][:], dtype=int)
        attrs = {k: nc.getncattr(k) for k in nc.ncattrs()}
    return Grid(path=path, alt=alt, lonlat=lonlat, mesh=mesh, attrs=attrs)


def read_edps(path: Path) -> np.ndarray:
    """The IRI samples ``EDPs`` (height, geo, sample), float32 (about 430 MB for 85 x 629 x 2000)."""
    import netCDF4
    with netCDF4.Dataset(path) as nc:
        nc.set_auto_mask(False)
        return np.asarray(nc["EDPs"][:], dtype=np.float32)


def prior_std(edps: np.ndarray) -> np.ndarray:
    """sigma_prior_s (m^-3) for s = k*V + v: sample standard deviation (n-1) over the samples, one height at a
    time (float64 accumulation)."""
    out = np.empty(edps.shape[:2])
    for k in range(edps.shape[0]):
        out[k] = edps[k].astype(float).std(axis=-1, ddof=1)
    return out.ravel()


def prior_log_samples_at(edps: np.ndarray, weights: dict[int, float]) -> np.ndarray:
    """log10 Ne (K, n_samples) of the IRI samples interpolated (barycentrically, in density) to a point."""
    col = sum(w * edps[:, i, :].astype(float) for i, w in weights.items())
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log10(np.where(col > 0, col, np.nan))


# ---- observation operator --------------------------------------------------------------------------
_ORIGINAL_FIND = None


def _original_find():
    """EDPSamples' own find_containing_triangles, captured before build_operator substitutes the fast one."""
    global _ORIGINAL_FIND
    if _ORIGINAL_FIND is None:
        import EDPSamples.edp_samples as E
        if E.find_containing_triangles is fast_find_containing_triangles:
            raise RuntimeError("original find_containing_triangles not captured")
        _ORIGINAL_FIND = E.find_containing_triangles
    return _ORIGINAL_FIND


def fast_find_containing_triangles(query_latlon, geolocation, mesh, degrees: bool = True, k: int = 8,
                                   max_k: int | None = None, eps: float = 1e-10, return_bary: bool = False,
                                   block: int = 20000):
    """Same result as ``EDPSamples.edp_samples.find_containing_triangles``, much faster for points outside the
    mesh.

    The original tests the k nearest triangles (by centroid) in order of distance and doubles k until the
    point is resolved or every triangle has been tried. Points outside the mesh cost a full escalation each.
    Here the first pass (k nearest) is the original's first round, with the same arithmetic. The points still
    unresolved are screened against all triangles at once with a matrix product and a containment tolerance
    widened by 1e-12 of the operands' magnitude, far more than any rounding difference between the matrix
    product and the original's per-row sums, so the screen never misses a triangle the original would find.
    Points the screen rules out (outside the mesh: the expensive case) get -1; the few others are passed to
    the original function. The result is therefore identical to the original's, whatever the BLAS library.
    """
    from scipy.spatial import cKDTree
    from EDPSamples.edp_samples import _geodetic_to_ecef
    q = np.asarray(query_latlon, dtype=float).reshape(-1, 2)
    g = np.asarray(geolocation, dtype=float).reshape(-1, 2)
    mesh = np.asarray(mesh, dtype=np.int64).reshape(-1, 3)
    if not degrees:
        q, g = np.degrees(q), np.degrees(g)
    n_tri = mesh.shape[0]
    max_k = n_tri if max_k is None else max_k
    V = _geodetic_to_ecef(g[:, 0], g[:, 1], 0.0)
    Q = _geodetic_to_ecef(q[:, 0], q[:, 1], 0.0)
    A, B, C = V[mesh[:, 0]], V[mesh[:, 1]], V[mesh[:, 2]]
    AB, BC, CA = np.cross(A, B), np.cross(B, C), np.cross(C, A)
    orient = np.einsum("ij,ij->i", AB, C)
    cen = (A + B + C) / 3.0
    cen /= np.linalg.norm(cen, axis=1, keepdims=True)
    tri_idx = np.full(len(Q), -1, dtype=np.int64)
    # pass 1: the k nearest triangles, nearest first (as the original's first round)
    kk = min(k, n_tri)
    _, cand = cKDTree(cen).query(Q, k=kk)
    cand = cand[:, None] if kk == 1 else cand
    for col in range(cand.shape[1]):
        still = np.where(tri_idx == -1)[0]
        if still.size == 0:
            break
        t, p, r = cand[still, col], Q[still], orient[cand[still, col]]
        ins = ((np.einsum("ij,ij->i", AB[t], p) * r >= -eps) & (np.einsum("ij,ij->i", BC[t], p) * r >= -eps)
               & (np.einsum("ij,ij->i", CA[t], p) * r >= -eps))
        tri_idx[still[ins]] = t[ins]
    # pass 2: unresolved points against all triangles (only when the original would widen to all of them)
    rest = np.where(tri_idx == -1)[0]
    if rest.size and max_k >= n_tri and kk < n_tri:
        a_or = np.abs(orient)
        scale = [1e-12 * np.linalg.norm(X, axis=1) * a_or for X in (AB, BC, CA)]
        maybe = []
        for a0 in range(0, rest.size, block):
            idx = rest[a0:a0 + block]
            p = Q[idx]
            pn = np.linalg.norm(p, axis=1)[:, None]
            ins = np.ones((idx.size, n_tri), dtype=bool)
            for X, sc in zip((AB, BC, CA), scale):
                ins &= (p @ X.T) * orient >= -eps - pn * sc[None, :]
            maybe.append(idx[ins.any(axis=1)])
        maybe = np.concatenate(maybe)
        if maybe.size:                                          # possibly inside: the original decides
            tri_idx[maybe] = _original_find()(q[maybe], g, mesh, degrees=True, k=k, max_k=max_k, eps=eps)
    elif rest.size and kk < max_k:
        raise NotImplementedError("fast_find_containing_triangles: max_k < number of triangles")
    if not return_bary:
        return tri_idx
    bary = np.zeros((len(Q), 3))
    found = tri_idx != -1
    if found.any():
        t = tri_idx[found]
        a, b, c, p = A[t], B[t], C[t], Q[found]
        v0, v1, v2 = b - a, c - a, p - a
        d00, d01, d11 = (np.einsum("ij,ij->i", v0, v0), np.einsum("ij,ij->i", v0, v1),
                         np.einsum("ij,ij->i", v1, v1))
        d20, d21 = np.einsum("ij,ij->i", v2, v0), np.einsum("ij,ij->i", v2, v1)
        den = d00 * d11 - d01 * d01
        wB = (d11 * d20 - d01 * d21) / den
        wC = (d00 * d21 - d01 * d20) / den
        bary[found, 0], bary[found, 1], bary[found, 2] = 1.0 - wB - wC, wB, wC
    return tri_idx, bary


def build_operator(grid: Grid, gnss: np.ndarray, rec: np.ndarray, num_segments: int = 1000, chunk: int = 500):
    """Sparse H (n_rays x K*V), CSR, built with the assimilation's own integrator
    (``EDPSamples.get_observation_operator``) in chunks of rays so the dense matrix never exists whole."""
    import scipy.sparse as sp
    import EDPSamples.edp_samples as E
    blocks = []
    _original_find()                                   # capture the original before substituting the fast one
    orig_tqdm, orig_find = E.tqdm, E.find_containing_triangles
    E.tqdm = lambda it, *a, **k: it                    # no progress bars in the extraction log
    E.find_containing_triangles = fast_find_containing_triangles
    try:
        for a in range(0, len(gnss), chunk):
            d = {"rec_ecef_km": rec[a:a + chunk].T, "gnss_ecef_km": gnss[a:a + chunk].T}
            H = E.EDPSamples.get_observation_operator(grid, d, num_segments=num_segments)
            blocks.append(sp.csr_matrix(H))
    finally:
        E.tqdm, E.find_containing_triangles = orig_tqdm, orig_find
    if not blocks:
        return sp.csr_matrix((0, grid.K * grid.V))
    return sp.vstack(blocks).tocsr()


# ---- solar geometry (context, Section 7) -------------------------------------------------------------
def solar(t: pd.Timestamp, lat: float, lon: float) -> tuple[float, float]:
    """(local solar time in hours, solar zenith angle in degrees) at UTC time t (NOAA approximation,
    accurate to about 0.1 degree / 1 minute)."""
    t = pd.Timestamp(t)
    doy = t.day_of_year
    hour = t.hour + t.minute / 60 + t.second / 3600
    g = 2 * np.pi / 365 * (doy - 1 + (hour - 12) / 24)
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g)
                    - 0.040849 * np.sin(2 * g))
    dec = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
           + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    lst = (hour * 60 + eqt + 4 * lon) / 60 % 24
    ha = np.radians(15 * (lst - 12))
    la = np.radians(lat)
    cz = np.sin(la) * np.sin(dec) + np.cos(la) * np.cos(dec) * np.cos(ha)
    return float(lst), float(np.degrees(np.arccos(np.clip(cz, -1, 1))))


def read_apf107(path: Path, day: pd.Timestamp) -> dict | None:
    """3-hourly ap, daily Ap and F10.7 (daily, 81-day, 365-day) of ``day`` from an IRI ``apf107.dat``
    (format 3I3, 8I3, I3, I3, 3F5.1)."""
    if not path.exists():
        return None
    yy, mm, dd = day.year % 100, day.month, day.day
    with open(path) as f:
        for line in f:
            try:
                if (int(line[0:3]), int(line[3:6]), int(line[6:9])) != (yy, mm, dd):
                    continue
                ap = [int(line[9 + 3 * i: 12 + 3 * i]) for i in range(8)]
                return dict(ap3h=ap, Ap=int(line[33:36]), f107=float(line[39:44]), f107_81=float(line[44:49]),
                            f107_365=float(line[49:54]))
            except ValueError:
                continue
    return None


# ---- cache on the hour context --------------------------------------------------------------------------
class HourGeometry:
    """Lazily computed geometry of one hour; ``ctx.geometry``."""

    def __init__(self, ctx):
        self.ctx = ctx
        self._ops: dict = {}

    @cached_property
    def rays(self) -> Rays:
        return load_rays(self.ctx.hour_dir)

    @cached_property
    def grid(self) -> Grid:
        p = grid_path(self.ctx.hour_dir)
        if p is None:
            from .extractors.base import Unavailable
            raise Unavailable("no edp_samples.nc (grid) in the hour folder")
        return load_grid(p)

    @cached_property
    def edps(self) -> np.ndarray:
        return read_edps(self.grid.path)

    @cached_property
    def prior_std(self) -> np.ndarray:
        return prior_std(self.edps)

    def operator(self, which: str = "all"):
        """Sparse H of 'ro' or 'all' rays (rows in Rays order)."""
        if "all" not in self._ops:
            r = self.rays
            self._ops["all"] = build_operator(self.grid, r.gnss, r.rec, int(self.ctx.param("operator.num_segments")))
        if which == "all":
            return self._ops["all"]
        return self._ops["all"][np.where(self.rays.is_ro)[0]]

    def save_operator(self, path) -> bool:
        """Write the built operator (if any) for another process of the same hour (parallel extract)."""
        if "all" not in self._ops:
            return False
        import scipy.sparse as sp
        sp.save_npz(path, self._ops["all"].tocsr(), compressed=False)
        return True

    def load_operator(self, path) -> None:
        """Use an operator written by save_operator instead of building it again."""
        import scipy.sparse as sp
        self._ops["all"] = sp.load_npz(path)

    @cached_property
    def centre(self) -> tuple[float, float]:
        roi = self.rays.roi
        return float(roi["roi_center_lat"]), float(roi["roi_center_lon"])

    @cached_property
    def stations(self) -> list[dict]:
        """Validation stations (one per code) within the ROI radius of the centre: [{code, lat, lon, dist_km}]."""
        lat0, lon0 = self.centre
        R = float(self.rays.roi["roi_radius_km"])
        out, seen = [], set()
        for s in self.ctx.shared.station_points():
            if s["code"] in seen:
                continue
            d = float(haversine_km(lat0, lon0, s["lat"], s["lon"]))
            if d <= R:
                seen.add(s["code"])
                out.append(dict(code=s["code"], lat=s["lat"], lon=s["lon"], dist_km=d))
        return out

    def references(self) -> list[dict]:
        """The ROI centre followed by the stations inside the ROI: [{reference, lat, lon}]."""
        lat0, lon0 = self.centre
        return [dict(reference="center", lat=lat0, lon=lon0)] + \
               [dict(reference=s["code"], lat=s["lat"], lon=s["lon"]) for s in self.stations]
