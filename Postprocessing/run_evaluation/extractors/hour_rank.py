"""H9-H9b: effective rank and degrees of freedom for signal of the noise-scaled observation operator
(plan 8.0b.11-8.0b.15).

Whitened operator: G = R^(-1/2) H_J S with R = diag(sigma_j^2) (one observation error per ray, rebuilt as the
run's assimilation built it, or from a model; ``rank.noise_model``) and S = diag(prior std).

For a region A (the whole grid; the cylinder of radius R_c around the ROI centre or a validation station; or,
for R_c = 0, the single column at the mesh vertex nearest that point) two definitions are computed:

* ``conditional``: s_i = singular values of G_A = G[:, A]. The state outside A is treated as known.
* ``marginal``: s_i = singular values of R_eff^(-1/2) H_J[:, A] S_A with R_eff = R + H_J[:, ~A] S_~A^2 H_J[:, ~A]^T,
  i.e. the state outside A is uncertain with its prior spread and integrated out. Computed through the full
  averaging kernel: with C = I + G G^T, Q_A = G_A^T C^(-1) G_A has eigenvalues q_i = s_i^2 / (1 + s_i^2).

rank = #{s_i >= tau}, DFS = sum s_i^2 / (1 + s_i^2). For the whole grid both definitions coincide.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp

from ..geometry import R_E_KM, chord_inside_sphere_km, haversine_km

NAME = "hour_rank"
DESCRIPTION = ("H9-H9b: effective rank and DFS of the noise-scaled observation operator (whole grid, centre and "
               "station regions and columns; conditional and marginal)")
LEVEL = "L2"
TIER = "raw"
VERSION = 2
PARAMS = ("operator.num_segments", "rank.thresholds", "rank.center_radii_km", "rank.spectrum_rel_floor",
          "rank.noise_model", "rank.noise_sigma_ref_tecu", "rank.noise_path_ref_km", "rank.noise_path_exponent",
          "rank.noise_sigma_min_tecu", "rank.noise_top_alt_km", "rank.marginal_max_rows")
VALIDATION = ("isr", "ionosonde")          # station locations
NEEDS_DECODE = False
METHODS = ("conditional", "marginal")
COLUMNS = {
    "region": ("", "roi (whole grid, H9), center (H9a) or a validation station code (H9b)"),
    "radius_km": ("km", "region radius R_c (empty for roi); 0 = the single column at the nearest mesh vertex"),
    "method": ("", "conditional (state outside the region known) or marginal (integrated out with its prior spread)"),
    "obs_set": ("", "ro or all"),
    "n_rows": ("", "n_J, rays of the set"),
    "n_rows_nonzero": ("", "rays crossing the region"),
    "n_cols": ("", "|A|, grid entries of the region (K x vertices)"),
    "n_cols_active": ("", "entries with nonzero prior spread"),
    "n_vertices": ("", "|V_A|, mesh vertices of the region"),
    "vertex_offset_km": ("km", "column regions: distance from the point to the column's vertex"),
    "disk_in_mesh_frac": ("", "share of the region's disk area inside the mesh (column: 1 if the point is inside)"),
    "noise_model": ("", "rank.noise_model used: run | constant | path_length"),
    "sigma_tecu": ("TECU", "median observation error sigma_j over the set's rays"),
    "sigma_min_tecu": ("TECU", "smallest sigma_j"),
    "sigma_max_tecu": ("TECU", "largest sigma_j"),
    "sigma_source": ("", "where sigma_j came from: run config | registry | folder name | path_length (...) | unknown"),
    "sv1_tecu": ("TECU", "conditional, one sigma for all rays: largest singular value of H_J S"),
    "sv1": ("", "largest noise-scaled singular value"),
    "rank_ge_<t>": ("", "number of noise-scaled singular values >= t (rank.thresholds)"),
    "dfs": ("", "degrees of freedom for signal, sum s^2/(1+s^2)"),
    "n_sv_stored": ("", "singular values stored (>= rank.spectrum_rel_floor x sv1)"),
    "n_sv_below_floor": ("", "singular values below the floor (not resolved, not stored)"),
    "message": ("", ""),
}
TABLES = {
    "hour_spectrum": ("H9 spectra: noise-scaled singular values per region and method", {
        "region": ("", ""), "radius_km": ("km", ""), "method": ("", ""), "obs_set": ("", ""),
        "singular_values": ("", "descending noise-scaled s_i >= the floor (empty when sigma is unknown)"),
        "singular_values_tecu": ("TECU", "conditional with one sigma for all rays (or sigma unknown): singular "
                                         "values of H_J S; else empty"),
    }),
}


# ---- observation error ------------------------------------------------------------------------------
def run_noise_config(hour_dir: Path) -> dict | None:
    """The observation-error settings the run recorded in ``<label>_config.json`` (condition folders):
    {path, obs_sigma, altitude_grid, receiver_sigma_table_path}, or None (runs before 2026-12-10)."""
    for cond in ("no_boost", "boosted"):
        d = hour_dir / cond
        for p in (sorted(d.glob("*_config.json")) if d.is_dir() else []):
            try:
                cfg = json.loads(p.read_text())
            except (OSError, ValueError):
                continue
            if "obs_sigma" in cfg:
                return dict(path=p, obs_sigma=cfg["obs_sigma"], altitude_grid=cfg.get("altitude_grid"),
                            receiver_sigma_table_path=cfg.get("receiver_sigma_table_path"))
    return None


def _file_stamp(path) -> str:
    try:
        st = Path(path).stat()
        return f"{st.st_size}:{st.st_mtime_ns}"
    except (OSError, TypeError):
        return "missing"


def signature_extra(ctx) -> str:
    """Inputs outside the hour folder's files and the parameters that change sigma_j: the registry's (or folder
    name's) sigma, and the run's recorded noise settings with the receiver table's size and time. Appended to
    the input signature, so a change makes H9 stale."""
    sigma, src = ctx.shared.obs_sigma(ctx.run_label)
    cfg = run_noise_config(ctx.hour_dir)
    parts = [repr(sigma), src]
    if cfg:
        parts += [json.dumps(cfg["obs_sigma"]), json.dumps(cfg["altitude_grid"]),
                  str(cfg["receiver_sigma_table_path"]), _file_stamp(cfg["receiver_sigma_table_path"])]
    return hashlib.md5("|".join(parts).encode()).hexdigest()[:12]


def sigma_from_run_config(cfg: dict, rays, grid_alt: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """sigma_j (TECU) per ray as the assimilation builds R (``observation_stream._entries_to_batch``):
    ``obs_sigma`` flat, or a profile on ``altitude_grid`` interpolated at each RO ray's tangent altitude (IGS
    rays and RO rays without a tangent altitude: the profile's mean); then the receiver table, where it covers
    the ray's receiver and tangent altitude."""
    notes = []
    prof = np.asarray(cfg["obs_sigma"], dtype=float)
    n = len(rays.is_ro)
    tan = np.asarray(rays.tangent_saved, dtype=float)
    if prof.ndim == 0:
        sigma = np.full(n, float(prof))
    else:
        alt = np.asarray(cfg["altitude_grid"], dtype=float) if cfg.get("altitude_grid") is not None else grid_alt
        if alt.size != prof.size:
            notes.append(f"obs_sigma profile ({prof.size}) and altitude_grid ({alt.size}) differ in length; "
                         "model heights used")
            alt = grid_alt if grid_alt.size == prof.size else np.linspace(alt.min(), alt.max(), prof.size)
        sigma = np.full(n, float(prof.mean()))
        ok = rays.is_ro & np.isfinite(tan)
        sigma[ok] = np.interp(tan[ok], alt, prof)
    tpath = cfg.get("receiver_sigma_table_path")
    if tpath:
        if not Path(tpath).exists():
            notes.append(f"receiver sigma table not found ({tpath}); its overrides are missing")
        else:
            from observation_preparation.receiver_sigma_table import load_receiver_sigma_table, match_receiver
            table = load_receiver_sigma_table(tpath)
            prof_df = rays.profiles
            for o in np.unique(rays.obs[rays.is_ro]):
                row = prof_df.iloc[int(o)]
                ent = SimpleNamespace(label=row.get("label"), rec_id=row.get("rec_id"), obs_source=row.get("obs_source"))
                rec = match_receiver(ent, table.receivers)
                idx = np.where((rays.obs == o) & rays.is_ro)[0]
                if rec is None or not np.isfinite(tan[idx]).any():
                    continue
                looked = table.lookup(rec, tan[idx])
                sigma[idx] = np.where(np.isnan(looked), sigma[idx], looked)
    return sigma, notes


def path_below_km(rays, top_alt_km) -> np.ndarray:
    """Length (km) of each ray segment below the top height: ``top_alt_km`` (spherical Earth), or, when None,
    the ray's own receiver radius (RO: below the LEO), using the median RO receiver radius for ground
    receivers."""
    r_rec = np.linalg.norm(rays.rec, axis=1)
    if top_alt_km is None:
        leo = r_rec > R_E_KM + 100.0
        default = float(np.median(r_rec[leo])) if leo.any() else R_E_KM + 550.0
        r_top = np.where(leo, r_rec, default)
    else:
        r_top = np.full(len(r_rec), R_E_KM + float(top_alt_km))
    return chord_inside_sphere_km(rays.rec, rays.gnss, r_top)


def ray_sigma(ctx, rays, grid_alt) -> tuple[np.ndarray | None, dict]:
    """(sigma_j per ray in TECU or None, info) for ``rank.noise_model``:

    * run         - as the run's assimilation built R (its ``*_config.json``); runs without one: the registry's
                    (else the folder name's) single sigma
    * constant    - the registry's (else the folder name's) single sigma for every ray
    * path_length - sigma_j = max(sigma_min, sigma_ref (L_j / L_ref)^p), L_j the ray's path length below the top
                    height (``rank.noise_*``); sigma_ref defaults to the run's single sigma
    """
    model = ctx.param("rank.noise_model")
    n = len(rays.is_ro)
    s0, src0 = ctx.shared.obs_sigma(ctx.run_label)
    notes = []
    if model == "run":
        cfg = run_noise_config(ctx.hour_dir)
        if cfg is not None:
            sigma, notes = sigma_from_run_config(cfg, rays, grid_alt)
            src = "run config"
        else:
            sigma, src = (np.full(n, s0) if s0 is not None else None), src0
    elif model == "constant":
        sigma, src = (np.full(n, s0) if s0 is not None else None), src0
    elif model == "path_length":
        ref = ctx.param("rank.noise_sigma_ref_tecu")
        ref, rsrc = (float(ref), "parameter") if ref is not None else (s0, src0)
        if ref is None:
            sigma, src = None, "unknown"
        else:
            L = path_below_km(rays, ctx.param("rank.noise_top_alt_km"))
            p = float(ctx.param("rank.noise_path_exponent"))
            sigma = np.maximum(float(ctx.param("rank.noise_sigma_min_tecu")),
                               ref * (L / float(ctx.param("rank.noise_path_ref_km"))) ** p)
            src = f"path_length (sigma_ref from {rsrc})"
    else:
        raise ValueError(f"rank.noise_model must be run, constant or path_length, not {model!r}")
    if sigma is not None and not (np.all(np.isfinite(sigma)) and np.all(sigma > 0)):
        raise ValueError(f"observation errors must be finite and positive ({src})")
    return sigma, dict(noise_model=model, sigma_source=src, notes=notes)


# ---- spectra ----------------------------------------------------------------------------------------
def spectrum(H, cols: np.ndarray, S: np.ndarray):
    """Singular values (descending) of H[:, cols] diag(S[cols]) via the smaller Gram matrix; also the number
    of nonzero rows."""
    G = H[:, cols] @ sp.diags(S[cols])
    G = sp.csr_matrix(G)
    nzr = np.diff(G.indptr) > 0
    G = G[nzr]
    if G.shape[0] == 0 or G.shape[1] == 0:
        return np.zeros(0), int(nzr.sum())
    M = (G @ G.T) if G.shape[0] <= G.shape[1] else (G.T @ G)
    lam = np.linalg.eigvalsh(M.toarray().astype(np.float64))[::-1]
    return np.sqrt(np.clip(lam, 0.0, None)), int(nzr.sum())


class Marginal:
    """Lower Cholesky factor of C = I + G G^T for the whitened operator G = Hw[:, active] diag(S[active]) of all
    active grid entries; ``spectrum(cols)`` gives the marginal singular values of a region."""

    def __init__(self, Hw, S: np.ndarray, active: np.ndarray):
        self.active = active
        self.G = sp.csc_matrix(Hw[:, active] @ sp.diags(S[active]))
        C = (self.G @ self.G.T).toarray().astype(np.float64)
        C[np.diag_indices_from(C)] += 1.0
        self.L = sla.cholesky(C, lower=True, overwrite_a=True, check_finite=False)

    def spectrum(self, cols: np.ndarray) -> np.ndarray:
        """s_i (descending) with s_i^2 = q_i / (1 - q_i), q_i the eigenvalues of G_A^T C^-1 G_A (the region's
        block of the averaging kernel)."""
        pos = np.searchsorted(self.active, cols)
        if pos.size == 0:
            return np.zeros(0)
        Y = sla.solve_triangular(self.L, self.G[:, pos].toarray(), lower=True, check_finite=False)
        Q = Y.T @ Y
        q = np.clip(np.linalg.eigvalsh(Q)[::-1], 0.0, 1.0 - 1e-15)
        return np.sqrt(q / (1.0 - q))


def reduce(s: np.ndarray, thresholds) -> dict:
    """Ranks, DFS and the largest value of noise-scaled singular values (NaN when there are none)."""
    if not len(s):
        return {**{f"rank_ge_{t:g}": np.nan for t in thresholds}, "dfs": np.nan, "sv1": np.nan}
    out = {f"rank_ge_{t:g}": int(np.sum(s >= t)) for t in thresholds}
    out["dfs"] = float(np.sum(s * s / (1 + s * s)))
    out["sv1"] = float(s[0])
    return out


# ---- regions ----------------------------------------------------------------------------------------
def regions(ctx, geo) -> list[tuple]:
    """[(name, radius_km, vertices, disk_in_mesh_frac, vertex_offset_km)]; radius 0 = nearest-vertex column."""
    grid = geo.grid
    out = [("roi", np.nan, np.arange(grid.V), 1.0, np.nan)]
    for ref in geo.references():
        if ref["reference"] != "center":
            for e in ctx.shared.stations("isr") + ctx.shared.stations("ionosonde"):
                if e["code"] == ref["reference"]:
                    ctx.use_validation(e)
        for Rc in ctx.param("rank.center_radii_km"):
            Rc = float(Rc)
            if Rc == 0:
                d = haversine_km(ref["lat"], ref["lon"], grid.lonlat[:, 1], grid.lonlat[:, 0])
                v = int(np.argmin(d))
                inside = grid.point_weights(ref["lat"], ref["lon"], 1e-9) is not None
                out.append((ref["reference"], 0.0, np.array([v]), float(inside), float(d[v])))
            else:
                out.append((ref["reference"], Rc, grid.vertices_within(ref["lat"], ref["lon"], Rc),
                            grid.disk_coverage(ref["lat"], ref["lon"], Rc), np.nan))
    return out


def extract(ctx):
    geo = ctx.geometry
    grid, rays = geo.grid, geo.rays
    S = geo.prior_std
    K, V = grid.K, grid.V
    floor = float(ctx.param("rank.spectrum_rel_floor"))
    thr = list(ctx.param("rank.thresholds"))
    max_rows = int(ctx.param("rank.marginal_max_rows"))
    sigma_all, info = ray_sigma(ctx, rays, grid.alt)
    sets = {"ro": (geo.operator("ro"), np.where(rays.is_ro)[0])}
    if rays.n_igs:
        sets["all"] = (geo.operator("all"), np.arange(len(rays.is_ro)))
    regs = regions(ctx, geo)
    active_all = np.where(S > 0)[0]

    rows, spectra = [], []
    for j, (H, ray_idx) in sets.items():
        sigma = None if sigma_all is None else sigma_all[ray_idx]
        uniform = sigma is not None and np.ptp(sigma) <= 1e-12 * sigma.max()
        Hw = H if sigma is None else sp.csr_matrix(sp.diags(1.0 / sigma) @ H)
        notes = list(info["notes"])
        if sigma is None:
            notes.append("observation error unknown: ranks need obs_sigma_tecu")
        marg, marg_msg = None, ""
        if sigma is None:
            marg_msg = "marginal needs the observation error"
        elif H.shape[0] > max_rows:
            marg_msg = f"marginal skipped: {H.shape[0]} rays > rank.marginal_max_rows ({max_rows})"
        cache = {}
        for name, Rc, verts, frac, off in regs:
            cols = (np.arange(K)[:, None] * V + verts[None, :]).ravel()
            active = cols[S[cols] > 0]
            base = dict(region=name, radius_km=Rc, obs_set=j, n_rows=H.shape[0], n_cols=int(cols.size),
                        n_cols_active=int(active.size), n_vertices=int(verts.size), vertex_offset_km=off,
                        disk_in_mesh_frac=frac, noise_model=info["noise_model"],
                        sigma_tecu=float(np.median(sigma)) if sigma is not None else np.nan,
                        sigma_min_tecu=float(sigma.min()) if sigma is not None else np.nan,
                        sigma_max_tecu=float(sigma.max()) if sigma is not None else np.nan,
                        sigma_source=info["sigma_source"])
            if verts.size == 0:
                for m in METHODS:
                    rows.append(dict(base, method=m, message="no mesh vertex within the radius"))
                continue
            key = verts.tobytes()
            if key not in cache:
                sv_c, nzr = spectrum(Hw, active, S)
                if name == "roi":                      # nothing outside: marginal = conditional
                    sv_m, mm = sv_c, ""
                elif marg_msg:
                    sv_m, mm = None, marg_msg
                else:
                    if marg is None:
                        marg = Marginal(Hw, S, active_all)
                    sv_m, mm = marg.spectrum(active), ""
                cache[key] = (sv_c, sv_m, nzr, mm)
            sv_c, sv_m, nzr, mm = cache[key]
            for m, sv, msg in (("conditional", sv_c, ""), ("marginal", sv_m, mm)):
                msg = "; ".join([x for x in notes + [msg] if x])
                if sv is None:
                    rows.append(dict(base, method=m, n_rows_nonzero=nzr, message=msg))
                    continue
                keep = sv >= floor * sv[0] if sv.size and sv[0] > 0 else np.zeros(sv.size, dtype=bool)
                kept = sv[keep]
                tecu = None
                if m == "conditional" and (sigma is None or uniform):
                    tecu = kept if sigma is None else kept * float(sigma[0])
                r = dict(base, method=m, n_rows_nonzero=nzr,
                         sv1_tecu=float(tecu[0]) if tecu is not None and tecu.size else np.nan,
                         n_sv_stored=int(keep.sum()), n_sv_below_floor=int((~keep).sum()), message=msg)
                r.update(reduce(kept if sigma is not None else np.zeros(0), thr))
                rows.append(r)
                spectra.append(dict(region=name, radius_km=Rc, method=m, obs_set=j,
                                    singular_values=[float(x) for x in kept.astype(np.float32)] if sigma is not None else [],
                                    singular_values_tecu=[float(x) for x in tecu.astype(np.float32)] if tecu is not None else []))
    if "all" not in sets:                         # no IGS: the 'all' values equal the 'ro' values
        rows += [dict(r, obs_set="all") for r in rows if r["obs_set"] == "ro"]
    return {NAME: rows, "hour_spectrum": spectra}
