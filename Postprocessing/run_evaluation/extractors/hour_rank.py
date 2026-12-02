"""H9-H9b: effective rank and degrees of freedom for signal of the noise-scaled observation operator
(plan 8.0b.11-8.0b.14).

G = H_J S restricted to the columns of a region (the whole grid, or the cylinder of radius R_c around the ROI
centre or a validation station); hat s_i are its singular values (TECU). With one observation error sigma per
run, tilde s_i = hat s_i / sigma, rank = #{tilde s_i >= tau}, DFS = sum tilde s^2 / (1 + tilde s^2).
The spectrum hat s is stored (``hour_spectrum``), so a new sigma or threshold needs no recomputation.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

NAME = "hour_rank"
DESCRIPTION = "H9-H9b: effective rank and DFS of the noise-scaled observation operator (whole grid, centre and station regions)"
LEVEL = "L2"
TIER = "raw"
VERSION = 1
PARAMS = ("operator.num_segments", "rank.thresholds", "rank.center_radii_km", "rank.spectrum_rel_floor")
VALIDATION = ("isr", "ionosonde")          # station locations
NEEDS_DECODE = False
COLUMNS = {
    "region": ("", "roi (whole grid, H9), center (H9a) or a validation station code (H9b)"),
    "radius_km": ("km", "region radius R_c (empty for roi)"),
    "obs_set": ("", "ro or all"),
    "n_rows": ("", "n_J, rays of the set"),
    "n_rows_nonzero": ("", "rays crossing the region"),
    "n_cols": ("", "|A|, grid entries of the region (K x vertices)"),
    "n_cols_active": ("", "entries with nonzero prior spread"),
    "n_vertices": ("", "|V_A|, mesh vertices within R_c"),
    "disk_in_mesh_frac": ("", "share of the region's disk area inside the mesh"),
    "sigma_tecu": ("TECU", "observation error used (registry obs_sigma_tecu, else the folder name)"),
    "sigma_source": ("", "registry | folder name | unknown"),
    "sv1_tecu": ("TECU", "largest singular value of H_J S"),
    "sv1": ("", "largest noise-scaled singular value (sv1_tecu / sigma)"),
    "rank_ge_<t>": ("", "number of noise-scaled singular values >= t (rank.thresholds)"),
    "dfs": ("", "degrees of freedom for signal, sum s^2/(1+s^2)"),
    "n_sv_stored": ("", "singular values stored (>= rank.spectrum_rel_floor x sv1_tecu)"),
    "n_sv_below_floor": ("", "singular values below the floor (not resolved, not stored)"),
    "message": ("", ""),
}
TABLES = {
    "hour_spectrum": ("H9 spectra: singular values of H_J S (TECU), per region", {
        "region": ("", ""), "radius_km": ("km", ""), "obs_set": ("", ""),
        "singular_values_tecu": ("TECU", "descending list of hat s_i >= the floor"),
    }),
}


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


def reduce(sv_tecu: np.ndarray, sigma: float | None, thresholds) -> dict:
    out = {}
    if sigma is None or not len(sv_tecu):
        out.update({f"rank_ge_{t:g}": np.nan for t in thresholds}, dfs=np.nan, sv1=np.nan)
        return out
    s = sv_tecu / sigma
    out.update({f"rank_ge_{t:g}": int(np.sum(s >= t)) for t in thresholds})
    out["dfs"] = float(np.sum(s * s / (1 + s * s)))
    out["sv1"] = float(s[0])
    return out


def extract(ctx):
    geo = ctx.geometry
    grid, rays = geo.grid, geo.rays
    S = geo.prior_std
    K, V = grid.K, grid.V
    sigma, src = ctx.shared.obs_sigma(ctx.run_label)
    floor = float(ctx.param("rank.spectrum_rel_floor"))
    thr = list(ctx.param("rank.thresholds"))
    sets = {"ro": geo.operator("ro")}
    if rays.n_igs:
        sets["all"] = geo.operator("all")

    regions = [("roi", np.nan, np.arange(V), 1.0)]
    for ref in geo.references():
        if ref["reference"] != "center":
            for e in ctx.shared.stations("isr") + ctx.shared.stations("ionosonde"):
                if e["code"] == ref["reference"]:
                    ctx.use_validation(e)
        for Rc in ctx.param("rank.center_radii_km"):
            verts = grid.vertices_within(ref["lat"], ref["lon"], Rc)
            regions.append((ref["reference"], float(Rc), verts, grid.disk_coverage(ref["lat"], ref["lon"], Rc)))

    rows, spectra, cache = [], [], {}
    for j, H in sets.items():
        for name, Rc, verts, frac in regions:
            cols = (np.arange(K)[:, None] * V + verts[None, :]).ravel()
            active = cols[S[cols] > 0]
            base = dict(region=name, radius_km=Rc, obs_set=j, n_rows=H.shape[0], n_cols=int(cols.size),
                        n_cols_active=int(active.size), n_vertices=int(verts.size), disk_in_mesh_frac=frac,
                        sigma_tecu=sigma, sigma_source=src)
            if verts.size == 0:
                rows.append(dict(base, message="no mesh vertex within the radius"))
                continue
            key = (j, verts.tobytes())
            if key not in cache:
                cache[key] = spectrum(H, active, S)
            sv, nzr = cache[key]
            keep = sv >= floor * sv[0] if sv.size else np.zeros(0, dtype=bool)
            r = dict(base, n_rows_nonzero=nzr, sv1_tecu=float(sv[0]) if sv.size else np.nan,
                     n_sv_stored=int(keep.sum()), n_sv_below_floor=int((~keep).sum()),
                     message="" if sigma is not None else "observation error unknown: ranks need obs_sigma_tecu")
            r.update(reduce(sv[keep], sigma, thr))
            rows.append(r)
            spectra.append(dict(region=name, radius_km=Rc, obs_set=j,
                                singular_values_tecu=[float(x) for x in sv[keep].astype(np.float32)]))
    if "all" not in sets:                         # no IGS: the 'all' values equal the 'ro' values
        rows += [dict(r, obs_set="all") for r in rows if r["obs_set"] == "ro"]
    return {NAME: rows, "hour_spectrum": spectra}
