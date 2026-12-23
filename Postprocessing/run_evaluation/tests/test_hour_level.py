"""Milestone M3: hour-level characteristics (H1-H7, H9, context) on a synthetic mesh and synthetic rays."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from Postprocessing.run_evaluation import geometry as G
from Postprocessing.run_evaluation.config import params as P
from Postprocessing.run_evaluation.context import HourContext, Shared
from Postprocessing.run_evaluation.extractors import code_version, context, counts, coverage, hour_rank, ray_geometry

LAT0, LON0 = 42.6195, -71.4917
ALT = np.arange(60.0, 901.0, 60.0)                      # 15 levels


# ---- synthetic inputs ---------------------------------------------------------------------------
def mesh(d=2.5, n=4):
    lats = LAT0 + d * np.arange(-n, n + 1)
    lons = LON0 + d * np.arange(-n, n + 1)
    m = len(lons)
    lonlat = np.array([(lo, la) for la in lats for lo in lons])
    tri = []
    for i in range(len(lats) - 1):
        for j in range(m - 1):
            a, b, c, e = i * m + j, i * m + j + 1, (i + 1) * m + j, (i + 1) * m + j + 1
            tri += [(a, b, e), (a, e, c)]
    return lonlat, np.array(tri)


def write_grid(path, rng):
    import netCDF4
    lonlat, tri = mesh()
    with netCDF4.Dataset(path, "w") as nc:
        nc.createDimension("height", ALT.size)
        nc.createDimension("geo_vertex", len(lonlat))
        nc.createDimension("lat_lon", 2)
        nc.createDimension("mesh_triangle", len(tri))
        nc.createDimension("vertex", 3)
        nc.createDimension("sample", 40)
        nc.setncattr("nSample", 40)
        nc.setncattr("hour_sample_range", 3)
        nc.setncattr("dLat", 2.5)
        nc.createVariable("altitude", "f8", ("height",))[:] = ALT
        nc.createVariable("geolocation", "f8", ("geo_vertex", "lat_lon"))[:] = lonlat
        nc.createVariable("Mesh", "i8", ("mesh_triangle", "vertex"))[:] = tri
        chap = 1e12 * np.exp(-((ALT - 300) / 120.0) ** 2)
        edps = chap[:, None, None] * np.exp(0.3 * rng.standard_normal((ALT.size, len(lonlat), 40)))
        nc.createVariable("EDPs", "f4", ("height", "geo_vertex", "sample"))[:] = edps


def ray(lat, lon, h_tan, az_deg=90.0, leo_alt=550.0, gnss_dist=20000.0):
    """(gnss, rec) ECEF km of a straight ray whose tangent point is (lat, lon, h_tan); LEO at leo_alt."""
    from EDPSamples.edp_samples import _geodetic_to_ecef
    P_ = _geodetic_to_ecef(lat, lon, h_tan * 1000.0) / 1000.0
    la, lo = np.radians(lat), np.radians(lon)
    east = np.array([-np.sin(lo), np.cos(lo), 0.0])
    north = np.array([-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)])
    a = np.radians(az_deg)
    e = np.sin(a) * east + np.cos(a) * north
    e = e - P_ * (e @ P_) / (P_ @ P_)
    e /= np.linalg.norm(e)
    L = np.sqrt((6371.0 + leo_alt) ** 2 - P_ @ P_)
    return P_ - gnss_dist * e, P_ + L * e


def write_obs(path, profiles, roi_radius=2000.0):
    """profiles: list of (label, rec_id, occ_type, [(lat, lon, h_tan), ...])."""
    import netCDF4
    nmax = max(len(p[3]) for p in profiles)
    with netCDF4.Dataset(path, "w") as nc:
        nc.createDimension("obs", len(profiles))
        nc.createDimension("ray", nmax)
        nc.createDimension("xyz", 3)
        for k, v in dict(roi_center_lat=LAT0, roi_center_lon=LON0, roi_radius_km=roi_radius, roi_mode="full_los",
                         roi_fraction_required=0.65).items():
            nc.setncattr(k, v)
        nr = nc.createVariable("n_rays", "i4", ("obs",))
        g = nc.createVariable("gnss_ecef_km", "f8", ("obs", "ray", "xyz"))
        r = nc.createVariable("rec_ecef_km", "f8", ("obs", "ray", "xyz"))
        t = nc.createVariable("tangent_alt_km", "f4", ("obs", "ray"))
        sv = {k: nc.createVariable(k, str, ("obs",)) for k in ("label", "rec_id", "occ_type", "obs_source")}
        for o, (lab, rec_id, occ, rays) in enumerate(profiles):
            nr[o] = len(rays)
            for j, (la, lo, h) in enumerate(rays):
                gg, rr = ray(la, lo, h)
                g[o, j, :], r[o, j, :], t[o, j] = gg, rr, h
            sv["label"][o], sv["rec_id"][o], sv["occ_type"][o], sv["obs_source"][o] = lab, rec_id, occ, "RO_podTc2"


@pytest.fixture
def hour(tmp_path):
    rng = np.random.default_rng(1)
    h = tmp_path / "MIL_test_R2k_Obs5" / "2025-08-27_14001500"
    for c in ("no_boost", "boosted"):
        (h / c).mkdir(parents=True)
    write_grid(h / "edp_samples.nc", rng)
    profiles = [("p_center", "4", "rising", [(LAT0, LON0, z) for z in (150.0, 250.0, 350.0)]),
                ("p_north", "5", "setting", [(LAT0 + 5.0, LON0, z) for z in (80.0, 200.0)]),
                ("p_far", "8", "setting", [(LAT0 - 9.0, LON0 + 9.0, 290.0)])]
    write_obs(h / "accepted_ro_observations.nc", profiles)
    pd.DataFrame([dict(condition=c, n_ro_profiles=3, n_tec_rays=6, elapsed_seconds=600.0, boost_log_space=True,
                       initial_edp_source="fresh_iri2020") for c in ("no_boost", "boosted")]).to_csv(
        h / "hourly_summary.csv", index=False)
    (h / "no_boost" / "apf107.dat").write_text(
        " 25  8 27  5  3  3  9 12  6  7  7  7-11230.3158.3148.1\n")
    return h


def ctx_for(h, registry=None, stations=()):
    sh = Shared(params=P.defaults(), registry=registry or {}, validation={"stations": []})
    sh._datasets["_points"] = list(stations)
    return HourContext(h, sh)


# ---- H2-H3 -----------------------------------------------------------------------------------------
def test_counts(hour):
    (r,) = counts.extract(ctx_for(hour))
    assert r["n_ro_profiles"] == 3 and r["n_tec_ro"] == 6 and r["n_tec_igs"] == 0 and r["summary_consistent"]
    assert json.loads(r["ro_by_rec_id"]) == {"4": 1, "5": 1, "8": 1} and r["n_receivers"] == 3


# ---- H5-H7 -----------------------------------------------------------------------------------------
def test_tangent_points_and_distances(hour):
    out = ray_geometry.extract(ctx_for(hour, stations=[dict(code="XX", lat=LAT0 + 5.0, lon=LON0)]))
    (h,) = out["ray_geometry"]
    assert h["tangent_check_max_abs_km"] < 1e-3                       # recomputed = constructed tangent altitude
    ro = pd.DataFrame(out["ro_geometry"]).set_index("obs_label")
    assert ro.loc["p_center", "lowest_tangent_alt_km"] == pytest.approx(150.0, abs=1e-3)
    assert ro.loc["p_north", "lowest_tangent_alt_km"] == pytest.approx(80.0, abs=1e-3)
    assert h["n_profiles_tangent_le_100km"] == 1 and h["n_profiles_tangent_le_300km"] == 3
    d = pd.DataFrame(out["ro_reference_distance"]).set_index(["obs_label", "reference"])
    assert d.loc[("p_center", "center"), "tangent_distance_km"] == pytest.approx(0.0, abs=1e-3)
    assert d.loc[("p_north", "XX"), "tangent_distance_km"] == pytest.approx(0.0, abs=1e-3)
    assert d.loc[("p_north", "center"), "tangent_distance_km"] == pytest.approx(
        G.haversine_km(LAT0, LON0, LAT0 + 5, LON0), rel=1e-6)
    assert np.isfinite(d.loc[("p_north", "center"), "tangent_distance_F_km"])         # its 200 km ray is in F
    refs = pd.DataFrame(out["ray_geometry_reference"]).set_index("reference")
    assert refs.loc["center", "n_profiles_within_250km"] == 1 and set(refs.index) == {"center", "XX"}


def test_path_fraction_limits(hour):
    rays = G.load_rays(hour)
    big = G.Rays(**{**rays.__dict__, "roi": dict(rays.roi, roi_radius_km=20000.0)})
    assert np.allclose(ray_geometry.path_fractions(big, big.roi, 200, 1e-6), 1.0)
    tiny = G.Rays(**{**rays.__dict__, "roi": dict(rays.roi, roi_radius_km=1.0)})
    rho = ray_geometry.path_fractions(tiny, tiny.roi, 200, 1e-6)
    assert (rho < 0.05).all()


# ---- H4 --------------------------------------------------------------------------------------------
def test_point_weights_vertex_edge_interior(hour):
    grid = G.load_grid(hour / "edp_samples.nc")
    assert len(grid.point_weights(LAT0, LON0, 1e-9)) == 1                         # on a vertex
    assert len(grid.point_weights(LAT0, LON0 + 1.25, 1e-9)) == 2                  # mid-edge (east-west edge)
    assert len(grid.point_weights(LAT0 + 0.4, LON0 + 1.6, 1e-9)) == 3             # inside a triangle
    assert grid.point_weights(LAT0 + 30, LON0, 1e-9) is None                     # outside the mesh


def test_column_coverage_counts():
    grid = G.Grid(path=Path("x"), alt=np.array([100.0, 200.0, 500.0]), lonlat=np.zeros((4, 2)),
                  mesh=np.zeros((1, 3), int), attrs={})
    obs = np.zeros(12, dtype=bool)
    obs[[0 * 4 + 1, 1 * 4 + 2, 2 * 4 + 1]] = True                      # (k=0,v=1), (k=1,v=2), (k=2,v=1)
    n_e, n_o, w_t, w_o = coverage.column_coverage(grid, {1: 0.75, 2: 0.25}, obs)
    assert n_e.tolist() == [2, 2, 2] and n_o.tolist() == [1, 1, 1]
    assert w_o.tolist() == [0.75, 0.25, 0.75] and np.allclose(w_t, 1.0)


def test_coverage_extractor(hour):
    out = coverage.extract(ctx_for(hour))
    df = pd.DataFrame(out["coverage"]).set_index(["reference", "obs_set"])
    r = df.loc[("center", "ro")]
    assert r["n_vertices"] == 1 and r["n_entries"] == ALT.size
    assert 0 < r["coverage_pct"] < 100 and r["coverage_pct"] == pytest.approx(r["weighted_coverage_pct"])
    lv = pd.DataFrame(out["coverage_levels"])
    lv = lv[(lv.reference == "center") & (lv.obs_set == "ro")]
    assert 100 * lv.n_observed.sum() / lv.n_entries.sum() == pytest.approx(r["coverage_pct"])
    # bands recombine: weighted average of band coverages by entries = overall
    m = coverage.band_masks(ALT, [150.0, 450.0])
    tot = sum(r[f"coverage_{b}_pct"] * lv.n_entries[m[b]].sum() for b in m) / lv.n_entries.sum()
    assert tot == pytest.approx(r["coverage_pct"])
    # the rays through the centre column at 150-350 km cover F-band levels there; nothing at 900 km
    assert lv.set_index("alt_km").loc[900.0, "n_observed"] == 0


# ---- H9 --------------------------------------------------------------------------------------------
def test_spectrum_known_singular_values():
    rng = np.random.default_rng(0)
    s_true = np.array([50.0, 12.0, 6.0, 0.5])                        # none exactly on a threshold
    U, _ = np.linalg.qr(rng.standard_normal((6, 4)))
    W, _ = np.linalg.qr(rng.standard_normal((9, 4)))
    H = sp.csr_matrix(U @ np.diag(s_true) @ W.T)
    sv, nzr = hour_rank.spectrum(H, np.arange(9), np.ones(9))
    assert nzr == 6 and np.allclose(sv[:4], s_true, rtol=1e-8) and np.allclose(sv[4:], 0, atol=1e-6)
    sv2, _ = hour_rank.spectrum(H, np.arange(9), np.full(9, 2.0))      # S scales singular values
    assert np.allclose(sv2[:4], 2 * s_true)
    r5 = hour_rank.reduce(sv[:4] / 5.0, [1.0, 2.0])
    assert r5["rank_ge_1"] == 3 and r5["rank_ge_2"] == 2
    assert r5["dfs"] == pytest.approx(sum(x * x / (1 + x * x) for x in s_true / 5.0))
    r10 = hour_rank.reduce(sv[:4] / 10.0, [1.0])                      # doubling sigma halves every s
    assert r10["sv1"] == pytest.approx(r5["sv1"] / 2) and r10["rank_ge_1"] == 2
    sub, _ = hour_rank.spectrum(H, np.arange(5), np.ones(9))          # fewer columns: no larger
    assert (sub[:4] <= sv[:4] + 1e-9).all()


def _marginal_brute(H, S, sigma, A):
    """Singular values of R_eff^-1/2 H_A S_A, R_eff = diag(sigma^2) + H_~A S_~A^2 H_~A^T (dense, direct)."""
    out = np.setdiff1d(np.arange(H.shape[1]), A)
    Reff = np.diag(sigma ** 2) + H[:, out] @ np.diag(S[out] ** 2) @ H[:, out].T
    Li = np.linalg.inv(np.linalg.cholesky(Reff))
    return np.linalg.svd(Li @ H[:, A] @ np.diag(S[A]), compute_uv=False)


def test_marginal_matches_brute_force_and_bounds():
    rng = np.random.default_rng(3)
    M, N = 12, 30
    H = rng.random((M, N)) * (rng.random((M, N)) < 0.4)
    S = rng.uniform(0.5, 3.0, N)
    sigma = rng.uniform(1.0, 4.0, M)                                  # a different error for each ray
    Hw = sp.csr_matrix(H / sigma[:, None])
    mg = hour_rank.Marginal(Hw, S, np.arange(N))
    for A in (np.arange(5), np.array([2, 7, 11, 19, 25, 29]), np.arange(0, N, 2)):
        s_m = mg.spectrum(A)
        k = min(len(A), M)
        assert np.allclose(s_m[:k], _marginal_brute(H, S, sigma, A)[:k], rtol=1e-8, atol=1e-10)
        s_c, _ = hour_rank.spectrum(Hw, A, S)
        assert (s_m[:k] <= s_c[:k] + 1e-10).all()                    # integrating out adds noise
    # the whole grid: marginal = conditional
    s_c, _ = hour_rank.spectrum(Hw, np.arange(N), S)
    assert np.allclose(mg.spectrum(np.arange(N))[:M], s_c[:M], rtol=1e-6)
    # generalised whitening: R^-1/2 H S with R = diag(sigma^2) is the row-scaled operator
    s_g = np.linalg.svd(np.diag(1 / sigma) @ H @ np.diag(S), compute_uv=False)
    assert np.allclose(s_c[:M], s_g, rtol=1e-8)


def test_chord_inside_sphere():
    r = 6371.0 + 550.0
    rt = 6371.0 + 300.0
    L = np.sqrt(r ** 2 - rt ** 2)
    rec = np.array([[rt, L, 0.0]])                                    # tangent point (rt, 0, 0), ray along y
    gnss = np.array([[rt, -20000.0, 0.0]])
    assert G.chord_inside_sphere_km(rec, gnss, r)[0] == pytest.approx(2 * L)
    assert G.chord_inside_sphere_km(rec, gnss, 6000.0)[0] == 0.0     # misses the sphere
    up = np.array([[0.0, 0.0, r]]), np.array([[0.0, 0.0, r + 20000.0]])   # upward from the sphere surface
    assert G.chord_inside_sphere_km(*up, r)[0] == pytest.approx(0.0, abs=1e-9)


def _rows(out, **kw):
    df = pd.DataFrame(out["hour_rank"])
    for k, v in kw.items():
        df = df[df[k] == v]
    return df


def test_hour_rank_extractor(hour):
    out = hour_rank.extract(ctx_for(hour, registry={"MIL_test_R2k_Obs5": {"obs_sigma_tecu": 5.0}}))
    df = pd.DataFrame(out["hour_rank"])
    assert set(df.method) == {"conditional", "marginal"}
    roi = _rows(out, region="roi", obs_set="ro", method="conditional").iloc[0]
    assert roi["sigma_tecu"] == 5.0 and roi["sigma_source"] == "registry" and roi["n_rows"] == 6
    assert roi["noise_model"] == "run"
    assert roi["n_cols"] == ALT.size * 81 and 0 <= roi["rank_ge_1"] <= 6 and roi["dfs"] <= 6
    roim = _rows(out, region="roi", obs_set="ro", method="marginal").iloc[0]
    assert roim["dfs"] == pytest.approx(roi["dfs"]) and roim["rank_ge_1"] == roi["rank_ge_1"]
    for Rc in (0.0, 250.0, 500.0, 1000.0):
        c = _rows(out, region="center", radius_km=Rc, obs_set="ro", method="conditional").iloc[0]
        m = _rows(out, region="center", radius_km=Rc, obs_set="ro", method="marginal").iloc[0]
        assert c["dfs"] <= roi["dfs"] + 1e-9 and c["rank_ge_1"] <= roi["rank_ge_1"]
        assert m["dfs"] <= c["dfs"] + 1e-9 and m["rank_ge_1"] <= c["rank_ge_1"]
    col = _rows(out, region="center", radius_km=0.0, obs_set="ro", method="conditional").iloc[0]
    assert col["n_vertices"] == 1 and col["n_cols"] == ALT.size and col["rank_ge_1"] <= ALT.size
    assert col["vertex_offset_km"] == pytest.approx(0.0, abs=1e-6) and col["disk_in_mesh_frac"] == 1.0
    assert col["n_rows_nonzero"] >= 3                                # the three rays of p_center cross it
    c250 = _rows(out, region="center", radius_km=250.0, method="conditional").iloc[0]
    assert c250["n_vertices"] == 3 and c250["disk_in_mesh_frac"] == pytest.approx(1.0)   # E/W neighbours at 204 km
    assert set(df.obs_set) == {"ro", "all"}                           # 'all' copied when no IGS
    spec = pd.DataFrame(out["hour_spectrum"])
    sr = spec[(spec.region == "roi") & (spec.method == "conditional")].iloc[0]
    s, st = np.array(sr["singular_values"]), np.array(sr["singular_values_tecu"])
    assert st[0] == pytest.approx(roi["sv1_tecu"], rel=1e-6) and (np.diff(st) <= 1e-6).all()
    assert np.allclose(s, st / 5.0, rtol=1e-6) and s[0] == pytest.approx(roi["sv1"], rel=1e-6)
    sm = spec[(spec.region == "center") & (spec.radius_km == 0.0) & (spec.method == "marginal")].iloc[0]
    assert len(sm["singular_values_tecu"]) == 0                       # TECU spectrum only for conditional
    # sigma from the folder name when not registered
    out2 = hour_rank.extract(ctx_for(hour))
    assert pd.DataFrame(out2["hour_rank"]).iloc[0]["sigma_source"] == "folder name"


def test_hour_rank_sigma_unknown(hour):
    h2 = hour.parent.parent / "MIL_test_R2k" / hour.name
    h2.parent.mkdir()
    hour.rename(h2)
    out = hour_rank.extract(ctx_for(h2))
    c = _rows(out, region="roi", method="conditional").iloc[0]
    m = _rows(out, region="center", radius_km=0.0, method="marginal").iloc[0]
    assert np.isnan(c["rank_ge_1"]) and c["sv1_tecu"] > 0 and "unknown" in c["message"]
    assert np.isnan(m["dfs"]) and "marginal needs" in m["message"]


def _config(hour, **kw):
    cfg = dict(label="x", obs_sigma=5.0, altitude_grid=ALT.tolist(), receiver_sigma_table_path=None)
    cfg.update(kw)
    (hour / "no_boost" / "x_config.json").write_text(json.dumps(cfg))


def test_run_noise_matches_assimilation(hour, tmp_path):
    """sigma_j rebuilt from the run's config equals the assimilation's own R (observation_stream)."""
    from Assimilation_Cycle.observation_stream import _resolve_obs_sigma_profile
    from observation_preparation.receiver_sigma_table import load_receiver_sigma_table, sigma_for_entry
    prof = np.linspace(8.0, 3.0, ALT.size)
    table = tmp_path / "rx.csv"
    pd.DataFrame({"alt_min_km": [0.0, 200.0], "alt_max_km": [199.9, 1000.0], "p_center": [2.0, np.nan],
                  "p_north": [np.nan, 9.0]}).to_csv(table, index=False)
    _config(hour, obs_sigma=prof.tolist(), receiver_sigma_table_path=str(table))
    rays = G.load_rays(hour)
    sig, notes = hour_rank.sigma_from_run_config(hour_rank.run_noise_config(hour), rays, ALT)
    assert not notes
    tab = load_receiver_sigma_table(table)
    from types import SimpleNamespace
    exp = []
    for o, row in rays.profiles.iterrows():
        idx = np.where(rays.obs == o)[0]
        ent = SimpleNamespace(obs_type="RO", n_rays=len(idx), tangent_alt_km=rays.tangent_saved[idx],
                              label=row["label"], rec_id=row["rec_id"], obs_source=row["obs_source"])
        exp.append(sigma_for_entry(ent, tab, _resolve_obs_sigma_profile(ent, ALT, prof)))
    assert np.allclose(sig, np.concatenate(exp))
    assert sig[0] == 2.0 and sig[4] == 9.0                            # table: p_center < 200 km, p_north >= 200 km
    assert sig[1] == pytest.approx(np.interp(250.0, ALT, prof))       # blank cell: the profile
    out = hour_rank.extract(ctx_for(hour, registry={"MIL_test_R2k_Obs5": {"obs_sigma_tecu": 5.0}}))
    r = _rows(out, region="roi", method="conditional", obs_set="ro").iloc[0]
    assert r["sigma_source"] == "run config" and r["sigma_min_tecu"] == 2.0 and r["sigma_max_tecu"] == 9.0
    assert np.isnan(r["sv1_tecu"])                                    # no single sigma: no TECU spectrum
    # missing table: profile only, with a message
    _config(hour, obs_sigma=prof.tolist(), receiver_sigma_table_path=str(tmp_path / "gone.csv"))
    out = hour_rank.extract(ctx_for(hour))
    assert "not found" in _rows(out, region="roi", method="conditional").iloc[0]["message"]


def test_noise_models_and_staleness(hour):
    reg = {"MIL_test_R2k_Obs5": {"obs_sigma_tecu": 5.0}}
    ctx = ctx_for(hour, registry=reg)
    rays = G.load_rays(hour)
    # path_length: sigma_j = sigma_ref (L_j / L_ref)^p; below the LEO, L_j = 2 sqrt(r_leo^2 - p_j^2), p_j the
    # ray's closest approach to the Earth's centre
    ctx.shared.params.update({"rank.noise_model": "path_length", "rank.noise_path_ref_km": 4000.0,
                              "rank.noise_path_exponent": 1.0})
    sig, info = hour_rank.ray_sigma(ctx, rays, ALT)
    L = hour_rank.path_below_km(rays, None)
    r_leo = np.linalg.norm(rays.rec, axis=1)
    p = np.linalg.norm(np.cross(rays.rec, rays.gnss), axis=1) / np.linalg.norm(rays.gnss - rays.rec, axis=1)
    assert np.allclose(L, 2 * np.sqrt(r_leo ** 2 - p ** 2))
    assert np.allclose(sig, np.maximum(0.5, 5.0 * L / 4000.0)) and info["sigma_source"].startswith("path_length")
    L700 = hour_rank.path_below_km(rays, 700.0)                       # a fixed top above the LEO: longer paths
    assert (L700 > L).all()
    ctx.shared.params.update({"rank.noise_model": "constant"})
    assert np.allclose(hour_rank.ray_sigma(ctx, rays, ALT)[0], 5.0)
    ctx.shared.params.update({"rank.noise_model": "nonsense"})
    with pytest.raises(ValueError):
        hour_rank.ray_sigma(ctx, rays, ALT)
    # the input signature follows the registry sigma and the run's noise settings
    s1 = ctx_for(hour, registry=reg).signature_for(hour_rank)
    s2 = ctx_for(hour, registry={"MIL_test_R2k_Obs5": {"obs_sigma_tecu": 10.0}}).signature_for(hour_rank)
    _config(hour)
    s3 = ctx_for(hour, registry=reg).signature_for(hour_rank)
    assert len({s1, s2, s3}) == 3
    assert ctx_for(hour, registry=reg).signature_for(counts) == ctx_for(hour).signature_for(counts)


# ---- H1 --------------------------------------------------------------------------------------------
def _hour_files(tree, name, start, minutes):
    h = tree / name
    h.mkdir(parents=True)
    pd.DataFrame([dict(condition="no_boost", elapsed_seconds=minutes * 60.0)]).to_csv(h / "hourly_summary.csv", index=False)
    (h / "accepted_ro_observations.nc").write_bytes(b"")
    t0 = pd.Timestamp(start, tz="UTC").timestamp()
    os.utime(h / "accepted_ro_observations.nc", (t0, t0))
    os.utime(h / "hourly_summary.csv", (t0 + minutes * 60, t0 + minutes * 60))


def test_launch_clustering(tmp_path):
    tree = tmp_path / "RUN"
    _hour_files(tree, "2025-08-27_00000100", "2026-11-29 06:00", 300)   # parallel pool: overlapping hours
    _hour_files(tree, "2025-08-27_01000200", "2026-11-29 06:05", 200)
    _hour_files(tree, "2025-08-27_02000300", "2026-11-29 09:30", 120)   # starts while the first still runs
    _hour_files(tree, "2025-08-27_03000400", "2026-11-30 12:00", 60)    # a re-run a day later
    code_version._LAUNCHES.clear()
    L = code_version.launches(tree, 60.0)
    assert L["launch_index"].tolist() == [0, 0, 0, 1]
    assert (L.loc[L.launch_index == 0, "launch_start"] == pd.Timestamp("2026-11-29 06:00", tz="UTC")).all()
    assert L.loc["2025-08-27_03000400", "launch_n_hours"] == 1


def test_code_version_uses_launch_start(tmp_path, monkeypatch):
    tree = tmp_path / "RUN"
    _hour_files(tree, "2025-08-27_00000100", "2026-11-29 06:00", 300)
    _hour_files(tree, "2025-08-27_02000300", "2026-11-29 09:30", 120)
    code_version._LAUNCHES.clear()
    hist = pd.DataFrame(dict(commit=["a" * 40, "b" * 40], parents=["p", "q " + "d" * 40], subject=["", ""],
                             time=[pd.Timestamp("2026-11-28", tz="UTC"), pd.Timestamp("2026-11-29 08:00", tz="UTC")]))
    monkeypatch.setattr(code_version, "server_history", lambda: hist)
    monkeypatch.setattr(code_version, "is_ancestor", lambda a, b: True)
    monkeypatch.setattr(code_version, "fingerprints", lambda ctx: [])
    (r,) = code_version.extract(ctx_for(tree / "2025-08-27_02000300"))
    assert r["server_commit"] == "a" * 12                    # code loaded at the launch (06:00), before b
    assert r["server_commit_at_hour_start"] == "b" * 12 and r["confidence"] == "ambiguous"
    (r0,) = code_version.extract(ctx_for(tree / "2025-08-27_00000100"))
    assert r0["confidence"] == "fingerprint-only" or r0["server_commit"] == "a" * 12


# ---- context ---------------------------------------------------------------------------------------
def test_solar_and_kp():
    lst, sza = G.solar(pd.Timestamp("2025-03-20 12:00"), 0.0, 0.0)
    assert abs(lst - 12) < 0.2 and sza < 3.0
    _, sza_n = G.solar(pd.Timestamp("2025-03-20 00:00"), 0.0, 0.0)
    assert sza_n > 170
    assert context.kp_from_ap(7) == 2.0 and context.kp_from_ap(8) == 2.0 and context.kp_from_ap(400) == 9.0


def test_context_extractor(hour):
    out = context.extract(ctx_for(hour))
    (r,) = out["context"]
    assert r["f107"] == 230.3 and r["f107_81"] == 158.3 and r["Ap_daily"] == 7 and r["ap_3h"] == 12   # 14:30 UT: 12-15 UT interval
    assert r["nSample"] == 40
    ref = out["context_reference"][0]
    assert ref["light_class"] == "day" and 9 < ref["solar_local_time_h"] < 11
    assert 250 <= ref["prior_hmF2_median_km"] <= 360 and ref["prior_log_std_F_median_dex"] > 0


def test_fast_triangle_finder_matches_original():
    from EDPSamples.edp_samples import find_containing_triangles
    lonlat, tri = mesh()
    rng = np.random.default_rng(3)
    q = np.column_stack([rng.uniform(LON0 - 15, LON0 + 15, 3000), rng.uniform(LAT0 - 15, LAT0 + 15, 3000)])
    q = np.vstack([q, lonlat[:20], (lonlat[:10] + lonlat[1:11]) / 2])     # vertices and edge midpoints too
    t1, b1 = find_containing_triangles(q, lonlat, tri, return_bary=True)
    t2, b2 = G.fast_find_containing_triangles(q, lonlat, tri, return_bary=True)
    assert (t1 == t2).all() and np.array_equal(b1, b2) and (t1 < 0).any() and (t1 >= 0).any()


def test_operator_handoff(hour, tmp_path):
    """Parallel extract: the operator built by an hour's task is saved and loaded by its parts unchanged."""
    a = ctx_for(hour)
    H = a.geometry.operator("all")
    p = tmp_path / "op.npz"
    assert a.geometry.save_operator(p)
    b = ctx_for(hour)
    assert not b.geometry.save_operator(tmp_path / "none.npz")        # nothing built yet
    b.geometry.load_operator(p)
    assert (abs(b.geometry.operator("all") - H)).max() == 0
    assert (b.geometry.operator("ro") != a.geometry.operator("ro")).nnz == 0
