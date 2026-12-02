"""Tier R products (plan Section 4.2, milestone M4): compact reductions per (hour, condition, style), from which
most metrics are computed later without the raw run outputs.

One NetCDF file per (condition, style), ``postproc/reductions/<condition>_<style>.nc``:

* ``ref_*`` (batch, reference, height): forecast and analysis ensemble mean, std, std of log10 Ne and the
  quantiles ``reductions.quantiles`` at each reference point (the ROI centre and every validation station
  inside the ROI), for every assimilation batch. Batch 0's forecast is the decoded prior; batch i's forecast is
  batch i-1's analysis (the assimilation's own convention).
* ray variables (ray): observed TEC ``y``, its batch, ensemble-mean predicted TEC of the prior and of the final
  analysis (``Y_prior``/``Y_final``, the npz convention: every ray against the final analysis), of the ray's own
  batch forecast and analysis (``Y_f``/``Y_a``), their ensemble spread (prior, final), and the part from levels
  below the E-band top (``YE_prior``/``YE_final``).
* ``tp_*`` (profile, height): prior and final mean and std of log10 Ne at each RO profile's TEC-maximum tangent
  point (``extra_lat/lon_tecmax_tangent``).
* ``grid_*`` (height, geo): prior and final ensemble mean and std of log10 Ne on the model grid.
* ray metadata (version 2): ``ray_tangent_km`` (saved tangent altitude; NaN for IGS) and, per observation
  (profile or IGS arc, dimension ``obs``), ``obs_label``, ``obs_tec_type`` and ``obs_is_ro``; the mean-state
  prediction ``Ymean_state_prior``/``Ymean_state_final`` (H applied to the decoded ensemble-mean state, the run's
  own internal diagnostic); attributes ``n_state``, ``n_members``.
* version 3: ``impact`` (batch, impact_point, entry, height), the per-entry impact profiles at each query point the
  run wrote (``<prefix>_<STYLE>/impact_vectors/<point>/batchNNNN_data.nc``; S10), with ``impact_entry`` labels and
  ``impact_point_code`` (the validation station code matched by station name); member-level S13 statistics per
  grid column for prior and final (``s13_{prior,final}_{nonfinite,nonpositive,extreme}`` counts over heights x
  members; version 4: the non-positive count leaves out the bottom level when ``s13.skip_bottom_level``, ``..._p999``, and ``..._npeaks_members`` (sampled member, geo), the log10 peak count of up to
  ``s13.members`` members); vertex coordinates ``geo_lat``/``geo_lon``.

Conventions follow ``Run_Scoring/extract_run_diagnostics.py`` (std with ddof 0; log std of max(Ne, 1)), so
products from npz extracts and from raw outputs are comparable. A product built from an npz extract has only the
variables the npz holds (ISR stations, Y_prior/Y_final/YE_*, mean/std/log-std); the rest are absent and listed in
the attribute ``unavailable``.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

UNAVAILABLE_FROM_NPZ = ["ref quantiles", "ROI-centre and ionosonde references", "per-batch forecast/analysis",
                        "Y_f/Y_a", "ray spread", "mean-state prediction", "tangent-point profiles", "grid fields",
                        "n_state", "n_members"]


# ---- interpolation to a point (as Assimilation_Cycle.output._interpolate_field_at_latlon) -----------------
def point_operator(grid, lat: float, lon: float) -> tuple[list[int], list[float], str]:
    """(vertices, weights, how): barycentric weights of the containing triangle, or the nearest vertex when
    the point is outside the mesh (the assimilation's own fallback)."""
    from EDPSamples.edp_samples import find_containing_triangles
    tri, bary = find_containing_triangles(np.array([[lon, lat]]), grid.lonlat, grid.mesh, return_bary=True)
    if tri[0] >= 0:
        return [int(v) for v in grid.mesh[tri[0]]], [float(w) for w in bary[0]], "barycentric"
    from scipy.spatial import cKDTree
    _, near = cKDTree(grid.lonlat).query([[lon, lat]])
    return [int(near[0])], [1.0], "nearest vertex (outside mesh)"


def column(field: np.ndarray, op) -> np.ndarray:
    verts, w, _ = op
    return sum(wi * field[:, v, ...] for v, wi in zip(verts, w))


def profile_stats(prof: np.ndarray, quantiles) -> dict[str, np.ndarray]:
    """prof (K, members) -> mean, std, logstd (K,) and quantiles (Q, K)."""
    return dict(mean=prof.mean(axis=-1), std=prof.std(axis=-1),
                logstd=np.log10(np.clip(prof, 1.0, None)).std(axis=-1),
                q=np.percentile(prof, quantiles, axis=-1))


# ---- raw outputs -------------------------------------------------------------------------------------------
def batch_files(ctx, condition: str, style: str) -> list[Path]:
    pre = ctx.prefix(condition)
    return sorted((ctx.hour_dir / condition / f"{pre}_{style}_ensembles").glob("ensemble_batch_*.nc"))


def ray_batches(rays, metas: list[dict]) -> np.ndarray:
    """Batch index of every ray: the batch whose [start, end] holds its profile's epoch (one batch: all 0)."""
    n = len(rays.gnss)
    if len(metas) <= 1:
        return np.zeros(n, dtype=int)
    t = pd.to_datetime(rays.profiles.get("date_epoch_s", pd.Series(np.nan, index=rays.profiles.index)),
                       unit="s", errors="coerce")
    out = np.full(n, -1, dtype=int)
    for b, m in enumerate(metas):
        s, e = pd.Timestamp(m.get("batch_start_time")), pd.Timestamp(m.get("batch_end_time"))
        prof_in = np.where((t >= s) & (t <= e))[0]
        out[np.isin(rays.obs, prof_in)] = b
    return out


def build_raw(ctx, condition: str, style: str) -> xr.Dataset:
    from Assimilation_Cycle.ensemble_io import load_ensemble_netcdf
    from Ensemble_Kalman_Engine import EnsembleState
    from Ensemble_Kalman_Engine.observation_operator import GenericObservationOperator
    from Parameterization import Parameterized_EDPSamples

    geo = ctx.geometry
    grid, rays = geo.grid, geo.rays
    H = geo.operator("all")
    quant = list(ctx.param("reductions.quantiles"))
    e_top = float(ctx.param("bands.edges_km")[0])
    pre = ctx.prefix(condition)
    pes = Parameterized_EDPSamples.fromNetCDF(ctx.hour_dir / condition / f"{pre}_{style}_parameterized.nc")
    alt = np.asarray(pes.EDPSamples.altitude, dtype=float)
    K, V = alt.size, pes.EDPSamples.edps.shape[1]
    if (K, V) != (grid.K, grid.V) or not np.allclose(alt, grid.alt):
        raise ValueError(f"grid of {style} ({K}x{V}) differs from the hour's edp_samples.nc ({grid.K}x{grid.V})")
    prior = EnsembleState.from_parameterized_edp_samples(pes)
    n_state, n_members = int(prior.X.shape[0]), int(prior.X.shape[1])
    op = GenericObservationOperator(parameterization=pes.Parameterization, H_grid=np.zeros((0, K * V)),
                                    param_shape=prior.param_shape, n_height=K, n_geo=V, altitude=alt)
    del pes
    files = batch_files(ctx, condition, style)
    if not files:
        from .extractors.base import Unavailable
        raise Unavailable(f"no saved ensemble batches for {condition}/{style}")
    refs = geo.references()
    ref_ops = [point_operator(grid, r["lat"], r["lon"]) for r in refs]
    tp = rays.profiles[rays.profiles["source"] == "RO"]
    tp_ops = [point_operator(grid, la, lo) if np.isfinite(la) and np.isfinite(lo) else None
              for la, lo in zip(tp.get("extra_lat_tecmax_tangent", np.full(len(tp), np.nan)),
                                tp.get("extra_lon_tecmax_tangent", np.full(len(tp), np.nan)))]
    e_mask = np.repeat(alt < e_top, V)

    metas, nb = [], len(files)
    shape_ref = (nb, len(refs), K)
    R = {f"{t}_{s}": np.full(shape_ref, np.nan) for t in ("f", "a") for s in ("mean", "std", "logstd")}
    RQ = {t: np.full((nb, len(refs), len(quant), K), np.nan) for t in ("f", "a")}
    Yf, Ya = np.full(H.shape[0], np.nan), np.full(H.shape[0], np.nan)
    out = {}

    s13p = (float(ctx.param("s13.extreme_ne")), float(ctx.param("s13.waviness_prominence")), int(ctx.param("s13.members")))
    k_np = 1 if ctx.param("s13.skip_bottom_level") else 0               # the bottom level may be 0 by construction

    def s13_members(D, name):
        ext, prom, nm = s13p
        fin = np.isfinite(D)
        out[f"s13_{name}_nonfinite"] = (~fin).sum(axis=(0, 2)).astype(np.int32)
        out[f"s13_{name}_nonpositive"] = (fin[k_np:] & (D[k_np:] <= 0)).sum(axis=(0, 2)).astype(np.int32)
        out[f"s13_{name}_extreme"] = (fin & (D > ext)).sum(axis=(0, 2)).astype(np.int32)
        out[f"s13_{name}_p999"] = np.nanpercentile(np.where(fin, D, np.nan).transpose(1, 0, 2).reshape(V, -1), 99.9, axis=1)
        pick = np.random.default_rng(0).choice(D.shape[-1], size=min(nm, D.shape[-1]), replace=False)
        out[f"s13_{name}_npeaks_members"] = np.stack([count_peaks(D[:, :, m], prom) for m in pick]).astype(np.int8)

    def summarise(D, tag, b):
        for i, o in enumerate(ref_ops):
            st = profile_stats(column(D, o), quant)
            R[f"{tag}_mean"][b, i], R[f"{tag}_std"][b, i], R[f"{tag}_logstd"][b, i] = st["mean"], st["std"], st["logstd"]
            RQ[tag][b, i] = st["q"]

    def mean_state(ens, name):
        from Ensemble_Kalman_Engine.ensemble_state import unflatten_to_param_shape
        xm = ens.X.mean(axis=1)
        Dm = np.asarray(op.decode(unflatten_to_param_shape(xm, prior.param_shape)), dtype=float).reshape(-1)
        out[f"Ymean_state_{name}"] = H @ Dm

    def full_products(D, name):
        s13_members(D, name)
        Dm = D.mean(axis=-1)
        flat = Dm.reshape(-1)
        out[f"Y_{name}"] = H @ flat
        out[f"YE_{name}"] = H[:, e_mask] @ flat[e_mask]
        Ym = H @ D.reshape(K * V, -1)                                      # (rays, members)
        out[f"Ystd_{name}"] = Ym.std(axis=-1)
        out[f"grid_{name}_mean"] = Dm
        out[f"grid_{name}_logstd"] = np.log10(np.clip(D, 1.0, None)).std(axis=-1)
        tm = np.full((len(tp_ops), K), np.nan)
        ts = np.full((len(tp_ops), K), np.nan)
        for j, o in enumerate(tp_ops):
            if o is not None:
                c = column(D, o)
                tm[j], ts[j] = c.mean(axis=-1), np.log10(np.clip(c, 1.0, None)).std(axis=-1)
        out[f"tp_{name}_mean"], out[f"tp_{name}_logstd"] = tm, ts

    D_prev = op.decode(prior.to_param_shape())                             # (K, V, members)
    full_products(D_prev, "prior")
    mean_state(prior, "prior")
    for b, f in enumerate(files):                                          # forecast(b) = analysis(b-1)
        ens, meta = load_ensemble_netcdf(f)
        metas.append(meta)
        D_a = op.decode(ens.to_param_shape())
        summarise(D_prev, "f", b)
        summarise(D_a, "a", b)
        if b == nb - 1:
            full_products(D_a, "final")
            mean_state(ens, "final")
        D_prev = D_a
        del ens
    rb = ray_batches(rays, metas)
    # own-batch forecast/analysis predictions (the ray-batch map needs every batch's window): a second pass
    # is needed only for multi-batch hours
    if nb == 1:
        Yf[:], Ya[:] = out["Y_prior"], out["Y_final"]
    else:
        D_prev = op.decode(prior.to_param_shape())
        for b, f in enumerate(files):
            ens, _ = load_ensemble_netcdf(f)
            D_a = op.decode(ens.to_param_shape())
            rows = np.where(rb == b)[0]
            if rows.size:
                Yf[rows] = H[rows] @ D_prev.mean(axis=-1).reshape(-1)
                Ya[rows] = H[rows] @ D_a.mean(axis=-1).reshape(-1)
            D_prev = D_a
    del D_prev

    y = observed_tec(ctx)
    imp, imp_entries, imp_points, imp_codes = impact_profiles(ctx, condition, style, nb, K)
    ds = xr.Dataset(
        {**{f"ref_{k}": (("batch", "reference", "height"), v) for k, v in R.items()},
         "ref_f_quantile": (("batch", "reference", "quantile", "height"), RQ["f"]),
         "ref_a_quantile": (("batch", "reference", "quantile", "height"), RQ["a"]),
         "y": (("ray",), y), "ray_batch": (("ray",), rb), "ray_obs": (("ray",), rays.obs),
         "ray_is_ro": (("ray",), rays.is_ro.astype(np.int8)),
         "Y_f": (("ray",), Yf), "Y_a": (("ray",), Ya),
         **{k: (("ray",), out[k]) for k in ("Y_prior", "Y_final", "YE_prior", "YE_final", "Ystd_prior", "Ystd_final",
                                             "Ymean_state_prior", "Ymean_state_final")},
         "ray_tangent_km": (("ray",), rays.tangent_saved),
         **obs_vars(rays.profiles),
         **{k: (("profile", "height"), out[k]) for k in ("tp_prior_mean", "tp_prior_logstd", "tp_final_mean", "tp_final_logstd")},
         **{k: (("height", "geo"), out[k].astype(np.float32)) for k in ("grid_prior_mean", "grid_prior_logstd",
                                                                          "grid_final_mean", "grid_final_logstd")},
         **{f"s13_{n}_{k}": (("geo",), out[f"s13_{n}_{k}"]) for n in ("prior", "final")
            for k in ("nonfinite", "nonpositive", "extreme", "p999")},
         **{f"s13_{n}_npeaks_members": (("s13_member", "geo"), out[f"s13_{n}_npeaks_members"]) for n in ("prior", "final")},
         "impact": (("batch", "impact_point", "entry", "height"), imp)},
        coords=dict(height=alt, reference=[r["reference"] for r in refs], quantile=np.asarray(quant, dtype=float),
                    batch=np.arange(nb), ref_lat=("reference", [r["lat"] for r in refs]),
                    ref_lon=("reference", [r["lon"] for r in refs]),
                    ref_interpolation=("reference", [o[2] for o in ref_ops]),
                    profile_label=("profile", [str(x) for x in tp.get("label", pd.Series(range(len(tp))))]),
                    geo_lat=("geo", grid.lonlat[:, 1]), geo_lon=("geo", grid.lonlat[:, 0]),
                    impact_entry=("entry", imp_entries), impact_point=imp_points,
                    impact_point_code=("impact_point", imp_codes)),
        attrs=dict(source="raw", n_batches=nb, e_top_km=e_top, n_state=n_state, n_members=n_members,
                   param_shape=json.dumps(list(prior.param_shape)), s13_extreme_ne=s13p[0],
                   s13_waviness_prominence=s13p[1], s13_skip_bottom_level=int(k_np),
                   batch_start=json.dumps([str(m.get("batch_start_time")) for m in metas]),
                   batch_end=json.dumps([str(m.get("batch_end_time")) for m in metas]),
                   unavailable="[]"))
    return ds


def count_peaks(N: np.ndarray, prominence: float) -> np.ndarray:
    """Number of local maxima of log10 max(N, 1e6) per column (K, V) with prominence >= ``prominence`` dex,
    counting maxima at the top or bottom level (Run_Scoring/extract_run_diagnostics.count_peaks)."""
    from scipy.signal import find_peaks
    L = np.log10(np.clip(np.nan_to_num(N, nan=1e6), 1e6, None))
    floor = L.min() - 1.0
    return np.array([len(find_peaks(np.r_[floor, c, floor], prominence=prominence)[0]) for c in L.T])


def station_names(ctx) -> dict[str, str]:
    """{station_name attribute: code} of the validation files (impact-vector folders are named after it)."""
    import netCDF4
    out = {}
    for s in ctx.shared.validation.get("stations", []):
        try:
            with netCDF4.Dataset(s["path"]) as nc:
                out[str(nc.getncattr("station_name"))] = s["code"]
        except (OSError, AttributeError):
            continue
    return out


def impact_profiles(ctx, condition: str, style: str, nb: int, K: int):
    """Impact profiles of every RO/IGS entry at each query point (S10 input); empty arrays when the run wrote
    none (runs before 2026-11-05)."""
    import netCDF4
    root = ctx.hour_dir / condition / f"{ctx.prefix(condition)}_{style}" / "impact_vectors"
    points = sorted(p for p in root.iterdir() if p.is_dir()) if root.exists() else []
    names = station_names(ctx) if points else {}
    entries, data = None, {}
    for pi, pdir in enumerate(points):
        for b in range(nb):
            f = pdir / f"batch{b:04d}_data.nc"
            if not f.exists():
                continue
            with netCDF4.Dataset(f) as nc:
                nc.set_auto_mask(False)
                e = [str(x) for x in nc["entry"][:]]
                if entries is None:
                    entries = e
                if e == entries and nc["impact"].shape[1] == K:
                    data[(b, pi)] = np.asarray(nc["impact"][:], dtype=float)
    entries = entries or []
    arr = np.full((nb, len(points), len(entries), K), np.nan)
    for (b, pi), v in data.items():
        arr[b, pi] = v
    return arr, np.array(entries, dtype=object), [p.name for p in points], [names.get(p.name, "") for p in points]


def obs_vars(profiles) -> dict:
    """Per-observation metadata (dimension ``obs``; ``ray_obs`` indexes it)."""
    n = len(profiles)
    get = lambda k, d: [str(x) for x in profiles[k]] if k in profiles else [d] * n  # noqa: E731
    return {"obs_label": (("obs",), np.array(get("label", ""), dtype=object)),
            "obs_tec_type": (("obs",), np.array(get("tec_type", "absolute"), dtype=object)),
            "obs_is_ro": (("obs",), (profiles["source"] == "RO").to_numpy().astype(np.int8))}


def observed_tec(ctx) -> np.ndarray:
    """Observed TEC of every assimilated ray, in the order of geometry.Rays (RO, then IGS)."""
    import netCDF4
    from .geometry import igs_file
    vals = []
    for p in (ctx.hour_dir / "accepted_ro_observations.nc", igs_file(ctx.hour_dir)):
        if p is None or not Path(p).exists():
            continue
        with netCDF4.Dataset(p) as nc:
            nc.set_auto_mask(False)
            n = np.asarray(nc["n_rays"][:], dtype=int)
            t = np.asarray(nc["tec"][:], dtype=float)
        vals += [t[o, :n[o]] for o in range(len(n))]
    return np.concatenate(vals) if vals else np.zeros(0)


# ---- npz extracts ------------------------------------------------------------------------------------------
def npz_runs(npz_path: Path) -> list[str]:
    with np.load(npz_path, allow_pickle=True) as d:
        return [str(r) for r in d["runs"]]


def build_npz(npz_path: Path, condition: str, style: str, profiles=None) -> xr.Dataset:
    """A Tier R product from an extract_run_diagnostics.py npz (prior = forecast, final analysis). ``profiles``
    (geometry.Rays.profiles of the hour, when the accepted-observation file is present) supplies the
    observation labels and TEC types; the npz has only an occultation index."""
    with np.load(npz_path, allow_pickle=True) as d:
        key = f"{condition}|{style}"
        if f"{key}|Yf" not in d.files:
            from .extractors.base import Unavailable
            raise Unavailable(f"npz has no {key}")
        alt = np.asarray(d["alt"], dtype=float)
        st = [str(s) for s in d["stations"]]
        R = {}
        for t in ("f", "a"):
            for s in ("mean", "std", "logstd"):
                R[f"{t}_{s}"] = np.stack([d[f"{key}|{c}|{t}{s}"] for c in st])[None]       # (1, refs, K)
        ds = xr.Dataset(
            {**{f"ref_{k}": (("batch", "reference", "height"), v) for k, v in R.items()},
             "y": (("ray",), np.asarray(d["y"], dtype=float)), "ray_obs": (("ray",), np.asarray(d["occ"], dtype=int)),
             "ray_batch": (("ray",), np.zeros(len(d["y"]), dtype=int)),
             "Y_prior": (("ray",), d[f"{key}|Yf"]), "Y_final": (("ray",), d[f"{key}|Ya"]),
             "YE_prior": (("ray",), d[f"{key}|YEf"]), "YE_final": (("ray",), d[f"{key}|YEa"]),
             "ray_tangent_km": (("ray",), np.asarray(d["tang"], dtype=float)),
             **(obs_vars(profiles) if profiles is not None and len(profiles) == int(np.max(d["occ"])) + 1 else
                {"obs_label": (("obs",), np.array([f"occ{i}" for i in range(int(np.max(d["occ"])) + 1)], dtype=object)),
                 "obs_tec_type": (("obs",), np.array(["absolute"] * (int(np.max(d["occ"])) + 1), dtype=object)),
                 "obs_is_ro": (("obs",), np.ones(int(np.max(d["occ"])) + 1, dtype=np.int8))})},
            coords=dict(height=alt, reference=st, batch=[0], ref_lat=("reference", np.asarray(d["station_lat"], float)),
                        ref_lon=("reference", np.asarray(d["station_lon"], float))),
            attrs=dict(source="npz", n_batches=int(d["n_batches"]), e_top_km=float(d["e_top_km"]),
                       batch_start=json.dumps([str(d["batch_start"])]), batch_end=json.dumps([str(d["batch_end"])]),
                       unavailable=json.dumps(UNAVAILABLE_FROM_NPZ)))
    return ds


def write_dataset(ds: xr.Dataset, path: Path) -> None:
    enc = {v: {"zlib": True, "complevel": 4} for v in ds.data_vars if ds[v].dtype.kind in "fiu"}
    ds.to_netcdf(path, engine="netcdf4", encoding=enc, format="NETCDF4")


# ---- comparisons (verification, plan Section 10) ------------------------------------------------------------
def compare(a: xr.Dataset, b: xr.Dataset) -> dict:
    """Max relative differences of the variables two products share (e.g. raw vs npz)."""
    out = {}
    if a.sizes.get("ray") == b.sizes.get("ray") and np.allclose(a["y"], b["y"], rtol=1e-6, atol=1e-6):
        for v in ("Y_prior", "Y_final", "YE_prior", "YE_final"):
            if v in a and v in b:
                x, y = np.asarray(a[v]), np.asarray(b[v])
                out[v] = float(np.nanmax(np.abs(x - y) / np.maximum(np.abs(y), 1e-6)))
    else:
        out["rays"] = "ray sets or order differ"
    common = sorted(set(map(str, a["reference"].values)) & set(map(str, b["reference"].values)))
    for v in ("ref_f_mean", "ref_a_mean", "ref_f_logstd", "ref_a_logstd"):
        if v in a and v in b and common:
            bi = -1 if v.startswith("ref_a") else 0           # prior = first forecast, final = last analysis
            x = a[v].isel(batch=bi).sel(reference=common).values
            y = b[v].isel(batch=bi).sel(reference=common).values
            out[v] = float(np.nanmax(np.abs(x - y) / np.maximum(np.abs(y), 1e-30)))
    return out


def dual_isr_qc(ds: xr.Dataset, dual: pd.DataFrame, isr_by_code: dict, window_mid, condition: str,
                style: str) -> float | None:
    """Max relative difference between |final analysis mean at the station, log-interpolated to the ISR gates,
    minus the ISR profile nearest the window middle| and the run's own dual_isr_errors.csv (as the npz QC)."""
    worst = None
    alt = ds["height"].values
    for code, isr in isr_by_code.items():
        if code not in set(map(str, ds["reference"].values)):
            continue
        d = dual[(dual["style"] == style) & (dual["condition"] == condition) & (dual["station"] == code)]
        if d.empty:
            continue
        d = d.sort_values("altitude_km")
        j = int(np.argmin(np.abs(isr.time - window_mid)))
        log_a = np.log10(np.clip(ds["ref_a_mean"].isel(batch=-1).sel(reference=code).values, 1.0, None))
        model = 10.0 ** np.interp(isr.altitude, alt, log_a, left=np.nan, right=np.nan)
        err = np.abs(model - isr.density[:, j])
        stored = d["analysis_error_m3"].to_numpy()
        if stored.size != err.size:
            continue
        v = float(np.nanmax(np.abs(err - stored) / stored))
        worst = v if worst is None else max(worst, v)
    return worst
