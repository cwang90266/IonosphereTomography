"""Milestone M4: postproc/ manifest, verification, archiving support, Tier R from npz."""
from __future__ import annotations

import shutil

import numpy as np
import pandas as pd
import pytest

from Postprocessing.run_evaluation import engine, postproc
from Postprocessing.run_evaluation import reductions as R

from conftest import make_hour

Q = dict(log=lambda *a, **k: None)


def _write_txt(text):
    return lambda tmp: tmp.write_text(text)


def test_manifest_write_verify_detects_changes(tmp_path):
    h = tmp_path / "RUN" / "2025-08-27_14001500"
    h.mkdir(parents=True)
    e = postproc.write(h, "reductions/no_boost_SPLINE.nc", _write_txt("abc"), dict(extractor="t"))
    assert e["bytes"] == 3 and len(e["sha256"]) == 64
    assert postproc.verify(h) == []
    (postproc.postproc_dir(h) / "reductions" / "no_boost_SPLINE.nc").write_text("abd")          # modified
    assert any("checksum differs" in p for p in postproc.verify(h))
    (postproc.postproc_dir(h) / "stray.txt").write_text("x")
    assert any("not in manifest: stray.txt" in p for p in postproc.verify(h))
    (postproc.postproc_dir(h) / "reductions" / "no_boost_SPLINE.nc").unlink()
    assert any("missing" in p for p in postproc.verify(h))
    assert postproc.verify(tmp_path) == ["no postproc/ folder"]


def test_compare_archive(tmp_path):
    h = tmp_path / "staging" / "RUN" / "2025-08-27_14001500"
    h.mkdir(parents=True)
    postproc.write(h, "reductions/a.nc", _write_txt("data"), {})
    arch = tmp_path / "net" / "RUN" / "2025-08-27_14001500"
    assert postproc.compare_archive(h, arch) == ["not archived: reductions/a.nc"]
    shutil.copytree(postproc.postproc_dir(h), postproc.postproc_dir(arch))
    assert postproc.compare_archive(h, arch) == []
    (postproc.postproc_dir(arch) / "reductions" / "a.nc").write_text("DATA")
    assert postproc.compare_archive(h, arch) == ["archived copy differs: reductions/a.nc"]


def test_to_archive_cycle(tmp_path):
    db = engine.Database.init(tmp_path / "db")
    staging = tmp_path / "staging"
    hours = ["2025-08-27_14001500", "2025-08-27_15001600"]
    for hr in hours:
        make_hour(staging / "RUN_A", hr)
        postproc.write(staging / "RUN_A" / hr, "reductions/x.nc", _write_txt(hr), {})
    rows = [dict(run_label="RUN_A", hour=hr, extractor="reductions", extracted_utc=postproc_time(), session_id="s",
                 host="h", status="ok", error="", path="reductions/x.nc", sha256="-", bytes=1) for hr in hours]
    db.tables.append("postproc_files", rows, "s1")
    ta = engine.to_archive(db)
    assert ta.loc[0, "run_label"] == "RUN_A" and ta.loc[0, "n_hours"] == 2
    # archive one hour only -> verify-archive marks that one, the run stays on the list
    arch = tmp_path / "net"
    shutil.copytree(postproc.postproc_dir(staging / "RUN_A" / hours[0]),
                    postproc.postproc_dir(arch / "RUN_A" / hours[0]))
    res = engine.verify_archive(db, arch, [staging])
    assert res.set_index("hour").loc[hours[0], "ok"] and not res.set_index("hour").loc[hours[1], "ok"]
    assert engine.to_archive(db).loc[0, "n_hours"] == 1
    engine.mark_archived(db, ["RUN_A"], "copied by hand")
    assert engine.to_archive(db).empty
    # writing again puts it back on the list
    db.tables.append("postproc_files", [dict(rows[0], extracted_utc=postproc_time())], "s2")
    assert engine.to_archive(db).loc[0, "n_hours"] == 1


def postproc_time():
    from Postprocessing.run_evaluation.store.parquet_store import utc_now
    import time
    time.sleep(0.002)
    return utc_now()


def test_verify_postproc_over_staging(tmp_path):
    staging = tmp_path / "staging"
    h = make_hour(staging / "RUN_A", "2025-08-27_14001500")
    make_hour(staging / "RUN_A", "2025-08-27_15001600")                  # no postproc: not listed
    postproc.write(h, "reductions/x.nc", _write_txt("1"), {})
    df = engine.verify_postproc([staging])
    assert len(df) == 1 and df.iloc[0]["ok"]


def test_staging_time_warning(tmp_path):
    staging = tmp_path / "staging"
    hs = [make_hour(staging / "RUN_A", f"2025-08-27_{h:02d}00{h + 1:02d}00") for h in range(10, 14)]
    assert engine.staging_time_warnings(hs)                                # just written: looks like a plain copy
    import os
    for i, h in enumerate(hs):
        t = 1.7e9 + 3600 * i
        os.utime(h / "hourly_summary.csv", (t, t))
    assert not engine.staging_time_warnings(hs)


def _npz(path, n_rays=50):
    rng = np.random.default_rng(0)
    alt = np.arange(60.0, 901.0, 10.0)
    d = dict(y=rng.uniform(5, 50, n_rays), tang=rng.uniform(50, 500, n_rays), occ=np.repeat(np.arange(5), 10),
             n_batches=1, window_start="2025-05-18 13:00:00", window_end="2025-05-18 14:00:00",
             batch_start="2025-05-18 13:00:10", batch_end="2025-05-18 13:59:50", obs_sigma=5.0, e_top_km=150.0,
             stations=np.array(["TRO"]), station_lat=np.array([69.58]), station_lon=np.array([19.23]), alt=alt,
             runs=np.array(["no_boost|ANCHOR"]))
    for t in ("f", "a"):
        d[f"no_boost|ANCHOR|Y{t}"] = rng.uniform(5, 50, n_rays)
        d[f"no_boost|ANCHOR|YE{t}"] = rng.uniform(0, 2, n_rays)
        for s in ("mean", "std", "logstd"):
            d[f"no_boost|ANCHOR|TRO|{t}{s}"] = rng.uniform(1e10, 1e12, alt.size)
    np.savez_compressed(path, **d)
    return d


def test_build_npz_and_compare(tmp_path):
    d = _npz(tmp_path / "h.npz")
    ds = R.build_npz(tmp_path / "h.npz", "no_boost", "ANCHOR")
    assert ds.attrs["source"] == "npz" and "ray spread" in ds.attrs["unavailable"]
    assert np.array_equal(ds["Y_final"].values, d["no_boost|ANCHOR|Ya"])
    assert np.array_equal(ds["ref_f_mean"].sel(reference="TRO").values[0], d["no_boost|ANCHOR|TRO|fmean"])
    c = R.compare(ds, ds)
    assert c["Y_prior"] == 0 and c["ref_a_mean"] == 0
    ds2 = ds.copy(deep=True)
    ds2["Y_final"] = ds2["Y_final"] * (1 + 1e-6)
    assert R.compare(ds2, ds)["Y_final"] == pytest.approx(1e-6, rel=1e-3)
    p = tmp_path / "out.nc"
    R.write_dataset(ds, p)
    import xarray as xr
    with xr.open_dataset(p) as back:
        assert np.allclose(back["Y_prior"], ds["Y_prior"])
    with pytest.raises(Exception):
        R.build_npz(tmp_path / "h.npz", "boosted", "ANCHOR")


def test_ray_batches():
    class _R:
        pass
    r = _R()
    r.gnss = np.zeros((6, 3))
    r.obs = np.array([0, 0, 1, 1, 2, 2])
    epoch = (pd.to_datetime(["2025-01-01 13:05", "2025-01-01 13:25", "2025-01-01 13:50"])
             - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)   # unit-independent (pandas 3: not ns)
    r.profiles = pd.DataFrame(dict(date_epoch_s=np.asarray(epoch, dtype=np.int64)))
    metas = [dict(batch_start_time="2025-01-01 13:00", batch_end_time="2025-01-01 13:30"),
             dict(batch_start_time="2025-01-01 13:30:01", batch_end_time="2025-01-01 14:00")]
    assert R.ray_batches(r, metas).tolist() == [0, 0, 0, 0, 1, 1]
    assert R.ray_batches(r, metas[:1]).tolist() == [0] * 6


def test_profile_stats():
    prof = np.array([[1e11, 2e11, 3e11], [1e10, 1e10, 1e10]])
    s = R.profile_stats(prof, [50])
    assert s["mean"][0] == 2e11 and s["std"][1] == 0 and s["q"][0, 0] == 2e11 and s["logstd"][1] == 0
