"""Tier R: writes ``postproc/reductions/<condition>_<style>.nc`` for every condition and style of the hour, records
it in ``postproc/manifest.json`` and mirrors it in the database (plan Sections 4.2, 4.6.3; milestone M4).

Source, in order of preference: the raw run outputs (saved ensemble batches, decoded) and, where they are gone,
the npz extract in ``postproc/npz/<hour>.npz``. Where both exist the two products are compared (plan Section
10), and where the run has ``dual_isr_errors.csv`` the final analysis at each ISR is checked against it.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from .. import postproc
from .. import reductions as R
from .base import Unavailable

NAME = "reductions"
DESCRIPTION = "Tier R products per condition and style (postproc/reductions/*.nc): source, size, checks"
LEVEL = "L3"
TIER = "R"
VERSION = 4                                # 2: ray tangent, obs metadata, mean-state TEC, sizes; 3: impacts, S13 stats;
                                           # 4: non-positive count without the bottom level
PARAMS = ("operator.num_segments", "bands.edges_km", "reductions.quantiles", "s13.extreme_ne",
          "s13.waviness_prominence", "s13.members", "s13.skip_bottom_level")
VALIDATION = ("isr", "ionosonde")          # station locations (references) and the dual_isr_errors check
NEEDS_DECODE = True
COLUMNS = {
    "condition": ("", "boosted or no_boost"),
    "style": ("", "parameterization style"),
    "source": ("", "raw (decoded ensembles) | npz (extract_run_diagnostics.py extract)"),
    "n_batches": ("", "assimilation batches of the hour"),
    "n_rays": ("", "rays in the product"),
    "references": ("", "JSON list of the reference points (centre, stations)"),
    "file": ("", "postproc/ path of the product"),
    "sha256": ("", "checksum of the product file"),
    "bytes": ("", "size of the product file"),
    "mirrored": ("", "true if copied to the database's reductions/ mirror"),
    "qc_dual_isr_max_rel": ("", "max relative difference of the final-analysis ISR error vs dual_isr_errors.csv"),
    "qc_npz": ("", "JSON {variable: max relative difference} raw vs npz product, where both exist"),
    "unavailable": ("", "JSON list of the products the source could not provide"),
}
TABLES = {
    "postproc_files": ("Files written to postproc/ (for the 'to archive' list)", {
        "path": ("", "path below postproc/"), "sha256": ("", ""), "bytes": ("", ""),
    }),
}


def _npz(ctx) -> Path | None:
    p = postproc.postproc_dir(ctx.hour_dir) / "npz" / f"{ctx.hour}.npz"
    return p if p.exists() else None


def _isr_by_code(ctx) -> dict:
    out = {}
    refs = {r["reference"] for r in ctx.geometry.references()}
    for e in ctx.shared.stations("isr"):
        if e["code"] in refs:
            out[e["code"]] = ctx.shared.dataset(e)
            ctx.use_validation(e)
    return out


def extract(ctx):
    npz = _npz(ctx)
    pairs = [(c, s) for c in ctx.conditions for s in ctx.styles(c, complete_only=False)]
    if npz is not None:
        pairs += [tuple(r.split("|", 1)) for r in R.npz_runs(npz) if tuple(r.split("|", 1)) not in pairs]
    if not pairs:
        raise Unavailable("no styles and no npz extract")
    for r in ctx.geometry.references():                       # stations used as reference points
        for e in ctx.shared.stations("isr") + ctx.shared.stations("ionosonde"):
            if e["code"] == r["reference"]:
                ctx.use_validation(e)
    dual_p = ctx.hour_dir / "dual_isr_errors.csv"
    dual = None
    if dual_p.exists() and dual_p.stat().st_size > 5:
        import pandas as pd
        dual = pd.read_csv(dual_p)
    start, end = ctx.window
    mid = start + (end - start) / 2
    isrs = _isr_by_code(ctx) if dual is not None else {}
    meta = dict(extractor=NAME, extractor_version=ctx.shared.versions.get(NAME, str(VERSION)),
                code_commit=ctx.shared.code_commit, params_hash=ctx.shared.params_hash)
    rows, files = [], []
    for cond, style in pairs:
        has_raw = bool(R.batch_files(ctx, cond, style)) if cond in ctx.conditions and ctx.prefix(cond) else False
        if has_raw:
            ds, src = R.build_raw(ctx, cond, style), "raw"
        elif npz is not None:
            prof = None
            try:
                prof = ctx.geometry.rays.profiles
            except Exception:                   # no accepted_ro_observations.nc: npz labels only
                pass
            ds, src = R.build_npz(npz, cond, style, prof), "npz"
        else:
            rows.append(dict(condition=cond, style=style, source="none", unavailable=json.dumps(["all: no ensembles, no npz"])))
            continue
        rel = f"reductions/{cond}_{style}.nc"
        ds.attrs.update(run_label=ctx.run_label, hour=ctx.hour, condition=cond, style=style, **{k: str(v) for k, v in meta.items()})
        entry = postproc.write(ctx.hour_dir, rel, lambda tmp: R.write_dataset(ds, tmp), dict(meta, source=src))
        files.append(dict(path=rel, sha256=entry["sha256"], bytes=entry["bytes"]))
        mirrored = False
        if ctx.shared.store_root is not None:
            m = Path(ctx.shared.store_root) / "reductions" / ctx.run_label / ctx.hour / f"{cond}_{style}.nc"
            m.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(postproc.postproc_dir(ctx.hour_dir) / rel, m)
            mirrored = True
        qc_npz = {}
        if src == "raw" and npz is not None and f"{cond}|{style}" in R.npz_runs(npz):
            qc_npz = R.compare(ds, R.build_npz(npz, cond, style, ctx.geometry.rays.profiles))
        qc_dual = R.dual_isr_qc(ds, dual, isrs, mid, cond, style) if dual is not None else None
        rows.append(dict(condition=cond, style=style, source=src, n_batches=int(ds.attrs["n_batches"]),
                         n_rays=int(ds.sizes.get("ray", 0)), references=json.dumps(list(map(str, ds["reference"].values))),
                         file=rel, sha256=entry["sha256"], bytes=entry["bytes"], mirrored=mirrored,
                         qc_dual_isr_max_rel=qc_dual, qc_npz=json.dumps(qc_npz), unavailable=ds.attrs["unavailable"]))
        del ds
    return {NAME: rows, "postproc_files": files}
