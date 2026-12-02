"""Inventory of run folders (plan Section 5, milestone M1).

For every run folder under the given roots: its hour folders, conditions and styles, and the configuration
the run's own files record (read from file headers of a sample hour only — the tree is never walked, so this
is fast on network and Drive mounts). The inventory is stored in the database table ``inventory`` (one row per
run, latest scan wins) and is what ``registry check`` compares the registry against.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .context import CONDITIONS, HOUR_RE, find_run_trees, hour_dirs

PARAM_SUFFIX = "_parameterized.nc"


def _attrs(path: Path) -> dict:
    import netCDF4
    try:
        with netCDF4.Dataset(path) as nc:
            return {k: nc.getncattr(k) for k in nc.ncattrs()}
    except (OSError, RuntimeError):
        return {}


def _plain(v):
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    return v


PREFIX_SITES = {"mil": "MIL", "millstone": "MIL", "tromso": "TRO", "tro": "TRO", "svalbard": "SVL", "svl": "SVL"}


def site_from_prefix(prefix: str | None) -> str | None:
    """Site from the output file prefix (e.g. 'tromso_allstyles_boosted_20250518_2100_2200' -> TRO)."""
    if not prefix:
        return None
    return PREFIX_SITES.get(prefix.split("_")[0].lower())


def styles_in_hour(hour: Path, prefixes: list | None = None) -> dict[str, list[str]]:
    """{condition: [styles with a *_parameterized.nc]} (one directory listing per condition). The output file
    prefix found is appended to ``prefixes`` if given."""
    out = {}
    for c in CONDITIONS:
        d = hour / c
        if not d.is_dir():
            continue
        names = [p.name for p in d.iterdir()]
        pre = next((n[: -len("_edp_samples.nc")] for n in names if n.endswith("_edp_samples.nc")), None)
        if pre is None:
            out[c] = []
            continue
        if prefixes is not None:
            prefixes.append(pre)
        out[c] = sorted(n[len(pre) + 1: -len(PARAM_SUFFIX)] for n in names
                        if n.startswith(pre + "_") and n.endswith(PARAM_SUFFIX))
    return out


def spline_transform(fit_space, alpha) -> str | None:
    if fit_space is None:
        return None
    fs = str(fit_space).lower()
    if fs in ("linear", "lin"):
        return "linear"
    if fs.startswith("log"):
        return "log10"
    if fs.startswith("pow") and alpha is not None:
        a = float(alpha)
        return "pow" + (f"{a:g}".replace(".", "p"))
    return fs


def hour_metadata(hour: Path, deep: bool = False) -> dict:
    """Configuration recorded in one hour folder's files (keys follow the registry schema where possible;
    ``meta.*`` keys are recorded values without a registry counterpart).

    Small files are always read (``accepted_ro_observations.nc``, ``hourly_summary.csv``). The headers of the
    large files (``*_edp_samples.nc``, ``*_parameterized.nc``, about 1 GB each) are read only with ``deep``:
    instant on a local disk, but on network or Drive mounts opening them can download the whole file."""
    m: dict = {}
    a = _attrs(hour / "accepted_ro_observations.nc")
    if a:
        m["roi_center_lat"] = _plain(a.get("roi_center_lat"))
        m["roi_center_lon"] = _plain(a.get("roi_center_lon"))
        m["roi_radius_km"] = _plain(a.get("roi_radius_km"))
        m["ro_los_fraction_required"] = _plain(a.get("roi_fraction_required"))
        m["meta.roi_mode"] = _plain(a.get("roi_mode"))
        m["meta.roi_alt_limit_mode"] = _plain(a.get("roi_alt_limit_mode"))
    hs = hour / "hourly_summary.csv"
    if hs.exists():
        d = pd.read_csv(hs)
        b = d[d["condition"] == "boosted"]
        if len(b):
            r = b.iloc[0]
            if "boost_amplitude" in r and pd.notna(r["boost_amplitude"]):
                m["boost_amplitude"] = float(r["boost_amplitude"])
            if "boost_log_space" in r and pd.notna(r["boost_log_space"]):
                m["boost_log_space"] = bool(r["boost_log_space"])
            for k in ("boost_taper_start_km", "boost_taper_end_km", "boost_taper_floor"):
                if k in r and pd.notna(r[k]):
                    m[f"meta.{k}"] = float(r[k])
        nb = d[d["condition"] == "no_boost"]
        if len(nb) and "boost_amplitude" in nb and pd.notna(nb.iloc[0]["boost_amplitude"]):
            m["meta.no_boost_has_amplitude"] = float(nb.iloc[0]["boost_amplitude"])
    for c in CONDITIONS if deep else ():
        cd = hour / c
        if not cd.is_dir():
            continue
        names = sorted(p.name for p in cd.iterdir())
        edp = next((n for n in names if n.endswith("_edp_samples.nc")), None)
        if edp and "n_ensemble" not in m:
            e = _attrs(cd / edp)
            if e:
                m["n_ensemble"] = _plain(e.get("nSample"))
                hr = _plain(e.get("hour_sample_range"))
                m["iri_sampling_scale"] = None if hr is None else float(hr) / 3.0
                m["meta.grid_dlat_deg"] = _plain(e.get("dLat"))
                m["meta.grid_radius_deg"] = _plain(e.get("radius"))
        spl = next((n for n in names if n.endswith("_SPLINE" + PARAM_SUFFIX)), None)
        if spl and "spline_transform" not in m:
            s = _attrs(cd / spl)
            m["spline_transform"] = spline_transform(s.get("Parameterization_Spline_fit_space"),
                                                     s.get("Parameterization_Spline_alpha"))
            m["meta.spline_grid_file"] = Path(str(s.get("Parameterization_grid_file_path", ""))).name or None
    return {k: v for k, v in m.items() if v is not None}


def scan_run(tree: Path, full: bool = False, deep: bool = False) -> dict:
    hours = [h.name for h in hour_dirs(tree)]
    sample = hours if full else sorted({hours[0], hours[len(hours) // 2], hours[-1]}) if hours else []
    conds, styles, prefixes = set(), set(), []
    for h in sample:
        for c, ss in styles_in_hour(tree / h, prefixes).items():
            conds.add(c)
            styles.update(ss)
    meta, meta_hour = {}, None
    for h in sample:                                   # first sampled hour with recorded configuration
        meta = hour_metadata(tree / h, deep)
        if meta:
            meta_hour = h
            break
    site = site_from_prefix(prefixes[0]) if prefixes else None
    if site:
        meta["meta.site_from_file_prefix"] = site
    return dict(run_label=tree.name, root=str(tree.parent), n_hours=len(hours),
                first_hour=hours[0] if hours else None, last_hour=hours[-1] if hours else None,
                hours=json.dumps(hours), conditions=json.dumps(sorted(conds)), styles=json.dumps(sorted(styles)),
                styles_scanned="all hours" if full else "first, middle, last hour",
                metadata_depth="all files" if deep else "small files only",
                metadata=json.dumps(meta, default=str), metadata_hour=meta_hour)


def scan(roots, full: bool = False, deep: bool = False, log=print) -> pd.DataFrame:
    rows = []
    for t in find_run_trees(roots):
        rows.append(scan_run(t, full, deep))
        r = rows[-1]
        log(f"[inventory] {t.name}: {r['n_hours']} hours, conditions {json.loads(r['conditions'])}, "
            f"styles {json.loads(r['styles'])}")
    return pd.DataFrame(rows)


def decode(df: pd.DataFrame) -> pd.DataFrame:
    """Turn the JSON columns of a stored inventory back into Python objects."""
    out = df.copy()
    for c in ("hours", "conditions", "styles", "metadata"):
        if c in out:
            out[c] = out[c].map(lambda s: json.loads(s) if isinstance(s, str) else ([] if c != "metadata" else {}))
    return out


LABEL_PATTERNS = [
    (re.compile(r"ROI(\d+)kmRadius"), "roi_radius_km", lambda g: float(g)),
    (re.compile(r"(?:^|_)R(\d+)k(?:_|$)"), "roi_radius_km", lambda g: float(g) * 1000),
    (re.compile(r"(\d+)kmHorizontalBoostScale"), "boost_horizontal_scale_km", lambda g: float(g)),
    (re.compile(r"(\d+)TECUObsErr"), "obs_sigma_tecu", lambda g: float(g)),
    (re.compile(r"(?:^|_)Obs(\d+)(?:_|$)"), "obs_sigma_tecu", lambda g: float(g)),
    (re.compile(r"(?:^|_)B?Op(\d+)(?:Boost)?(?:_|$)"), "boost_amplitude", lambda g: float("0." + g)),
    (re.compile(r"(?:^|_)(\d)p(\d+)Boost(?:_|$)"), "boost_amplitude", None),
    (re.compile(r"IRI(?:Tuning)?Scale(\d+)"), "iri_sampling_scale", lambda g: float(g)),
    (re.compile(r"LOSfrac(\d+)p(\d+)"), "ro_los_fraction_required", None),
    (re.compile(r"LOSfrac(?:O|0)p(\d+)"), "ro_los_fraction_required", lambda g: float("0." + g)),
    (re.compile(r"AreaInclusion100"), "ro_los_fraction_required", lambda g=None: 1.0),
    (re.compile(r"PCA(?:dis|Retention)Scale(\d+)"), "pca_retention_scale", lambda g: float(g)),
    (re.compile(r"LinearSpline"), "spline_transform", lambda g=None: "linear"),
    (re.compile(r"Log10Spline"), "spline_transform", lambda g=None: "log10"),
    (re.compile(r"PowerLaw(\d+)p(\d+)Spline"), "spline_transform", None),
    (re.compile(r"PowerLaw(\d+)Spline"), "spline_transform", lambda g: f"pow{g}"),
    (re.compile(r"^(MIL|TRO|SVL)[_a-z]", re.I), "site", lambda g: g.upper()),
    (re.compile(r"^(tromso|millstone)", re.I), "site", lambda g: {"tromso": "TRO", "millstone": "MIL"}[g.lower()]),
]


def label_suggestions(label: str) -> dict:
    """Configuration values suggested by the run folder name (the naming conventions used so far)."""
    out = {}
    for rx, key, conv in LABEL_PATTERNS:
        if key in out:
            continue
        m = rx.search(label)
        if not m:
            continue
        g = m.groups()
        if conv is None:                     # two-group decimal patterns: 0p65 -> 0.65, 1p1 -> pow1p1
            if key == "spline_transform":
                out[key] = f"pow{g[0]}p{g[1]}"
            elif key == "boost_amplitude":
                out[key] = float(f"{g[0]}.{g[1]}")
            else:
                out[key] = float(f"{g[0]}.{g[1]}")
        else:
            out[key] = conv(g[0]) if g else conv()
    return out
