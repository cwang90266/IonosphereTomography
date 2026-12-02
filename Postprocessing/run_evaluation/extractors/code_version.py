"""H1: code version of each hour (plan Section 5.1).

When the hour was computed (file modification times), which commit the server checkout was running then (the
first-parent history of the ``server`` branch), and the lower bound set by output fingerprints
(``config/code_changes.yaml``). Each hour also gets ``has_<change>`` flags for the result-affecting changes.

A driver process keeps the code it loaded at launch, and runs hours in parallel (a pool of workers). The
code version is therefore taken at the **launch** start: the hours of a run are grouped into launches (chains
of overlapping computations, a new launch when an hour starts more than ``h1.launch_gap_min`` after all
earlier hours ended), and the deployed commit is the last first-parent ``server`` commit before the launch
start. If the commit at the hour's own start differs (code merged during the launch), the hour is
``ambiguous``.
"""
from __future__ import annotations

import fnmatch
import json
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .. import _paths
from ..store.config_store import canonical_hash
from .base import Unavailable

CHANGES_PATH = Path(__file__).resolve().parents[1] / "config" / "code_changes.yaml"
SERVER_REFS = ("origin/server", "server")


def _load_changes() -> dict:
    with open(CHANGES_PATH) as f:
        return yaml.safe_load(f) or {}


_CHANGES = _load_changes()
NAME = "code_version"
DESCRIPTION = "H1: computation time of the hour, deployed server commit, fingerprint lower bound, has_<change> flags"
LEVEL = "L2"
TIER = "raw"
VERSION = 1
DEFINITION_HASH = canonical_hash(_CHANGES)     # part of the version key: editing code_changes.yaml re-runs H1
PARAMS = ("h1.launch_gap_min",)
VALIDATION = ()
NEEDS_DECODE = False
COLUMNS = {
    "computed_start_utc": ("UTC", "start of the hour's computation: min(mtime of accepted_ro_observations.nc, end - sum of elapsed_seconds)"),
    "launch_start_utc": ("UTC", "start of the launch (chain of overlapping hour computations) the hour belongs to"),
    "launch_index": ("", "0-based launch number within the run, in time order"),
    "launch_n_hours": ("", "hours computed in that launch"),
    "server_commit_at_hour_start": ("", "deployed commit at the hour's own start"),
    "computed_end_utc": ("UTC", "end of the computation: mtime of hourly_summary.csv"),
    "elapsed_seconds_total": ("s", "sum of elapsed_seconds over the conditions (hourly_summary.csv)"),
    "server_commit": ("", "last first-parent commit of the server branch before the launch start (the code the process loaded)"),
    "server_commit_utc": ("UTC", "commit time of server_commit"),
    "develop_commit": ("", "the develop commit server_commit merged (its second parent), if it is a merge"),
    "server_commit_at_end": ("", "deployed commit at the end of the computation"),
    "deployment_during_hour": ("", "true if the server branch moved between the launch start and the hour's end"),
    "fingerprints_present": ("", "JSON list of the output fingerprints found"),
    "fingerprint_lower_bound": ("", "newest commit among the fingerprints present (the code is at least this new)"),
    "confidence": ("", "time+branch | ambiguous (commit at launch != at hour start) | fingerprint-only | inconsistent (plan 5.1)"),
    "code_changes_hash": ("", "hash of config/code_changes.yaml used"),
}
for _c in _CHANGES.get("changes", []):
    COLUMNS[f"has_{_c['name']}"] = ("", f"the hour's code includes {_c['commit']}: {_c['description']}")


# ---- git (cached per session) ----------------------------------------------------------------------
def _git(*args) -> str:
    return subprocess.run(["git", "-C", str(_paths.REPO), *args], capture_output=True, text=True,
                          timeout=60).stdout.strip()


@lru_cache(maxsize=1)
def server_history() -> pd.DataFrame:
    """First-parent server history: commit, time (UTC), parents, subject; oldest first."""
    for ref in SERVER_REFS:
        out = _git("log", ref, "--first-parent", "--format=%H|%ct|%P|%s")
        if out:
            rows = [ln.split("|", 3) for ln in out.splitlines()]
            df = pd.DataFrame(rows, columns=["commit", "ct", "parents", "subject"])
            df["time"] = pd.to_datetime(df["ct"].astype(int), unit="s", utc=True)
            return df.iloc[::-1].reset_index(drop=True)
    return pd.DataFrame(columns=["commit", "ct", "parents", "subject", "time"])


@lru_cache(maxsize=4096)
def is_ancestor(a: str, b: str) -> bool | None:
    if not a or not b:
        return None
    r = subprocess.run(["git", "-C", str(_paths.REPO), "merge-base", "--is-ancestor", a, b], capture_output=True,
                       timeout=60)
    return {0: True, 1: False}.get(r.returncode)


@lru_cache(maxsize=256)
def commit_time(c: str) -> pd.Timestamp | None:
    out = _git("log", "-1", "--format=%ct", c)
    return pd.Timestamp(int(out), unit="s", tz="UTC") if out else None


def deployed_at(t: pd.Timestamp):
    h = server_history()
    before = h[h["time"] <= t]
    return None if before.empty else before.iloc[-1]


def _mtime(p: Path) -> pd.Timestamp | None:
    return pd.Timestamp(p.stat().st_mtime, unit="s", tz="UTC") if p.exists() else None


def hour_times(hour_dir: Path) -> tuple | None:
    """(start, end, elapsed) of one hour's computation from file times, or None without hourly_summary.csv."""
    hs = hour_dir / "hourly_summary.csv"
    if not hs.exists():
        return None
    t_end = _mtime(hs)
    try:
        elapsed = float(pd.to_numeric(pd.read_csv(hs).get("elapsed_seconds"), errors="coerce").fillna(0).sum())
    except (OSError, ValueError, pd.errors.ParserError):
        elapsed = 0.0
    t_start = t_end - pd.Timedelta(seconds=elapsed)
    t_obs = _mtime(hour_dir / "accepted_ro_observations.nc")
    if t_obs is not None:
        t_start = min(t_start, t_obs)
    return t_start, t_end, elapsed


_LAUNCHES: dict = {}


def launches(tree: Path, gap_min: float) -> pd.DataFrame:
    """Per hour of a run: computation start/end, launch index and launch start (cached per run and session)."""
    key = (str(tree), gap_min)
    if key not in _LAUNCHES:
        from ..context import hour_dirs
        rows = []
        for h in hour_dirs(tree):
            t = hour_times(h)
            if t is not None:
                rows.append(dict(hour=h.name, start=t[0], end=t[1], elapsed=t[2]))
        df = pd.DataFrame(rows).sort_values("start").reset_index(drop=True)
        idx, run_end, launch_start, lid, starts = [], None, None, -1, []
        for _, r in df.iterrows():
            if run_end is None or r["start"] > run_end + pd.Timedelta(minutes=gap_min):
                lid += 1
                launch_start = r["start"]
            idx.append(lid)
            starts.append(launch_start)
            run_end = r["end"] if run_end is None else max(run_end, r["end"])
        df["launch_index"], df["launch_start"] = idx, starts
        df["launch_n_hours"] = df.groupby("launch_index")["hour"].transform("size")
        _LAUNCHES[key] = df.set_index("hour")
    return _LAUNCHES[key]


def fingerprints(ctx) -> list[dict]:
    found = []
    for fp in _CHANGES.get("fingerprints", []):
        if fp["kind"] == "column":
            df = ctx.read_csv(fp["file"])
            if df is not None and fp["column"] in df.columns:
                found.append(fp)
        elif fp["kind"] == "file":
            for c in ctx.conditions:
                if any(fnmatch.fnmatch(p.name, fp["pattern"]) for p in (ctx.hour_dir / c).iterdir()):
                    found.append(fp)
                    break
    return found


def extract(ctx):
    if hour_times(ctx.hour_dir) is None:
        raise Unavailable("hourly_summary.csv not found")
    L = launches(ctx.tree, float(ctx.param("h1.launch_gap_min"))).loc[ctx.hour]
    t_start, t_end, t_launch = L["start"], L["end"], L["launch_start"]
    dep, dep_hour, dep_end = deployed_at(t_launch), deployed_at(t_start), deployed_at(t_end)
    fps = fingerprints(ctx)
    lb = None
    if fps:
        lb = max(fps, key=lambda f: commit_time(f["commit"]) or pd.Timestamp(0, tz="UTC"))["commit"]
    row = dict(computed_start_utc=t_start, computed_end_utc=t_end, elapsed_seconds_total=float(L["elapsed"]),
               launch_start_utc=t_launch, launch_index=int(L["launch_index"]), launch_n_hours=int(L["launch_n_hours"]),
               fingerprints_present=json.dumps([f.get("column") or f.get("pattern") for f in fps]),
               fingerprint_lower_bound=lb, code_changes_hash=DEFINITION_HASH)
    if dep is not None:
        parents = dep["parents"].split()
        row.update(server_commit=dep["commit"][:12], server_commit_utc=dep["time"],
                   develop_commit=parents[1][:12] if len(parents) > 1 else None,
                   server_commit_at_hour_start=dep_hour["commit"][:12],
                   server_commit_at_end=dep_end["commit"][:12],
                   deployment_during_hour=bool(dep_end["commit"] != dep["commit"]))
        ok = all(is_ancestor(f["commit"], dep["commit"]) for f in fps)
        row["confidence"] = ("inconsistent" if not ok else
                             "ambiguous" if dep_hour["commit"] != dep["commit"] else "time+branch")
        ref = dep["commit"]
    else:
        row.update(server_commit=None, deployment_during_hour=None)
        row["confidence"] = "fingerprint-only" if lb else "inconsistent"
        ref = None
    for c in _CHANGES.get("changes", []):
        if ref is not None:
            row[f"has_{c['name']}"] = is_ancestor(c["commit"], ref)
        elif lb is not None:
            row[f"has_{c['name']}"] = True if is_ancestor(c["commit"], lb) else None
        else:
            row[f"has_{c['name']}"] = None
    return [row]
