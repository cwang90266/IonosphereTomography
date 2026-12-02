"""Run status, observation counts, state size and wall time per (condition, style); no decoding.

Sources: the hour folder's ``hourly_summary.csv`` (one row per condition, including failures and their
message) and ``mode_timing.csv`` (one row per condition x style), plus which output files exist.
"""
import numpy as np

from .base import Unavailable

NAME = "status"
DESCRIPTION = "run status, observation counts, state size and wall time per condition and style (S1 core)"
LEVEL = "L3"
TIER = "raw"
VERSION = 1
PARAMS = ()
VALIDATION = ()
NEEDS_DECODE = False
COLUMNS = {
    "condition": ("", "boosted or no_boost"),
    "style": ("", "parameterization style ('' when a failed condition has no style rows)"),
    "run_status": ("", "status of the condition in hourly_summary.csv (success / failure text)"),
    "message": ("", "failure message from hourly_summary.csv, truncated to 300 characters"),
    "outputs_complete": ("", "True if the style's parameterized file and saved ensemble batches exist"),
    "n_ro_profiles": ("", "RO profiles assimilated (mode_timing.csv, else hourly_summary.csv)"),
    "n_tec_rays": ("", "TEC rays assimilated"),
    "n_state": ("", "state vector dimension (mode_timing.csv)"),
    "assimilation_wall_time_min": ("min", "assimilation wall time of the style"),
    "condition_elapsed_s": ("s", "elapsed time of the whole condition (hourly_summary.csv)"),
    "initial_edp_source": ("", "source of the initial EDP samples"),
    "boost_amplitude": ("", "diagonal boost amplitude recorded by the run for this condition"),
    "boost_log_space": ("", "whether the boost was applied in log space"),
}


def _get(row, name):
    if row is None:
        return None
    v = row.get(name)
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else v


def extract(ctx):
    hs = ctx.read_csv("hourly_summary.csv")
    mt = ctx.read_csv("mode_timing.csv")
    if hs is None and mt is None and not ctx.conditions:
        raise Unavailable("no hourly_summary.csv, mode_timing.csv or condition folders")
    cond_info = {r["condition"]: r for _, r in hs.iterrows()} if hs is not None else {}
    timing = {(r["condition"], r["style"]): r for _, r in mt.iterrows()} if mt is not None else {}
    styles = dict(timing)
    for c in ctx.conditions:
        for s in ctx.styles(c, complete_only=False):
            styles.setdefault((c, s), None)

    rows = []
    for c in sorted(set(cond_info) | {c for c, _ in styles}):
        ci = cond_info.get(c)
        cs = [s for cc, s in styles if cc == c] or [""]
        complete = set(ctx.styles(c, complete_only=True)) if c in ctx.conditions else set()
        for s in sorted(cs):
            t = styles.get((c, s))
            msg = _get(ci, "message")
            rows.append(dict(
                condition=c, style=s,
                run_status=_get(ci, "status"),
                message=None if msg is None else str(msg)[:300],
                outputs_complete=s in complete,
                n_ro_profiles=_get(t, "n_ro_profiles") if t is not None else _get(ci, "n_ro_profiles"),
                n_tec_rays=_get(t, "n_tec_rays") if t is not None else _get(ci, "n_tec_rays"),
                n_state=_get(t, "n_state"),
                assimilation_wall_time_min=_get(t, "assimilation_wall_time_minutes"),
                condition_elapsed_s=_get(ci, "elapsed_seconds"),
                initial_edp_source=_get(ci, "initial_edp_source"),
                boost_amplitude=_get(ci, "boost_amplitude"),
                boost_log_space=_get(ci, "boost_log_space"),
            ))
    return rows
