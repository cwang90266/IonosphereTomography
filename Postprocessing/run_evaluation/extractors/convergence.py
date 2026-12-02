"""S6: convergence status per condition and style (plan 8.0c.5). Existing runs do not save the analysis
diagnostics, so the status is recovered from ``<prefix>_style_comparison.png`` (convergence_plot); runs that save
the diagnostics (Phase 7) will be read directly in a later version.

Style order (the plot's slots) follows ``mode_timing.csv`` (written in the run's style loop order); when every
slot holds a bar the order does not matter.
"""
from __future__ import annotations

import pandas as pd

from ..convergence_plot import convergence_from_plot
from .base import Unavailable

NAME = "convergence"
DESCRIPTION = "S6: fraction of batches converged per style (from the style-comparison plot for existing runs)"
LEVEL = "L3"
TIER = "raw"
VERSION = 1
PARAMS = ()
VALIDATION = ()
NEEDS_DECODE = False
COLUMNS = {
    "condition": ("", ""), "style": ("", ""),
    "n_batches": ("", "saved ensemble batches of the style"),
    "converged_rate": ("", "fraction of batches converged (one batch: 0 or 1)"),
    "converged_rate_relative": ("", "for several batches: rate relative to the best style (axis scale unknown)"),
    "bar_height": ("", "measured bar height as a fraction of the axes height (1/1.05 = the largest bar)"),
    "n_bars": ("", "bars found in the panel"),
    "source": ("", "plot (one batch) | plot_relative (several batches)"),
    "style_order": ("", "mode_timing (slot order taken from mode_timing.csv)"),
}


def _styles_in_order(ctx, cond: str) -> list[str]:
    mt = ctx.read_csv("mode_timing.csv")
    if mt is not None and "style" in mt and "condition" in mt:
        s = list(dict.fromkeys(mt.loc[mt["condition"] == cond, "style"].astype(str)))
        if s:
            return s
    return ctx.styles(cond, complete_only=False)


def extract(ctx):
    rows = []
    for cond in ctx.conditions:
        pre = ctx.prefix(cond)
        if pre is None:
            continue
        png = ctx.hour_dir / cond / f"{pre}_style_comparison.png"
        if not png.exists():
            continue
        styles = _styles_in_order(ctx, cond)
        nb = {s: len(list((ctx.hour_dir / cond / f"{pre}_{s}_ensembles").glob("ensemble_batch_*.nc"))) for s in styles}
        n_batches = max(nb.values()) if nb else 0
        for r in convergence_from_plot(png, styles, max(n_batches, 1)):
            rows.append(dict(r, condition=cond, n_batches=nb.get(r["style"], 0), style_order="mode_timing"))
    if not rows:
        raise Unavailable("no *_style_comparison.png (runs before 2026-09-27 have none)")
    return rows
