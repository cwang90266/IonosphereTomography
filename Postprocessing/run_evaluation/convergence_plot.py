"""S6 recovery for existing runs: read the convergence rate per style from ``<prefix>_style_comparison.png``
(plan 8.0c.5).

The lower-right panel of ``Assimilation_Cycle.output.plot_style_comparison_summary`` is a matplotlib bar chart of
gamma_s = fraction of batches converged, one bar per style (colour C0 = (31, 119, 180), width 0.8, y autoscaled to
[0, 1.05 max gamma]). The reader finds that panel's axes frame, measures each C0 bar, and assigns bars to the
category slots x_i = (i + 0.4 + 0.05 w) / (1.1 w), w = S - 0.2, as fractions of the axes width.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

C0 = np.array([31, 119, 180])


def _frame(dark: np.ndarray) -> tuple[int, int, int, int] | None:
    """(top, bottom, left, right) pixel rows/columns of the axes spines in a quadrant (boolean dark mask)."""
    h, w = dark.shape
    cols = np.where(dark.sum(axis=0) > 0.5 * h * 0.5)[0]
    rows = np.where(dark.sum(axis=1) > 0.5 * w * 0.5)[0]
    if cols.size < 2 or rows.size < 2:
        return None
    return int(rows.min()), int(rows.max()), int(cols.min()), int(cols.max())


def read_bars(path: str | Path, n_styles: int, tol: int = 12) -> dict:
    """{'heights': [h per slot, 0 if no bar], 'frame': (top, bottom, left, right), 'n_bars': k}; heights are
    fractions of the axes height (bar top to the bottom spine)."""
    from PIL import Image
    im = np.asarray(Image.open(path).convert("RGB")).astype(int)
    H, W, _ = im.shape
    q = im[H // 2:, W // 2:]                                        # lower-right panel
    dark = (q < 80).all(axis=-1)
    fr = _frame(dark)
    if fr is None:
        raise ValueError(f"{path}: axes frame of the convergence panel not found")
    top, bot, left, right = fr
    inner = q[top + 2:bot - 1, left + 2:right - 1]
    blue = (np.abs(inner - C0) <= tol).all(axis=-1)
    colmask = blue.any(axis=0)
    bars, start = [], None
    for x in range(colmask.size + 1):
        on = x < colmask.size and colmask[x]
        if on and start is None:
            start = x
        elif not on and start is not None:
            if x - start >= 3:
                bars.append((start, x - 1))
            start = None
    axes_h = (bot - top)
    axes_w = (right - left)
    w = n_styles - 0.2
    centres = [(i + 0.4 + 0.05 * w) / (1.1 * w) for i in range(n_styles)]
    heights = [0.0] * n_styles
    for a, b in bars:
        c = ((a + b) / 2 + 2) / axes_w
        i = int(np.argmin([abs(c - x) for x in centres]))
        ys = np.where(blue[:, a:b + 1].any(axis=1))[0]
        heights[i] = float(((bot - 1) - (top + 2 + ys.min())) / axes_h)
    return dict(heights=heights, frame=fr, n_bars=len(bars))


def convergence_from_plot(path, styles: list[str], n_batches: int) -> list[dict]:
    """Per style: converged (one batch: 1 if its slot has a bar), the bar height and the source label."""
    r = read_bars(path, len(styles))
    out = []
    hmax = max(r["heights"]) if r["heights"] else 0.0
    for s, h in zip(styles, r["heights"]):
        row = dict(style=s, bar_height=h, n_bars=r["n_bars"])
        if n_batches == 1:
            row.update(converged_rate=1.0 if h > 0 else 0.0, source="plot")
        else:                                         # fractional rates: only relative to the largest
            row.update(converged_rate_relative=h / hmax if hmax > 0 else 0.0, converged_rate=np.nan,
                       source="plot_relative")
        out.append(row)
    return out
