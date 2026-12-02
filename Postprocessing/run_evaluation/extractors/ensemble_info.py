"""S1: state dimension, ensemble size and number of batches per condition and style (plan 8.0c)."""
from __future__ import annotations

import numpy as np

from ._tier_r import products

NAME = "ensemble_info"
DESCRIPTION = "S1: state dimension, ensemble size, number of batches"
LEVEL = "L3"
TIER = "M"
VERSION = 1
PARAMS = ()
VALIDATION = ()
NEEDS_DECODE = False
COLUMNS = {
    "condition": ("", ""), "style": ("", ""),
    "n_state": ("", "dimension of the style's state vector (missing for npz-based products)"),
    "n_members": ("", "ensemble size (missing for npz-based products)"),
    "n_batches": ("", "assimilation batches in the hour"),
    "source": ("", "source of the Tier R product: raw | npz"),
}


def _attr(ds, k):
    v = ds.attrs.get(k)
    return int(v) if v is not None and str(v) not in ("", "nan") else np.nan


def extract(ctx):
    return [dict(condition=c, style=s, n_state=_attr(ds, "n_state"), n_members=_attr(ds, "n_members"),
                 n_batches=_attr(ds, "n_batches"), source=ds.attrs.get("source")) for c, s, ds in products(ctx)]
