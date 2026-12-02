"""Helpers for extractors that read Tier R products (Tier M)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import xarray as xr

from .base import Unavailable


def products(ctx):
    """Yield (condition, style, dataset) for every Tier R product of the hour (loaded into memory)."""
    keys = ctx.reduction_keys()
    if not keys:
        raise Unavailable("no Tier R products (run the 'reductions' extractor first)")
    for cond, style, path in keys:
        with xr.open_dataset(path) as ds:
            yield cond, style, ds.load()


def batch_mid_times(ds) -> list[pd.Timestamp]:
    s = json.loads(ds.attrs.get("batch_start", "[]"))
    e = json.loads(ds.attrs.get("batch_end", "[]"))
    return [pd.Timestamp(a) + (pd.Timestamp(b) - pd.Timestamp(a)) / 2 for a, b in zip(s, e)]


def var(ds, name):
    return np.asarray(ds[name].values) if name in ds else None
