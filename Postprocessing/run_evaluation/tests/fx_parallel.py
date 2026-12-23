"""Importable test extractors for the parallel driver (worker processes import extractors by module name, so
the monkeypatched fakes of test_engine.py cannot be used there). Selected with fx_parallel.install()."""
from __future__ import annotations

import os
import sys
import types

from Postprocessing.run_evaluation.extractors.base import Unavailable

_COLS = {"condition": ("", ""), "style": ("", ""), "value": ("", ""), "pid": ("", "")}


def _module(name, **attrs):
    m = types.ModuleType(f"{__name__}.{name}")
    m.__dict__.update(NAME=name, DESCRIPTION="test", LEVEL="L3", TIER="raw", VERSION=1, PARAMS=(), VALIDATION=(),
                      NEEDS_DECODE=False, COLUMNS=dict(_COLS), **attrs)
    sys.modules[m.__name__] = m
    return m


def _plain(ctx):
    return [dict(condition=c, style="SPLINE", value=float(len(ctx.hour)), pid=os.getpid()) for c in ctx.conditions]


def _units(ctx):
    return [(c, s) for c in ctx.conditions for s in ("A", "B")]


def _unit(ctx, unit):
    c, s = unit
    if ctx.run_label.endswith("RunB") and s == "B" and os.environ.get("FX_PARALLEL_FAIL"):
        raise ValueError("unit boom")
    return {"fx_parts": [dict(condition=c, style=s, value=1.0, pid=os.getpid())],
            "fx_parts_detail": [dict(condition=c, style=s, value=2.0, pid=os.getpid())]}


def _parts_extract(ctx):
    out = {"fx_parts": [], "fx_parts_detail": []}
    for u in _units(ctx):
        for t, rs in _unit(ctx, u).items():
            out[t] += rs
    return out


def _no_parts_units(ctx):
    return []


def _no_parts_extract(ctx):
    raise Unavailable("no parts")


fx_plain = _module("fx_plain", extract=_plain)
fx_parts = _module("fx_parts", extract=_parts_extract, units=_units, extract_unit=_unit,
                   TABLES={"fx_parts_detail": ("detail", dict(_COLS))})
fx_none = _module("fx_none", extract=_no_parts_extract, units=_no_parts_units)
MODULES = (fx_plain, fx_parts, fx_none)


def install(monkeypatch):
    """Register the test extractors (in this process; workers re-import this module, see _worker_init)."""
    from Postprocessing.run_evaluation.extractors import ALL
    for m in MODULES:
        monkeypatch.setitem(ALL, m.NAME, m)
    return [m.NAME for m in MODULES]
