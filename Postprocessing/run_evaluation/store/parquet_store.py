"""Append-only Parquet tables (plan Section 3.3).

Layout: ``<store>/tables/<table>/part-*.parquet``. Every write session appends new part files; nothing is
rewritten in place, so an interrupted session never damages earlier results. Each row carries the
bookkeeping columns META. The unit of extraction is one hour folder, keyed by KEY = (run_label, hour):
re-extracting an hour appends a new set of rows, and readers by default keep only the latest extraction of
each key (``latest=True``). Superseded rows stay in the files as history; ``compact`` merges part files but
keeps every row.
"""
from __future__ import annotations

import datetime as dt
import os
from pathlib import Path

import pandas as pd

KEY = ["run_label", "hour"]
META = ["extractor", "extractor_version", "params_hash", "input_signature", "validation_ids", "code_commit",
        "extracted_utc", "session_id", "host", "status", "error"]


class ParquetStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.tables_dir = self.root / "tables"

    # ---- writing -------------------------------------------------------------------------
    def append(self, table: str, rows: list[dict] | pd.DataFrame, session_id: str) -> Path | None:
        df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
        if df.empty:
            return None
        d = self.tables_dir / table
        d.mkdir(parents=True, exist_ok=True)
        n = len(list(d.glob(f"part-{session_id}-*.parquet")))
        path = d / f"part-{session_id}-{n:05d}.parquet"
        tmp = path.with_suffix(".tmp")
        _to_parquet(df, tmp)
        os.replace(tmp, path)               # atomic: a reader never sees a half-written part
        return path

    def compact(self, table: str, session_id: str) -> tuple[int, int]:
        """Merge all part files of a table into one (all rows kept). Returns (files before, rows)."""
        d = self.tables_dir / table
        parts = sorted(d.glob("part-*.parquet"))
        if len(parts) <= 1:
            return len(parts), int(sum(len(pd.read_parquet(p)) for p in parts))
        df = self.read(table, latest=False)
        path = d / f"part-{session_id}-compact.parquet"
        tmp = path.with_suffix(".tmp")
        _to_parquet(df, tmp)
        os.replace(tmp, path)
        for p in parts:
            if p != path:
                p.unlink()
        return len(parts), len(df)

    # ---- reading -------------------------------------------------------------------------
    def tables(self) -> list[str]:
        return sorted(p.name for p in self.tables_dir.iterdir() if p.is_dir()) if self.tables_dir.exists() else []

    def read(self, table: str, latest: bool = True, key: list[str] | None = None) -> pd.DataFrame:
        """All rows of a table; with ``latest`` only the latest extraction of each ``key`` (default KEY;
        validation-level tables use their own key, e.g. ``["station_code"]``)."""
        key = key or KEY
        d = self.tables_dir / table
        parts = sorted(d.glob("part-*.parquet")) if d.exists() else []
        if not parts:
            return pd.DataFrame(columns=key + META)
        df = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
        if latest and len(df):
            last = df.groupby(key)["extracted_utc"].transform("max")
            df = df[df["extracted_utc"] == last].reset_index(drop=True)
        return df

    def done(self, table: str) -> dict[tuple[str, str], dict]:
        """{(run_label, hour): bookkeeping of the latest extraction} for skip decisions."""
        df = self.read(table)
        if df.empty:
            return {}
        first = df.groupby(KEY, sort=False).first()
        cols = ["extractor_version", "input_signature", "status"]
        return {k: {c: (None if pd.isna(r[c]) else str(r[c])) for c in cols} for k, r in first.iterrows()}


def _to_parquet(df: pd.DataFrame, path: Path) -> None:
    out = df.copy()
    for c in out.columns:                   # mixed-type object columns (e.g. str and float) -> strings
        if out[c].dtype == object:
            kinds = {type(v) for v in out[c].dropna()}
            if len(kinds) > 1 and not kinds <= {int, float, bool}:
                out[c] = out[c].map(lambda v: v if v is None or (isinstance(v, float) and pd.isna(v)) else str(v))
    out.to_parquet(path, index=False, engine="pyarrow")


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
