"""Configuration held inside the database (plan Section 4.5).

Kinds: ``params`` (processing parameters), ``registry`` (run configuration), ``validation`` (validation data
list with content hashes). Every version of each kind is kept as an immutable snapshot
``<store>/config/<kind>/<hash>.yaml``, named by the hash of its canonical form; ``<store>/config/<kind>.current``
holds the hash in force; every change adds a row to the ``config_log`` table (kind, hash, previous hash, time,
user, host, reason). The database is therefore self-describing: any stored row can be traced to the exact
configuration that produced it, and a copy of the store carries its configuration with it.
"""
from __future__ import annotations

import getpass
import hashlib
import json
import socket
from pathlib import Path

import pandas as pd
import yaml

from .parquet_store import ParquetStore, utc_now

KINDS = ("params", "registry", "validation")


def canonical_hash(obj) -> str:
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:12]


class ConfigStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.dir = self.root / "config"
        self.log = ParquetStore(self.root)

    def _check(self, kind: str) -> None:
        if kind not in KINDS:
            raise ValueError(f"unknown configuration kind {kind!r}; expected one of {KINDS}")

    def current_hash(self, kind: str) -> str | None:
        self._check(kind)
        p = self.dir / f"{kind}.current"
        return p.read_text().strip() if p.exists() else None

    def get(self, kind: str, h: str | None = None) -> dict | None:
        self._check(kind)
        h = h or self.current_hash(kind)
        if h is None:
            return None
        p = self.dir / kind / f"{h}.yaml"
        if not p.exists():
            raise FileNotFoundError(f"no {kind} snapshot {h}")
        with open(p) as f:
            return yaml.safe_load(f) or {}

    def put(self, kind: str, data: dict, reason: str, session_id: str) -> tuple[str, bool]:
        """Store ``data`` as the current version of ``kind``. Returns (hash, changed). The caller must hold the
        database lock."""
        self._check(kind)
        if not reason or not reason.strip():
            raise ValueError("a reason is required for every configuration change")
        h = canonical_hash(data)
        prev = self.current_hash(kind)
        if h == prev:
            return h, False
        d = self.dir / kind
        d.mkdir(parents=True, exist_ok=True)
        snap = d / f"{h}.yaml"
        if not snap.exists():
            tmp = snap.with_suffix(".tmp")
            with open(tmp, "w") as f:
                yaml.safe_dump(data, f, sort_keys=True)
            tmp.replace(snap)
        cur = self.dir / f"{kind}.current"
        tmp = cur.with_suffix(".tmp")
        tmp.write_text(h + "\n")
        tmp.replace(cur)
        self.log.append("config_log", [dict(
            run_label="", hour="", kind=kind, hash=h, previous_hash=prev or "", reason=reason.strip(),
            user=getpass.getuser(), host=socket.gethostname(), extracted_utc=utc_now(), session_id=session_id,
        )], session_id)
        return h, True

    def history(self, kind: str | None = None) -> pd.DataFrame:
        df = self.log.read("config_log", latest=False)
        if df.empty or kind is None:
            return df
        return df[df["kind"] == kind].sort_values("extracted_utc").reset_index(drop=True)
