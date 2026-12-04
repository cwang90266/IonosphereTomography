"""Validation data list (plan Section 6), imported into the database with content hashes.

File format (``validation.yaml``)::

    stations:
      - id: MIL_ISR                  # unique id, used in validation_id = <id>@<hash8>
        type: isr                    # isr | ionosonde
        code: MIL                    # station code (matched to runs by location)
        path: /data/MILISR2025_nonan.nc
        # optional site attributes (used from M2 on):
        isr_calibration: suspect     # ok | suspect
        nmf2_reference: ionosonde    # isr | ionosonde

At import the content hash (sha256) of every file is computed and stored with the entry. At extraction the
files are re-hashed: if a file's content changed, processing stops and asks for a re-import (so a changed
validation file always becomes a recorded configuration change); if only the path changed but the content is
identical, a re-import is still needed but makes no rows stale (the hash, not the path, enters version keys).
M2 adds filled-gate detection, uncertainties and the ISR calibration factor.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import yaml

TYPES = ("isr", "ionosonde")
CALIBRATION = ("ok", "suspect")
NMF2_REFERENCE = ("isr", "ionosonde")


def calibration_of(entry: dict) -> tuple[str, str]:
    """(isr_calibration, nmf2_reference) of an ISR entry; nmf2_reference defaults to 'ionosonde' when the
    calibration is suspect, else 'isr' (plan Section 6)."""
    cal = entry.get("isr_calibration", "ok")
    return cal, entry.get("nmf2_reference") or ("ionosonde" if cal == "suspect" else "isr")


def file_hash(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


TEMPLATE = Path(__file__).with_name("validation_template.yaml")


def load_validation_file(path: str | Path) -> dict:
    if not Path(path).is_file():
        raise ValueError(f"validation list {path} not found. It is written by the operator: copy {TEMPLATE} and "
                         f"set the paths of the ISR and ionosonde files on this machine "
                         f"(Run_Evaluation_Operator_Guide.md, Section 2).")
    with open(path) as f:
        doc = yaml.safe_load(f) or {}
    stations = doc.get("stations")
    if not isinstance(stations, list) or not stations:
        raise ValueError(f"{path}: expected a non-empty 'stations' list")
    ids = set()
    for s in stations:
        for k in ("id", "type", "code", "path"):
            if k not in s:
                raise ValueError(f"{path}: station entry {s} is missing {k!r}")
        if s["type"] not in TYPES:
            raise ValueError(f"{path}: station {s['id']}: type must be one of {TYPES}")
        if s["id"] in ids:
            raise ValueError(f"{path}: duplicate station id {s['id']!r}")
        ids.add(s["id"])
        cal = s.get("isr_calibration", "ok")
        if cal not in CALIBRATION:
            raise ValueError(f"{path}: station {s['id']}: isr_calibration must be one of {CALIBRATION}")
        ref = s.get("nmf2_reference")
        if ref is not None and ref not in NMF2_REFERENCE:
            raise ValueError(f"{path}: station {s['id']}: nmf2_reference must be one of {NMF2_REFERENCE}")
        if not Path(s["path"]).is_file():
            raise FileNotFoundError(f"{path}: station {s['id']}: file not found: {s['path']}")
    return doc


def with_hashes(doc: dict) -> dict:
    missing = [f"  {s['id']}: {s['path']}" for s in doc["stations"] if not Path(s["path"]).is_file()]
    if missing:
        raise ValueError("validation file(s) not found (fix the paths in the validation list):\n" + "\n".join(missing))
    out = {k: v for k, v in doc.items() if k != "stations"}
    out["stations"] = [dict(s, content_hash=file_hash(s["path"])) for s in doc["stations"]]
    return out


def validation_id(entry: dict) -> str:
    return f"{entry['id']}@{entry['content_hash'][:8]}"


def check_files(doc: dict) -> list[str]:
    """Problems with the stored validation list against the files on disk (empty list = all good)."""
    problems = []
    for s in doc.get("stations", []):
        p = Path(s["path"])
        if not p.is_file():
            problems.append(f"{s['id']}: file not found: {p}")
        elif file_hash(p) != s["content_hash"]:
            problems.append(f"{s['id']}: content of {p} changed since import; re-import validation.yaml")
    return problems


def station_coords(doc: dict) -> list[dict]:
    """[{code, type, id, lat, lon}] of the stations in a validation list (read from the files' global
    attributes station_latitude / station_longitude)."""
    import netCDF4
    out = []
    for s in doc.get("stations", []):
        try:
            with netCDF4.Dataset(s["path"]) as nc:
                lat, lon = float(nc.getncattr("station_latitude")), float(nc.getncattr("station_longitude"))
        except (OSError, AttributeError, KeyError, ValueError):
            continue
        out.append(dict(code=s["code"], type=s["type"], id=s["id"], lat=lat, lon=lon))
    return out
