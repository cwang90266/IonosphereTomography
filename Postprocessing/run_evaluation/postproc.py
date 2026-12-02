"""The ``postproc/`` subfolder of an hour folder and its manifest (plan Section 4.6.3, milestone M4).

    <hour>/postproc/
        npz/<hour>.npz                          extract_run_diagnostics.py extract (copied in once, phase 0)
        reductions/<condition>_<style>.nc       Tier R products
        manifest.json                           every file: sha256, size, when, by which extractor/version/commit

Files are written atomically (temporary name, then rename) and the manifest is rewritten atomically after
each file, so an interrupted extraction never leaves a manifest pointing at a half-written file.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

MANIFEST = "manifest.json"
FORMAT = "run_evaluation postproc 1"


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def postproc_dir(hour_dir: Path) -> Path:
    return Path(hour_dir) / "postproc"


def load_manifest(hour_dir: Path) -> dict:
    p = postproc_dir(hour_dir) / MANIFEST
    if not p.exists():
        return {"format": FORMAT, "files": {}}
    with open(p) as f:
        return json.load(f)


def _save_manifest(hour_dir: Path, man: dict) -> None:
    d = postproc_dir(hour_dir)
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / (MANIFEST + ".tmp")
    with open(tmp, "w") as f:
        json.dump(man, f, indent=1, sort_keys=True, default=str)
    os.replace(tmp, d / MANIFEST)


def record(hour_dir: Path, rel: str, meta: dict) -> dict:
    """Add/replace the manifest entry of ``postproc/<rel>`` (the file must exist); returns the entry."""
    p = postproc_dir(hour_dir) / rel
    entry = dict(meta, sha256=sha256(p), bytes=p.stat().st_size)
    man = load_manifest(hour_dir)
    man.setdefault("files", {})[rel] = entry
    man["format"] = FORMAT
    _save_manifest(hour_dir, man)
    return entry


def write(hour_dir: Path, rel: str, writer, meta: dict) -> dict:
    """Write ``postproc/<rel>`` with ``writer(tmp_path)`` atomically, then record it in the manifest."""
    p = postproc_dir(hour_dir) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    writer(tmp)
    os.replace(tmp, p)
    return record(hour_dir, rel, meta)


def copy_in(hour_dir: Path, rel: str, source: Path, meta: dict) -> dict:
    """Copy an existing file (e.g. an npz extract) into ``postproc/<rel>`` and record it."""
    return write(hour_dir, rel, lambda tmp: shutil.copy2(source, tmp), meta)


def verify(hour_dir: Path, check_extra: bool = True) -> list[str]:
    """Problems of one hour's postproc/ against its manifest (empty list = complete and unchanged)."""
    d = postproc_dir(hour_dir)
    if not d.exists():
        return ["no postproc/ folder"]
    if not (d / MANIFEST).exists():
        return ["postproc/ has no manifest.json"]
    man = load_manifest(hour_dir)
    problems = []
    for rel, e in sorted(man.get("files", {}).items()):
        p = d / rel
        if not p.exists():
            problems.append(f"missing: {rel}")
        elif p.stat().st_size != e.get("bytes"):
            problems.append(f"size differs: {rel}")
        elif sha256(p) != e.get("sha256"):
            problems.append(f"checksum differs (modified): {rel}")
    if check_extra:
        listed = set(man.get("files", {}))
        for p in sorted(d.rglob("*")):
            if p.is_file() and p.name != MANIFEST and not p.name.endswith(".tmp"):
                rel = p.relative_to(d).as_posix()
                if rel not in listed:
                    problems.append(f"not in manifest: {rel}")
    return problems


def compare_archive(staged_hour: Path, archived_hour: Path) -> list[str]:
    """Problems of an archived copy's postproc/ against the staged manifest."""
    man = load_manifest(staged_hour)
    if not man.get("files"):
        return ["staged hour has no manifest entries"]
    problems = []
    a = postproc_dir(archived_hour)
    for rel, e in sorted(man["files"].items()):
        p = a / rel
        if not p.exists():
            problems.append(f"not archived: {rel}")
        elif p.stat().st_size != e["bytes"] or sha256(p) != e["sha256"]:
            problems.append(f"archived copy differs: {rel}")
    return problems
