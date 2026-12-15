"""Database operations: init/open, plan, extract, report, table, compact (plan Sections 4 and 4.6)."""
from __future__ import annotations

import datetime as dt
import os
import socket
import subprocess
import time
import traceback
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import pandas as pd

from . import _paths  # noqa: F401
from .config import params as P
from .config.registry import config_table, effective_config
from .config.validation import check_files
from .context import HourContext, Shared, find_run_trees, hour_dirs
from .extractors import ALL
from .extractors.base import Unavailable, check_module, version_key
from .store import KEY, META, ConfigStore, ParquetStore, StoreLock
from .store.parquet_store import utc_now

FORMAT = "run_evaluation_db 1"
MARKER = "DATABASE"
L3_KEYS = ["condition", "style", "batch_index"]


# ---- provenance ------------------------------------------------------------------------------
def new_session_id() -> str:
    return (f"{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%S}-{socket.gethostname().split('.')[0]}-"
            f"{os.getpid()}")


def code_commit() -> str:
    repo = _paths.REPO
    try:
        head = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short=12", "HEAD"], capture_output=True,
                              text=True, timeout=20).stdout.strip()
        # dirty: modified tracked files anywhere, or untracked files inside this package (new extractors)
        tracked = subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
                                 capture_output=True, text=True, timeout=60).stdout.strip()
        own = subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=all", "--",
                              str(Path(__file__).resolve().parent)],
                             capture_output=True, text=True, timeout=60).stdout.strip()
        return (head or "unknown") + ("-dirty" if tracked or own else "")
    except (OSError, subprocess.SubprocessError):
        return "unknown"


# ---- database --------------------------------------------------------------------------------
class NotADatabase(RuntimeError):
    pass


@dataclass
class Database:
    root: Path

    @classmethod
    def init(cls, root, reason: str = "initial defaults") -> "Database":
        root = Path(root)
        if (root / MARKER).exists():
            raise FileExistsError(f"{root} is already a database")
        if root.exists() and any(root.iterdir()):
            raise FileExistsError(f"{root} exists and is not empty; choose a new folder")
        root.mkdir(parents=True, exist_ok=True)
        (root / MARKER).write_text(FORMAT + "\n")
        db = cls(root)
        with db.lock("init"):
            db.config.put("params", P.defaults(), reason, db.session_id)
        return db

    @classmethod
    def open(cls, root) -> "Database":
        root = Path(root)
        if not (root / MARKER).exists():
            raise NotADatabase(f"{root} is not a run evaluation database (run `init` first)")
        return cls(root)

    @cached_property
    def session_id(self) -> str:
        return new_session_id()

    @cached_property
    def tables(self) -> ParquetStore:
        return ParquetStore(self.root)

    @cached_property
    def config(self) -> ConfigStore:
        return ConfigStore(self.root)

    def lock(self, command: str, break_stale: bool = False) -> StoreLock:
        return StoreLock(self.root, command, break_stale)

    # current configuration
    @property
    def params(self) -> dict:
        return P.validate(self.config.get("params") or {})

    @property
    def params_hash(self) -> str:
        return self.config.current_hash("params")

    @property
    def registry(self) -> dict:
        return self.config.get("registry") or {}

    @property
    def validation(self) -> dict:
        return self.config.get("validation") or {}


def extractor_modules(names=None) -> list:
    schema = P.load_schema()
    # on-demand extractors (e.g. s11b) run only when named explicitly
    mods = [ALL[n] for n in names] if names else [m for m in ALL.values() if not getattr(m, "ON_DEMAND", False)]
    for m in mods:
        check_module(m, schema)
    tier = {"raw": 0, "R": 1, "M": 2}
    # Tier M reads Tier R products, so raw and R run first; within a tier, cheap extractors first
    return sorted(mods, key=lambda m: (tier[m.TIER], m.NEEDS_DECODE))


# ---- what needs to be done -------------------------------------------------------------------
def decide(prev: dict | None, version: str, signature: str, force=False, retry_failed=False) -> str:
    """Action for one (hour, extractor): 'compute:<reason>' or 'skip:<reason>'."""
    if force:
        return "compute:forced"
    if prev is None:
        return "compute:new"
    if prev["extractor_version"] != version:
        return "compute:stale-version"
    if prev["input_signature"] != signature:
        return "compute:stale-input"
    if prev["status"] == "error":
        return "compute:retry-failed" if retry_failed else "skip:failed"
    if prev["status"] == "unavailable":
        return "skip:unavailable"
    return "skip:done"


def _staged(roots, runs=None, hours=None) -> list[Path]:
    trees = find_run_trees(roots)
    if runs:
        trees = [t for t in trees if t.name in runs]
    return [h for t in trees for h in hour_dirs(t, hours)]


def plan(db: Database, roots, extractors=None, runs=None, hours=None, force=False, retry_failed=False) -> pd.DataFrame:
    params, validation = db.params, db.validation
    mods = extractor_modules(extractors)
    versions = {m.NAME: version_key(m, params, validation) for m in mods}
    done = {m.NAME: db.tables.done(m.NAME) for m in mods}
    shared = Shared(params=params, registry=db.registry)     # registry: part of some input signatures
    rows = []
    for h in _staged(roots, runs, hours):
        ctx = HourContext(h, shared)
        for m in mods:
            act = decide(done[m.NAME].get((ctx.run_label, ctx.hour)), versions[m.NAME], ctx.signature_for(m),
                         force, retry_failed)
            rows.append(dict(run_label=ctx.run_label, hour=ctx.hour, extractor=m.NAME, action=act))
    return pd.DataFrame(rows, columns=["run_label", "hour", "extractor", "action"])


# ---- extraction ------------------------------------------------------------------------------
def extract(db: Database, roots, extractors=None, runs=None, hours=None, force=False, retry_failed=False,
            flush_every: int = 5, verbose=False, break_stale_lock=False, log=print) -> dict:
    """Process the staged hour folders; returns {extractor: {status: count}}."""
    problems = check_files(db.validation)
    if problems:
        raise RuntimeError("validation data do not match the database's validation list:\n  " + "\n  ".join(problems))
    params, validation, registry = db.params, db.validation, db.registry
    mods = extractor_modules(extractors)
    versions = {m.NAME: version_key(m, params, validation) for m in mods}
    commit = code_commit()
    host = socket.gethostname()
    shared = Shared(params=params, registry=registry, validation=validation, store_root=db.root,
                    code_commit=commit, params_hash=db.params_hash, versions=versions)
    counts = {m.NAME: {} for m in mods}
    buffers = {m.NAME: [] for m in mods}

    def flush():
        for name, rows in buffers.items():
            if rows:
                db.tables.append(name, rows, db.session_id)
                rows.clear()

    with db.lock("extract", break_stale_lock):
        act = derive_validation(db, log=log, _locked=True)        # validation products first, if stale
        if act == "derived":
            log("[extract] validation products updated")
        done = {m.NAME: db.tables.done(m.NAME) for m in mods}
        todo = _staged(roots, runs, hours)
        for w in staging_time_warnings(todo):
            log(f"[extract] warning: {w}")
        unregistered = sorted({h.parent.name for h in todo} - set(registry)) if registry else []
        if unregistered:
            log(f"[extract] warning: {len(unregistered)} staged run(s) not in the registry "
                f"(configuration will be parsed from the folder name): {unregistered}")
        log(f"[extract] session {db.session_id}; {len(todo)} hour folders staged; extractors: "
            + ", ".join(f"{n} {v}" for n, v in versions.items()))
        try:
            for i, h in enumerate(todo, 1):
                ctx = HourContext(h, shared)
                for m in mods:
                    act = decide(done[m.NAME].get((ctx.run_label, ctx.hour)), versions[m.NAME],
                                 ctx.signature_for(m), force, retry_failed)
                    if act.startswith("skip"):
                        continue
                    t0 = time.time()
                    meta = dict(run_label=ctx.run_label, hour=ctx.hour, extractor=m.NAME,
                                extractor_version=versions[m.NAME], params_hash=db.params_hash,
                                input_signature=ctx.signature_for(m), code_commit=commit,
                                extracted_utc=utc_now(), session_id=db.session_id, host=host)
                    extra = {}
                    try:
                        out = m.extract(ctx)
                        if isinstance(out, dict):           # several tables: primary NAME + detail tables
                            extra = {t: rs for t, rs in out.items() if t != m.NAME}
                            out = out.get(m.NAME, [])
                        status = "ok" if out else "empty"
                        rows = [dict(meta, status="ok", error="", **r) for r in out] or \
                               [dict(meta, status="empty", error="extractor returned no rows")]
                    except Unavailable as exc:
                        status, rows = "unavailable", [dict(meta, status="unavailable", error=str(exc)[:500])]
                    except Exception as exc:                                   # recorded; the session goes on
                        status = "error"
                        rows = [dict(meta, status="error", error=f"{type(exc).__name__}: {exc}"[:500])]
                        if verbose:
                            traceback.print_exc()
                    vids = ",".join(sorted(ctx.used_validation))
                    for r in rows:
                        r["validation_ids"] = vids
                    buffers[m.NAME].extend(rows)
                    for t, rs in extra.items():
                        buffers.setdefault(t, []).extend(
                            dict(meta, status="ok", error="", validation_ids=vids, **r) for r in rs)
                    counts[m.NAME][status] = counts[m.NAME].get(status, 0) + 1
                    log(f"[extract] ({i}/{len(todo)}) {ctx.run_label}/{ctx.hour} {m.NAME}: {status} "
                        f"[{act.split(':')[1]}], {len(rows)} rows, {time.time() - t0:.0f}s")
                if i % flush_every == 0:
                    flush()
        finally:
            flush()                    # also on interruption: finished hours are kept
    return counts


# ---- reporting -------------------------------------------------------------------------------
def report(db: Database, extractors=None) -> pd.DataFrame:
    """Coverage per run x extractor against the registry, for the current definitions."""
    params, validation, registry = db.params, db.validation, db.registry
    rows = []
    for m in extractor_modules(extractors):
        cur = version_key(m, params, validation)
        df = db.tables.read(m.NAME)
        per_hour = (df.groupby(KEY).agg(status=("status", "first"), version=("extractor_version", "first"))
                    .reset_index() if len(df) else pd.DataFrame(columns=KEY + ["status", "version"]))
        labels = sorted(set(registry) | set(per_hour["run_label"]))
        for lab in labels:
            g = per_hour[per_hour["run_label"] == lab]
            current = g[g["version"] == cur]
            expected = (registry.get(lab) or {}).get("hours")
            n_exp = len(expected) if expected else None
            have = set(current["hour"])
            rows.append(dict(
                extractor=m.NAME, run_label=lab, in_registry=lab in registry, hours_expected=n_exp,
                ok=int((current["status"] == "ok").sum()), failed=int((current["status"] == "error").sum()),
                unavailable=int((current["status"] == "unavailable").sum()),
                empty=int((current["status"] == "empty").sum()),
                stale=int((g["version"] != cur).sum()),
                missing=(len(set(expected) - have) if expected else None)))
    return pd.DataFrame(rows)


def table(db: Database, extractors=None) -> tuple[pd.DataFrame, dict]:
    """Join the extractors' current, successful rows with the run configuration. Rows computed with an
    older definition (version key) are left out and counted, so different definitions are never mixed."""
    params, validation = db.params, db.validation
    mods = [m for m in extractor_modules(extractors) if m.LEVEL == "L3"]
    excluded = {}
    wide = None
    for m in mods:
        df = db.tables.read(m.NAME)
        cur = version_key(m, params, validation)
        excluded[m.NAME] = int((df["extractor_version"] != cur).sum()) if len(df) else 0
        df = df[(df["status"] == "ok") & (df["extractor_version"] == cur)]
        keep = KEY + [c for c in df.columns if c not in KEY + META]
        df = df[keep].rename(columns={c: f"{m.NAME}.{c}" for c in keep if c not in KEY + L3_KEYS})
        if wide is None:
            wide = df
        else:
            on = [c for c in KEY + L3_KEYS if c in wide.columns and c in df.columns]
            wide = wide.merge(df, on=on, how="outer")
    if wide is None or wide.empty:
        return pd.DataFrame(), excluded
    labels = wide["run_label"].unique()
    if "condition" in wide:                    # effective configuration: boost settings only for 'boosted'
        cfg = effective_config(db.registry, extra_labels=labels)
        wide = wide.merge(cfg, on=["run_label", "condition"], how="left")
    else:
        wide = wide.merge(config_table(db.registry, extra_labels=labels), on="run_label", how="left")
    return wide, excluded


# ---- inventory and registry check (milestone M1) ---------------------------------------------
def inventory(db: Database, roots, full: bool = False, deep: bool = False, break_stale_lock=False,
              log=print) -> pd.DataFrame:
    """Scan run folders under ``roots`` and store the result (table 'inventory', one row per run, latest
    scan wins)."""
    from .inventory import scan
    df = scan(roots, full, deep, log=log)
    if df.empty:
        return df
    df = df.assign(hour="", extractor="inventory", extracted_utc=utc_now(), session_id=db.session_id,
                   host=socket.gethostname(), status="ok", error="")
    with db.lock("inventory", break_stale_lock):
        db.tables.append("inventory", df, db.session_id)
    return df


def registry_check(db: Database, out: Path | None = None) -> pd.DataFrame:
    """Issues of the current registry against the latest inventory; optionally the coworkers' workbook."""
    from .config.registry import check, write_sheet
    from .config.validation import station_coords
    inv = db.tables.read("inventory")
    stations = station_coords(db.validation)
    issues = check(db.registry, inv, stations)
    if out is not None:
        write_sheet(out, db.registry, inv, issues, stations)
    return issues


# ---- staging, postproc/ and archiving support (milestone M4; plan 4.6.4) -----------------------
def staging_time_warnings(hours: list[Path], fresh_days: float = 2.0, span_s: float = 120.0) -> list[str]:
    """Runs whose file times look reset by a plain copy: every hour's hourly_summary.csv written within
    ``span_s`` seconds of each other, and recently. File times are evidence for H1 (plan 5.1)."""
    by_run: dict = {}
    for h in hours:
        p = h / "hourly_summary.csv"
        if p.exists():
            by_run.setdefault(h.parent.name, []).append(p.stat().st_mtime)
    now, out = time.time(), []
    for run, ts in by_run.items():
        if len(ts) >= 3 and max(ts) - min(ts) < span_s and now - max(ts) < fresh_days * 86400:
            out.append(f"{run}: file times look reset by the copy (all hours written within {span_s:.0f} s, "
                       f"recently); copy with `rsync -a` / `cp -p` to keep them (needed for code_version)")
    return out


def to_archive(db: Database) -> pd.DataFrame:
    """Hours whose postproc/ content was written after they were last marked archived, per run."""
    w = db.tables.read("postproc_files", latest=False)
    if w.empty:
        return pd.DataFrame(columns=["run_label", "n_hours", "n_files", "last_written_utc"])
    w = w.groupby(KEY)["extracted_utc"].max().rename("written").reset_index()
    a = db.tables.read("archived", latest=False)
    if len(a):
        a = a.groupby(KEY)["extracted_utc"].max().rename("archived").reset_index()
        w = w.merge(a, on=KEY, how="left")
        w = w[w["archived"].isna() | (w["written"] > w["archived"])]
    files = db.tables.read("postproc_files", latest=False)
    files = files.assign(_k=files["hour"] + "/" + files["path"])
    nf = files.groupby("run_label")["_k"].nunique().rename("n_files")
    out = w.groupby("run_label").agg(n_hours=("hour", "size"), last_written_utc=("written", "max")).reset_index()
    return out.merge(nf, on="run_label", how="left")[["run_label", "n_hours", "n_files", "last_written_utc"]]


def _archived_rows(db: Database, run_hours, method: str, note: str) -> int:
    rows = [dict(run_label=r, hour=h, extractor="archived", extracted_utc=utc_now(), session_id=db.session_id,
                 host=socket.gethostname(), status="ok", error="", method=method, note=note) for r, h in run_hours]
    if rows:
        db.tables.append("archived", rows, db.session_id)
    return len(rows)


def mark_archived(db: Database, runs: list[str], reason: str, break_stale_lock=False) -> int:
    """Mark every pending hour of the given runs as archived (the coworker ticked them off by hand)."""
    pend = db.tables.read("postproc_files", latest=False)
    hours = sorted({(r, h) for r, h in zip(pend.get("run_label", []), pend.get("hour", [])) if r in set(runs)})
    with db.lock("mark-archived", break_stale_lock):
        return _archived_rows(db, hours, "mark-archived", reason)


def verify_postproc(roots, runs=None, hours=None) -> pd.DataFrame:
    """Every staged hour with a postproc/ folder: problems against its manifest."""
    from . import postproc
    rows = []
    for h in _staged(roots, runs, hours):
        if not postproc.postproc_dir(h).exists():
            continue
        probs = postproc.verify(h)
        rows.append(dict(run_label=h.parent.name, hour=h.name, ok=not probs, problems="; ".join(probs)))
    return pd.DataFrame(rows, columns=["run_label", "hour", "ok", "problems"])


def verify_archive(db: Database, archive_root: Path, roots, break_stale_lock=False) -> pd.DataFrame:
    """Compare the archived copies of the 'to archive' runs (under ``archive_root``, typed at the time, not
    stored) with the staged manifests; hours whose every postproc file matches are marked archived."""
    from . import postproc
    pending = to_archive(db)
    rows, ok_hours = [], []
    staged = {(h.parent.name, h.name): h for h in _staged(roots)}
    for run in pending["run_label"]:
        for (r, hr), h in sorted(staged.items()):
            if r != run or not postproc.postproc_dir(h).exists():
                continue
            probs = postproc.compare_archive(h, Path(archive_root) / r / hr)
            rows.append(dict(run_label=r, hour=hr, ok=not probs, problems="; ".join(probs)))
            if not probs:
                ok_hours.append((r, hr))
    with db.lock("verify-archive", break_stale_lock):
        _archived_rows(db, ok_hours, "verify-archive", "")
    return pd.DataFrame(rows, columns=["run_label", "hour", "ok", "problems"])


def import_npz(db: Database, npz_dir: Path, run_root: Path, overwrite: bool = False, break_stale_lock=False,
               log=print) -> int:
    """Phase 0: copy existing npz extracts (<hour>.npz) into <run_root>/<hour>/postproc/npz/, record them in
    the manifests, and add them to the 'to archive' list."""
    from . import postproc
    n, rows = 0, []
    for f in sorted(Path(npz_dir).glob("*.npz")):
        h = Path(run_root) / f.stem
        if not h.is_dir():
            log(f"[import-npz] skip {f.name}: no hour folder {h}")
            continue
        dest = postproc.postproc_dir(h) / "npz" / f.name
        if dest.exists() and not overwrite:
            continue
        e = postproc.copy_in(h, f"npz/{f.name}", f, dict(extractor="import-npz", source=str(f.name),
                                                           imported_utc=utc_now()))
        rows.append(dict(run_label=Path(run_root).name, hour=h.name, extractor="import-npz", extracted_utc=utc_now(),
                         session_id=db.session_id, host=socket.gethostname(), status="ok", error="",
                         path=f"npz/{f.name}", sha256=e["sha256"], bytes=e["bytes"]))
        n += 1
    if rows:
        with db.lock("import-npz", break_stale_lock):
            db.tables.append("postproc_files", rows, db.session_id)
    log(f"[import-npz] {n} npz files copied into {run_root}")
    return n


# ---- validation data products (milestone M2) -------------------------------------------------
VALIDATION_TABLES = {"validation_isr": ["isr_id"], "validation_h8": ["station_code"],
                     "validation_h8_period": ["station_code"]}


def validation_version(db: Database) -> str:
    from . import validation_data as V
    return version_key(V, db.params, db.validation)


def derive_validation(db: Database, force: bool = False, break_stale_lock=False, log=print, _locked=False) -> str:
    """Compute the validation-level tables (filled gates, ISR uncertainty summary, H8) when the validation
    list or the parameters they use changed since the last derivation (or with ``force``). Returns the
    action taken: 'derived', 'up to date' or 'no validation data'."""
    from contextlib import nullcontext
    from . import validation_data as V
    if not db.validation.get("stations"):
        return "no validation data"
    key = validation_version(db)
    prev = db.tables.read("validation_isr", key=["isr_id"])
    if not force and len(prev) and set(prev["extractor_version"]) == {key}:
        return "up to date"
    problems = check_files(db.validation)
    if problems:
        raise RuntimeError("validation data do not match the database's validation list:\n  " + "\n  ".join(problems))
    tabs = V.derive(db.validation, db.params, log=log)
    meta = dict(extractor=V.NAME, extractor_version=key, params_hash=db.params_hash, input_signature="",
                validation_ids=",".join(sorted(f"{s['id']}@{s['content_hash'][:8]}" for s in db.validation["stations"])),
                code_commit=code_commit(), extracted_utc=utc_now(), session_id=db.session_id,
                host=socket.gethostname(), status="ok", error="")
    with (nullcontext() if _locked else db.lock("validation derive", break_stale_lock)):
        for name, df in tabs.items():
            if len(df):
                db.tables.append(name, df.assign(**meta), db.session_id)
    return "derived"


def validation_tables(db: Database) -> dict[str, pd.DataFrame]:
    """The validation-level tables of the current validation list and parameters (latest derivation)."""
    key = validation_version(db)
    out = {}
    for name, k in VALIDATION_TABLES.items():
        df = db.tables.read(name, key=k)
        out[name] = df[df["extractor_version"] == key].reset_index(drop=True) if len(df) else df
    return out


def compact(db: Database, break_stale_lock=False) -> dict:
    out = {}
    with db.lock("compact", break_stale_lock):
        for t in db.tables.tables():
            out[t] = db.tables.compact(t, db.session_id)
    return out
