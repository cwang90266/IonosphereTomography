#!/usr/bin/env python3
"""Run evaluation database — command line.

    python -m Postprocessing.run_evaluation.cli <command> --store DB [options]

Commands (see Documentation/Run_Evaluation_Operator_Guide.md):
  init        create a new database with the default parameters
  params      show | set NAME=VALUE ... | import FILE | export FILE | diff HASH1 HASH2 | history
  inventory   scan run folders (hours, conditions, styles, configuration recorded in their files)
  registry    import FILE(.yaml|.xlsx)... | show | export FILE.yaml | check [WORKBOOK.xlsx]
  validation  import FILE | show | check | derive [--force] | export FILE(.xlsx|.csv prefix)
  plan        list what an extract would compute or skip for the staged runs (writes nothing)
  extract     process the staged runs and add the results to the database
  report      coverage per run and extractor
  table       export the joined results (CSV or .xlsx) with run configuration
  compact     merge part files (keeps all rows)
  verify-postproc  check every staged hour's postproc/ against its manifest
  verify-archive   compare archived postproc/ copies with the manifests; mark matching runs archived
  mark-archived    mark runs archived by hand (removes them from the 'to archive' list)
  import-npz       phase 0: copy existing npz extracts into <run>/<hour>/postproc/npz/
  datadict    write the data dictionary (Markdown) from the extractor declarations
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):                       # allow `python cli.py` as well as `python -m ...`
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "Postprocessing.run_evaluation"

import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from .config import params as P  # noqa: E402
from .config.registry import load_registry_files  # noqa: E402
from .config.validation import check_files, load_validation_file, with_hashes  # noqa: E402
from .config.registry import dump_yaml  # noqa: E402
from .engine import (DEFAULT_WORKERS, Database, compact, derive_validation, extract, import_npz, inventory, mark_archived,  # noqa: E402
                     plan, registry_check, report, table, to_archive, validation_tables, verify_archive,
                     verify_postproc)
from .extractors import ALL  # noqa: E402


def _pd_show(df: pd.DataFrame) -> str:
    with pd.option_context("display.width", 250, "display.max_rows", 1000, "display.max_colwidth", 60):
        return df.to_string(index=False) if len(df) else "(none)"


def cmd_init(a):
    db = Database.init(a.store, a.reason)
    print(f"created database {db.root}; parameters {db.params_hash}")


def cmd_params(a):
    db = Database.open(a.store)
    schema = P.load_schema()
    if a.action == "show":
        cur, dflt = db.params, P.defaults(schema)
        print(f"parameter set {db.params_hash}")
        for k in sorted(cur):
            mark = "" if cur[k] == dflt.get(k) else f"   (default {dflt.get(k)})"
            print(f"  {k} = {cur[k]}{mark}")
    elif a.action == "history":
        print(_pd_show(db.config.history("params")[["extracted_utc", "hash", "previous_hash", "user", "host",
                                                    "reason"]]))
    elif a.action == "diff":
        if len(a.args) != 2:
            sys.exit("params diff needs two hashes")
        p1, p2 = (P.validate(db.config.get("params", h)) for h in a.args)
        for k in sorted(set(p1) | set(p2)):
            if p1.get(k) != p2.get(k):
                print(f"  {k}: {p1.get(k)} -> {p2.get(k)}")
    elif a.action == "export":
        if len(a.args) != 1:
            sys.exit("params export needs a file name")
        Path(a.args[0]).write_text(yaml.safe_dump(db.params, sort_keys=True))
        print(f"wrote {a.args[0]}")
    elif a.action in ("set", "import"):
        if not a.reason:
            sys.exit(f"params {a.action} needs --reason")
        new = dict(db.params)
        if a.action == "set":
            for item in a.args:
                if "=" not in item:
                    sys.exit(f"expected NAME=VALUE, got {item!r}")
                k, v = item.split("=", 1)
                new[k] = P.coerce(k, v, schema)
        else:
            with open(a.args[0]) as f:
                new = yaml.safe_load(f) or {}
        new = P.validate(new, schema)
        with db.lock(f"params {a.action}", a.break_stale_lock):
            h, changed = db.config.put("params", new, a.reason, db.session_id)
        print(f"parameter set {h}" + ("" if changed else " (unchanged)"))
        if changed:
            print("run `plan` to see which results are now stale")


def cmd_inventory(a):
    db = Database.open(a.store)
    df = inventory(db, a.roots, a.full, a.deep, a.break_stale_lock)
    print(f"[inventory] {len(df)} run folders recorded")


def cmd_registry(a):
    db = Database.open(a.store)
    if a.action == "show":
        reg = db.registry
        print(f"registry {db.config.current_hash('registry')}: {len(reg)} runs")
        for lab in sorted(reg):
            print("  " + lab)
        return
    if a.action == "export":
        if len(a.files) != 1:
            sys.exit("registry export needs one output file (.yaml)")
        dump_yaml(db.registry, a.files[0], f"# Run registry exported from {db.root} "
                  f"(version {db.config.current_hash('registry')}). Edit, then `registry import` it.")
        print(f"wrote {a.files[0]}")
        return
    if a.action == "check":
        out = Path(a.files[0]) if a.files else None
        issues = registry_check(db, out)
        if issues.empty:
            print("registry check: no issues")
        else:
            print(_pd_show(issues.groupby("issue").size().rename("count").reset_index()))
        if out:
            print(f"wrote {out} (send it to the coworkers completing the registry)")
        return
    if not a.reason:
        sys.exit("registry import needs --reason")
    missing = [f for f in a.files if not Path(f).is_file()]
    if missing or not a.files:
        sys.exit(f"registry file(s) not found: {', '.join(missing) or '(none given)'}. The registries kept in the "
                 "repository are in Postprocessing/run_evaluation/registry/ (e.g. MIL_2025-08.yaml).")
    reg = load_registry_files(a.files)
    with db.lock("registry import", a.break_stale_lock):
        h, changed = db.config.put("registry", reg, a.reason, db.session_id)
    print(f"registry {h}: {len(reg)} runs" + ("" if changed else " (unchanged)"))


def cmd_validation(a):
    db = Database.open(a.store)
    if a.action == "show":
        for s in db.validation.get("stations", []):
            print(f"  {s['id']:12s} {s['type']:9s} {s['code']:5s} {s['content_hash'][:8]}  {s['path']}")
        return
    if a.action == "check":
        probs = check_files(db.validation)
        print("all validation files match" if not probs else "\n".join(probs))
        return
    if a.action == "derive":
        print(derive_validation(db, force=a.force, break_stale_lock=a.break_stale_lock))
        return
    if a.action == "export":
        if not a.files:
            sys.exit("validation export needs an output file")
        _export_tables(validation_tables(db), Path(a.files[0]))
        return
    if not a.reason:
        sys.exit("validation import needs --reason")
    if len(a.files) != 1:
        sys.exit("validation import needs one validation list (.yaml); template: "
                 "Postprocessing/run_evaluation/config/validation_template.yaml")
    try:
        doc = with_hashes(load_validation_file(a.files[0]))
    except (ValueError, FileNotFoundError) as exc:
        sys.exit(str(exc))
    with db.lock("validation import", a.break_stale_lock):
        h, changed = db.config.put("validation", doc, a.reason, db.session_id)
    print(f"validation list {h}: {len(doc['stations'])} stations" + ("" if changed else " (unchanged)"))
    print("validation products:", derive_validation(db, break_stale_lock=a.break_stale_lock))


def _export_tables(tabs: dict, out: Path) -> None:
    """Write several tables: one workbook with a sheet each (.xlsx), or <stem>_<table>.csv files."""
    drop = ["extractor", "params_hash", "input_signature", "session_id", "host", "status", "error"]
    tabs = {k: v.drop(columns=[c for c in drop if c in v.columns]) for k, v in tabs.items()}
    if out.suffix.lower() == ".xlsx":
        with pd.ExcelWriter(out) as xw:
            for name, df in tabs.items():
                df.to_excel(xw, sheet_name=name[:31], index=False)
        print(f"wrote {out} ({', '.join(f'{k}: {len(v)}' for k, v in tabs.items())})")
    else:
        for name, df in tabs.items():
            p = out.with_name(f"{out.stem}_{name}.csv")
            df.to_csv(p, index=False)
            print(f"wrote {p} ({len(df)} rows)")


def _store_mode(a, db):
    """--from-store: roots = the Tier R mirror, extractors = the Tier M ones (all by default)."""
    if getattr(a, "from_store", False):
        a.results_root = [db.root / "reductions"]
        tier_m = [n for n, m in ALL.items() if m.TIER == "M"]
        bad = [e for e in (a.extractors or []) if e not in tier_m]
        if bad:
            sys.exit(f"--from-store runs Tier M extractors only; not: {bad}")
        a.extractors = a.extractors or tier_m
        if not a.results_root[0].exists():
            sys.exit("the database has no Tier R mirror yet (run `extract` with the 'reductions' extractor)")


def cmd_plan(a):
    db = Database.open(a.store)
    _store_mode(a, db)
    df = plan(db, a.results_root, a.extractors, a.runs, a.hours, a.force, a.retry_failed)
    if df.empty:
        print("no staged hour folders found")
        return
    summary = df.groupby(["extractor", "action"]).size().unstack(fill_value=0)
    print(_pd_show(summary.reset_index()))
    if a.details:
        print(_pd_show(df[df["action"].str.startswith("compute")]))


def cmd_extract(a):
    db = Database.open(a.store)
    _store_mode(a, db)
    counts = extract(db, a.results_root, a.extractors, a.runs, a.hours, a.force, a.retry_failed,
                     a.flush_every, a.verbose, a.break_stale_lock, workers=a.workers, threads=a.threads)
    print("[extract] done: " + "; ".join(f"{k} {v}" for k, v in counts.items()))


def cmd_report(a):
    db = Database.open(a.store)
    df = report(db, a.extractors)
    print(_pd_show(df))
    if a.out:
        df.to_csv(a.out, index=False)
    ta = to_archive(db)
    if len(ta):
        print(f"\nTo archive ({len(ta)} runs whose postproc/ has results that exist nowhere else; copy them back "
              f"to network storage, then `verify-archive` or `mark-archived`):")
        print(_pd_show(ta))
    else:
        print("\nTo archive: nothing")


def cmd_verify_postproc(a):
    df = verify_postproc(a.results_root, a.runs, a.hours)
    bad = df[~df["ok"]] if len(df) else df
    print(f"[verify-postproc] {len(df)} hours with postproc/, {len(bad)} with problems")
    if len(bad):
        print(_pd_show(bad))
        sys.exit(1)


def cmd_verify_archive(a):
    db = Database.open(a.store)
    df = verify_archive(db, a.archive, a.results_root, a.break_stale_lock)
    bad = df[~df["ok"]] if len(df) else df
    print(f"[verify-archive] {len(df) - len(bad)} hours verified and marked archived, {len(bad)} with problems")
    if len(bad):
        print(_pd_show(bad))
        sys.exit(1)


def cmd_mark_archived(a):
    if not a.reason:
        sys.exit("mark-archived needs --reason (e.g. 'copied to network by <name>')")
    db = Database.open(a.store)
    n = mark_archived(db, a.runs, a.reason, a.break_stale_lock)
    print(f"[mark-archived] {n} hours marked archived")


def cmd_import_npz(a):
    db = Database.open(a.store)
    import_npz(db, a.npz_dir, a.run_folder, a.overwrite, a.break_stale_lock)


def cmd_table(a):
    db = Database.open(a.store)
    df, excluded = table(db, a.extractors)
    out = Path(a.out)
    if out.suffix.lower() == ".xlsx":
        df.to_excel(out, index=False)
    else:
        df.to_csv(out, index=False)
    print(f"[table] {len(df)} rows x {df.shape[1]} columns -> {out}")
    for k, n in excluded.items():
        if n:
            print(f"[table] {k}: {n} rows from an older definition left out (run `plan`/`extract` to update)")


def cmd_compact(a):
    db = Database.open(a.store)
    for t, (n_files, n_rows) in compact(db, a.break_stale_lock).items():
        print(f"  {t}: {n_files} part file(s) -> 1, {n_rows} rows")


def cmd_datadict(a):
    from .datadict import render
    Path(a.out).write_text(render())
    print(f"wrote {a.out}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, func, store=True):
        s = sub.add_parser(name)
        if store:
            s.add_argument("--store", required=True, type=Path, help="database folder")
        s.set_defaults(func=func)
        return s

    def selection(s, roots=True):
        if roots:
            g = s.add_mutually_exclusive_group(required=True)
            g.add_argument("--from-store", action="store_true",
                           help="Tier M extractors only, over the database's Tier R mirror (nothing staged)")
            g.add_argument("--results-root", nargs="+", type=Path,
                           help="staging folder(s): a run folder, or a folder holding run folders")
        s.add_argument("--extractors", nargs="*", choices=list(ALL))
        s.add_argument("--runs", nargs="*", help="only these run labels")
        s.add_argument("--hours", nargs="*", help="only these hour folders")
        s.add_argument("--force", action="store_true", help="recompute even if up to date")
        s.add_argument("--retry-failed", action="store_true", help="recompute hours whose last attempt failed")

    s = add("init", cmd_init)
    s.add_argument("--reason", default="initial defaults")
    s = add("params", cmd_params)
    s.add_argument("action", choices=["show", "set", "import", "export", "diff", "history"])
    s.add_argument("args", nargs="*")
    s.add_argument("--reason")
    s.add_argument("--break-stale-lock", action="store_true")
    s = add("inventory", cmd_inventory)
    s.add_argument("--roots", nargs="+", required=True, type=Path,
                   help="folders holding run folders (e.g. the network archive or the staging area)")
    s.add_argument("--full", action="store_true", help="list styles in every hour (slower) instead of 3 sample hours")
    s.add_argument("--deep", action="store_true",
                   help="also read the headers of the large files (ensemble size, IRI sampling, spline transform); "
                        "use on local disk, slow on network/Drive mounts")
    s.add_argument("--break-stale-lock", action="store_true")
    s = add("registry", cmd_registry)
    s.add_argument("action", choices=["import", "show", "export", "check"])
    s.add_argument("files", nargs="*")
    s.add_argument("--reason")
    s.add_argument("--break-stale-lock", action="store_true")
    s = add("validation", cmd_validation)
    s.add_argument("action", choices=["import", "show", "check", "derive", "export"])
    s.add_argument("files", nargs="*")
    s.add_argument("--reason")
    s.add_argument("--force", action="store_true", help="derive: recompute even if up to date")
    s.add_argument("--break-stale-lock", action="store_true")
    s = add("plan", cmd_plan)
    selection(s)
    s.add_argument("--details", action="store_true", help="list every hour to be computed")
    s = add("extract", cmd_extract)
    selection(s)
    s.add_argument("--flush-every", type=int, default=5, help="write results to disk every N hours")
    s.add_argument("--workers", type=int, default=DEFAULT_WORKERS,
                   help=f"hours computed at the same time, in separate processes (default {DEFAULT_WORKERS}; "
                        "1 = one hour at a time in this process). Each needs about 3.5 GB at its peak")
    s.add_argument("--threads", type=int, default=None,
                   help="numerical-library threads per worker (default: number of CPUs / workers)")
    s.add_argument("--verbose", action="store_true")
    s.add_argument("--break-stale-lock", action="store_true")
    s = add("report", cmd_report)
    s.add_argument("--extractors", nargs="*", choices=list(ALL))
    s.add_argument("--out", type=Path)
    s = add("table", cmd_table)
    s.add_argument("--extractors", nargs="*", choices=list(ALL))
    s.add_argument("--out", required=True)
    s = add("verify-postproc", cmd_verify_postproc, store=False)
    s.add_argument("--results-root", nargs="+", required=True, type=Path)
    s.add_argument("--runs", nargs="*")
    s.add_argument("--hours", nargs="*")
    s = add("verify-archive", cmd_verify_archive)
    s.add_argument("--archive", required=True, type=Path, help="folder holding the archived run folders (not stored)")
    s.add_argument("--results-root", nargs="+", required=True, type=Path)
    s.add_argument("--break-stale-lock", action="store_true")
    s = add("mark-archived", cmd_mark_archived)
    s.add_argument("runs", nargs="+")
    s.add_argument("--reason")
    s.add_argument("--break-stale-lock", action="store_true")
    s = add("import-npz", cmd_import_npz)
    s.add_argument("--npz-dir", required=True, type=Path, help="folder of <hour>.npz extracts of ONE run")
    s.add_argument("--run-folder", required=True, type=Path, help="the run folder the extracts belong to")
    s.add_argument("--overwrite", action="store_true")
    s.add_argument("--break-stale-lock", action="store_true")
    s = add("compact", cmd_compact)
    s.add_argument("--break-stale-lock", action="store_true")
    s = add("datadict", cmd_datadict, store=False)
    s.add_argument("--out", required=True)

    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
