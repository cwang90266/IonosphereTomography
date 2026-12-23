"""The extractor contract (plan Sections 4.2, 4.5, 14.1).

An extractor is a module defining:

    NAME          table name (one table per extractor)
    DESCRIPTION   one line, shown in the data dictionary
    LEVEL         "L1" | "L2" | "L3" — the level of the rows it writes (plan Section 3.1)
    TIER          "raw" (needs run outputs) | "R" (writes intermediate products) | "M" (from intermediate products)
    VERSION       integer; increase whenever the definition or output changes -> every hour becomes stale
    PARAMS        names of the parameters it uses (must exist in config/postproc_params_defaults.yaml)
    VALIDATION    validation data types it uses ("isr", "ionosonde"); a change of those files makes it stale
    NEEDS_DECODE  True if it decodes ensembles (slow); cheap extractors run first
    COLUMNS       {column: (unit, description)} for every column it writes besides the key/bookkeeping ones
    extract(ctx)  -> list of row dicts for one hour folder (ctx: context.HourContext); raise Unavailable(msg)
                     when a required input does not exist (recorded as status "unavailable", not "error").
                     An extractor with detail tables returns {NAME: rows, <detail table>: rows, ...} and
                     declares them in TABLES = {<detail table>: (description, {column: (unit, description)})};
                     skip decisions and status use the primary table NAME.

Optional, for extractors whose hour splits into independent parts (e.g. s11b, one part per condition and style):

    units(ctx)              -> list of picklable part keys (may raise Unavailable)
    extract_unit(ctx, unit) -> the output of extract() restricted to that part
    With ``extract --workers N`` (N > 1) each part runs as its own task; the parts' outputs are concatenated in
    order, and an error (else an Unavailable) in any part becomes the hour's status. extract(ctx) must give the
    same rows as running all parts in order (it is used with --workers 1).

The driver adds the key (run_label, hour) and bookkeeping columns (store.parquet_store.META).
"""
from __future__ import annotations

from ..config.params import subset_hash
from ..store.config_store import canonical_hash

LEVELS = ("L1", "L2", "L3")
TIERS = ("raw", "R", "M")
REQUIRED = ("NAME", "DESCRIPTION", "LEVEL", "TIER", "VERSION", "PARAMS", "VALIDATION", "NEEDS_DECODE",
            "COLUMNS", "extract")


class Unavailable(Exception):
    """A required input of the extractor does not exist for this hour."""


def check_module(mod, schema: dict) -> None:
    missing = [a for a in REQUIRED if not hasattr(mod, a)]
    if missing:
        raise TypeError(f"extractor {mod.__name__} is missing {missing}")
    if mod.LEVEL not in LEVELS or mod.TIER not in TIERS:
        raise TypeError(f"extractor {mod.NAME}: bad LEVEL/TIER {mod.LEVEL}/{mod.TIER}")
    unknown = [p for p in mod.PARAMS if p not in schema]
    if unknown:
        raise TypeError(f"extractor {mod.NAME}: unknown parameters {unknown}")
    for t, spec in getattr(mod, "TABLES", {}).items():
        if not (isinstance(spec, tuple) and len(spec) == 2 and isinstance(spec[1], dict)):
            raise TypeError(f"extractor {mod.NAME}: TABLES[{t!r}] must be (description, columns)")
    bad = [v for v in mod.VALIDATION if v not in ("isr", "ionosonde")]
    if bad:
        raise TypeError(f"extractor {mod.NAME}: unknown validation types {bad}")


def _vid(s: dict) -> str:
    """Validation id for version keys: id@hash8, plus the calibration attributes when they are not the
    defaults (a change of isr_calibration / nmf2_reference changes the calibrated ISR reference)."""
    v = f"{s['id']}@{s['content_hash'][:8]}"
    if s.get("isr_calibration", "ok") != "ok" or s.get("nmf2_reference"):
        v += f":{s.get('isr_calibration', 'ok')}:{s.get('nmf2_reference') or ''}"
    return v


def version_key(mod, params: dict, validation: dict) -> str:
    """VERSION | hash of its parameter values | hash of the validation files of the types it uses."""
    vids = sorted(_vid(s) for s in validation.get("stations", []) if s["type"] in mod.VALIDATION)
    vhash = canonical_hash(vids) if mod.VALIDATION else "-"
    extra = getattr(mod, "DEFINITION_HASH", None)     # e.g. code_changes.yaml for code_version
    ver = f"{mod.VERSION}" + (f"+{extra}" if extra else "")
    return f"{ver}|p{subset_hash(params, mod.PARAMS)}|v{vhash}"
