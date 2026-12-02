"""Generate the data dictionary (plan Section 14.5) from the extractor declarations, so it cannot drift
from the code: python -m Postprocessing.run_evaluation.cli datadict --out Documentation/Run_Evaluation_Data_Dictionary.md
"""
from __future__ import annotations

from .config.params import load_schema
from .engine import extractor_modules
from .extractors import ALL

META_DOC = {
    "run_label": ("", "run folder name (run group, level L1)"),
    "hour": ("", "hour folder name YYYY-MM-DD_HHMMHHMM (level L2)"),
    "extractor": ("", "name of the extractor (table) that wrote the row"),
    "extractor_version": ("", "definition key: VERSION | hash of its parameter values | hash of its validation files"),
    "params_hash": ("", "hash of the complete parameter set in force (see `params history`)"),
    "input_signature": ("", "fingerprint of the hour folder's contents when extracted; a change makes the row stale"),
    "validation_ids": ("", "validation data used, as <id>@<content hash>"),
    "code_commit": ("", "git commit of the code that wrote the row ('-dirty': uncommitted changes present)"),
    "extracted_utc": ("UTC", "time of extraction; the latest extraction of each (run_label, hour) is current"),
    "session_id": ("", "extraction session (time-host-pid)"),
    "host": ("", "computer that ran the extraction"),
    "status": ("", "ok | empty (no rows) | unavailable (a required input does not exist) | error"),
    "error": ("", "error or unavailability message"),
}


def _table(rows) -> list[str]:
    out = ["| Column | Unit | Description |", "|---|---|---|"]
    for name, (unit, desc) in rows:
        out.append(f"| `{name}` | {unit} | {desc.replace('|', chr(92) + '|')} |")
    return out


def render() -> str:
    lines = ["# Run evaluation database — data dictionary", "",
             "Generated from the extractor declarations by `cli datadict`; do not edit by hand. Definitions are",
             "in `Documentation/Run_Evaluation_Database_Plan.md` (Sections 5, 7, 8–9). A `*` or `<...>` in a column",
             "name stands for a family of columns (e.g. `_median`, `_p90`; one per band or threshold).", "",
             "## Columns present in every table", ""]
    lines += _table(META_DOC.items())
    schema = load_schema()
    for m in extractor_modules(list(ALL)):
        od = " — on demand: run only when named in `--extractors`" if getattr(m, "ON_DEMAND", False) else ""
        lines += ["", f"## Table `{m.NAME}` (level {m.LEVEL}, tier {m.TIER}, version {m.VERSION}){od}", "", m.DESCRIPTION, ""]
        if m.PARAMS:
            lines.append("Parameters: " + ", ".join(
                f"`{p}` (default {schema[p]['default']} {schema[p].get('unit', '')})".replace(" )", ")")
                for p in m.PARAMS) + ".")
            lines.append("")
        if m.VALIDATION:
            lines += ["Validation data: " + ", ".join(m.VALIDATION) + ".", ""]
        lines += _table(m.COLUMNS.items())
        for t, (desc, cols) in getattr(m, "TABLES", {}).items():
            lines += ["", f"### Detail table `{t}` (written by `{m.NAME}`)", "", desc, ""]
            lines += _table(cols.items())
    from . import validation_data as V
    lines += ["", f"## Validation-level tables (version {V.VERSION})", "",
              "Computed from the validation files alone (`validation derive`; automatically after `validation import`",
              "and before `extract` when stale). Shared by all runs. Parameters: "
              + ", ".join(f"`{p}`" for p in V.PARAMS) + "."]
    for name, (desc, key, cols) in V.TABLES.items():
        lines += ["", f"### Table `{name}` (latest derivation per {', '.join(key)})", "", desc, ""]
        lines += _table(cols.items())
    lines += ["", "## Parameters", "", "| Parameter | Default | Unit | Changing it needs staging? | Description |",
              "|---|---|---|---|---|"]
    for name, spec in schema.items():
        lines.append(f"| `{name}` | {spec['default']} | {spec.get('unit', '')} | "
                     f"{'yes' if spec.get('needs_staging') else 'no'} | {spec.get('description', '')} |")
    return "\n".join(lines) + "\n"
