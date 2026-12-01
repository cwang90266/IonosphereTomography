"""Run registry (plan Section 5): run_label -> configuration, maintained by hand and imported into the database.

* Schema: ``registry_schema.yaml`` (keys, units, types, scope, where the run files record them).
* Effective configuration (plan Section 3.1): one row per (run, condition); keys with scope ``boosted`` are
  null for ``no_boost``.
* Check (milestone M1): the registry against the inventory of run folders — unregistered runs, missing
  values, values that disagree with the run's own files, hour lists that do not match — written as a
  spreadsheet for coworkers, who fill it in; the sheet is imported back with ``registry import``.

Runs found but not registered are still processed; their configuration is then suggested from the folder
name (``config_source = label-parse``).
"""
from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import yaml

SCHEMA_PATH = Path(__file__).with_name("registry_schema.yaml")
LIST_SEP = ", "


def load_schema(path: Path = SCHEMA_PATH) -> dict[str, dict]:
    with open(path) as f:
        return yaml.safe_load(f)


# ---- files ---------------------------------------------------------------------------------
def load_registry_file(path: str | Path) -> dict[str, dict]:
    path = Path(path)
    if path.suffix.lower() == ".xlsx":
        return read_sheet(path)
    with open(path) as f:
        reg = yaml.safe_load(f) or {}
    if not isinstance(reg, dict):
        raise ValueError(f"{path}: top level must be a mapping run_label -> configuration")
    for label, entry in list(reg.items()):
        if entry is None:
            reg[label] = {}
        elif not isinstance(entry, dict):
            raise ValueError(f"{path}: entry {label!r} must be a mapping")
    return reg


def load_registry_files(paths) -> dict[str, dict]:
    """Merge several registry files (one per campaign); a run label defined twice is an error."""
    merged: dict[str, dict] = {}
    for p in paths:
        reg = load_registry_file(p)
        dup = sorted(set(reg) & set(merged))
        if dup:
            raise ValueError(f"{p}: run label(s) already defined in another registry file: {dup}")
        merged.update(reg)
    return merged


def dump_yaml(registry: dict, path: str | Path, header: str = "") -> None:
    text = yaml.safe_dump(registry, sort_keys=True, default_flow_style=None, width=120)
    Path(path).write_text((header.rstrip() + "\n\n" if header else "") + text)


# ---- effective configuration ---------------------------------------------------------------
def effective_config(registry: dict, extra_labels=(), conditions=("boosted", "no_boost"),
                     schema: dict | None = None) -> pd.DataFrame:
    """One row per (run_label, condition). Keys of scope 'boosted' are null for no_boost. Unregistered labels
    get configuration suggested from the folder name (config_source = label-parse)."""
    from ..inventory import label_suggestions

    schema = schema or load_schema()
    boosted_only = {k for k, s in schema.items() if s.get("scope") == "boosted"}
    rows = []
    entries = [(lab, "registry", e) for lab, e in registry.items()]
    entries += [(lab, "label-parse", label_suggestions(lab)) for lab in sorted(set(extra_labels) - set(registry))]
    for lab, src, entry in entries:
        base = {k: (LIST_SEP.join(map(str, v)) if isinstance(v, list) else v)
                for k, v in entry.items() if k != "hours"}
        for c in conditions:
            r = dict(run_label=lab, condition=c, config_source=src, **base)
            if c != "boosted":
                for k in boosted_only:
                    if k in r:
                        r[k] = None
            rows.append(r)
    return pd.DataFrame(rows)


def config_table(registry: dict, extra_labels=()) -> pd.DataFrame:
    """Run-level configuration (one row per run; boost keys as registered). Kept for run-level tables."""
    df = effective_config(registry, extra_labels, conditions=("boosted",))
    return df.drop(columns=["condition"])


# ---- check against the inventory -----------------------------------------------------------
def _required(entry: dict, styles: list[str]) -> list[str]:
    keys = ["site", "roi_radius_km", "obs_sigma_tecu", "ro_los_fraction_required", "iri_sampling_scale",
            "boost_amplitude", "boost_horizontal_scale_km", "styles", "hours"]
    st = set(entry.get("styles") or styles or [])
    if "SPLINE" in st:
        keys.append("spline_transform")
    if any(s.startswith("PCA") for s in st):
        keys.append("pca_retention_scale")
    if any(s.endswith("_pow") for s in st):
        keys.append("pow_alpha")
    return keys


def _same(a, b) -> bool:
    if a is None or b is None:
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-9)
    return str(a) == str(b)


def site_from_centre(meta: dict, stations: list[dict], tol_deg: float = 0.5) -> str | None:
    lat, lon = meta.get("roi_center_lat"), meta.get("roi_center_lon")
    if lat is None or lon is None:
        return None
    for s in stations:
        if abs(s["lat"] - lat) <= tol_deg and abs(s["lon"] - lon) <= tol_deg:
            return s["code"]
    return None


def check(registry: dict, inventory: pd.DataFrame, stations: list[dict] | None = None,
          schema: dict | None = None) -> pd.DataFrame:
    """Issues of the registry against the inventory: one row per (run, issue, key)."""
    from ..inventory import decode, label_suggestions

    schema = schema or load_schema()
    inv = decode(inventory).set_index("run_label") if len(inventory) else pd.DataFrame()
    stations = stations or []
    out = []

    def add(run, issue, key="", reg=None, found=None, source="", suggestion=None, detail=""):
        out.append(dict(run_label=run, issue=issue, key=key, registry_value=reg, found_value=found, source=source,
                        suggestion=suggestion, detail=detail))

    for run in sorted(set(registry) | set(inv.index)):
        entry = registry.get(run)
        rec = inv.loc[run] if run in inv.index else None
        meta = dict(rec["metadata"]) if rec is not None else {}
        site = site_from_centre(meta, stations)
        if site:
            meta["site"] = site
        found_styles = list(rec["styles"]) if rec is not None else []
        found_hours = list(rec["hours"]) if rec is not None else []
        if found_styles:
            meta["styles"] = found_styles
        sugg = {**label_suggestions(run), **{k: v for k, v in meta.items() if not k.startswith("meta.")}}
        if "site" not in sugg and meta.get("meta.site_from_file_prefix"):
            sugg["site"] = meta["meta.site_from_file_prefix"]
        if entry is None:
            add(run, "unregistered", detail=f"{len(found_hours)} hours found under {rec['root']}")
            continue
        if rec is None:
            add(run, "not in inventory", detail="registered, but not found under the scanned roots")
        for k in sorted(set(entry) - set(schema)):
            add(run, "unknown key", k, entry[k], detail="not in registry_schema.yaml")
        for k in _required(entry, found_styles):
            if k not in schema:
                continue
            v = entry.get(k)
            if v is None or (isinstance(v, str) and v.strip().upper().startswith("TODO")):
                add(run, "missing value", k, v, meta.get(k), "run files" if k in meta else "",
                    sugg.get(k) if k != "hours" else f"{len(found_hours)} hours found")
        if rec is None:
            continue
        for k, found in meta.items():
            if k.startswith("meta.") or k in ("styles", "roi_center_lat", "roi_center_lon"):
                continue
            v = entry.get(k)
            if v is not None and not _same(v, found):
                add(run, "disagrees with run files", k, v, found, schema.get(k, {}).get("checked_against", ""))
        if entry.get("styles") is not None and found_styles and set(entry["styles"]) != set(found_styles):
            add(run, "disagrees with run files", "styles", LIST_SEP.join(entry["styles"]), LIST_SEP.join(found_styles),
                f"styles in hours scanned ({rec['styles_scanned']})")
        if entry.get("hours"):
            exp, got = set(entry["hours"]), set(found_hours)
            if exp != got:
                add(run, "hours differ", "hours", f"{len(exp)} expected", f"{len(got)} found", "hour folders",
                    detail=f"missing: {sorted(exp - got)}; not listed: {sorted(got - exp)}"[:2000])
    return pd.DataFrame(out, columns=["run_label", "issue", "key", "registry_value", "found_value", "source",
                                      "suggestion", "detail"])


# ---- the coworkers' sheet ------------------------------------------------------------------
SHEET_KEYS_FIRST = ["site", "roi_radius_km", "obs_sigma_tecu", "ro_los_fraction_required", "iri_sampling_scale",
                    "pca_retention_scale", "n_ensemble", "styles", "spline_transform", "pow_alpha",
                    "boost_amplitude", "boost_horizontal_scale_km", "boost_log_space", "period", "notes", "hours"]

INSTRUCTIONS = """Run registry completeness check
================================
This workbook lists every run found on the scanned drives and the configuration recorded for it.

Sheet "Registry": one row per run. Please complete or correct the values.
  * Yellow cells were filled in automatically (from the run's own files or its folder name) and need to be
    confirmed: correct them if wrong, otherwise leave them as they are.
  * Empty cells in a row are unknown values: fill them in where you can (see "Field guide").
  * status NEW = run found but not yet in the registry; "not found" = registered run not on the scanned drives.
  * Lists (styles, hours): comma-separated.
  * Do not rename the run_label column or the sheet.
Sheet "Issues": what the check found (missing values, values that disagree with the run's files, hour lists).
Sheet "Field guide": what each column means and where to find it.

When done, send the workbook back; it is imported with
    python -m Postprocessing.run_evaluation.cli registry import <workbook>.xlsx --reason "..." --store DB
"""


def build_sheet_rows(registry: dict, inventory: pd.DataFrame, issues: pd.DataFrame, stations=None,
                     schema=None) -> tuple[pd.DataFrame, set]:
    """Rows of the 'Registry' sheet and the set of (row, column) cells filled automatically."""
    from ..inventory import decode, label_suggestions

    schema = schema or load_schema()
    inv = decode(inventory).set_index("run_label") if len(inventory) else pd.DataFrame()
    keys = SHEET_KEYS_FIRST + [k for k in schema if k not in SHEET_KEYS_FIRST]
    rows, auto = [], set()
    for i, run in enumerate(sorted(set(registry) | set(inv.index))):
        entry = registry.get(run) or {}
        rec = inv.loc[run] if run in inv.index else None
        status = "registered" if run in registry and rec is not None else ("NEW" if run not in registry else "not found")
        meta = dict(rec["metadata"]) if rec is not None else {}
        site = site_from_centre(meta, stations or [])
        if site:
            meta["site"] = site
        if rec is not None:
            meta["styles"] = list(rec["styles"])
            meta["hours"] = list(rec["hours"])
        sugg = {**label_suggestions(run), **{k: v for k, v in meta.items() if not k.startswith("meta.")}}
        if "site" not in sugg and meta.get("meta.site_from_file_prefix"):
            sugg["site"] = meta["meta.site_from_file_prefix"]
        row = dict(status=status, run_label=run)
        for k in keys:
            v = entry.get(k)
            if v is None and k in sugg:
                v = sugg[k]
                auto.add((i, k))
            row[k] = LIST_SEP.join(map(str, v)) if isinstance(v, list) else v
        rows.append(row)
    return pd.DataFrame(rows, columns=["status", "run_label"] + keys), auto


def write_sheet(path: str | Path, registry: dict, inventory: pd.DataFrame, issues: pd.DataFrame,
                stations=None, schema=None) -> None:
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    schema = schema or load_schema()
    reg_rows, auto = build_sheet_rows(registry, inventory, issues, stations, schema)
    guide = pd.DataFrame([dict(column=k, unit=s.get("unit", ""), applies_to=s.get("scope", "run"),
                               description=s.get("description", ""), checked_against=s.get("checked_against", ""),
                               where_to_find=s.get("where_to_find", "")) for k, s in schema.items()])
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        pd.DataFrame({"Instructions": INSTRUCTIONS.splitlines()}).to_excel(xw, sheet_name="Instructions", index=False)
        reg_rows.to_excel(xw, sheet_name="Registry", index=False)
        issues.to_excel(xw, sheet_name="Issues", index=False)
        guide.to_excel(xw, sheet_name="Field guide", index=False)
        yellow = PatternFill("solid", fgColor="FFF2B2")
        ws = xw.sheets["Registry"]
        cols = list(reg_rows.columns)
        for (i, k) in auto:
            ws.cell(row=i + 2, column=cols.index(k) + 1).fill = yellow
        for j, c in enumerate(cols, 1):
            ws.column_dimensions[get_column_letter(j)].width = 70 if c == "run_label" else (40 if c in ("hours", "notes") else 16)
            ws.cell(row=1, column=j).font = Font(bold=True)
        ws.freeze_panes = "C2"
        for name, widths in (("Issues", {1: 70, 2: 22, 3: 24, 4: 22, 5: 22, 6: 40, 7: 22, 8: 80}),
                             ("Field guide", {1: 26, 2: 8, 3: 10, 4: 60, 5: 60, 6: 60}), ("Instructions", {1: 120})):
            w = xw.sheets[name]
            for j, wd in widths.items():
                w.column_dimensions[get_column_letter(j)].width = wd
            for row in w.iter_rows(min_row=2):
                for cell in row:
                    cell.alignment = Alignment(wrap_text=True, vertical="top")


def _convert(value, typ: str):
    if value is None or (isinstance(value, float) and math.isnan(value)) or (isinstance(value, str) and not value.strip()):
        return None
    if typ == "list":
        return [s.strip() for s in str(value).split(",") if s.strip()]
    if typ == "float":
        return float(value)
    if typ == "int":
        return int(float(value))
    if typ == "bool":
        return value if isinstance(value, bool) else str(value).strip().lower() in ("true", "1", "yes")
    return str(value).strip()


def read_sheet(path: str | Path, schema: dict | None = None) -> dict[str, dict]:
    """Registry from the 'Registry' sheet of a check workbook (empty cells = unknown, left out)."""
    schema = schema or load_schema()
    df = pd.read_excel(path, sheet_name="Registry", dtype=object)
    if "run_label" not in df:
        raise ValueError(f"{path}: sheet 'Registry' has no run_label column")
    reg = {}
    for _, r in df.iterrows():
        lab = r["run_label"]
        if not isinstance(lab, str) or not lab.strip():
            continue
        entry = {}
        for k in df.columns:
            if k in ("status", "run_label"):
                continue
            v = _convert(r[k], schema.get(k, {}).get("type", "str"))
            if v is not None:
                entry[k] = v
        reg[lab.strip()] = entry
    return reg
