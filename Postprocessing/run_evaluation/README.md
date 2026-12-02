# run_evaluation — developer notes

Builds the run evaluation database described in `Documentation/Run_Evaluation_Database_Plan.md` (the
design; Sections 3–4 for storage and the collection tool, 8–9 for the definitions, 14 for the implementation
plan). Operators: see `Documentation/Run_Evaluation_Operator_Guide.md`. Column meanings:
`Documentation/Run_Evaluation_Data_Dictionary.md` (generated).

Status: milestones **M0** (foundations: store, configuration in the database, CLI, `status` and `peaks`
version 1) and **M1** (inventory, registry schema, effective configuration, registry check workbook).
Replaces the earlier `Postprocessing/feature_table` prototype.

## Layout

| Path | Role |
|---|---|
| `cli.py` | command line (`python -m Postprocessing.run_evaluation.cli ...`) |
| `engine.py` | `Database` (init/open), `plan`, `extract`, `report`, `table`, `compact` |
| `store/parquet_store.py` | append-only Parquet tables, latest extraction wins, `compact` keeps history |
| `store/config_store.py` | parameter / registry / validation snapshots inside the database, with change log |
| `store/lock.py` | single-writer lock (`<store>/LOCK`), stale-lock detection |
| `config/params.py`, `config/postproc_params_defaults.yaml` | parameter schema and defaults |
| `config/registry.py`, `config/validation.py` | run registry; validation data list with content hashes |
| `context.py` | finds staged hour folders; `HourContext` loads and caches inputs per hour |
| `extractors/` | one module per characteristic; contract in `extractors/base.py` |
| `datadict.py` | generates the data dictionary from the extractor declarations |
| `inventory.py` | scans run folders (hours, conditions, styles, configuration recorded in their files); folder-name suggestions |
| `config/registry_schema.yaml` | registry fields: unit, type, scope (run or boosted only), where recorded |
| `registry/` | run registry source files, one per campaign (`<site>_<YYYY-MM>.yaml`); imported with `registry import` |
| `tests/` | unit tests (synthetic data) and `test_realdata.py` (acceptance, needs staged runs) |

## The database folder

```
<store>/
  DATABASE                         marker and format version
  LOCK                             present while a writing command runs
  config/<kind>/<hash>.yaml        every version of params, registry, validation (immutable)
  config/<kind>.current            hash in force
  tables/<table>/part-*.parquet    rows; tables: one per extractor, plus config_log
```

## Writing an extractor

1. Create `extractors/<name>.py` with the declarations listed in `extractors/base.py` (`NAME`,
   `DESCRIPTION`, `LEVEL`, `TIER`, `VERSION`, `PARAMS`, `VALIDATION`, `NEEDS_DECODE`, `COLUMNS`) and
   `extract(ctx) -> list[dict]`. Rows normally carry `condition`, `style` (and `batch_index` if per batch).
   Declare every output column in `COLUMNS` (unit, description). Raise `Unavailable("...")` when a required
   input does not exist; any other exception is recorded as `status=error` and the session continues.
2. Add any new parameter to `config/postproc_params_defaults.yaml` (default, unit, description,
   needs_staging) and read it with `ctx.param(name)`; list it in `PARAMS`.
3. Register the module in `extractors/__init__.py`.
4. Add a unit test with a synthetic case (`tests/`), and an acceptance check on real data.
5. Regenerate the data dictionary: `python -m Postprocessing.run_evaluation.cli datadict --out
   Documentation/Run_Evaluation_Data_Dictionary.md`.

**Changing a definition:** write the change into the plan (Sections 8–9) first, then the code, then increase
`VERSION`. The version key (`VERSION | parameter hash | validation hash`) makes all affected rows stale; the
next `extract` recomputes them and the old rows remain as history.

## Tests

```
python -m pytest Postprocessing/run_evaluation/tests -q                 # unit tests, seconds
RUN_EVAL_RUN=/staging/<run> RUN_EVAL_VALIDATION=/path/validation.yaml \
  python -m pytest -m realdata Postprocessing/run_evaluation/tests      # acceptance on real outputs
```

## Dependencies

`pandas`, `numpy`, `pyarrow` (Parquet), `PyYAML`, `openpyxl` (Excel export); the package's own modules for
decoding. `duckdb` is optional, for SQL queries on the tables.
