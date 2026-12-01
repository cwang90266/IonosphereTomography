# Run evaluation — operator's guide

For the people running the post-processing on the server. It covers what exists so far (milestones M0–M1) and
grows with each milestone; the full cycle with archiving support is completed in M7. Background and
definitions: `Documentation/Run_Evaluation_Database_Plan.md` (Section 4.6 describes the concept of
operations).

All commands are run from the repository's top folder:

```
python -m Postprocessing.run_evaluation.cli <command> --store DB ...
```

`DB` is the database folder on the server's local disk. It must **not** be inside the staging area.

## 1. Installation (once per machine)

The tool uses the repository's environment plus `pyarrow`, `PyYAML` and `openpyxl` (`duckdb` is optional).

```
pipenv install                                   # if the server uses the Pipfile
pip install -r Documentation/requirements.txt    # if it uses requirements.txt
```

Check: `python -m pytest Postprocessing/run_evaluation/tests -q` should end with "passed".

## 2. Creating the database (once)

```
python -m Postprocessing.run_evaluation.cli init --store DB
python -m Postprocessing.run_evaluation.cli validation import validation.yaml --reason "initial list" --store DB
python -m Postprocessing.run_evaluation.cli registry import run_registry_MIL_Aug2025.yaml --reason "initial registry" --store DB
```

`validation.yaml` lists the ISR and ionosonde files with their paths on the server:

```
stations:
  - {id: MIL_ISR,  type: isr,       code: MIL, path: /path/on/server/MILISR2025_nonan.nc}
  - {id: MIL_IONO, type: ionosonde, code: MIL, path: /path/on/server/MILIONO_Aug2530_2025.nc}
```

Every import needs a `--reason`; it is recorded in the database's change log.

## 3. Inventory and registry check (whenever runs are added or the registry is updated)

```
python -m Postprocessing.run_evaluation.cli inventory --roots ARCHIVE_ROOT [ARCHIVE_ROOT ...] --deep --store DB
python -m Postprocessing.run_evaluation.cli registry check registry_check_<date>.xlsx --store DB
```

* `inventory` lists every run folder under the roots: hours, conditions, styles, and the configuration
  recorded in the run's files.
* `--deep` also reads the headers of the large files (ensemble size, IRI sampling, spline transform). Use it
  on local disk. On a network or Drive mount, leave it out: opening those files can download them whole.
* `registry check` writes the workbook for the coworkers completing the registry (see
  `Documentation/Run_Registry_Guide.md`). When it comes back:
  `registry import registry_check_<date>.xlsx --reason "..." --store DB`, then run the check again.
* `registry export FILE.yaml` writes the current registry as YAML, for the repository.

## 4. One processing session

1. **Stage** the chosen run folders on the server's disk, keeping file times:
   `rsync -a NETWORK/<run_folder> STAGING/`
2. **Preview** what will be computed (nothing is written):
   `python -m Postprocessing.run_evaluation.cli plan --store DB --results-root STAGING`
3. **Extract**:
   `python -m Postprocessing.run_evaluation.cli extract --store DB --results-root STAGING`
   It can be stopped (Ctrl-C) and started again at any time; finished hours are not redone.
4. **Check** coverage and failures:
   `python -m Postprocessing.run_evaluation.cli report --store DB`
5. (From M4 on: archive the staged folders back before deleting them — see the plan, Section 4.6.4.)

`--runs RUN ...` and `--hours HOUR ...` restrict any of these to part of the staged data.

## 5. Changing a parameter

```
python -m Postprocessing.run_evaluation.cli params show --store DB
python -m Postprocessing.run_evaluation.cli params set peaks.f_top_km=500 --reason "why" --store DB
python -m Postprocessing.run_evaluation.cli plan --store DB --results-root STAGING     # shows what is now stale
```

`params history` lists all changes; `params diff HASH1 HASH2` compares two parameter sets.

## 6. Exporting results

```
python -m Postprocessing.run_evaluation.cli table --store DB --out results.csv     # or results.xlsx
```

Rows computed with an older definition or parameter set are left out of the export (and counted).

## 7. Troubleshooting

| Message | Meaning and action |
|---|---|
| `database is locked by {...}` | Another command is writing. Wait for it. If the message says the lock looks stale (the process no longer exists, e.g. after a crash), rerun with `--break-stale-lock`. |
| `validation data do not match the database's validation list` | A validation file was changed or moved since it was imported. Re-import `validation.yaml` with a reason. |
| `status=error` rows in `report` | The error text is in the `error` column (`table` or the Parquet files). Fix the cause, then `extract --retry-failed`. |
| `status=unavailable` | A required input does not exist for that hour (e.g. no saved ensembles). Not retried; it is a coverage limit of that run. |
| `warning: ... staged run(s) not in the registry` | Those runs are processed with configuration parsed from the folder name. Add them to the registry. |
