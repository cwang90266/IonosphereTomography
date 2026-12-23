# Run evaluation — operator's guide

For the people running the post-processing on the server. It covers what exists so far (milestones M0–M6) and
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
cp Postprocessing/run_evaluation/config/validation_template.yaml validation.yaml   # then edit the paths
python -m Postprocessing.run_evaluation.cli validation import validation.yaml --reason "initial list" --store DB
python -m Postprocessing.run_evaluation.cli registry import Postprocessing/run_evaluation/registry/*.yaml --reason "initial registry" --store DB
```

The registry is one YAML file per campaign in `Postprocessing/run_evaluation/registry/` (`MIL_2025-08.yaml`,
`TRO_2025.yaml`, ...). Always import **all** of them together: an import replaces the whole registry.

`validation.yaml` is **written by the operator** (it is not in the repository, because the paths depend on the
machine): copy the template `Postprocessing/run_evaluation/config/validation_template.yaml`, replace each
`/path/on/server/...` with the file's real path, and delete the stations whose files you do not have. Keep the
edited copy (for example next to the database) for later re-imports. It lists the ISR and ionosonde files:

```
stations:
  - {id: MIL_ISR,  type: isr,       code: MIL, path: /path/on/server/MILISR2025_nonan.nc, isr_calibration: suspect}
  - {id: MIL_IONO, type: ionosonde, code: MIL, path: /path/on/server/MILIonosonde_Ne_Aug2530_2025.nc}
  - {id: TRO_ISR,  type: isr,       code: TRO, path: /path/on/server/TROISR2025_nonan.nc}
  - {id: TRO_IONO_MAY, type: ionosonde, code: TRO, path: /path/on/server/TROIonosonde_Ne_May1821_2025.nc}
  - {id: TRO_IONO_OCT, type: ionosonde, code: TRO, path: /path/on/server/TROIonosonde_Ne_Oct1417_2025.nc}
```

* `code` pairs an ISR with the ionosondes of the same site. Several ionosonde files (campaigns) per site are
  fine; each is its own calibration period.
* For ionosondes, list the **profile** files (`*Ionosonde_Ne_*.nc`), not the peak-only files
  (`MILIONO_*.nc`): the shape comparisons need the profiles.
* `isr_calibration: suspect` (default `ok`) makes the comparisons use the ionosonde-calibrated ISR profile.
  `nmf2_reference` (`isr` or `ionosonde`) defaults to `ionosonde` for a suspect ISR.

Every import needs a `--reason`; it is recorded in the database's change log. After the import the
validation products are computed (a few seconds per site) and a summary is printed, e.g.

```
[validation] MIL_ISR: 768 profiles, 1346 filled cells detected (file: 1346), 894 interior runs, ...
[validation] H8 MIL MIL_IONO#0: 61 matched profiles, c = 1.314 (log10 +0.119), IQR 0.035 dex
```

Check that the filled-cell count matches the file's own count where the file gives one, and look for
`UNSTABLE` (the ISR calibration factor varies by more than 0.1 dex within a campaign). To look at the
products: `validation export validation_products.xlsx --store DB`. They are recomputed automatically when a
validation file or one of their parameters changes; `validation derive --force` recomputes them by hand.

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
   It computes 10 hours at a time by default (see **Parallel processing** below). It can be stopped (Ctrl-C)
   and started again at any time; finished hours are not redone.
4. **Check** coverage and failures:
   `python -m Postprocessing.run_evaluation.cli report --store DB`
   The end of the report is the **"To archive"** list: runs whose `postproc/` folders now hold results that
   exist nowhere else.
5. **Verify** the postproc output: `python -m Postprocessing.run_evaluation.cli verify-postproc --results-root STAGING`
6. **Archive (manual):** copy the listed run folders back to network storage, keeping file times:
   `rsync -a STAGING/<run> NETWORK/` (only the new `postproc/` subfolders are actually transferred).
   Then either let the tool check the copy and tick the runs off:
   `python -m Postprocessing.run_evaluation.cli verify-archive --archive NETWORK --results-root STAGING --store DB`
   or tick them off by hand: `mark-archived RUN ... --reason "copied by <name>" --store DB`.
7. **Clear** a run from STAGING only once it is off the "To archive" list.

**Phase 0 (once):** existing npz extracts made by `Run_Scoring/extract_run_diagnostics.py` are copied into
their runs with `import-npz --npz-dir DIR --run-folder STAGING/<run> --store DB` (one run per call). They are
then used for the hours whose ensembles are no longer available, and appear on the "To archive" list.

**Cost of `reductions`** (Tier R): dominated by decoding each style's ensembles. Minutes per condition and
style for ANCHOR; the products are small (under 1 MB per condition and style).

`--runs RUN ...` and `--hours HOUR ...` restrict any of these to part of the staged data.

**Order and tiers.** `extract` always runs the extractors that read run files first, then `reductions` (Tier R,
writes `postproc/`), then the metrics computed from Tier R (Tier M: `ensemble_info`, `tec_stats`, `edp_stats`,
`peaks`). Tier M metrics are recomputed automatically when the Tier R products change.

**Parallel processing.** `extract --workers N` (default 10) computes N hours at the same time, each in its own
worker process; `--workers 1` is the old one-hour-at-a-time mode. Only the main process writes to the database,
so the database lock is unchanged: still **one `extract` per database**, and a second `extract` on the same
database stops with "database is locked". Points to know:

* **Memory sets the limit**, not the CPUs: a worker needs about 3–3.5 GB at its peak (`hour_rank`, decoding
  ensembles), so `N ≤ (free memory) / 3.5 GB`. Check with `free -g` while a session runs. If a worker is killed
  for lack of memory, `extract` stops with "a worker process died (most likely out of memory)"; the finished
  hours are kept, rerun with a smaller N.
* **Threads.** Each worker's numerical libraries (numpy/scipy BLAS) get `CPUs / N` threads (6 with 64 CPUs and
  10 workers), so the workers do not compete for the cores. `--threads T` overrides it.
* **The disk** can become the limit before the CPUs: many workers read large ensemble files at once. If the
  hours do not get faster with more workers, the staging disk is saturated.
* **Progress lines** of a worker's hour appear together when that hour is finished, so the first lines take a
  few minutes; hours finish out of order. Results are written to the database every `--flush-every` hours.
* **Stopping.** Ctrl-C, `kill PID` or a closed terminal stops the workers at once; the finished hours are
  saved and the hours being computed are redone next time. After `kill -9` the workers end by themselves
  within seconds; rerun with `--break-stale-lock`. For long sessions over ssh use `nohup`, `screen` or `tmux`.
* `s11b` is split further: one task per (hour, condition, style), so it is parallel even for a single hour.
  The hour's observation operator is built once and passed to its tasks through a scratch folder in the
  system temporary directory (`$TMPDIR`, one sparse operator per hour being split; removed at the end). It needs a few GB
  per task; choose N for it by memory as well (e.g. `--workers 4`).
* **Numerical threads and `s11`.** Results do not depend on the number of workers, but `s11` can depend
  slightly on the number of threads per worker: where its two starting points (prior, analysis) give almost
  the same misfit, a rounding difference can pick the other one (seen once, 0.108 vs 0.111 dex). Such rows
  are not stale; recomputing them with another `--threads` may change them within that margin.

**On-demand diagnostics.** `s11b` (best robust fit of the hour's TEC; several minutes and a few GB per hour and
style) is never run by default. Run it for selected hours: `extract --extractors s11b --runs RUN --hours HOUR ...`.
A profile is flagged `ro_inconsistent` only when it is an outlier among the hour's profiles (robust z > 3.5)
and its misfit exceeds the observation error (`s11b.rms_min`).

**Without staging.** After a parameter change or a new Tier M metric, recompute from the database's copy of the
Tier R products, with nothing staged:

```
python -m Postprocessing.run_evaluation.cli plan    --store DB --from-store
python -m Postprocessing.run_evaluation.cli extract --store DB --from-store
```

**What one hour costs** (4,000 km run, local disk): about 1 minute for the hour-level extractors
(`code_version`, `counts`, `ray_geometry`, `context`, `coverage`, `hour_rank`) and about 3 GB of memory at
the peak (`hour_rank`), per worker (see **Parallel processing**). `code_version` reads the
`hourly_summary.csv` of every hour of a run once per worker (to find the launches), so the first hour of each
run in a worker takes a little longer. `hour_rank` needs the observation error of each run. It takes the per-ray errors
from the run's own `<label>_config.json` (runs from 2026-12-10 on). Older runs use `obs_sigma_tecu` in the
registry, or `ObsN` / `NTECUObsErr` in the folder name. Without any of these the ranks are left empty. Correcting
`obs_sigma_tecu` in the registry later makes `hour_rank` stale, and the run must be staged again. If a run used a
receiver sigma table (`receiver_sigma_table_path`), that file must exist at the same path on the server;
otherwise the message column says so and the table's values are missing. `hour_rank` also computes the
"marginal" ranks: one dense matrix of 8 × (rays)² bytes per hour, which is 0.9 GB for 10,700 rays. Above
`rank.marginal_max_rows` rays (12,000) they are skipped.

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
| `a worker process died (most likely out of memory)` | Rerun `extract` with a smaller `--workers`; finished hours are kept. |
| `database is locked by {...}` | Another command is writing (only one `extract` per database; use `--workers` for parallel work). Wait for it. If the message says the lock looks stale (the process no longer exists, e.g. after a crash), rerun with `--break-stale-lock`. |
| `UNSTABLE` in the validation summary | The ISR/ionosonde NmF2 ratio scatters by more than 0.1 dex within a campaign; comparisons against the calibrated ISR carry a warning. Report it to the analyst. |
| `validation data do not match the database's validation list` | A validation file was changed or moved since it was imported. Re-import `validation.yaml` with a reason. |
| `status=error` rows in `report` | The error text is in the `error` column (`table` or the Parquet files). Fix the cause, then `extract --retry-failed`. |
| `warning: ... file times look reset by the copy` | The run was staged without keeping file times; the code version (H1) cannot be dated. Re-stage with `rsync -a` (or `cp -p`). |
| `verify-postproc` reports `checksum differs` / `missing` | A postproc file was changed or deleted after it was written. Re-run `extract --force --extractors reductions` for that run. |
| `status=unavailable` | A required input does not exist for that hour (e.g. no saved ensembles). Not retried; it is a coverage limit of that run. |
| `warning: ... staged run(s) not in the registry` | Those runs are processed with configuration parsed from the folder name. Add them to the registry. |
