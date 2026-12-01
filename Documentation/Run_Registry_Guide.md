# Completing the run registry — guide for coworkers

The run registry records, for every data-assimilation run folder, the configuration it was run with (ROI
radius, observation error, boost settings, parameterization style, ...). Run folder names were made by hand
and their conventions changed over time, so the evaluation of the runs relies on the registry rather than on
the names. This guide explains how to check and complete it.

## What you receive

A workbook `registry_check_<date>.xlsx`, produced by
`python -m Postprocessing.run_evaluation.cli registry check registry_check_<date>.xlsx --store DB`, with four
sheets:

| Sheet | Content |
|---|---|
| **Instructions** | a short version of this guide |
| **Registry** | one row per run folder found on the scanned drives, plus any registered run not found. Columns are the configuration fields. |
| **Issues** | what the check found: unregistered runs, missing values, values that disagree with the run's own files, hour lists that do not match |
| **Field guide** | what each column means, its unit, whether it applies to the boosted condition only, and where to find its value |

## What to do

Work in the **Registry** sheet:

1. **Rows marked `NEW`** are runs found but not yet registered. Their **yellow** cells were filled in
   automatically, either from the run's own files (reliable) or from the folder name (a guess based on the
   naming conventions used so far). Check every yellow cell. Correct it if it is wrong; otherwise leave it.
2. **Empty cells** are values nobody knows yet. Fill them in where you can. The `where_to_find` column of the
   **Field guide** says where. Typical sources:
   * the run's driver script settings: the `server` branch keeps them, as the "Pre-update commit" commits
     made before each code update;
   * the folder name;
   * the code default at the time of the run.
3. **Rows with issues** (see the **Issues** sheet):
   * *missing value*: as for empty cells;
   * *disagrees with run files*: the registry says one thing, the run's own files another. The files are
     usually right. Correct the registry, or note in `notes` why the files are misleading.
   * *hours differ*: the expected hour list and the hour folders found differ. Usually the run is incomplete
     or was re-run partly. Correct `hours` only if the registry's list is wrong.
   * *not in inventory*: a registered run that was not found on the scanned drives. Keep the row if the run
     is stored elsewhere; delete it if the run no longer exists.
4. Do not rename the `run_label` column, the run labels or the sheet. Lists (`styles`, `hours`) are
   comma-separated.
5. Use `notes` for anything worth knowing about a run: its purpose, known problems, or a run that supersedes
   it.

## Fields that need particular care

| Field | Why |
|---|---|
| `obs_sigma_tecu` | Not recorded in any run file. Only the driver settings or the folder name tell it (`Obs5`, `10TECUObsErr`). |
| `boost_horizontal_scale_km` | Not recorded in any run file. Folder names mention it only when it differs from the default (`200kmHorizontalBoostScale`). Otherwise it is the code default at the time of the run (500 km assumed). |
| `pca_retention_scale`, `pow_alpha` | PCA styles only. Not recorded in the run files. |
| `boost_amplitude`, `boost_horizontal_scale_km`, `boost_log_space` | Describe the **boosted** condition only. The `no_boost` condition of the same run has no boost, whatever these say. |

## Returning the workbook

Send the completed workbook back. It is imported with

```
python -m Postprocessing.run_evaluation.cli registry import registry_check_<date>.xlsx --reason "completed by <name>" --store DB
```

and a fresh check is produced to confirm nothing is left. The import is recorded in the database's change log
with your reason. The registry can also be exported as YAML (`registry export`) and kept in the repository
(`Postprocessing/run_evaluation/registry/`).
