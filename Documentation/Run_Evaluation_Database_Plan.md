# Run Evaluation Database — Post-processing and Evaluation Plan

Status: **draft for review** (2026-12-01; revised the same day with answers to the open questions).
Section 8 (metric catalogue) and Section 12 (intermediate results to save in future runs) are filled in
incrementally.

**Scope:** every run that can be found, Millstone Hill, Tromsø and Svalbard alike. Runs whose outputs lack some
intermediate data (for example older runs without saved ensembles) are included, with those statistics marked
unavailable (Section 4.1).

## 1. Purpose

Over the past weeks many data-assimilation runs have been made with different configurations: ROI radius,
observation error, IRI sampling, PCA retention, boost amplitude and horizontal scale, and parameterization
style and transform. Looking at them one PDF or one table at a time no longer supports conclusions about which
configuration choices matter. This plan describes:

1. a **run evaluation database**: detailed, consistently computed statistics for every run, hour and style,
   together with the configuration and context needed to interpret them;
2. the **collection tool** that fills it, working with the constraints of the server;
3. the **evaluation layer**: the comparisons, aggregations and reports built on the database.

The collection tool must work recursively in two ways:

* **Staging recursion:** only part of the run outputs fits on the server's local disk. The tool processes
  whatever is staged, updates the database, and is run again after the next batch is staged.
* **Metric recursion:** when a new characteristic is introduced, or an existing one or a validation data
  set changes, the tool recomputes just that characteristic for all runs and adds it to the database,
  without recomputing everything else.

## 2. Starting point

| Item | State |
|---|---|
| `Postprocessing/feature_table/` | Incremental extractor framework (committed and merged into `develop`). Per-extractor append-only CSV tables keyed by (run_label, hour); skips hours already done at the same extractor version and input signature; `extract` / `report` / `table` CLI. Extractors: `status`, `peaks`. Section 4 says how it will be extended. |
| Run registry | `run_registry_MIL_Aug2025.yaml` (draft, 27 entries; Millstone Hill-centred runs only; several TODO values). |
| `Postprocessing/tabulate_nmf2_hmf2.py` | Older one-shot tabulation (rewrites the whole CSV; walks the whole tree, which hangs on the Drive). To be retired once `peaks` replaces it. `peaks` reproduces its forecast/analysis values exactly. |
| `Run_Scoring/`, `Assimilation_Cycle/metrics.py`, `abel_consistency.py`, `isr_comparison.py`, `impact_vectors.py` | Existing metric code to be reused by extractors (peak retrieval, RMSE reduction, rank histogram, effective rank, Abel consistency, ISR reconstruction from saved ensembles, impact vectors). |
| Run outputs | On the server, with a subset on the shared Drive (`tomography_output`: 21 run folders today, 20 MIL Aug 2025 SPLINE runs and one May 2025 run). Many older runs (PCA styles, R2k pow runs) are no longer on the Drive. |

### What a run folder contains (relevant to extraction)

```
<run_label>/
  <YYYY-MM-DD_HHMMHHMM>/                      hour (assimilation window)
    hourly_summary.csv, mode_timing.csv        status, counts, timing per condition / style
    accepted_ro_observations.nc                RO observations used: per-obs metadata, per-ray TEC and geometry,
                                               Abel Ne profiles
    edp_samples.nc                             IRI prior samples (EDPs[height, geo_vertex, sample])
    dual_isr_errors.csv                        analysis error vs altitude at the ISR
    <condition>/                               no_boost | boosted
      <prefix>_<STYLE>_parameterized.nc        basis / transform of the style
      <prefix>_<STYLE>_ensembles/ensemble_batch_NNNN.nc   analysis state X[state, member]
      <prefix>_<STYLE>/                        per-style plots
      <prefix>_isr_comparison_cross_style/     pooled_rmse.csv (forecast/analysis RMSE vs altitude), plots
      <prefix>_impact_vectors_cross_style/     per-RO impact vectors
      <prefix>_cross_style_profiles/           per-RO profile plots
```

The full analysis ensemble is saved. Any statistic of the analysis field, at any location, can therefore be
recomputed after the run by decoding the ensemble. Decoding costs about 100 s per hour over the Drive and
should be faster on local disk.

## 3. Data model

### 3.1 Levels and keys

| Level | Key | Examples of content |
|---|---|---|
| L1 run group | `run_label` | configuration from the registry; site; period |
| L2 hour | `run_label, hour` | number of RO profiles and TEC rays; geophysical context; local time and solar zenith angle at the validation sites |
| L2b condition | `run_label, hour, condition` | boost on/off and its actual amplitude; status; elapsed time |
| L3 style | `run_label, hour, condition, style` | **most performance metrics** |
| L3 detail | L3 key + one detail key | per batch (`batch_index`), per altitude bin (`altitude_km`), per RO profile (`obs_label`), per validation station (`station`) |

Three points about the levels:

* **Metrics exist at every level, not only L3.** Some characteristics belong to the run group (L1; for
  example a run-level QC summary or the receiver mix over the whole period). Others belong to the hour (L2;
  for example observation counts, geophysical conditions, or prior spread at the validation sites). They are
  stored once at their own level and **inherited** by every L3 row below them when the analysis table is
  built. A per-style analysis can therefore filter or stratify on any L1 or L2 characteristic. Each extractor
  declares its level (L1, L2, L2b or L3), which fixes its key and how often it runs.

* **Condition is its own level.** `boosted`/`no_boost` sits between hour and style. Every L3 metric is keyed by
  condition, so boosted-minus-no-boost comparisons are paired by construction.
* **Some configuration belongs to a condition, not to the run group.** A run normally contains both a
  `no_boost` and a `boosted` condition. The boost settings (`boost_amplitude`, e.g. 0.2, 0.3 or 0.5;
  `boost_horizontal_scale_km`, e.g. 200 or 500; and the other `boost_*` settings) describe **only the
  `boosted` condition**. The database therefore uses an **effective configuration** per (run, condition):
  * the run-level configuration;
  * plus the boost settings for `boosted`;
  * with the boost settings set to "not applicable" (null) for `no_boost`.

  Consequences:
  * **Matching on effective configuration.** Comparisons are matched on the effective configuration. The
    `no_boost` conditions of two runs that differ only in boost settings have **the same** effective
    configuration: they are replicates, not a contrast.
  * **Replicates as a check.** Such replicates check reproducibility. Identical observations and prior
    should give identical or nearly identical results; any difference reveals random-seed or code-version
    effects.
  * **Pooling.** In pooled statistics the replicates are counted once (the mean over replicates per hour),
    so they do not get extra weight.
  * **Boost-setting comparisons** (amplitude, horizontal scale) use only `boosted` rows.
* **Every row carries the identity of its validation data.** Validation-dependent rows have a
  `validation_id` column, for example `MIL_ISR@<content-hash>` (Section 6). Comparisons against different
  versions of a validation file are never mixed silently.

### 3.2 Tables

The database is a set of long-format tables, one per extractor, joined on the keys above:

* **L1:** `runs`, generated from the registry (configuration columns, parse source, notes), plus L1 metric
  tables.
* **L2:** `hour_context` (Section 7) plus L2 metric tables.
* **L3 scalar tables:** for example `status`, `peaks`, `isr_errors`. One row per L3 key, or per L3 key plus
  batch.
* **L3 detail tables in long format.** Profiles and per-RO statistics stay tabular, with one row per
  (L3 key, detail key):
  * `profile_stats`: altitude bin × metric;
  * `ro_stats`: RO profile × metric.

  These are larger tables but the same kind of object. A 2 km altitude bin over 85 levels × 4 styles ×
  2 conditions × 40 hours × 50 runs is about 1.4 M rows, which is small for Parquet.

A wide "analysis table" is produced on demand by the `table` step: one row per L3 key, with all L3 scalar
metrics plus the inherited L1 and L2 columns (prefixed `run.` and `hour.`) and the configuration. It is not
stored as the primary record.

### 3.3 Storage

* **Location:** the database lives in a folder on the **server's local disk**, outside the staging area. Its
  path is an argument (`--store`). It is backed up to the Google Drive by hand. Because it is a folder of
  Parquet files, a backup is a plain folder copy, and a copy can be queried on a laptop.

Two changes from the current CSV store:

* **Format: per-session Parquet part files.** Each extraction session writes new rows to its own file:
  `<store>/<extractor>/part-<session-id>.parquet`.
  * No file locking, and nothing is rewritten, so a crash cannot corrupt earlier results.
  * Only one `extract` session writes to a database at a time, enforced by a lock file (Section 4.6.4).
    The format itself would allow concurrent writers; the lock keeps operations simple.
  * Parallel work happens inside one session (added 2026-12-22): `extract --workers N` (default 10) computes N
    hours at a time in spawned worker processes, which return their rows to the main process; only the main
    process writes. Extractors that declare `units(ctx)` / `extract_unit(ctx, unit)` (S11b: one part per
    condition and style) are split into one task per part, and the parts of an hour are merged into the same
    rows as a sequential run (an error in any part makes the hour `error`). Each worker's BLAS threads are
    limited to CPUs / N.
  * Part files are typed and compressed, and are read as one table, for example with DuckDB
    `read_parquet('<store>/peaks/*.parquet')` or with pandas.
  * The latest row per key (by `extracted_utc`) wins.
  * A periodic `compact` step merges the part files into fewer, larger files. It keeps superseded rows as
    history (Section 4.5). Superseded rows are removed only by an explicit `prune`, which is not part of
    routine operations.
* **Query layer: DuckDB.** It queries the Parquet store directly, without a database server. SQLite is
  avoided because a single-file database is harder to back up while in use and is unsafe if a copy is
  queried from a shared drive.

## 4. Collection tool

The collection tool extends `Postprocessing/feature_table`. It is renamed to `run_evaluation` only if the
scope grows enough to justify it.

### 4.1 Staging recursion (existing behaviour, kept)

* At each session the data are staged on the server's local disk and the staging root is given as an input
  argument (`--results-root`).
* `extract` finds the run trees and hour folders under the staging root(s). It never walks the whole tree, so
  it does not hang on the Drive.
* An hour is processed by an extractor only when one of these holds:
  1. it has no row yet;
  2. the extractor's version key changed;
  3. the hour folder changed (input signature);
  4. the last attempt failed and `--retry-failed` is given.
* Runs that are not staged are not counted as failed.
* Failures are stored with their message.
* **Unavailable is a separate outcome from failed.** Each extractor checks that its required inputs exist,
  for example saved ensembles, `accepted_ro_observations.nc` or the `*_parameterized.nc` basis. If they don't,
  it records `status=unavailable` with the missing input named. Such hours are not retried and are not listed
  as "to stage". They show up in `report` as a coverage limit of that run, so older runs contribute whatever
  statistics their outputs allow.
* `report` lists coverage per run and extractor against the registry, and which runs still need staging.
* The store must sit outside the staging area.

### 4.2 Metric recursion: two tiers

Re-staging every run whenever a new metric is defined is the expensive part. Extraction is therefore split
into two tiers:

* **Tier R, reductions.**
  * **What they are:** compact intermediate products per (L3 key), from which most metrics can later be
    computed without the raw run outputs. They are written to the `postproc/` subfolder of each hour folder,
    so they are archived with the run, and mirrored in the database (Section 4.6.3).
  * **What they contain:** decoded ensemble mean, spread, and selected quantiles of
    1. the forecast and analysis density profiles at each validation site (ISR, ionosonde);
    2. the profiles at each RO tangent-point location (`extra_lat/lon_tecmax_tangent`);
    3. the model-predicted TEC for every accepted RO ray and IGS ray, from the forecast and analysis means
       through the package's own observation operator;
    4. optionally, a coarse 3-D mean and spread field, for example 1° × 10 km.
  * **Size:** a few MB per hour, so the whole archive fits on the shared store.
  * **Re-staging:** needed only when a new kind of reduction is required.
  * **Sources, in order of preference:**
    1. products saved by the assimilation code itself (future runs; Section 12);
    2. existing npz extracts written by `Run_Scoring/extract_run_diagnostics.py`, kept in
       `<hour>/postproc/npz/` (Section 4.6.3), for runs whose ensembles are no longer available. These already hold the observed and forecast/analysis ensemble-mean TEC per
       ray (`y`, `Yf`, `Ya`, E-region parts `YEf`/`YEa`), tangent altitude and occultation index, and the
       forecast and analysis mean, std and log10 std at each ISR station. Tier R is computed from them where
       they exist.
    3. the raw run outputs: decoded ensembles plus the observation operator.

    Products the npz files lack are marked `unavailable` for those runs. Examples are the ionosonde-site
    and RO tangent-point profiles, and the spread of predicted TEC. *As implemented (M4):* one file
    `postproc/reductions/<condition>_<style>.nc` per condition and style with: per batch and reference point
    (ROI centre and validation stations in the ROI) the forecast and analysis mean, std, std of log10 Ne and
    the 5/50/95 % quantiles (`reductions.quantiles`); per ray the observed TEC, its batch and the predicted TEC
    of the prior, the final analysis and the ray's own batch forecast and analysis, their ensemble spread and
    the E-band part; prior and final profiles at each RO tangent point; prior and final mean and log-spread on
    the grid. npz-based products hold the ISR references and the prior/final TEC only; the attribute
    `unavailable` lists the rest. Each Tier R row records its source
    (`saved`, `npz` or `raw`), and where two sources exist for the same run, verification (Section 10)
    compares them.
* **Tier M, metrics.** These are computed from Tier R products plus validation data.
  * **New metric:** a new metric is a Tier M extractor. It runs over the store alone in minutes, with no
    staging.
  * **Changed validation data:** the Tier M extractors that depend on that data set re-run (Section 6).

Each extractor declares its tier, its inputs (raw run files, Tier R products, validation sets) and its version
key. The driver uses these declarations to decide what to run.

* **`plan` subcommand (new):** a dry run that lists, per extractor, how many L3 keys are missing or stale
  and whether staging is needed.
* **Raw-only metrics:** some metrics will always need raw files, for example ensemble rank histograms
  against observations that are not in the reductions. These are marked `needs_staging`, and the report
  shows which runs to stage for them.

### 4.3 Versioning and provenance

Each row records:

* `extractor`, `extractor_version` (code version plus result-affecting options);
* `input_signature` (raw files or reductions used);
* `validation_id` (if any);
* `code_commit` (git hash of the repository at extraction);
* `extracted_utc`, `session_id`, `host`.

### 4.4 Robustness

Each extractor is isolated: one extractor's failure on an hour does not stop the others. The decoded
reconstruction is shared and cached per hour, so several decode-based extractors cost one decode.

* **Parallelism:** a `--workers N` option processes hours in separate processes, each writing its own part
  file.
* **Resume:** an interrupted session resumes on the next run because completion is tracked per row, not per
  session.

### 4.5 Parameters and their changes

All parameters that affect extracted values form one parameter set, held **in the database itself**.
Extractors read their parameters only from the database's current parameter set: no hard-coded values, and
no values taken from files outside the store. Once post-processing has started, **a change to any parameter
value must update the database.** This works as follows:

* **The database holds the parameters.** The store folder contains a `config/` area that is part of the
  database:
  * `config/params/<hash>.yaml`: every parameter set ever used, one file per set, named by the hash of its
    canonical form (sorted keys, normalised numbers), never modified;
  * `config/params_current`: the hash of the set in force;
  * the `params_log` table: one row per change, with the hash, the previous hash, UTC time, user, host,
    the reason (required; `--reason`), and the first session that used it.

  The database is therefore self-describing. Every stored row can be traced to the exact parameter values
  that produced it, and a backup copy of the store (Section 3.3) carries its parameters with it.
  Reprocessing a database needs only the database, the code and the staged run outputs.
* **Changing parameters.** A `params` subcommand sets them:
  * `params show` prints the current set, with defaults marked;
  * `params set NAME=VALUE ... --reason "..."` changes values;
  * `params import FILE --reason "..."` replaces the set from a YAML file;
  * `params diff HASH1 HASH2` compares two sets;
  * `params history` lists the changes.

  `params set` and `params import` write a new set, update `params_current` and add a `params_log` row.
  `extract` has no parameter overrides; it always runs with the current set and records its hash on every
  row. A `postproc_params.yaml` file in the repository holds only the **initial defaults** used to create a
  new database (`init`). After that the database is the authority, and the repository file is not
  consulted.
* **The other configuration inputs are stored the same way.** These are the run registry (Section 5), the
  validation-data list (`validation.yaml`, with content hashes of the data files; Section 6) and
  `code_changes.yaml` (Section 5.1). Each is kept as hashed snapshots in `config/`, with a current pointer and
  a log. A change to any of them makes the dependent rows stale, exactly as a parameter change does. Each
  row records the hashes of the configuration it depends on.
* **Dependencies are declared.** Each extractor declares the parameters it depends on. Its version key is
  `<code VERSION>|<hash of the values of its declared parameters>`, so a change to an unrelated parameter
  does not touch it.
* **A change makes rows stale.** When a value changes, every row of the dependent extractors becomes stale.
  The `plan` subcommand lists them, and the next `extract` recomputes them.
* **Where recomputation happens depends on the parameter:**
  * **From the store, no staging needed:** parameters that act only on values already stored at a finer
    level, such as summary thresholds applied to the per-RO-profile table.
  * **Staging needed:** parameters that change the finer-level values themselves (tolerances, band edges,
    sampling). These need the raw geometry or Tier R products. Tier R products are in the store, so
    staging is needed only where a parameter acts on raw files; `report` then lists the runs to stage.
* **Old rows are kept** and tagged with their parameter hash, so results under old and new settings can be
  compared. `table` and the evaluation layer use the current parameter set by default and refuse to mix
  parameter sets within one extractor's columns.
* **Reports name their parameters.** Every report or table exported from the database (`table`, the
  evaluation layer) records the parameter and configuration hashes it used, so an exported result can be
  matched to its settings.

Parameters defined so far (defaults confirmed 2026-12-01):

| Parameter | Default | Used by | Change needs staging? |
|---|---|---|---|
| `peaks.f_top_km`, `peaks.e_top_km`, `peaks.e_bottom_km`, `peaks.e_valley_top_km`, `peaks.e_min_prominence_dex` | 450, 150, 90, 200, 0.05 | `peaks` v2 / S9 | No once `peaks` runs on Tier R profiles; yes for the current raw-decode version |
| `coverage.eps_weight` ($\varepsilon_F$) | $10^{-9}$ | H4–H4c | Yes (raw geometry), unless the nonzero sets are stored |
| `coverage.eps_path_m` ($\varepsilon_H$) | $10^{-3}$ m | H4–H4c | Yes (raw geometry) |
| `bands.edges_km` | 150, 450 (bands `E`, `F`, `topside`) | H4a, H4b, H4c, H7 F-band variant | H4a–c: yes; H7: no if per-ray distances are stored (below) |
| `operator.num_segments` | 1000 (the assimilation's default) | H4, H9 operator | Yes |
| `h1.launch_gap_min` | 60 min | H1 launches | No |
| `geometry.los_num_segments` ($N$) | 200 | H5 | Yes |
| `geometry.ray_endpoint_tol_km` | $10^{-6}$ | H5 | Yes |
| `h5.profile_mean_cut` | 0.9 | H5 hour summary | No (per-RO table) |
| `h6.tangent_thresholds_km` | 100, 150, 200, 300 | H6 hour summary | No (per-RO table) |
| `h7.distance_thresholds_km` | 250, 500, 1000 | H7 hour summary | No (per-RO table) |
| `h7.bin_km` | 10 km | H7 per-profile minima by tangent-altitude bin | Yes |
| `rank.thresholds`, `rank.center_radii_km`, `rank.spectrum_rel_floor`, `rank.noise_*`, `rank.marginal_max_rows` | see 8.0b.14, 8.0b.14a | H9–H9b | see below |
| `context.sza_day_max_deg`, `context.sza_night_min_deg` | 85°, 100° | context day/terminator/night class | No |
| `summary.percentiles` | 10, 50, 90 | all hour summaries | No |
| `rank.thresholds` ($\tilde\tau$) | 1 | H9–H9b | No (spectrum stored) |
| `rank.center_radii_km` ($R_c$) | 0 (column), 250, 500, 1000 | H9a, H9b | Yes |
| `rank.spectrum_rel_floor` | $10^{-7}$ | H9–H9b (stored spectrum) | Yes |
| `obs_sigma_tecu` (registry, not a parameter) | per run | H9–H9b | Yes: part of H9's input signature (8.0b.14a) |
| `tec.rel_floor_tecu` ($y_{\min}$) | 1 TECU | S5 | No (per-ray Tier R product) |
| `edp.isr_max_dt_min` ($\Delta t_{\max}$) | 30 min (window $\pm 30$ min) | S7, S8 | No (Tier R station profiles) |
| `edp.iono_bottomside_only` | true | S7, S8 | No |
| `edp.gate_weighting` | none | S7, S8 | No |
| `summary.batch_reduce` | mean | S7, S8 L3 scalars | No |
| `isr.rel_sigma_floor` ($\rho_{\min}$) | 0.05 | S7u, S11 | No |
| `isr.reliable_rel_sigma` ($\rho_{\max}$) | 0.3 | S7u | No |
| `s11.r_max_dex` | 0.1 dex | S11 flag | No |
| `s11.max_iter`, `s11.rtol` | 50, $10^{-6}$ | S11 | Yes (needs decoding) |
| `s11b.huber_k` | 2 | S11b | Yes |
| `s11b.z_max` | 3.5 | S11b flag | No (per-RO values stored) |
| `isr.fill_interior_policy` | `drop_all` | filled gates (8.0d.1) | No |
| `validation.iono_match_max_dt_min` | 30 min | H8 | No |
| `validation.isr_calibration_mode` | `per_period` | H8, `isr_cal` | No |
| `validation.period_gap_days` | 7 days | H8 calibration periods | No |
| `h8.unstable_iqr_dex`, `h8.ref_disagree_dex`, `h8.ref_disagree_hmf2_km` | 0.1, 0.15 dex, 20 km | H8 flags | No |
| `h8.shape_min_peak_fraction` ($\eta$) | 0 (whole bottomside) | H8 shape difference | No |

**Keeping threshold changes cheap.** Threshold and summary parameters act on the per-RO-profile table
`ro_geometry`, so changing them never needs staging. For the band-dependent H7 variant, `ro_geometry` also
stores, for each profile and reference point, the minimum distance per altitude bin. The bins are
`h7.bin_km` (10 km) wide, at multiples of 10 km (so H5–H7 never need the grid file). Band minima for any edges
at 10 km multiples then follow from the store.
Similarly, H4–H4c store per-hour, per-level counts of observed and total nonzero entries (8.0b.2). Any band
edges at model heights can then be re-aggregated without staging. Only the tolerances and the ray sampling
remain staging-dependent.

### 4.6 Concept of operations (OPSCON)

This section describes how the tool is used in practice: where things live, what one processing session
does, how the database is kept and backed up, and what happens when parameters, metrics, validation data or
the registry change.

#### 4.6.1 Where things live

| Place | Contents | Notes |
|---|---|---|
| **Network storage / remote backup drives** (archive) | the run folders, MIL- and TRO-centred alike. **After post-processing, each hour folder also contains a `postproc/` subfolder** (4.6.3) | The authoritative copy of every run. Folders are staged from here and archived back here **by hand**; the tool does not access this location. |
| **Server local disk: staging area** | the run folders being processed in the current cycle | Temporary. Emptied after a run is archived. |
| **Server local disk: database** (`--store`) | the evaluation database: tables, parameter sets, registry and validation snapshots, logs | Permanent working copy. Never inside the staging area. |
| **Google Drive** | dated backup snapshots of the database; exported tables and reports | Updated by hand after each cycle (4.6.6). Not used for processing. |
| **Git repository** | the tool's code; the initial parameter defaults; the registry source files maintained by coworkers | The code commit used is recorded in every database row. |

#### 4.6.2 The database files, for readers new to Parquet and DuckDB

* **Parquet** is a file format for tables, used in the same way as CSV, but:
  * each column keeps its type (numbers stay numbers, times stay times);
  * the data are compressed;
  * reading selected columns is fast.

  A Parquet file cannot be opened in a text editor or in Excel directly. It is read with Python
  (`pandas.read_parquet`) or with DuckDB.
* **DuckDB** is a small database engine that runs inside Python (installed with `pip install duckdb`), with
  no database server to install or administer. It reads Parquet files in place and answers SQL queries on
  them, for example:

  ```python
  import duckdb
  duckdb.sql("""SELECT run_label, style, avg(rmse_log) FROM '<store>/edp_stats/*.parquet'
                WHERE condition = 'boosted' AND band = 'all' GROUP BY ALL""").df()
  ```
* **The database is a folder.** It holds one subfolder per table, each with one or more Parquet files, plus
  `config/` (parameters, registry, validation list; Section 4.5) and `logs/`.
* **Copying.** Copying the folder copies the whole database, so a backup is a folder copy, and a copy can be
  queried on any computer.
* **For non-Python users,** the `table` and evaluation commands export CSV and Excel files, so no one has to
  use DuckDB.

#### 4.6.3 Intermediate products travel with the run

Post-processing writes its intermediate products **into the run folders themselves**, in a `postproc/`
subfolder of each hour folder:

```
<run_label>/<YYYY-MM-DD_HHMMHHMM>/
    ...                                  run outputs (unchanged)
    postproc/
        npz/<hour>.npz                   extract_run_diagnostics.py extract (TEC per ray, station profiles)
        reductions/<condition>_<style>.nc   Tier R products (Section 4.2)
        manifest.json                    what was written, when, by which code commit and parameter set, checksums
```

* **Why in the run folder.** The intermediate products are archived together with the run they were derived
  from. A run that is staged again later brings its intermediate products with it, so a new metric that needs
  only the intermediate products needs only the small `postproc/` subfolders staged, not the full run
  outputs.
* **Mirror in the database.** The database also keeps a copy of the Tier R products (`<store>/reductions/`;
  a few MB per hour), so most new metrics can be computed with nothing staged at all. If disk space on the
  server becomes short, the mirror can be dropped. Staging the `postproc/` subfolders then takes its place.
* **Existing npz extracts.** The npz files made so far by `extract_run_diagnostics.py` (kept elsewhere
  today) are copied into `postproc/npz/` of their hour folders once, as part of phase 0.
* **Consequence for archiving.** After post-processing, **a staged run folder has changed**: it contains
  `postproc/`. It must be archived back to network storage before it is removed from the staging area
  (4.6.4, step 7). Otherwise the intermediate products are lost.

#### 4.6.4 The processing cycle

```
 network storage ──(1) stage──▶ server staging ──(3) extract──▶ database (server disk)
       ▲                            │   writes postproc/              │
       └────(7) archive back────────┘                                 └──(9) backup──▶ Google Drive
   (1), (2), (7), (8): manual          (3)–(6), (9): tool
```

One cycle processes the runs that fit on the server's disk. It is repeated until `report` shows everything
done.

**Division of work.** Staging (step 2), archiving (step 7) and clearing the staging area (step 8) are done
**by hand** by the team. The tool never reads from or writes to network storage, and network paths are not
part of its configuration. The tool supports the manual steps with lists and an optional check, marked
"helper" below.

1. **Choose what to stage.** `report` lists the runs that still have missing or stale results, and whether
   they need full staging or only their `postproc/` subfolders. Choose a set that fits the free disk space;
   the tool prints the size of each run.
2. **Stage (manual).** Copy the chosen run folders from network storage to the staging area **preserving
   file times** (`rsync -a SOURCE/ STAGING/`). File times are evidence for the code version (Section 5.1). A plain copy
   that resets them loses that evidence. The tool checks that times look preserved and warns otherwise.
3. **Preview.** Run `plan --results-root STAGING`. It lists, per extractor, the hours it will compute, skip
   (already done) or mark unavailable. Nothing is written.
4. **Extract.** Run `extract --results-root STAGING --store STORE`. It:
   * writes new rows to the database;
   * writes `postproc/` into each processed hour folder;
   * mirrors Tier R to the database.

   It can be interrupted and restarted at any time; finished hours are not redone. Only one `extract` runs
   at a time per database, enforced with a lock file.
5. **Check.** `report` shows coverage and failures. Failed hours keep their error message, so they can be
   fixed (for example a missing input) and redone with `--retry-failed`.
   * `report` also shows the **"to archive" list**: every run folder whose `postproc/` content was written or
     changed since it was last marked archived.
   * These folders now contain results that exist nowhere else.
6. **Verify the postproc output.** `verify-postproc --results-root STAGING` checks that every processed hour
   has a complete `postproc/manifest.json` and that the checksums match.
7. **Archive (manual).** Copy the folders on the "to archive" list back to network storage
   (`rsync -a STAGING/<run> NETWORK/`).
   * Only the new `postproc/` subfolders are transferred; the run outputs are unchanged.
   * **Helper:** `verify-archive --archive PATH --results-root STAGING`. The archive path is typed at the
     time; it is not stored. It compares the archived `postproc/` files with their manifests and, if they
     match, marks the runs as archived in the database, which removes them from the "to archive" list.
   * The check is optional. A coworker can instead tick the runs off by hand (`mark-archived RUN ...`).
8. **Clear the staging area (manual).** Delete a run folder from staging only after it is off the "to archive"
   list. Deleting earlier loses its intermediate products. They could be regenerated, but only by staging
   and processing the run again.
9. **Back up the database.** Back it up after each cycle, or at least daily during a campaign (4.6.6).

#### 4.6.5 Other maintenance cycles

| Event | What to do | Staging needed? |
|---|---|---|
| A parameter value changes | `params set NAME=VALUE --reason "…"`, then `plan` shows the stale rows, then `extract` | Usually none; only for parameters marked "yes" in Section 4.5 |
| A new metric is added | Write the extractor, commit it, then `plan` and `extract` | None if it uses Tier R products, which are in the database mirror; otherwise the `postproc/` subfolders or full runs, as `plan` reports |
| An extractor is corrected | Increase its `VERSION`, commit, then `plan` and `extract` | As for a new metric |
| Validation data change (new or revised file) | Update and import `validation.yaml`, then `plan` and `extract` | None for metrics computed from Tier R products |
| The registry is updated by coworkers | `registry check` produces the completeness sheet; after it is filled in, `registry import FILE --reason "…"` | None; only the configuration columns change (Section 5) |
| New runs are made | Add them to the registry and stage them in the next cycle | Yes, once |

Superseded rows stay in the database, tagged with their parameter set, code version and validation version
(Section 4.5). Results computed before and after a change can therefore be compared.

#### 4.6.6 Backup and restore

* **Backup.** `backup --store STORE --to "<Google Drive>/…/tomography_postproc/run_evaluation_db/"`:
  1. compacts the database (merges the part files; all rows, including superseded ones, are kept);
  2. writes a dated snapshot `run_eval_db_<YYYYMMDD_HHMM>/` with a checksum manifest;
  3. copies it to the destination.

  It runs only when no `extract` is running. The Google Drive copy is a backup and a read-only copy for
  analysis on laptops. Processing is never run against it.
* **Retention.** Snapshots are kept for at least the last 10 cycles, and permanently for any snapshot used
  in a report. Every report records its snapshot name.
* **Restore.** Copy a snapshot back to the server's disk and point `--store` at it. The database is
  self-describing: it holds its parameters, registry and validation snapshots (Section 4.5). After a restore,
  `plan` shows what has to be redone to catch up, for example the cycles made after the snapshot. The
  `postproc/` subfolders on network storage are not affected by a restore.
* **What is not backed up by this command:** the run folders and their `postproc/` subfolders. They are
  protected by the network storage archive (step 7).

## 5. Run registry (L1)

The registry is maintained by hand, in YAML, keyed by run folder name.

* **Scope:** extend it from MIL Aug 2025 to all runs, including other sites, other periods such as
  `may2025_ROI3000kmRadius_0p3Boost`, and the SPLINE and 10 TECU observation-error runs added since the draft.
* **Split:** one file per campaign, `registry/<site>_<period>.yaml`, all loaded together.
* **Schema:** a fixed set of configuration keys, each with units and a code default:
  * `site`, `roi_center`, `roi_radius_km`, `obs_sigma_tecu`, `ro_los_fraction_required`,
    `iri_sampling_scale`, `pca_retention_scale`;
  * `boost_amplitude`, `boost_horizontal_scale_km` and any other `boost_*` key: **apply to the `boosted`
    condition only**. They are stored as run-level fields for convenience, and the effective configuration
    of `no_boost` sets them to null (Section 3.1). Should a future run carry boost variants as more than
    one boosted condition, a `conditions:` block per condition takes over;
  * `styles`, `spline_transform`, `pow_alpha`;
  * `period`, `hours`, `notes`.
* **Checks:** a `validate` subcommand flags unknown keys, missing values, and mismatches between the
  registry and the run's own metadata, such as `hourly_summary.csv` boost amplitude and the
  `parameterized.nc` `Parameterization_*` attributes.
* **Source of truth:** where a run's own metadata records a parameter, that value wins and the registry value
  is checked against it.
* **Inventory:** an `inventory` command lists every run folder under a given root (the remote backup drives
  or the staging area) with its hours, conditions and styles. It is the starting point for completing the
  registry; open values are marked `null` with a TODO for you to fill in.
* **Registry updates and completeness.** The registry is expected to change as coworkers check it for
  completeness. The tool works with whatever version is current:
  * **Import.** A new version is imported with `registry import FILE --reason "..."`. It is stored as a
    snapshot in the database (Section 4.5), with the previous versions kept.
  * **What a change affects.** Extracted metrics do not depend on the registry; they come from run outputs,
    validation data and parameters. A registry change therefore does **not** trigger re-extraction. It
    changes the L1 configuration table, and every table and report built from it picks up the new values
    on the next `table` call.
  * **Exceptions.** Fields that select validation stations or the site (`site`, `roi_center`) make the
    station-dependent rows of the affected runs stale.
  * **Unregistered runs** are processed anyway, with configuration parsed from the folder name
    (`config_source = label-parse`), and listed by `validate`.
  * **Completeness report for coworkers.** `registry check` writes a list from the inventory (Section 5) and
    the current registry. It lists:
    1. run folders found but not registered;
    2. registry entries with missing (`null`) values;
    3. entries whose values disagree with the run's own metadata (boost amplitude, ROI centre and radius,
       style parameters, observation-error settings where recorded);
    4. registered runs whose hour list does not match the hour folders found.

    It is written as a spreadsheet so coworkers can fill in the gaps, and re-imported with
    `registry import`.
* **Site assignment:** the Tromsø- and Millstone Hill-centred runs are on the remote backup drives. The site
  is first taken from the run label, which usually contains `MIL` or `TRO`. It is then confirmed from the run's
  own metadata: the ROI centre (`roi_center_lat/lon` in `accepted_ro_observations.nc`, or `Lat`/`Lon` of
  `edp_samples.nc`) is compared with the coordinates of the ISR stations in `validation.yaml`. A mismatch,
  or a label without a site code, is reported by `validate`. A run centred on another site, such as the
  earlier Svalbard-centred runs, is assigned the nearest station.

### 5.1 Code version of each run

The run outputs do not record the code version. It is reconstructed from three pieces of evidence, which
were checked on 2026-12-01:

1. **When each hour was computed.** File modification times in the hour folder (`hourly_summary.csv`, the
   ensemble files) are the server's write times. The Google Drive copy preserves them. Subtracting
   `elapsed_seconds` gives the start time. Example:
   * `…ROI2000kmRadius_Op3Boost_LinearSpline`: hours written 2026-11-22 23:00 to 11-23 02:00 UTC.
   * `…ROI4000km…PowerLaw2Spline_500km…`: hours written 2026-11-29 10:00 to 11-30 03:00 UTC.
2. **What the server was running at that time.** The `server` branch is the deployment history of the
   server checkout (`/home/knelson/src/IonosphereTomography`, visible in the saved `hyper_params`).
   * Each update is a merge of `develop` into `server`, usually preceded by a "Pre-update commit" that
     commits the local edits made on the server since the last update.
   * A driver process keeps the code it loaded when it was **launched**, and it computes hours in parallel
     (a pool of workers; checked in M3: in the 4,000 km 500 km-boost run, about 18 hours started between
     06:18 and 06:30 UTC on 29 Nov and later hours started as earlier ones finished). The hours of a run are
     therefore grouped into **launches**: chains of overlapping hour computations, with a new launch when an
     hour starts more than `h1.launch_gap_min` (60 min) after all earlier hours ended. The library code of an
     hour is the last first-parent `server` commit before the start of its launch.
   * *Correction (M3, 2026-12-01).* The examples first quoted here (`4bde5b5`, `d67eb86`) were derived from
     end times, not launch starts. For the 4,000 km 500 km-boost run the launch started 2026-11-29 06:18 UTC,
     36 minutes after `9ba12c3` was merged on the server (05:42 UTC), so that run used `9ba12c3`.
   * The local edits are almost all **driver-script configuration**: ROI, run label and boost scale in
     `run_hourly_*_boost_compare.py`. The pre-update commit that follows a run shows the driver
     configuration that was in effect, which also cross-checks the registry.
3. **Output fingerprints.** Columns, attributes and files first written by a known commit bound the version
   from below. They are found with `git log -S'<string>'`. Examples:
   * `boost_log_space` column → `35d49b6` (2026-09-27);
   * `boost_taper_floor` → `ee9a706` (2026-09-30);
   * `<day>_ro_hourly_status.csv` → `36b7bc3` (2026-10-20).

   These are the fallback when modification times are not trustworthy, and a consistency check when they
   are.

The L2 extractor `code_version` records per hour:

* the start and end time of the computation, and the start, number and size of its launch;
* the deployed `server` commit at the launch start, and the `develop` commit it merged; also the commit at
  the hour's own start and end;
* the fingerprint lower bound;
* a confidence label:
  * `time+branch`: times and branch agree with the fingerprints;
  * `ambiguous`: the `server` branch moved between the launch start and the hour's start (code merged
    during a launch; whether new workers picked it up is unknown);
  * `fingerprint-only`;
  * `inconsistent`: flagged for review.

Hour times: start $= \min(\text{mtime of }$`accepted_ro_observations.nc`$,\ \text{mtime of }$`hourly_summary.csv`$ - \sum$`elapsed_seconds`$)$, end = mtime of `hourly_summary.csv`.
The changes and fingerprints are listed in `Postprocessing/run_evaluation/config/code_changes.yaml`
(diagonal boost `35d49b6`, progressive boost `ee9a706`, SPLINE style `16ceafe`, NaN fix `c20856e`); editing it
makes `code_version` stale.

Two details matter for the analysis:

* **The version is an hour-level property.** Hours of one run can be computed days apart, and failed hours
  are re-run. A deployment can fall in between, so the version can change within a run group. The L1 summary
  lists the distinct versions in a run and flags mixed runs.
* **What matters is which improvements a run includes.** A hand-maintained `code_changes.yaml` lists
  result-affecting changes, each with its introducing commit: for example the diagonal boost,
  `c20856e` (fix for NaN propagation from IRI2020 sentinel values), and the spline basis. For each change,
  each hour gets a boolean `has_<change>`, computed with `git merge-base --is-ancestor`. These booleans,
  inherited by the L3 rows, are what the evaluation layer stratifies on.

Limitations:

* **Modification times:** they are reliable only if a copy preserves them. Copies to the remote backup
  drives must be checked when staging; `rsync -a` and `cp -p` preserve them.
* **Edits made between updates:** local edits made between two updates may have been in effect for only
  part of the runs in that interval.
* **Older history:** before November 2026 the `server` history has fewer "Pre-update" commits, so
  attributions for older runs carry lower confidence.
* **Other machines:** runs computed outside the server checkout cannot be attributed this way. The checkout
  path in `hyper_params` detects them.

The server checkout's `git reflog` shows when HEAD moved on the server, so it confirms the deployment times.
It covers roughly the last 90 days. It should be exported once (`git reflog --date=iso > reflog.txt`) before
it expires.

## 6. Validation data

Validation data are expected to stay fairly stable. When a new or revised data set is introduced,
reprocessing is expected.

* **What counts as independent:** no RO or IGS data were withheld from any run, so RO and IGS comparisons
  measure **fit quality**, not independent skill. Independent validation is by the ISR and ionosonde data at
  the three sites:

  | Site | ISR | Ionosonde |
  |---|---|---|
  | Millstone Hill (MIL) | Millstone Hill UHF ISR | Millstone Hill digisonde |
  | Tromsø (TRO) | EISCAT UHF | Tromsø dynasonde |
  | Svalbard (SVA) | EISCAT Svalbard Radar | Svalbard ionosonde |

  These files are available now or will be later.
* **Paths as configuration:** the file paths are configuration parameters of the post-processing run, given
  in a `validation.yaml`, not hard-coded. It is imported into the database's `config/` area like the
  parameters (Section 4.5). Each entry has an id, type, station code, site coordinates, period covered,
  path and content hash. Because the server's staging paths can differ between sessions, a path change with
  an unchanged content hash is logged but does not make rows stale.
  * Runs centred on one site are compared with every validation station inside their ROI, not only the
    centre site. For example, a Tromsø-centred run can also be checked against Svalbard. The station match
    uses the ROI centre and radius from the run metadata.
* **Validation registry:** each `validation.yaml` entry also records a content hash computed at load time.
  * The `validation_id` written on each row is `<id>@<hash8>`.
  * This catches cases like the two different `MILISR2025_nonan.nc` copies found earlier (same gates,
    different values).
* **Reprocessing:** when a hash changes or a data set is added, the Tier M extractors that depend on it
  become stale. The next `extract` recomputes them from the Tier R products, so no staging is needed. Old rows
  stay in the store, tagged with the old `validation_id`, so results can be compared across validation
  versions.
* **ISR calibration and the choice of reference per quantity.** An ISR's absolute density depends on its
  calibration. The Millstone Hill ISR is suspected of a calibration problem: its NmF2 disagrees
  systematically with the ionosonde and with the analyses. Each site entry in `validation.yaml` therefore
  carries:
  * `isr_calibration`: `ok` or `suspect`;
  * `nmf2_reference`: `isr` or `ionosonde`. It defaults to `ionosonde` when the calibration is suspect.

  For a site with suspect calibration, an **ionosonde-calibrated ISR profile** is derived. The calibration is
  assumed stable over a campaign, so one factor per site and campaign is applied (H8, 8.0d.9):

  $$c_h = \frac{\mathrm{NmF2}^{\mathrm{iono}}_h}{\mathrm{NmF2}^{\mathrm{ISR}}_h}, \qquad c = \operatorname{median}_h c_h, \qquad \mathrm{Ne}^{\mathrm{ISR,cal}}_g = c\,\mathrm{Ne}^{\mathrm{ISR}}_g ,$$

  * **Inputs.** The ionosonde NmF2 is matched to the ISR profile time within ±30 min. The ISR NmF2 is
    retrieved as in S9.
  * **Effect.** The calibrated profile keeps the ISR's shape and height structure and takes its absolute
    level from the ionosonde.
  * **Stored values.** $c_h$ and its time series are stored as part of H8, the ISR–ionosonde consistency
    check: a stable $c_h$ supports a calibration offset; a scattered $c_h$ points to other problems.
  * **Hours without an ionosonde match** still get a calibrated profile, because $c$ is a campaign
    constant. Only the per-hour checks of H8 are unavailable for them.
  * **Parameters.** These are `validation.isr_calibration_mode`: `per_period` (default, the stable
    calibration assumption), `per_day` or `per_hour`, the latter two for diagnosis only; and
    `validation.iono_match_max_dt_min` (30).
* **Ionosonde file types.** Two are supported: peak-parameter files (`nmF2`, `hmF2`; e.g.
  `MILIONO_Aug2530_2025.nc`) and bottomside-profile files (`altitude`, `Ne` on a 1 km grid up to hmF2;
  e.g. `MILIonosonde_Ne_Aug2530_2025.nc`, `TROIonosonde_Ne_*.nc`), for which NmF2 and hmF2 are the
  profile maximum. Shape comparisons (S7, S8, S12, H8 shape) need the profile files, so these are the ones
  to list in `validation.yaml`.
* **Validation-level tables** (M2): `validation_isr`, `validation_h8`, `validation_h8_period`, computed from
  the validation files alone by `validation derive`, automatically after `validation import` and before an
  `extract` when the files or parameters changed.
* **Independence:** a validation data set used inside a run (for example `PCA_1D_10ex_ISR` uses ISR data to
  build its basis) is flagged per style. The evaluation layer can then separate "validated against
  independent data" from "validated against data the style has seen".

## 7. Context parameters (L2 and L1)

These are collected once per hour, without decoding.

* **Observations:**
  * number of RO profiles and TEC rays;
  * number of RO profiles by `occ_type`, `rec_id` and `obs_source`;
  * spatial coverage, as tangent-point spread and distance of the nearest RO to each validation site.
  * Earlier analysis found that the Millstone Hill 2,000 km degradation came from `rec_id 8` arcs, so
    receiver composition is a context variable.
* **Geophysical:** F10.7, ap and Kp for the hour (from `apf107.dat` in the run, or the IRI sample inputs);
  local time and solar zenith angle at each validation site; day, night or terminator class.
* **Prior:** spread of the IRI samples at the validation sites (from `edp_samples.nc`), and the sampling
  ranges used (attributes of `edp_samples.nc`).
* **Validation match:** time difference between the window and the matched ISR or ionosonde profile; ISR
  data quality (number of valid gates, gaps).
* **Cost:** wall time per condition and style, state size, and number of members and batches.

*Implemented in M3* (extractor `context`, table `context_reference` per reference point): F10.7 (daily,
81-day, 365-day), daily Ap and the 3-hourly ap of the interval containing the window middle from the run's
`apf107.dat`, with its Kp equivalent (standard ap–Kp table); the IRI sampling ranges and `nSample`; per
reference point the local solar time and solar zenith angle at the window middle (NOAA approximation), the
class `day` (SZA ≤ 85°), `night` (SZA ≥ 100°) or `terminator`, and the prior spread: median over the F-band
(and E-band) levels of the standard deviation over the samples of $\log_{10}$ Ne, and the median and spread
of the samples' F-band maximum and its height. Observation composition (receivers, occultation types) is in
`counts`; wall time and state size per style are in `status`; the validation-match quantities are part of
S7 (M5).

## 8. Metric catalogue (L1, L2, L3) — to be completed incrementally

The catalogue is organised by level. L1 and L2 entries are computed once per run or hour and inherited by
the L3 rows (Section 3.1). Section 7 lists the context parameters already planned at L2. The L1 and L2 lists
you provide extend it here as Sections 8.0a (L1) and 8.0b (L2).

Each entry is specified with this template:

| Field | Content |
|---|---|
| Name / table | extractor name, output table |
| Level | L1 / L2 / L2b / L3 scalar / per batch / per altitude bin / per RO / per station |
| Definition | formula, altitude ranges, units, log or linear space |
| Inputs | Tier R product(s), validation set(s), raw files if any |
| Tier | R or M; `needs_staging` yes/no |
| Status | requested / specified / implemented / verified |

### 8.0b L2 (hour) characteristics — requested

These do not depend on style or condition. The ray geometry and the accepted observations are the same for
`boosted` and `no_boost`. The extractor computes them once per hour, checks that the per-condition counts in
`hourly_summary.csv` agree, and flags any difference.

| # | Name | Short definition | Inputs | Status |
|---|---|---|---|---|
| H1 | `code_version` | Section 5.1: start/end time of the hour's computation, deployed `server` commit, merged `develop` commit, fingerprint lower bound, confidence, `has_<change>` flags | file mtimes, `hourly_summary.csv`, repository history, `code_changes.yaml` | specified |
| H2 | `n_ro_profiles` | number of RO profiles assimilated in the hour, all batches | `hourly_summary.csv`; cross-checked with the `obs` dimension of `accepted_ro_observations.nc` | specified |
| H3 | `n_tec_ro`, `n_tec_igs`, `n_tec` | number of TEC observations (rays) assimilated in the hour: RO, ground (IGS), and their sum | `hourly_summary.csv` `n_tec_rays`; $\sum$ `n_rays` of `accepted_ro_observations.nc` and of `*_igs_observations.nc` | specified |
| H4 | `center_coverage_ro_pct`, `center_coverage_all_pct` | data coverage of the ROI-centre column (8.0b.2) | `accepted_ro_observations.nc`, `*_igs_observations.nc`, grid of `edp_samples.nc` | specified |
| H4a | `center_coverage_<band>_ro_pct`, `…_all_pct` | H4 restricted to an altitude band (8.0b.3) | as H4 | specified |
| H4b | `station_coverage_ro_pct`, `…_all_pct` (one row per station) | H4 for the column above each validation station inside the ROI, overall and per band (8.0b.4) | as H4 plus `validation.yaml` | specified |
| H4c | `center_coverage_weighted_ro_pct`, `…_all_pct` (and per band / per station) | interpolation-weighted coverage (8.0b.5) | as H4 | specified |
| H5 | `roi_path_fraction` | per TEC ray: fraction of the ray path below the limiting altitude that lies inside the ROI; per-RO and hour summaries (8.0b.8) | ray geometry of `accepted_ro_observations.nc` and `*_igs_observations.nc`; ROI attributes | specified |
| H6 | `lowest_tangent_alt_km` | per RO profile: lowest tangent altitude of its assimilated rays; hour summaries (8.0b.9) | `tangent_alt_km` and ray geometry of `accepted_ro_observations.nc` | specified |
| H7 | `tangent_distance_km` | per RO profile and reference point (ROI centre, each validation station in the ROI): closest great-circle distance of its tangent points; hour summaries (8.0b.10) | ray geometry of `accepted_ro_observations.nc`; `validation.yaml` | specified |
| H9 | `rank_ro`, `rank_all`, `dfs_ro`, `dfs_all` | effective rank and degrees of freedom for signal of the observation operator scaled by observation error and prior spread, over the whole grid (8.0b.11) | as H4, plus the IRI samples of `edp_samples.nc` and `obs_sigma_tecu` (registry) | specified |
| H9a | `rank_center<R>_ro`, `dfs_center<R>_all`, … | H9 restricted to the grid columns within $R$ = 250, 500, 1,000 km of the ROI centre (8.0b.12) | as H9 | specified |
| H9b | as H9a, one row per station and radius | H9a around each validation station inside the ROI (8.0b.13) | as H9 plus `validation.yaml` | specified |

**IGS (ground) TEC.** IGS observations are included wherever they were assimilated. The assimilation writes
their geometry to `<label>_igs_observations.nc` when `obs_sources` is `IGS` or `both`
(`Assimilation_Cycle/package_run.py`). The RO geometry is in `accepted_ro_observations.nc` (RO only, checked
on the 4,000 km run, 27 Aug 14 UT: 65 profiles, 10,699 rays, equal to `hourly_summary.csv`). Every
TEC-dependent characteristic is reported in two versions:
* an `_ro` version over the RO rays;
* an `_all` version over RO and IGS rays.

When no IGS data were assimilated in the hour, `n_tec_igs = 0` and `_all` equals `_ro`.

#### 8.0b.1 Notation

The definitions follow the conventions of the assimilation code (`EDPSamples.get_observation_operator`,
`EDPSamples.interp`).

* **Model heights** $h_1 < h_2 < \dots < h_K$ (km), with $K =$ `n_alt`.
* **Horizontal mesh:** vertices $v = 1,\dots,V$, with $V =$ `n_horiz` (`geolocation`, stored as
  (lon, lat)), and triangles $T \subset \{1,\dots,V\}$ with $|T| = 3$ (`Mesh`).
* **State vector** $x \in \mathbb{R}^{KV}$: electron density on the grid. The entry for height $k$ and
  vertex $v$ has index $s(k,v) = (k-1)\,V + v$. In 0-based code this is `k * n_geo + v`.
* **Vertical weights.** For an altitude $z \in [h_1, h_K]$, $a_k(z)$ are the linear-interpolation weights
  (`interp_heights`): $a_k(z) \ge 0$, $\sum_k a_k(z) = 1$, nonzero for at most two adjacent $k$, and
  $a_k(h_m) = \delta_{km}$.
* **Horizontal weights.** For a horizontal location $p$ inside the mesh, $g_v(p)$ are the planar barycentric
  weights of the triangle $T(p)$ containing $p$: $g_v(p) \ge 0$, $\sum_v g_v(p) = 1$, and $g_v(p) = 0$ for
  $v \notin T(p)$.
* **Point operator** $f(p,z) \in \mathbb{R}^{KV}$: $f_{s(k,v)}(p,z) = a_k(z)\, g_v(p)$, so that
  $\mathrm{Ne}(p,z) = f(p,z) \cdot x$.
* **Observation operator.** Each assimilated TEC observation $j$ has a row $H_j \in \mathbb{R}^{KV}$, built
  by `get_observation_operator`. The straight path from transmitter to receiver is cut into segments
  $i$ with length $\Delta l_{ji}$ (m) and midpoint $(p_{ji}, z_{ji})$. Segments outside $[h_1, h_K]$ are
  dropped:

  $$H_{j} = \kappa \sum_i \Delta l_{ji}\; f(p_{ji}, z_{ji}), \qquad \kappa = 10^{-16},$$

  with the code's nearest-vertex rule ($g_v = 1$ for the nearest vertex) for midpoints outside the mesh but
  within 1,000 km of it. Midpoints farther away are dropped. With $x$ in m$^{-3}$, $H_j \cdot x$ is the
  slant TEC in TECU ($1\ \mathrm{TECU} = 10^{16}\ \mathrm{m^{-2}}$, the factor $\kappa$ applied in
  `get_observation_operator`). All entries of $H_j$ are $\ge 0$. The path-length content of an entry,
  $H_{j,s}/\kappa$ (m), is what the coverage tolerance $\varepsilon_H$ refers to.
* **Observation sets of the hour**, taken over all batches of the assimilation window:
  * $J_{\mathrm{RO}}$, all RO rays;
  * $J_{\mathrm{IGS}}$, all IGS rays (empty if none were assimilated);
  * $J_{\mathrm{all}} = J_{\mathrm{RO}} \cup J_{\mathrm{IGS}}$.
* **Nonzero set with tolerance:** for $u \in \mathbb{R}^{KV}$ and $\varepsilon \ge 0$,
  $\mathrm{nz}_\varepsilon(u) = \{\, s : |u_s| > \varepsilon \,\}$.

#### 8.0b.2 H4: centre-column coverage

Let $c$ be the ROI centre: `roi_center_lat/lon` of `accepted_ro_observations.nc`, cross-checked against `Lat`/`Lon`
of `edp_samples.nc`. The centre EDP is the column of densities at the model heights,
$\mathrm{Ne}_c(h_m) = F_c(h_m) \cdot x$ for $m = 1,\dots,K$, with $F_c(h_m) = f(c, h_m)$. Define

$$F_{c,\mathrm{sum}} = \sum_{m=1}^{K} F_c(h_m), \qquad F^{J}_{\mathrm{obs}} = \sum_{j \in J} H_j,$$

$$N_c = \mathrm{nz}_{\varepsilon_F}\!\left(F_{c,\mathrm{sum}}\right), \qquad N^{J}_{\mathrm{obs}} = \mathrm{nz}_{\varepsilon_H}\!\left(F^{J}_{\mathrm{obs}}/\kappa\right).$$

The coverage is

$$C^{J}_{c} = 100 \cdot \frac{\left|\,N_c \cap N^{J}_{\mathrm{obs}}\,\right|}{\left|\,N_c\,\right|} \quad [\%],$$

reported as `center_coverage_ro_pct` ($J = J_{\mathrm{RO}}$) and `center_coverage_all_pct`
($J = J_{\mathrm{all}}$).

Properties and recorded side values:

* **Structure of $N_c$.** Because $a_k(h_m) = \delta_{km}$,
  $N_c = \{\, s(k,v) : k = 1..K,\; v \in V_c \,\}$ with $V_c = \{v : g_v(c) > \varepsilon_F\}$. So
  $|N_c| = K\,|V_c|$, and $|V_c| \in \{1,2,3\}$ (vertex, edge or triangle interior). The extractor records
  `center_n_vertices` $= |V_c|$ and `center_n_entries` $= |N_c|$. When $|V_c| = 1$, $C^J_c$ is the percentage
  of centre-column levels crossed by at least one ray.
* **No cancellation.** All $H_j \ge 0$, so $N^{J}_{\mathrm{obs}} = \bigcup_{j \in J} \mathrm{nz}_{\varepsilon_H}(H_j/\kappa)$
  when $\varepsilon_H = 0$. With $\varepsilon_H > 0$, entries that are tiny in every ray are excluded.
* **Tolerances** (part of the extractor version; defaults confirmed 2026-12-01):
  * $\varepsilon_F = 10^{-9}$, which removes round-off barycentric weights of a centre on an edge or vertex;
  * $\varepsilon_H = 10^{-3}$ m, an accumulated (interpolation-weighted) path length of 1 mm, applied to
    $F^J_{\mathrm{obs}}/\kappa$.
* **Centre outside the mesh** (not expected): $C^J_c$ is undefined and recorded as missing with a message.
  The nearest-vertex rule is not applied.
* **Dependence.** $C^J_c$ depends only on the grid, $c$ and the ray geometry of $J$. It does not depend on
  the prior, style or condition.

#### 8.0b.3 H4a: coverage per altitude band

A band $B = [z_{\mathrm{lo}}, z_{\mathrm{hi}})$ selects the column levels $M_B = \{m : z_{\mathrm{lo}} \le h_m < z_{\mathrm{hi}}\}$. Define

$$F^{B}_{c,\mathrm{sum}} = \sum_{m \in M_B} F_c(h_m), \qquad N^{B}_c = \mathrm{nz}_{\varepsilon_F}\!\left(F^{B}_{c,\mathrm{sum}}\right), \qquad C^{J,B}_{c} = 100 \cdot \frac{|\,N^{B}_c \cap N^{J}_{\mathrm{obs}}\,|}{|\,N^{B}_c\,|}.$$

Bands are configurable options. The defaults partition the modelling grid into three bands. *M3 finding:*
the grid of the runs checked so far (`edp_samples.nc`, 4,000 km run) has 85 levels from $h_1 = 60$ km to
$h_K = 900$ km in 10 km steps, not 90–900 km, so `E` starts at 60 km.

| Band | Range (km) |
|---|---|
| `E` | $[h_1, 150)$ (60–150 km on the current grid) |
| `F` | $[150, 450)$ |
| `topside` | $[450, h_K]$ |

The upper edge of the last band is inclusive. The 150 and 450 km edges are the same as the E-top and F-top
limits of the `peaks` extractor. A band with no model level ($M_B = \emptyset$) is recorded as missing. Since
the bands partition the levels, $C^{J}_{c}$ is the $|N^B_c|$-weighted mean of the $C^{J,B}_{c}$.

#### 8.0b.4 H4b: coverage of validation-station columns

For each validation station $q$ in `validation.yaml` (ISR or ionosonde, coordinates $p_q$) whose great-circle
distance from $c$ is at most the ROI radius, apply 8.0b.2 and 8.0b.3 with $c$ replaced by $p_q$:

$$C^{J}_{q} = 100 \cdot \frac{|\,N_q \cap N^{J}_{\mathrm{obs}}\,|}{|\,N_q\,|}, \qquad N_q = \mathrm{nz}_{\varepsilon_F}\!\left(\sum_{m=1}^{K} f(p_q, h_m)\right),$$

and per band likewise. Output: one row per (hour, station). Stations outside the mesh are recorded as missing
(no nearest-vertex rule). For a station-centred run (for example MIL runs centred on the Millstone Hill ISR),
$C^J_q = C^J_c$ for that station. This serves as a consistency check.

#### 8.0b.5 H4c: weighted coverage

The unweighted coverage counts a grid entry the same whether it carries most of the interpolation weight
or a small fraction of it. The weighted version measures the fraction of the column's interpolation weight
that lies on observed entries:

$$W^{J}_{c} = 100 \cdot \frac{\sum_{s \in N_c \cap N^{J}_{\mathrm{obs}}} \left(F_{c,\mathrm{sum}}\right)_s}{\sum_{s \in N_c} \left(F_{c,\mathrm{sum}}\right)_s} \quad [\%].$$

* **Denominator.** It equals $K$ up to the dropped round-off weights, since each level contributes
  $\sum_v g_v(c) = 1$.
* **Interpretation.** $W^J_c$ is the percentage of the centre profile, level by level and weighted by how
  strongly each grid entry enters the interpolation, that is touched by at least one observation.
* **Relation to $C^J_c$.** $W^J_c = C^J_c$ when $|V_c| = 1$.
* **Variants.** The band version $W^{J,B}_c$ and the station version $W^J_q$ follow by the same
  substitutions as in 8.0b.3 and 8.0b.4.
* **Scope.** The weighting is by interpolation weight only. A weighting by the observations' own path
  lengths ($F^J_{\mathrm{obs}}$ values) is a different quantity, a measure of data density. It is not part of
  H4c and would be a separate entry if wanted.

#### 8.0b.6 Implementation notes (H4–H4c)

* **Operator.** $H_j$ is computed with `EDPSamples.get_observation_operator` (`num_segments` as in the run,
  default 1000) on the saved ray geometry, with the grid of `edp_samples.nc`. No ensembles are needed. Cost
  is about 1 minute per hour; $H$ is cached per hour for the other geometry-based metrics.
* **Per-level storage.** In addition to the percentages, the extractor stores, per hour, reference column
  and level $m$: $|N_{c,m}|$ and $|N_{c,m} \cap N^J_{\mathrm{obs}}|$, plus the weight sums used by H4c, where
  $N_{c,m} = \mathrm{nz}_{\varepsilon_F}(F_c(h_m))$. Band and overall values (8.0b.2–5) are sums of these
  per-level counts, so band edges can change without staging (Section 4.5).
* **Station and centre weights** $g_v(p)$ come from `EDPSamples.interp(…, coordinate="lla")`, the same
  routine `Run_Scoring/extract_run_diagnostics.py` uses.
* **npz extracts are not sufficient.** They hold $\mathrm{HG}_q = H\,G_q^{\mathsf T}$, which sums over the
  vertices of $V_q$ within each level. Their nonzero pattern shows whether a level is touched at any vertex
  of $V_q$, which is an upper bound on $C^J_q$ when $|V_q| > 1$. H4 is therefore computed from the saved ray
  geometry, which is small and present in every run with `accepted_ro_observations.nc`. Where only npz
  extracts exist, the upper bound is recorded with `source=npz_upper_bound`.
* **Verification.**
  * For a vertex-centred column the result must equal the level-touch fraction from $\mathrm{HG}$.
  * $|N_c| = K\,|V_c|$.
  * The bands recombine to $C^J_c$ as stated in 8.0b.3.

#### 8.0b.7 Per-observation characteristics and their hour summaries (H5–H7)

H5–H7 are defined for each ray or each RO profile. They are stored at two levels:

* **Per RO profile:** the L2 detail table `ro_geometry`, keyed by (run_label, hour, `obs_label`). It has one
  row per assimilated RO profile, with the per-profile values and the per-profile summaries of the ray-level
  H5. IGS rays are summarised per ground receiver and GNSS satellite pair in `igs_geometry`.
* **Per hour:** summary statistics over the profiles or rays of the hour, in the L2 table `hour_geometry`.
  These are the columns inherited by L3 rows.

Ray-level values are not stored. They can be recomputed in seconds from the saved geometry if a new summary
is needed.

The **summary operator** $\mathcal{S}$ applied to a set of values $\{y_i\}$ returns
$n$, $\min$, $P_{10}$, median, mean, $P_{90}$ and $\max$. Percentiles use linear interpolation
(`numpy.percentile` default). Columns are named `<quantity>_<stat>`, for example
`lowest_tangent_alt_km_median`. Threshold counts are added where stated. The thresholds are extractor
options and part of the extractor version.

Additional notation (consistent with 8.0b.1 and with `observation_preparation.roi_selection`):

* **Positions:** each ray $j$ has transmitter position $\mathbf{g}_j$ and receiver position
  $\mathbf{r}_j$ (ECEF, km): `gnss_ecef_km`, `rec_ecef_km`.
* **Chord:** $\mathbf{x}_j(t) = \mathbf{g}_j + t\,(\mathbf{r}_j - \mathbf{g}_j)$ for $t \in [0,1]$.
* **Geodetic coordinates:** $\phi(\mathbf{x})$, $\lambda(\mathbf{x})$ and $z(\mathbf{x})$ are the WGS84
  geodetic latitude, longitude and altitude (km) of an ECEF point.
* **Great-circle distance:** $d(p,p')$ is the distance between horizontal locations on a sphere of radius
  $R_E = 6371$ km (haversine; `haversine_km`).
* **ROI:** centre $c$, radius $R$ (`roi_center_lat/lon`, `roi_radius_km`).
* **RO profiles:** an RO profile $o$ has the set of assimilated rays $J_o \subseteq J_{\mathrm{RO}}$ (after
  QC, ROI selection and decimation), and $\mathcal{O}$ is the set of RO profiles of the hour.

#### 8.0b.8 H5: ROI path fraction per TEC ray

**Limiting altitude** $h^{\lim}_j$, the altitude below which the path is considered:

* **RO ray:** the altitude of the ray's own LEO receiver, $h^{\lim}_j = z(\mathbf{r}_j)$ (the receiver end
  of the chord, $t = 1$). With this choice $\Gamma_j$ is never empty, because it contains $t = 1$.
* **IGS ray:** the `roi_alt_limit_km` attribute of `*_igs_observations.nc`, the limit configured for IGS
  selection. The receiver is on the ground, so its own altitude cannot serve.

**Definition.** The part of the path below the limit is $\Gamma_j = \{t \in [0,1] : z(\mathbf{x}_j(t)) \le h^{\lim}_j\}$,
and its part inside the ROI is $\Gamma^{\mathrm{in}}_j = \{t \in \Gamma_j : d(c, (\phi,\lambda)(\mathbf{x}_j(t))) \le R\}$.
The ROI path fraction of ray $j$ is the ratio of path lengths:

$$\rho_j = \frac{\int_{\Gamma^{\mathrm{in}}_j} \|\mathbf{r}_j - \mathbf{g}_j\|\, dt}{\int_{\Gamma_j} \|\mathbf{r}_j - \mathbf{g}_j\|\, dt} = \frac{|\Gamma^{\mathrm{in}}_j|}{|\Gamma_j|}.$$

The chord is parameterised at constant speed, so this is the ratio of parameter-interval lengths.

**Computation.** The same discretisation as `los_within_roi` is used: $N$ points
$t_n = n/(N-1)$, $n = 0..N-1$ ($N$ = `los_num_segments`, default 200), and

$$\hat\rho_j = \frac{\left|\{\, n : z(\mathbf{x}_j(t_n)) \le h^{\lim}_j,\; d(c,(\phi,\lambda)(\mathbf{x}_j(t_n))) \le R \,\}\right|}{\left|\{\, n : z(\mathbf{x}_j(t_n)) \le h^{\lim}_j \,\}\right|}.$$

To avoid round-off excluding the end point, the test at $t = 1$ uses $z \le h^{\lim}_j + 10^{-6}$ km.

**Relation to the ROI selection.** The selection (`los_within_roi`, mode `auto_leo_mean_per_occultation`)
uses the same fraction but a different limit: the **mean** LEO altitude of the occultation, computed over
all parsed rays before decimation. That value is not saved (it is `alt_limit_km_used` in the selection
report only). The file attribute `roi_alt_limit_km` is a single number per file and does not reproduce it.
Selection-time values therefore cannot be recomputed exactly from the saved files. Checked on the 4,000 km
run, 27 Aug 14 UT (65 profiles, 10,699 rays):

| Limit used | Rays with empty $\Gamma_j$ | Rays with $\hat\rho_j < 0.65$ (`fraction_required`) | min $\hat\rho_j$ |
|---|---|---|---|
| own LEO altitude (this definition) | 0 | 47 | 0.630 |
| occultation mean LEO altitude of the saved (decimated) rays | 60 | 53 | 0.632 |
| file attribute `roi_alt_limit_km` (571.9 km) | 735 | 74 | 0.619 |

H5 is therefore defined geometrically, per ray, as above, and is **not** used to re-check selection. Saving
the per-occultation `alt_limit_km_used` and the per-ray selection fraction is added to Section 12. For runs
that save them, the selection value is recorded as an additional column `roi_path_fraction_selection`.

**Stored:**

* **Per RO profile** ($o$): $\mathcal{S}(\{\hat\rho_j\}_{j \in J_o})$.
* **Per hour:**
  * $\mathcal{S}(\{\hat\rho_j\}_{j \in J_{\mathrm{RO}}})$ over all RO rays;
  * the same over $J_{\mathrm{all}}$ when IGS was assimilated;
  * the fraction of rays with $\hat\rho_j = 1$ (path below the LEO entirely inside the ROI; 74 % in the
    example hour);
  * the fraction of RO profiles whose mean $\hat\rho$ is at least 0.9.

#### 8.0b.9 H6: lowest tangent altitude per RO profile

**Tangent point** of ray $j$ (as in `rayTangent`): the point of the chord closest to the Earth's centre,
$\mathbf{x}_j(t^*_j)$, with

$$t^*_j = \operatorname{clip}_{[0,1]}\!\left( -\,\frac{(\mathbf{r}_j - \mathbf{g}_j)\cdot \mathbf{g}_j}{\|\mathbf{r}_j - \mathbf{g}_j\|^2} \right).$$

Its altitude is $z^{\tan}_j = z(\mathbf{x}_j(t^*_j))$ (geodetic, WGS84). This is the saved `tangent_alt_km`;
the extractor recomputes it and checks the two agree (agreement within $3\times10^{-5}$ km on the example hour). The lowest tangent altitude of RO profile $o$ is

$$z^{\min}_o = \min_{j \in J_o} z^{\tan}_j.$$

* **Which rays.** The minimum is over the **assimilated** rays. It can be higher than the
  `lowest_tangent_alt_km` used in selection, which was taken over all measured rays with positive TEC before
  the ROI check and decimation. The extractor records the assimilated-ray value. The selection value is not
  in the saved files.
* **Stored per RO profile:** $z^{\min}_o$, plus $\max_{j\in J_o} z^{\tan}_j$ (the vertical extent of the
  profile).
* **Stored per hour:**
  * $\mathcal{S}(\{z^{\min}_o\}_{o \in \mathcal{O}})$;
  * the counts $|\{o : z^{\min}_o \le z_\theta\}|$ for $z_\theta \in \{100, 150, 200, 300\}$ km (default
    thresholds: reaching the E region, its top, the F bottomside, and the F peak region).

Example hour (4,000 km, 27 Aug 14 UT): $z^{\min}_o$ ranges from 0.5 to 558.7 km, with median 39.6 km. Most
assimilated RO profiles extend down into the neutral atmosphere, where they carry no ionospheric
information.

H6 and H7 are defined for RO only. Ground-to-satellite IGS rays have no tangent point in the atmosphere.

#### 8.0b.10 H7: closest tangent-point distance to a reference point

**Reference points:**
* $q_0 = c$, the ROI centre;
* $q = p_s$ for each validation station $s$ in `validation.yaml` (ISR or ionosonde) with $d(c, p_s) \le R$.
  For example, Svalbard is a reference point in a Tromsø-centred run.

The tangent-point location of ray $j$ is $\tau_j = (\phi,\lambda)(\mathbf{x}_j(t^*_j))$. The closest distance
of RO profile $o$ to reference point $q$ is

$$D_o(q) = \min_{j \in J_o} d\big(q, \tau_j\big) \quad [\mathrm{km}].$$

* **What it measures.** It is the horizontal distance between $q$ and the profile's tangent-point track,
  over all tangent altitudes of the profile. The tangent altitude at which the minimum is reached,
  $z^{\tan}_{j^*}$ with $j^* = \arg\min_{j\in J_o} d(q,\tau_j)$, is recorded too. This lets a later
  analysis tell "close, but only in the topside" apart from "close at F-peak heights".
* **Difference from the product's tangent point.** The product attribute `extra_lat/lon_tecmax_tangent`
  (one point per profile, at TEC maximum) is not used for $D_o$. It is recorded separately as
  `tecmax_tangent_distance_km`.
* **Stored per RO profile and reference point:** $D_o(q)$ and $z^{\tan}_{j^*}$.
* **Stored per hour and reference point:**
  * $\mathcal{S}(\{D_o(q)\}_{o\in\mathcal{O}})$; its minimum is the distance of the nearest RO profile;
  * the counts $|\{o : D_o(q) \le \delta\}|$ for $\delta \in \{250, 500, 1000\}$ km (defaults);
  * the closest distance restricted to rays with tangent altitude in the F region,
    $D^{F}_o(q) = \min\{ d(q,\tau_j) : j \in J_o,\ 150 \le z^{\tan}_j < 450 \text{ km}\}$, summarised in the
    same way. This uses the band edges of 8.0b.3.

Example hour (4,000 km, 27 Aug 14 UT): $D_o(c)$ ranges from 61 to 3,651 km, with median 1,925 km.

**Cost.** H5–H7 need only the saved ray geometry, with no observation operator and no ensembles. They take
seconds per hour and are available for every run that kept `accepted_ro_observations.nc`.

#### 8.0b.11 H9: effective rank of the noise-scaled observation operator

H4 tells whether grid entries are touched by rays. H9 measures how many independent density patterns the
hour's observations determine better than the prior does, taking the observation error into account
(definition agreed 2026-12-01: noise-scaled operator, option (b)).

**Scaled operator.** For an observation set $J$ (8.0b.1), stack the rows $H_j$, $j \in J$, into
$H^J \in \mathbb{R}^{n_J \times KV}$ and define

$$\tilde H^J = R_J^{-1/2}\, H^J\, S, \qquad R_J = \mathrm{diag}(\sigma_j^2)_{j\in J}, \qquad S = \mathrm{diag}(\sigma^{\mathrm{prior}}_s)_{s=1..KV}.$$

* $\sigma_j$ (TECU) is the observation-error standard deviation the run used for observation $j$. In all
  runs so far it is one constant for every observation, `obs_sigma` = `obs_sigma_tecu` of the registry
  (5 or 10 TECU; Section 5). The code also allows a per-observation table (`sigma_for_entry`); a run using
  it supplies $\sigma_j$ from that table.
* $\sigma^{\mathrm{prior}}_s$ (m$^{-3}$) is the standard deviation, over the ensemble members, of the
  density at grid entry $s$ in the hour's unboosted IRI ensemble (the samples of `edp_samples.nc`;
  sample standard deviation with $n-1$). Entries with $\sigma^{\mathrm{prior}}_s = 0$ contribute nothing.
* $\tilde H^J$ is dimensionless.

**Why this scaling.** Write the state as $x = x_b + S z$, so each component of $z$ has unit prior variance,
and the normalised innovation as $\tilde y = R_J^{-1/2}(y - H^J x_b) = \tilde H^J z + \tilde\varepsilon$,
where $\tilde\varepsilon$ has unit variance per observation. Let $\tilde H^J = U \tilde\Sigma V^{\mathsf T}$
be the singular value decomposition, with singular values $\tilde s_1 \ge \tilde s_2 \ge \dots \ge \tilde s_p \ge 0$,
$p = \min(n_J, KV)$. A perturbation of one prior standard deviation along the pattern $v_i$ (in $z$) changes
the normalised observations by $\tilde s_i$ along $u_i$, while the noise along $u_i$ has unit standard
deviation. So $\tilde s_i$ is the signal-to-noise ratio of pattern $i$. In a linear Gaussian analysis with
prior covariance $S^2$, the posterior variance along $v_i$ is $1/(1+\tilde s_i^2)$ of its prior variance.

**Definitions.**

$$r^J(\tilde\tau) = \#\{\, i : \tilde s_i \ge \tilde\tau \,\} \qquad \text{(effective rank)},$$

$$\mathrm{DFS}^J = \sum_{i=1}^{p} \frac{\tilde s_i^2}{1+\tilde s_i^2} = \mathrm{tr}\!\left[\tilde H^{J\mathsf T}\big(\tilde H^J \tilde H^{J\mathsf T} + I\big)^{-1}\tilde H^J\right] \qquad \text{(degrees of freedom for signal)}.$$

* **Threshold.** $\tilde\tau = 1$ by default: a pattern counts when the observations at least halve its
  prior variance, i.e. its signal equals or exceeds the observation noise. This is how the observation
  error sets the threshold; there is no ratio to the leading singular value. Further thresholds can be
  listed (`rank.thresholds`) and are cheap, because the spectrum is stored.
* **DFS** is a smooth version of the same count. Each pattern contributes between 0 and 1, and 1/2 at
  $\tilde s_i = 1$. It does not depend on a threshold.
* Reported as `rank_ro`, `rank_all`, `dfs_ro`, `dfs_all`, plus $\tilde s_1$ (`sv1_ro`, `sv1_all`), the
  number of nonzero rows and the number of columns.

**Properties and caveats** (to be kept in mind when interpreting H9):

* **Diagonal prior.** $S$ keeps only each entry's own prior spread and ignores the correlations of the IRI
  ensemble and the restriction to a style's parameter space. H9 therefore measures what the observation
  geometry and noise can determine on the model grid. It does not measure what a particular style can
  absorb, which would be a style-level (L3) quantity and is not requested.
* **Unboosted prior; same for both conditions.** The diagonal boost adds spread to the ensemble (30 % of
  each point's own standard deviation at amplitude 0.3, smoothed). Under the boosted spread, $\tilde s_i$
  would be larger and the ranks at least as large. H9 uses the unboosted ensemble so that it stays an hour
  characteristic shared by `boosted` and `no_boost`, like H4. A boosted variant is a possible extension.
* **Observation error.** $\tilde s_i \propto 1/\sigma$. A 10 TECU run has half the signal-to-noise ratio of a
  5 TECU run with the same rays, so its ranks are lower by construction. Comparisons across $\sigma$ are
  meaningful in this sense ("what the run could determine"), and should be labelled as such.
* **Grid.** The count depends on the grid, since a finer grid has more entries. Runs are compared on the same
  grid spacing; the grid spacing is recorded (`grid_dlat_deg`) and a comparison across different spacings is
  flagged.
* **Batches.** $J$ contains all rays of the hour, over all batches, as for H4. H9 describes the information
  content of the hour's data jointly, not of one sequential batch.
* **Bounds.** $r^J \le \min(n_J,\ \#\{s : \sigma^{\mathrm{prior}}_s > 0\})$, $\mathrm{DFS}^J \le p$, and
  $J_{\mathrm{RO}} \subseteq J_{\mathrm{all}}$ implies $r^{\mathrm{all}} \ge r^{\mathrm{RO}}$ and
  $\mathrm{DFS}^{\mathrm{all}} \ge \mathrm{DFS}^{\mathrm{RO}}$ (adding rows cannot decrease singular values).

#### 8.0b.12 H9a: effective rank for the centre region

For a region radius $R_c$, the centre region is the vertical cylinder of radius $R_c$ around the ROI centre
$c$, over all model levels. Its grid entries are

$$A(c, R_c) = \{\, s(k,v) : d(c, p_v) \le R_c,\ k = 1..K \,\},$$

where $p_v$ is the horizontal location of vertex $v$. $\tilde H^J_{A}$ keeps the columns of $\tilde H^J$ in
$A$ (the rows of rays that miss the region become zero and do not matter), and

$$r^J_A(\tilde\tau) = \#\{\, i : \tilde s_i(\tilde H^J_A) \ge \tilde\tau \,\}, \qquad \mathrm{DFS}^J_A = \sum_i \frac{\tilde s_i(\tilde H^J_A)^2}{1+\tilde s_i(\tilde H^J_A)^2}.$$

* **Radii:** $R_c \in \{250, 500, 1000\}$ km (`rank.center_radii_km`, agreed 2026-12-01). Columns are
  named `rank_center<R_c>_ro`, `dfs_center<R_c>_all`, and so on.
* **Comparable across ROI sizes.** The region is the same for the 2,000, 3,000 and 4,000 km runs, so H9a
  bears directly on Q1 (Section 9): does a larger ROI add information about the centre?
* **Interpretation.** Removing columns treats the density outside the region as known. H9a is therefore the
  information the rays carry about the region alone, not counting the confusion with density variations
  outside it. It is an upper bound on what the analysis can learn about the region. Removing columns
  cannot increase singular values, so $r^J_A \le r^J$ and $\mathrm{DFS}^J_A \le \mathrm{DFS}^J$.
* **Small regions.** The mesh spacing is about 2.5° (about 280 km; checked per run in M3). A 250 km region
  then contains only one or a few vertices, so $r^J_{A}(c, 250) \le K\,|V_A|$ is essentially a
  single-column measure. The number of vertices $|V_A|$ and of columns $|A|$ is recorded with each value.
  If $A$ is empty, the value is missing with a message.
* **Region beyond the ROI.** If $R_c$ exceeds the ROI radius (not the case for the radii above and current
  runs), $A$ is cut by the mesh boundary. The fraction of the cylinder's area covered by the mesh is
  recorded.

#### 8.0b.13 H9b: effective rank around each validation station

As H9a, with $c$ replaced by the location $p_q$ of each validation station $q$ in `validation.yaml` whose
distance from $c$ is at most the ROI radius (the station set of H4b and H7), and for each $R_c$ in
`rank.center_radii_km`. Output: one row per (hour, station, $R_c$, $J$). For a station-centred run, the value
for that station equals H9a, which serves as a consistency check. For a Tromsø-centred run, Svalbard is a
second station.

#### 8.0b.14 Implementation notes (H9–H9b)

* **Operator.** $H$ is the cached operator of 8.0b.6. $\sigma^{\mathrm{prior}}$ is computed once per hour
  from the samples in `edp_samples.nc`. M3 confirms that this file holds the unboosted ensemble (the hourly
  driver writes one base EDP per hour; the boost is applied afterwards, at ensemble construction).
* **Spectrum without $\sigma$.** When $\sigma_j$ is one constant $\sigma$ (all runs so far),
  $\tilde s_i = \hat s_i/\sigma$, where $\hat s_i$ are the singular values of $H^J S$ (TECU). The extractor
  stores $\hat s_i$, so the ranks and DFS for any $\sigma$ follow without recomputation. A correction of
  `obs_sigma_tecu` in the registry, or a new threshold, then needs no staging. For a run with
  per-observation $\sigma_j$, $\tilde s_i$ is stored directly and marked `scaled=per_observation`.
  *Superseded in version 2 (8.0b.14a):* $\sigma_j$ enters the spectrum, which is stored noise-scaled; a
  change of the registry $\sigma$ makes H9 stale and needs the run staged.
* **Computation.** Singular values come from the eigenvalues of the smaller Gram matrix: $GG^{\mathsf T}$
  ($n_J \times n_J$) or $G^{\mathsf T}G$ (columns × columns), with $G = H^J S$ or $H^J_A S_A$, formed from
  the sparse operator, in float64, with `numpy.linalg.eigvalsh`; $\hat s_i = \sqrt{\max(\lambda_i, 0)}$.
  Eigenvalues are accurate to about $10^{-16}\lambda_1$, so singular values below about
  $10^{-7}\hat s_1$ are not resolved. The extractor stores only $\hat s_i \ge 10^{-7}\hat s_1$
  (`rank.spectrum_rel_floor`) and the count of the rest. This is far below any threshold of interest:
  with $\sigma = 5$ TECU, $\tilde s_i \ge 1$ means $\hat s_i \ge 5$ TECU.
* **Cost.** For the 4,000 km example hour, $n_{\mathrm{RO}} = 10{,}699$. The dense Gram matrix is about
  0.9 GB, and the eigenvalues take about 1–2 minutes. *Measured in M3:* 41 s for all H9 regions, 20 s to
  build the sparse operator (2.1 million nonzeros), peak memory 3.1 GB. Building the operator with the
  assimilation's integrator unchanged took 16 minutes: its triangle search escalates to a brute-force scan
  for every segment outside the mesh. The extractor substitutes an equivalent search
  (`geometry.fast_find_containing_triangles`: same coordinates, containment test and weights; the
  nearest-centroid containing triangle chosen directly) and the operator is bit-identical to the
  original (checked on 268 rays of the example hour and on random points, 46 % outside the mesh). The region matrices are smaller (about 40 vertices,
  times $K$ levels, at 1,000 km). With RO and RO+IGS and up to three stations, about 20 spectra per hour.
  When no IGS rays were assimilated, the `_all` values are copied from `_ro`, not recomputed.
* **Storage.**
  * L2 table `hour_rank`: one row per (run_label, hour, region, $R_c$, $J$), where region is `roi`, `center`
    or a station id. Columns: $n_J$, the number of nonzero rows, $|A|$, $|V_A|$, $\sigma$ used, $\hat s_1$,
    $r(\tilde\tau)$ for each threshold, and DFS.
  * L2 detail table `hour_spectrum`: the same key, with the stored $\hat s_i$ as a float32 list. About
    30,000 values per hour, i.e. about 0.6 GB for 5,000 run hours.
  * The hour columns inherited by L3 rows are `rank_*` and `dfs_*` for the ROI and the centre region at
    each $R_c$; station values are joined on the station of the comparison.
* **Verification.**
  * Synthetic operators with known singular values: diagonal and orthogonally rotated, with exact ranks.
  * Scaling: doubling $\sigma$ halves every $\tilde s_i$; the ranks recomputed from the stored $\hat s$
    equal a direct computation.
  * Bounds: $r_A \le r$, $\mathrm{DFS}_A \le \mathrm{DFS}$, $r^{\mathrm{all}} \ge r^{\mathrm{RO}}$.
  * For a station-centred run, H9b equals H9a for that station.
  * On the example hour, the leading 50 singular values agree with `scipy.sparse.linalg.svds` to $10^{-6}$
    relative.

#### 8.0b.14a Generalisation (extractor version 2, 2026-12-14): centre column, marginal rank, per-ray error

**Whitened operator with any observation error.** With observation-error covariance $R_J$ (diagonal,
$\sigma_j^2$, as in the assimilation; a full $R_J$ would use its Cholesky factor $R_J = L L^{\mathsf T}$ in
place of $R_J^{1/2}$),

$$G = R_J^{-1/2} H^J S, \qquad G_A = G[:, A] .$$

In whitened coordinates the posterior covariance is $(I + G^{\mathsf T} G)^{-1}$ whatever $R_J$ is, so the
threshold $\tilde s_i \ge 1$ keeps its meaning (variance at least halved) and the DFS formula is unchanged.
With one $\sigma$ for all rays, $G = H^J S/\sigma$ as before.

**Observation error per ray** (`rank.noise_model`):

* `run` (default): $\sigma_j$ rebuilt exactly as the run's assimilation built $R$
  (`Assimilation_Cycle.observation_stream._entries_to_batch`) from the run's `<label>_config.json`: flat
  `obs_sigma`, or an `obs_sigma` profile on `altitude_grid` interpolated at each RO ray's tangent altitude
  (IGS rays: the profile's mean), then the per-receiver table (`receiver_sigma_table_path`) where it covers
  the ray's receiver and tangent altitude. Runs without a config file (before 2026-12-10) use the registry's
  `obs_sigma_tecu` (else the folder name). A missing receiver table is reported in `message`.
* `constant`: the registry's single $\sigma$ for every ray (version-1 behaviour).
* `path_length`: $\sigma_j = \max\!\big(\sigma_{\min},\ \sigma_{\mathrm{ref}}\,(L_j/L_{\mathrm{ref}})^{p}\big)$,
  with $L_j$ the length of the ray below the top height (default: the ray's receiver height, i.e. below the
  LEO; spherical Earth). A model for experiments, not what any run used.

The registry $\sigma$ and the run's noise settings (and the receiver table's size and time) are part of
the input signature: a change makes H9 stale. The spectrum stored is the noise-scaled one
(`singular_values`); the TECU spectrum of $H^J S$ is stored as well where it is meaningful (conditional,
one $\sigma$ for all rays, or $\sigma$ unknown).

**Centre column.** $R_c = 0$ in `rank.center_radii_km` (now the default first entry) is the region of one
vertex, the mesh vertex $v_0$ nearest the point, over all $K$ levels: $A = \{s(k, v_0) : k = 1..K\}$, so
$r \le K$. Computed for the ROI centre and each station (H9a, H9b); the distance from the point to $v_0$ is
recorded (`vertex_offset_km`). Its values scale with the mesh spacing (a ray's weight on one vertex is
proportional to the path length within the vertex's interpolation support), so they are comparable only
between runs on the same grid.

**Two definitions per region** (column `method`):

* `conditional` (version 1): singular values of $G_A$; the state outside $A$ is treated as known, an upper
  bound on what the rays determine about $A$.
* `marginal`: the state outside $A$ is uncertain with its prior spread and integrated out. Then
  $R_{\mathrm{eff}} = R_J + H^J_{\bar A} S_{\bar A}^2 H^{J\mathsf T}_{\bar A}$ and the singular values are
  those of $R_{\mathrm{eff}}^{-1/2} H^J_A S_A$. Computed through the full problem: with
  $C = I + G G^{\mathsf T}$ ($n_J \times n_J$, one Cholesky factor per hour and ray set),
  $Q_A = G_A^{\mathsf T} C^{-1} G_A$ is the region's block of the averaging kernel and its eigenvalues are
  $q_i = \tilde s_i^2 / (1+\tilde s_i^2)$, so $\tilde s_i^2 = q_i/(1-q_i)$, $\mathrm{DFS}_A = \mathrm{tr}\,Q_A$
  and $r_A = \#\{q_i \ge 1/2\}$. For the whole grid the two definitions coincide;
  $\tilde s_i^{\mathrm{marg}} \le \tilde s_i^{\mathrm{cond}}$. Skipped above `rank.marginal_max_rows` rays
  (dense $C$: $8 n_J^2$ bytes).

*Verified:* the marginal values equal a direct computation with $R_{\mathrm{eff}}$ on random operators with
a different $\sigma_j$ per ray; $\sigma_j$ from a run config equals the assimilation's own
`_resolve_obs_sigma_profile` + `sigma_for_entry`; the path length equals $2\sqrt{r_{\mathrm{LEO}}^2 - p_j^2}$.
On the Tromsø 3,000 km hour 2025-10-15 12 UT ($\sigma$ = 5 TECU; 2,482 RO rays): centre column
$\tilde s_1$ 0.89 / 0.35 (conditional / marginal), rank 0 / 0, DFS 0.77 / 0.22; 1,000 km region rank 76 / 45,
DFS 80.5 / 57.3. The marginal values add about 4 s to the hour (94 s in all, 0.7 GB).

#### 8.0b.15 First results (M3 acceptance, 27 Aug 2025 14 UT, PowerLaw2 spline runs, 500 km boost scale)

Observation error 5 TECU (assumed for the 3,000 and 4,000 km runs, not yet registered).

| ROI | RO profiles / rays | profiles within 250 / 500 / 1,000 km of the centre | centre coverage (E / F / topside) | rank, whole grid | rank / DFS, centre 250 km | 500 km | 1,000 km |
|---|---|---|---|---|---|---|---|
| 2,000 km | 30 / 4,352 | 6 / 9 / 18 | 87.5 % (67 / 100 / 83) | 533 | 22 / 28.8 | 71 / 85.8 | 235 / 250.3 |
| 3,000 km | 50 / 7,704 | 6 / 9 / 18 | 90.2 % (93 / 100 / 83) | 1,110 | 20 / 27.1 | 66 / 83.0 | 224 / 247.8 |
| 4,000 km | 65 / 10,699 | 6 / 9 / 18 | 89.4 % (93 / 100 / 82) | 1,751 | 19 / 26.3 | 65 / 81.1 | 219 / 244.7 |

In this hour the larger ROI more than triples the information over the whole grid but adds none in the
centre region: the profiles near the centre are the same, and the rank and DFS of the centre regions even
decrease slightly (fewer rays cross the centre region in the larger-ROI runs: 927, 855 and 798 within
250 km). Code versions: the 2,000 and 3,000 km runs were launched with `4bde5b5`, the 4,000 km run with
`9ba12c3`; all include the NaN fix `c20856e`.

### 8.0c L3 (hour × condition × style) characteristics — requested

Preliminary list received 2026-12-01. Numbered S1–S8; the user's list numbered two items "5", which are S5
and S6 here.

| # | Name | Short definition | Level / storage | Status |
|---|---|---|---|---|
| S1 | `n_state`, `n_members`, `n_batches` | dimension of the state vector; ensemble size; number of batches in the hour | L3 scalar | specified |
| S2 | `tec_resid_f` | predicted (forecast) minus measured TEC, per ray (8.0c.2) | per ray, Tier R product; hour summaries in L3 table | specified |
| S3 | `tec_resid_a` | analysis minus measured TEC, per ray (8.0c.2) | as S2 | specified |
| S4 | `tec_rmse_{f,a}_{E,F,total}` | per RO profile: RMSE of S2 / S3 over its rays, by tangent-altitude region and in total; pooled hour values (8.0c.3) | per RO (L3 detail `ro_tec_stats`) + L3 scalar | specified |
| S5 | `tec_relrmse_{f,a}_{E,F,total}` | as S4, relative to measured TEC (8.0c.4) | as S4 | specified |
| S6 | `convergence` | convergence status of the analysis iteration, per batch (8.0c.5) | per batch + L3 scalar | specified; not saved by existing runs, recovered from `*_style_comparison.png` |
| S7 | `edp_err_{f,a}_<band>` | forecast and analysis EDP vs ISR and ionosonde profiles, overall and per altitude band (8.0c.6) | per batch × station (L3 detail `edp_stats`) + L3 scalar | specified |
| S8 | `edp_shape_err_{f,a}_<band>` | as S7 for profiles normalised by their own peak density (8.0c.7) | as S7 | specified |
| S9 | `NmF2`, `hmF2`, `NmE`, `hmE` (+ errors) | F2 and E peak parameters of forecast, analysis, ISR and ionosonde profiles, with E fallback to the maximum in 90–150 km (8.0c.8) | as S7 | specified |

#### 8.0c.1 Notation (in addition to 8.0b.1 and 8.0b.7)

* **Key.** One L3 key is (run, hour, condition $\omega$, style $\sigma$). Everything below is for one key.
* **Batches.** The hour is processed in batches $b = 1..B$, in time order. Batch $b$ assimilates the
  observations $J^b$, so $J = \bigcup_b J^b$ (RO and, where assimilated, IGS). $b(j)$ is the batch of
  observation $j$.
* **Ensembles.** Members $m = 1..M$ have state vectors $x_m \in \mathbb{R}^{n}$, where $n$ is the state
  dimension. $D : \mathbb{R}^{n} \to \mathbb{R}^{KV}$ is the style's decoding to electron density on the
  model grid (m$^{-3}$; `GenericObservationOperator.decode`).
  * **Analysis of batch $b$**, $\{x^{a,b}_m\}$: `<prefix>_<STYLE>_ensembles/ensemble_batch_<b-1:04d>.nc`.
  * **Forecast of batch 1**, $\{x^{f,1}_m\}$: the prior ensemble of the condition, encoded in
    `<condition>/<prefix>_<STYLE>_parameterized.nc` (`EnsembleState.from_parameterized_edp_samples`; this is
    how `Run_Scoring/extract_run_diagnostics.py` reconstructs it). That it reproduces the run's own prior,
    including the diagonal boost for `boosted`, is checked in verification (Section 10).
  * **Forecast of batch $b > 1$:** $x^{f,b}_m = x^{a,b-1}_m$, the persistence used by `run_batch_loop`.
    If a run used `inter_batch_inflation_factor`, the inflated forecast is not saved. S2–S8 are then flagged
    `forecast_approx` for $b > 1$.
* **Mean density** of ensemble $t \in \{f, a\}$ for batch $b$:
  $\bar N^{t,b} = \frac{1}{M}\sum_m D(x^{t,b}_m) \in \mathbb{R}^{KV}$. This is the mean of the decoded
  members, not the decoding of the mean state. The two differ for non-linear styles (log10, power-law
  transforms).
* **Measured TEC** $y_j$ (TECU): `tec` in `accepted_ro_observations.nc` / `*_igs_observations.nc`.

#### 8.0c.2 S2, S3: TEC residual per ray

For each assimilated ray $j$ and $t \in \{f, a\}$:

$$\hat y^{t}_j = H_j \cdot \bar N^{t,b(j)} \;=\; \frac{1}{M}\sum_m H_j \cdot D\!\left(x^{t,b(j)}_m\right) \quad [\mathrm{TECU}], \qquad d^{t}_j = \hat y^{t}_j - y_j .$$

Sign convention: $d > 0$ means the model TEC is too high. Two companion values are stored per ray:

* **Ensemble spread of the predicted TEC:**
  $s^{t}_j = \Big(\frac{1}{M-1}\sum_m \big(H_j \cdot D(x^{t,b(j)}_m) - \hat y^t_j\big)^2\Big)^{1/2}$.
* **Mean-state prediction** $\tilde y^{t}_j = H_j \cdot D(\bar x^{t,b(j)})$, with
  $\bar x = \frac{1}{M}\sum_m x_m$. This is the quantity the run itself used for its internal diagnostics
  (`forward_single(ensemble_mean())` in `cycle_driver.run_batch_loop`). It is stored for comparison but is
  not the primary definition.

**Storage.** Per-ray values go in a Tier R product per L3 key: `obs_label`, ray index, batch, $y_j$,
$\hat y^f_j$, $\hat y^a_j$, $s^f_j$, $s^a_j$, $\tilde y^f_j$, $\tilde y^a_j$, $z^{\tan}_j$. This is about
10⁴ rows per key. The L3 table holds the summaries $\mathcal{S}(\{d^t_j\})$ and the pooled statistics of
8.0c.3–4.

**Sources.**
* **Raw:** decode the saved ensembles and apply $H$ (cached per hour, 8.0b.6).
* **npz extracts:** these hold `Yf` and `Ya`, the ensemble-mean-density TEC against the prior and the
  final analysis. They equal $\hat y^f_j$ and $\hat y^a_j$ when $B = 1$. For $B > 1$, `Ya` uses the final
  analysis for all rays, so npz-derived values are recorded with `source=npz` and $B$.
* **npz limits:** the npz extracts do not hold $s^t_j$ or $\tilde y^t_j$, so these are unavailable for
  npz-only runs.

#### 8.0c.3 S4: TEC RMSE per RO profile, by region and in total

**Regions.** These are the tangent-altitude bands of 8.0b.3: E $= [90,150)$ km, F $= [150,450)$ km, and
total = all rays. They use the same `bands.edges_km` parameter. For RO profile $o$ and region $B$, let
$J^{B}_o = \{ j \in J_o : z^{\tan}_j \in B \}$ (for total, $J^{B}_o = J_o$). Then

$$\mathrm{RMSE}^{t,B}_o = \Big(\frac{1}{|J^B_o|}\sum_{j\in J^B_o} \big(d^t_j\big)^2\Big)^{1/2}, \qquad \mathrm{bias}^{t,B}_o = \frac{1}{|J^B_o|}\sum_{j\in J^B_o} d^t_j \qquad [\mathrm{TECU}].$$

Both are undefined, and stored as missing, if $J^B_o = \emptyset$; the count $|J^B_o|$ is stored with them.

**Pooled values per L3 key.** The same formulas with $J_o$ replaced by $J_{\mathrm{RO}}$ give hour totals
weighted by ray count. The analysis-to-forecast ratio $\mathrm{RMSE}^{a,B}/\mathrm{RMSE}^{f,B}$ is also
stored. Per-profile values are summarised with $\mathcal{S}$ over profiles.

**IGS rays.** They have no tangent point, so only the total is computed for them, pooled over
$J_{\mathrm{IGS}}$ and reported separately.

**Note.** A ray's tangent-altitude band says where the ray is closest to the Earth, not where its TEC
comes from. A ray with its tangent point in the E region still crosses the F region twice. The regional
split is therefore a split of rays by tangent altitude.

#### 8.0c.4 S5: relative TEC error

For rays with absolute TEC (`tec_type = absolute`) and $y_j \ge y_{\min}$:

$$r^t_j = \frac{d^t_j}{y_j}, \qquad \mathrm{relRMSE}^{t,B}_o = 100\,\Big(\frac{1}{|J^{B,*}_o|}\sum_{j \in J^{B,*}_o} (r^t_j)^2\Big)^{1/2} \quad [\%],$$

where $J^{B,*}_o = \{ j \in J^B_o : y_j \ge y_{\min} \}$. The relative bias is
$100 \cdot \mathrm{mean}(r^t_j)$. Pooled hour values and IGS are treated as in S4. The number of rays
excluded by the floor is stored.

* **Normalised RMSE (also stored):**
  $\mathrm{NRMSE}^{t,B}_o = 100\,\mathrm{RMSE}^{t,B}_o \big/ \big(\frac{1}{|J^B_o|}\sum_{j\in J^B_o} y_j^2\big)^{1/2}$.
  It needs no floor and is less sensitive to rays with small TEC.
* **Parameter** `tec.rel_floor_tecu` ($y_{\min}$): default 1 TECU (confirmed 2026-12-01; avoids division by near-zero TEC). Relative TEC
  (`tec_type` other than `absolute`) is excluded from S5.

#### 8.0c.5 S6: convergence status

For each batch, the analysis engine (`Ensemble_Kalman_Engine.analysis_engine`) returns `AnalysisDiagnostics`:

* `converged` $\in \{0,1\}$: the iteration stopped because the relative step size fell below
  `convergence_tol` (default $10^{-3}$), or because the relative residual improvement fell below
  `residual_rel_tol` (default $10^{-2}$), within `max_iterations` (default 8);
* `n_iterations`;
* `residual_norm_history`, `alpha_history`;
* `stopped_nonfinite_linearization`.

Styles with a linear analysis (one Kalman update) report `converged = 1` and `n_iterations = 1` by
construction. Stored values:

* **Per batch:** converged, n_iterations, the first and last residual norm and their ratio, and
  stopped_nonfinite.
* **L3 scalar:** the fraction of batches converged, the maximum n_iterations, and whether any batch
  stopped on a non-finite linearisation.

**Availability.** These diagnostics are computed during the run but **not written to disk** by the current
code. The ensemble files, `mode_timing.csv` and `hourly_summary.csv` do not contain them. The convergence
diagnostics are added to Section 12, and Phase 7 adds them to the run outputs.

**Recovery from `*_style_comparison.png` for existing runs.** Since `35d49b6` (2026-09-27), every hour and
condition writes `<prefix>_style_comparison.png` (`output.plot_style_comparison_summary`). Its lower-right
panel is a bar chart of the convergence rate per style,

$$\gamma_\sigma = rac{1}{B}\sum_{b=1}^{B} \mathrm{converged}_{\sigma,b},$$

with one bar per style, in the order of the run's style loop. The bars carry no value labels, but the values
can be read from the pixels. Matplotlib draws them deterministically: colour `C0` = (31, 119, 180), bar
width 0.8, and the y-axis autoscaled to $[0,\, 1.05\max_\sigma \gamma_\sigma]$. The reader does the
following:

1. **Find the panel's axes frame** (lower-right quadrant) and, inside it, the columns of `C0` pixels.
2. **Read each bar's height.** It gives $h_\sigma$, the height of style $\sigma$'s bar as a fraction of the
   axes height, so that $\gamma_\sigma = 1.05\,\max_{\sigma'}\gamma_{\sigma'}\, h_\sigma$.
3. **Match bars to styles.** Each bar is assigned to its category slot. With $S$ styles the slot centres
   are at $x_i = (i + 0.4 + 0.05\,w)/(1.1\,w)$, for $i = 0..S-1$ and $w = S - 0.2$, as fractions of the axes
   width. A slot without a bar means $\gamma_\sigma = 0$.

**One batch per hour.** In every hour checked so far $B = 1$, from the number of `ensemble_batch_*.nc`
files, for example in the 2,000 km linear-spline, the 3,000 km 10 TECU and the May 2025 Tromsø runs. Then
$\gamma_\sigma \in \{0, 1\}$, and any visible bar has $\gamma = 1$. The status is read without knowing
the axis scale: `converged` = 1 if the slot has a bar, 0 if it does not. This was verified:

* **Real plots:** three real plots, one style and four styles, where all bars have $h = 0.952$–$0.955 = 1/1.05$.
* **Synthetic plots** rendered with the same function:
  * one of four styles failing gives an empty slot at its position;
  * all styles failing gives empty axes;
  * fractional rates give $h_\sigma = \gamma_\sigma / (1.05 \max\gamma)$.

**Limitations:**

* **More than one batch.** For $B > 1$, fractional $\gamma$ needs the absolute scale ($\max\gamma$), which
  is only on the tick labels. Those hours are recorded as `source=plot_relative`, unless a later version
  reads the tick labels (by template matching against matplotlib's rendering of the digits).
* **Style order.** When some bars are missing, the slot-to-style mapping needs the style order. It is taken
  from the order of the x tick labels. Rotated labels are matched against labels rendered for the style
  names present in `mode_timing.csv`. If all bars are present, the order does not matter.
* **Information lost.** Only `converged` (or $\gamma$) is recoverable. `n_iterations`, the residual history
  and `stopped_nonfinite_linearization` are not.
* **Older runs.** Runs before 2026-09-27 have no such plot, so S6 is unavailable for them.

S6 rows record `source = plot` and the measured bar heights, so a plot-derived value can be told apart from
a saved one.

#### 8.0c.6 S7: EDP comparison with ISR and ionosonde profiles

**Model column at a station.** For validation station $q$ at horizontal location $p_q$ (8.0b.4; stations
inside the ROI), $t \in \{f,a\}$ and batch $b$:

$$\mathrm{Ne}^{t,b}_q(h_k) = \frac{1}{M}\sum_m f(p_q, h_k) \cdot D\big(x^{t,b}_m\big), \quad k = 1..K,$$

the ensemble mean of the decoded members interpolated to the station column, as in
`isr_comparison`. On a validation gate $z \in [h_1, h_K]$ the model value is log-linearly interpolated:
$\mathrm{Ne}^{t,b}_q(z) = 10^{\,\mathcal{I}(z;\, h_k,\, \log_{10}\mathrm{Ne}^{t,b}_q(h_k))}$, where
$\mathcal{I}$ is linear interpolation (`_interp_log10`).

**Observed profile.** For batch $b$ with midpoint time $\bar t_b$:

* **ISR:** the profile nearest in time to $\bar t_b$, accepted if
  $|t_{\mathrm{ISR}} - \bar t_b| \le \Delta t_{\max}$; otherwise S7 is missing for this batch. Gates are
  $z_g$ with values $\mathrm{Ne}^{\mathrm{obs}}_g$.
* **Ionosonde:** the same matching, using the vertical-profile schema (`altitude`, `Ne`). Files with only
  `nmF2`/`hmF2` give no S7 profile; their peak values are already in `peaks`. Only bottomside gates
  $z_g \le \mathrm{hmF2}^{\mathrm{obs}}$ are used, because an ionosonde measures the bottomside and anything
  above the peak is a model extension.

The valid gates are
$G^* = \{ g : \mathrm{Ne}^{\mathrm{obs}}_g \text{ finite},\ \mathrm{Ne}^{\mathrm{obs}}_g > 0,\ h_1 \le z_g \le h_K \}$
(plus the bottomside condition for ionosondes), and $G^*_B = \{ g \in G^* : z_g \in B \}$ for band $B$,
with "all" $= G^*$.

**Error measures** for each band $B \in \{\text{all}, E, F, \text{topside}\}$, with
$\Delta_g = \log_{10}\mathrm{Ne}^{t,b}_q(z_g) - \log_{10}\mathrm{Ne}^{\mathrm{obs}}_g$:

| Measure | Definition | Unit |
|---|---|---|
| `n` | $\lvert G^*_B\rvert$ | — |
| `bias_log` | $\frac{1}{\lvert G^*_B\rvert}\sum_{g\in G^*_B}\Delta_g$ | dex |
| `rmse_log` | $\big(\frac{1}{\lvert G^*_B\rvert}\sum_{g\in G^*_B}\Delta_g^2\big)^{1/2}$ | dex |
| `rmse_lin` | $\big(\frac{1}{\lvert G^*_B\rvert}\sum_{g\in G^*_B}(\mathrm{Ne}^{t,b}_q(z_g)-\mathrm{Ne}^{\mathrm{obs}}_g)^2\big)^{1/2}$ | m$^{-3}$ |
| `relrmse` | $100\big(\frac{1}{\lvert G^*_B\rvert}\sum_{g\in G^*_B}\big(\mathrm{Ne}^{t,b}_q(z_g)/\mathrm{Ne}^{\mathrm{obs}}_g-1\big)^2\big)^{1/2}$ | % |

* **Missing values.** Measures are missing if $G^*_B = \emptyset$.
* **Gate weighting.** Gates are weighted equally (parameter `edp.gate_weighting = none`). An
  altitude-weighted (trapezoidal) alternative is a possible later option, which matters where gate spacing
  varies with altitude.
* **Improvement.** For each measure the improvement $X^{a} - X^{f}$ is stored, along with the ratio
  `rmse_log` $a/f$.
* **Storage.** One row per (L3 key, batch, station, band) goes in `edp_stats`. The L3 scalar is the mean
  over batches (parameter `summary.batch_reduce`: `mean` (default) or `last`).
* **Parameters:** `edp.isr_max_dt_min` ($\Delta t_{\max}$; default 30 min, i.e. a $\pm 30$ min window; confirmed),
  `edp.iono_bottomside_only` (default true; confirmed), `edp.gate_weighting`,
  `summary.batch_reduce`, `bands.edges_km`.

**Sources.**
* **Raw:** decode the ensembles and interpolate to the station column. This covers all stations, ISR and
  ionosonde.
* **npz extracts:** they hold `fmean` and `amean` at ISR stations only, against the prior and the final
  analysis. These are equal to the definitions above when $B = 1$, and are recorded with `source=npz`.
  Ionosonde comparisons are unavailable for npz-only runs.
* **Cross-check:** the run's `dual_isr_errors.csv` (analysis $|\mathrm{Ne}^a-\mathrm{Ne}^{\mathrm{obs}}|$ per gate) and
  `pooled_rmse.csv` validate the raw path.

#### 8.0c.7 S8: comparison of peak-normalised profiles (shape)

Each profile is divided by its own F2 peak density, so the comparison reflects shape differences and not
the peak-density error already measured in `peaks` and S7. On the valid gates $G^*$ of 8.0c.6, for each
profile $P \in \{\mathrm{obs}, f, a\}$:

$$N^{\mathrm{peak}}_P = \mathrm{NmF2}_P, \qquad \nu_P(z_g) = \frac{\mathrm{Ne}_P(z_g)}{N^{\mathrm{peak}}_P}.$$

* **Peak density.** $\mathrm{NmF2}_P$ comes from `retrieve_peak` on the same gates, with the F search range
  $[\,\text{E top}, \text{F top}\,] = [150, 450]$ km of `peaks`: maximum gate plus a 3-point log10 parabola.
  For ionosondes, $N^{\mathrm{peak}}_{\mathrm{obs}}$ is the file's `nmF2`.
* **Undefined peak.** If a peak is undefined, S8 is missing for that profile pair.

With $\delta_g = \nu_{t}(z_g) - \nu_{\mathrm{obs}}(z_g)$ (dimensionless), per band $B$:

| Measure | Definition |
|---|---|
| `shape_bias` | $\frac{1}{\lvert G^*_B\rvert}\sum_{g\in G^*_B}\delta_g$ |
| `shape_rmse` | $\big(\frac{1}{\lvert G^*_B\rvert}\sum_{g\in G^*_B}\delta_g^2\big)^{1/2}$ |
| `shape_rmse_log` | $\big(\frac{1}{\lvert G^*_B\rvert}\sum_{g\in G^*_B}(\Delta_g - \Delta^{\mathrm{peak}})^2\big)^{1/2}$, with $\Delta^{\mathrm{peak}} = \log_{10} N^{\mathrm{peak}}_t - \log_{10} N^{\mathrm{peak}}_{\mathrm{obs}}$ |

* **Log version.** `shape_rmse_log` is the log-space shape error: the S7 log error with the peak-density
  offset removed.
* **Peak height.** Both profiles are compared at the same altitudes, so a difference in hmF2 shows up as a
  shape difference. An alternative that aligns profiles on their own hmF2 ($z - \mathrm{hmF2}_P$) is not
  included; it can be added as a separate entry if wanted.
* **Storage and parameters** are as S7. Peak-search parameters are those of `peaks` (Section 4.5).
* **Model peak on ionosonde gates** (M5). Ionosonde gates end at the ionosonde's hmF2; when the model peak
  lies higher, no model peak exists on those gates. $N^{\mathrm{peak}}_t$ is then the F2 peak of the model
  column on the model heights.

#### 8.0c.8 S9: F2 and E peak parameters (NmF2, hmF2, NmE, hmE)

S9 replaces the current `peaks` extractor (8.1), which becomes version 2. The differences from version 1
are a fallback when there is no clear E layer, and an explicit prominence criterion. The E search range is
unchanged: 90–150 km, where 90 km is the bottom of the modelling grid.

**Profiles.** The peaks are computed for each profile $P$ of 8.0c.6: the observed profile (ISR, or the
ionosonde vertical profile) and the model profiles $t \in \{f, a\}$ per batch and station, all on the valid
observation gates $G^*$. This is the same grid for all profiles, so the differences compare like with like.
The peaks of the model profiles on the model heights $h_k$ at the ROI centre and at each station are also
stored, as `grid` peaks. These are available when no observation is matched.

For a profile with gate altitudes $z_g$ (increasing) and densities $n_g > 0$ on the gates $W$ of a search
range, define the **refined peak** at an interior gate $k \in W$ as the vertex of the parabola through
$(z_{k-1}, \log_{10} n_{k-1})$, $(z_k, \log_{10} n_k)$ and $(z_{k+1}, \log_{10} n_{k+1})$. Its height is
clipped to $[z_{k-1}, z_{k+1}]$. If the parabola is not concave, the refined peak is $(n_k, z_k)$. This is
the existing `retrieve_peak` refinement.

**F2 peak.**
* **Search range:** $W_F = \{ g \in G^* : z_{\mathrm{E,top}} \le z_g \le z_{\mathrm{F,top}} \}$, default
  $[150, 450]$ km.
* **Peak gate:** $k_F = \arg\max_{g\in W_F} n_g$.
* **Result:** $(\mathrm{NmF2}, \mathrm{hmF2})$ is the refined peak at $k_F$ if $k_F$ is interior to $W_F$
  and $|W_F| \ge 3$. Otherwise it is missing, with `f_peak_type = edge` or `insufficient`.
* **Behaviour:** this is unchanged from version 1. The 450 km top avoids the night-time topside artefacts
  found at Millstone Hill.

**E peak.**
* **Search range:** $W_E = \{ g \in G^* : z_{\mathrm{E,bot}} \le z_g \le z_{\mathrm{E,top}} \}$, default
  $[90, 150]$ km. At least 3 gates are needed, otherwise the E peak is missing (`e_peak_type = insufficient`).
* **Local maxima:** an interior gate $k$ of $W_E$ with $n_k > n_{k-1}$ and $n_k \ge n_{k+1}$.
* **Prominence:** the drop to the valley above,
  $\pi_k = \log_{10} n_k - \min\{ \log_{10} n_g : g \in G^*,\ z_k < z_g \le z_{\mathrm{valley}} \}$, with
  $z_{\mathrm{valley}}$ default 200 km. It is undefined, and the maximum is not a layer, if no gate lies in
  $(z_k, z_{\mathrm{valley}}]$.
* **Clear E layer:** a local maximum with $\pi_k \ge \pi_E$, where $\pi_E$ is the minimum prominence.
* **Result:**
  1. If at least one clear E layer exists, $k_E$ is the one with the largest $n_k$. NmE and hmE are its
     refined peak, with `e_peak_type = layer`.
  2. Otherwise (no clear local maximum), $k_E = \arg\max_{g \in W_E} n_g$, and
     $(\mathrm{NmE}, \mathrm{hmE}) = (n_{k_E}, z_{k_E})$ with no refinement, as you specified.
     `e_peak_type = max_in_range`. In this case hmE is usually the top of the range (150 km), where the
     density is still rising into the F region. hmE then describes the search range, not the profile, so
     analyses of hmE should be split by `e_peak_type`.
* **Stored with each E peak:** `e_peak_type` and $\pi_{k_E}$.

**Errors against the observation** (per batch, station, $t \in \{f,a\}$; missing if either peak is missing):

| Quantity | Definition | Unit |
|---|---|---|
| `dhmF2` | $\mathrm{hmF2}_t - \mathrm{hmF2}_{\mathrm{obs}}$ | km |
| `dlogNmF2` | $\log_{10}\mathrm{NmF2}_t - \log_{10}\mathrm{NmF2}_{\mathrm{obs}}$ | dex |
| `relNmF2` | $100\,(\mathrm{NmF2}_t/\mathrm{NmF2}_{\mathrm{obs}} - 1)$ | % |
| `dhmE`, `dlogNmE`, `relNmE` | the same for the E peak | km, dex, % |
| `e_type_match` | true if `e_peak_type` is the same for model and observation | — |

* **Ionosonde.** NmF2 and hmF2 are the values in the file (scaled parameters), as in version 1. The E peak
  of an ionosonde is computed from its vertical profile by the rule above, and is missing for
  peak-parameter-only files.
* **L3 scalars.** These are the batch reduction (`summary.batch_reduce`) of the per-batch values, per
  station. Over the hours of a run, the evaluation layer computes RMSE and bias of the errors in the usual
  way, restricted for E to `e_type_match`.
* **Parameters:**
  * `peaks.e_bottom_km`: 90, the bottom of the modelling grid;
  * `peaks.e_top_km`: 150;
  * `peaks.f_top_km`: 450;
  * `peaks.e_valley_top_km`: 200;
  * `peaks.e_min_prominence_dex` ($\pi_E$): 0.05 dex, about 12 % above the valley (confirmed
    2026-12-01).
    It replaces `peaks.e_valley_ratio` and prevents noise wiggles in ISR E-region gates from counting as a
    layer.

**E-region structure in S7 and S8.** Beyond the peak, the E-region shape is compared by the `E` band of S7
and S8. With the grid starting at 90 km, it covers the whole E-peak search range $[90, 150)$ km. E-region
retrievals are expected to be less reliable than F-region ones, both in the model and in the ISR E-region
gates. E statistics are therefore reported with their gate counts and `e_peak_type`, so they can be filtered
or down-weighted in the evaluation.

### 8.0d Characteristics from the analysis plan

These are needed by Section 9 (Q3 stability, Q7 diagnosis). Outlines are given in 9.2.3 and 9.3 (Q7). Full
definitions will follow the template above once agreed.

| # | Name | Purpose | Inputs | Status |
|---|---|---|---|---|
| S10 | `impact_attribution` | per-RO contribution to the analysis increment at each station; alignment with each reference and with the net change; dominance, cancellation, closure (8.0d.6) | `impact_vectors/<station>/batchNNNN_data.nc` (runs since 2026-11-05) | specified |
| S7u | `edp_err_uncertainty` | S7 measured against the ISR's own uncertainty; reliable-gate RMSE (8.0d.2) | ISR `Ne_standard_deviation` | specified |
| S11 | `representation_error` | best achievable profile error of the style's parameterization at the station: context for S7 (8.0d.3) | `*_parameterized.nc`, validation profile | specified |
| S11b | `tec_best_fit` | best achievable fit to the measured TEC; per-RO misfit at that fit flags inconsistent RO data (8.0d.4) | $H$, ray data, `*_parameterized.nc`, ensembles | specified; on demand |
| S12 | `spread_error` | errors, spread and change from prior to analysis, judged relative to the disagreement between ISR and ionosonde (8.0d.7) | Tier R station profiles (mean, spread, quantiles); references | specified |
| S13 | `physicality` | non-finite, non-positive and extreme densities, waviness (number of peaks per column), whole grid and centre region (8.0d.8) | decoded ensembles | specified |
| H8 | `isr_ionosonde_consistency` | per station and hour: calibration factor $c_h$ and period factor $c$, hmF2 difference, bottomside disagreement after calibration, disagreement flag (8.0d.9) | validation data only | specified |

#### 8.0d.1 ISR uncertainty and filled gates (used by S7u, S11)

The ISR products carry, per gate and time:

* `Ne_standard_deviation` $\sigma_g$: the sample standard deviation of the raw profiles within the median
  window. It is **zero when only one raw profile was available**; that means unknown uncertainty, not zero.
* `deviation_percent`: the mean absolute percentage departure from the median.

Millstone Hill, August 2025 product, relative standard deviation $\sigma_g/\mathrm{Ne}_g$:

| Band | Median | 90th percentile | Share with σ = 0 |
|---|---|---|---|
| 92–150 km | 0.27 | 0.98 | 13.9 % |
| 150–300 km | 0.15 | 0.61 | 6.4 % |
| 300–450 km | 0.12 | 0.26 | 1.9 % |
| 450–650 km | 0.32 | 0.75 | 4.9 % |

The topside and E-region gates are therefore much less certain than the F peak region.

**Uncertainty in log space,** per gate:

$$u_g = \frac{1}{\ln 10}\,\frac{\max(\sigma_g,\ \rho_{\min}\mathrm{Ne}_g)}{\mathrm{Ne}_g} \quad [\mathrm{dex}].$$

The floor $\rho_{\min}$ (parameter `isr.rel_sigma_floor`, 0.05) replaces zero and unrealistically
small values. Where $\sigma_g = 0$, the gate is flagged `sigma_unknown` and given the median $u$ of its band
in that file.

**Filled gates.** The Millstone Hill product fills missing gates by copying the nearest valid gate (attribute
`profile_completeness_policy`; 1,346 filled cells). The file has no flag for them. Copied gates are
identified as runs of identical $(\mathrm{Ne}_g, \sigma_g, \text{deviation}_g)$ at adjacent gates within one
profile. A run of length $L$ holds $L-1$ copies and one source gate:

* a run touching the **bottom** gate: the source is its top end (copies fill downwards);
* a run touching the **top** gate: the source is its bottom end;
* an **interior** run, between two different gates: the file does not tell which end is the source.
  Parameter `isr.fill_interior_policy`: `drop_all` (default) excludes every gate of the run; `keep_lower`
  or `keep_upper` keep one end.

Copies (and, under `drop_all`, the ambiguous gate of each interior run) are excluded from $G^*$ (8.0c.6).
The counts are recorded. If the data provider can supply an explicit fill flag, it replaces the heuristic.

*Checked in M2 (2026-12-01).* Millstone Hill: 1,346 copies detected, equal to the file's own count, in 1,083
runs; 894 runs are interior, so `drop_all` excludes 894 further real gates (0.9 % of the file). Tromsø
(`TROISR2025_nonan.nc`): 5,247 single-gate fills, one per profile as the product policy states (4,903 at the
lowest gate, 82 km, below the model grid; 343 at the top gate; 1 interior).

The relative-σ table above is computed over all gates with finite values, filled and $\sigma = 0$ gates
included. The database stores it in that form (`*_file`, reproducing the table exactly) and over the valid
gates with known σ (`*_valid`; for example the 92–150 km median is 0.33 instead of 0.27).

#### 8.0d.2 S7u: uncertainty-aware EDP comparison (extension of S7)

For each band $B$ and $t \in \{f, a\}$, with $\Delta_g$ as in S7:

| Measure | Definition |
|---|---|
| `chi_log` | $\big(\frac{1}{\lvert G^*_B\rvert}\sum_{g\in G^*_B}(\Delta_g/u_g)^2\big)^{1/2}$: the error in units of the ISR uncertainty; values ≲ 1 mean agreement within the measurement spread |
| `frac_within_2u` | the fraction of gates with $\lvert\Delta_g\rvert \le 2u_g$ |
| `rmse_log_reliable` | `rmse_log` restricted to gates with $\sigma_g/\mathrm{Ne}_g \le \rho_{\max}$ (parameter `isr.reliable_rel_sigma`, 0.3) and $\sigma_g > 0$ |

These let a large `rmse_log` driven by uncertain topside or E-region gates be told apart from a real
disagreement.

#### 8.0d.3 S11: representation error at the station (profile space)

**Question:** how close can the style's parameterization come to the observed profile at the station, if the
state were chosen optimally? It puts the S7 comparison into context. Where even the best representable
profile disagrees with the ISR, disagreement of the analysis with the ISR says little about the
assimilation.

**Definition.** For station $q$ and a matched observed profile (ISR, or ionosonde bottomside) on the valid
gates $G^*$, let $\mathrm{Ne}_q(z;\,x)$ be the station-column profile of a single state $x$: decoded, then
interpolated horizontally and log-linearly to the gates, as in 8.0c.6. Let $x_{\mathcal{V}}$ be the part of
the state that affects the station column:

* **local styles:** styles whose state is per vertex, recognised from the saved `param_shape`
  $= (n_{\mathrm{coef}}, V)$; SPLINE is one, with `param_shape` [14, 629] in the 4,000 km runs. The fitted
  part is the coefficients at the vertices $V_q$ of the station's triangle, at most
  $3 \times n_{\mathrm{coef}}$ values (42 for the 14-knot splines);
* **global styles:** all other `param_shape`s; all coefficients are fitted.

Which existing styles are local is established from `param_shape` when the extractor is implemented.

The remaining state is fixed at the prior mean $\bar x^{f,1}$. Then

$$x^{\star}_q = \arg\min_{x_{\mathcal{V}}} \sum_{g \in G^*} w_g\,\big(\log_{10}\mathrm{Ne}_q(z_g;\,x) - \log_{10}\mathrm{Ne}^{\mathrm{obs}}_g\big)^2,$$

$$R_q = \Big(\frac{\sum_{g\in G^*} w_g\,(\log_{10}\mathrm{Ne}_q(z_g; x^\star_q) - \log_{10}\mathrm{Ne}^{\mathrm{obs}}_g)^2}{\sum_{g\in G^*} w_g}\Big)^{1/2} \quad [\mathrm{dex}].$$

Two versions are stored:

* $R_q$ with $w_g = 1$, directly comparable to `rmse_log` of S7;
* $R^{u}_q$ with $w_g = 1/u_g^2$, the uncertainty-weighted fit, reported as `chi` like S7u.

Per-band values are computed from the same $x^\star_q$, restricted to $G^*_B$.

* **Solver.** Levenberg–Marquardt from $\bar x^{f,1}$, using the style's own decoding.
  * **Linear styles:** the problem is linear in Ne but not in $\log_{10}$ Ne, so LM is used for all styles.
  * **Parameters:** iteration limit 50, relative tolerance $10^{-6}$ (`s11.*`).
  * **Starting point:** a second start from the analysis mean $\bar x^{a,B}$ guards against local minima;
    the smaller $R_q$ is kept.
* **Derived quantities:**
  * **Excess error** $E_q = \text{rmse\_log}^{a} - R_q$: the part of the analysis error not explained by
    the representation limit.
  * **Representability flag:** $R_q > r_{\max}$ (parameter `s11.r_max_dex`, 0.1 dex) marks
    profiles the style cannot represent well. In Q3 and Q7 such hours are reported separately: a mismatch
    there is a limit of the style or of the validation profile, not a failure of the assimilation.
* **Caveats:**
  * For non-linear transforms, the ensemble-mean profile is not necessarily itself representable. So
    $R_q \le \text{rmse\_log}^{a}$ is expected but not guaranteed. Violations are recorded, not treated as
    errors.
  * The fit uses only the station column, so $R_q$ says nothing about the rest of the field.
* **Cost:** a small fit per (hour, condition, style, station, batch), with no observation operator.
* **As implemented (M6).** Least squares with the engine's analytic decode Jacobian composed with the station
  interpolation (`fitting.station_fit`); local styles detected from `param_shape` = (n_coef, V): SPLINE (42
  coefficients), ANCHOR (24); PCA_3D_10ex is global (244). First results: R ≤ `rmse_log_a` in all 7 rows; SPLINE
  at Millstone Hill R = 0.03 dex against an analysis error of 0.21 dex (the ISR profile is representable; the
  analysis misses it); ANCHOR at Tromsø R = 0.15 dex (not representable).

#### 8.0d.4 S11b: best achievable fit to the measured TEC (observation space)

**Question:** do the observations of the hour admit a consistent explanation within the style's
parameterization, and which RO profiles cannot be fitted together with the rest? A profile that stays badly
misfitted at the best achievable state points to a problem in that RO's data: levelling or DCB bias, a bad
receiver arc, or an inconsistent geometry. This is the main RO-data diagnostic behind unstable runs (Q7, cause
C2).

**Definition.** For L3 key (run, hour, condition, style) with assimilated rays $J$, measured TEC $y_j$ and
observation-error standard deviation $\sigma_j$:

$$x^{\star} = \arg\min_{x} \; \Phi(x), \qquad \Phi(x) = \sum_{j \in J} \rho_k\!\left(\frac{H_j \cdot D(x) - y_j}{\sigma_j}\right).$$

* **No prior term.** This is the best fit the parameterization allows, not an analysis.
* **Loss.** $\rho_k$ is the Huber loss with threshold $k$ (parameter `s11b.huber_k`, 2):
  $\rho_k(r) = r^2/2$ for $\lvert r\rvert \le k$, $k\lvert r\rvert - k^2/2$ otherwise. A few bad profiles
  then cannot pull the fit towards themselves and hide their own misfit. A least-squares version
  ($k = \infty$) is also computed, for comparison with the analysis.
* **Observation error.** $\sigma_j$ is the run's observation error: `obs_sigma_tecu` from the registry, or the
  per-ray values if the run used `receiver_sigma_table` and saved them (Section 12). Otherwise the
  registry value is used and the row is flagged `sigma_from_registry`.
* **Solver.**
  * Linear-transform styles: $D$ is affine and the problem is solved by iteratively reweighted LSQR.
  * Other transforms: Levenberg–Marquardt with matrix-free conjugate-gradient steps.
  * Warm start: from the analysis mean $\bar x^{a,B}$.
  * Limits: iteration limit and tolerance as parameters `s11b.*`.
  * The minimiser need not be unique (the null space of $H$), but the residuals at the minimum are what
    is used.

**Stored quantities**, with residuals $r^\star_j = (H_j\cdot D(x^\star) - y_j)/\sigma_j$:

* **Per L3 key:**
  * the best-fit TEC RMSE, $\big(\frac{1}{\lvert J\rvert}\sum_j (H_j\cdot D(x^\star)-y_j)^2\big)^{1/2}$
    (TECU), overall and by tangent band (E, F, topside), RO and IGS separately;
  * the normalised misfit $\chi^2/N = \frac{1}{\lvert J\rvert}\sum_j (r^\star_j)^2$;
  * the ratio of the analysis TEC RMSE (S4) to the best-fit TEC RMSE. Much more than 1 means the
    assimilation did not reach a good fit; about 1 means the misfit is in the data or the parameterization.
* **Per RO profile $o$:**
  * $\mathrm{RMS}^\star_o = \big(\frac{1}{\lvert J_o\rvert}\sum_{j\in J_o}(r^\star_j)^2\big)^{1/2}$ and the
    mean $\bar r^\star_o$, which shows a bias;
  * the robust z-score of $\mathrm{RMS}^\star_o$ among the profiles of the hour,
    $z_o = (\mathrm{RMS}^\star_o - \mathrm{median}) / (1.4826\,\mathrm{MAD})$;
  * the flag `ro_inconsistent` if $z_o > z_{\max}$ (parameter `s11b.z_max`, 3.5) **and**
    $\mathrm{RMS}^\star_o > \mathrm{RMS}_{\min}$ (parameter `s11b.rms_min`, 1: the profile's misfit exceeds its
    observation error). A profile fitted within its error is never flagged, however small the other misfits
    are (decided after M6, below).
* **Context of each flagged profile:** `rec_id`, `occ_type`, H5–H7, and its S10 impact at the station. These
  separate "bad data" from "far away, little influence" and from "strong gradients the style cannot
  represent". Gradients typically affect several neighbouring profiles; a data problem usually affects one
  profile, or one receiver across hours.

**First result (M6, 4,000 km SPLINE, 27 Aug 14 UT; 95 s).** With no prior term, SPLINE's 8,806 coefficients
nearly interpolate the 10,699 rays: best-fit RMSE 0.55 TECU (χ²/N = 0.012 at σ = 5 TECU), against an analysis
RMSE of 16.7 TECU (ratio 30: the analysis is far from the best fit the style allows). The robust z-score is then
relative to a tiny median misfit (0.03σ), and the 5 profiles it flags (all receiver 4) have misfits of only
0.1–0.5σ. *Decided (2026-12-01):* a small best-fit misfit is not a problem in itself; the flag also requires
$\mathrm{RMS}^\star_o > 1$ (`s11b.rms_min`, S11b version 2), so none of these 5 profiles is flagged. The fit is not
regularised. The large analysis-to-best-fit ratio is not a contradiction either: the analysis is held back by the
correlations between the spline coefficients in the IRI ensemble (the prior), which S11b deliberately leaves out.

**Aggregation for Q7:**

* **Recurrence:** how often each `rec_id` and each GNSS satellite (`prn_id`) is flagged across hours. A
  receiver flagged repeatedly is a data-quality candidate.
* **Association:** flagged profiles are compared with the large-error cases. Are hours with large EDP errors
  those whose influential profiles (S10) are flagged?

**Cost and scope.** S11b needs the observation operator $H$ (dense: rays × $KV$; about 2 GB for 10⁴ rays
and the 4,000 km grid) and a full non-linear fit. It is the most expensive characteristic. It is therefore
computed **on demand**: for the Q7 cases, a random control sample of equal size, and any runs selected
explicitly (`extract --extractors s11b --select ...`). It is not computed for every row. The database
records which rows have it.

#### 8.0d.5 Common notation for S10, S12 and H8: references at a station

For station $q$, batch $b$, the following are defined on the model heights $h_k$ of the station column.

**References** $r \in \mathcal{R}_q$:
* `isr`: the raw ISR profile;
* `isr_cal`: the ionosonde-calibrated ISR profile (Section 6), at sites with `isr_calibration: suspect`;
* `iono`: the ionosonde vertical profile, bottomside only.

Each reference is matched in time as in S7. It is interpolated log-linearly onto the model heights **only
inside its own coverage**, $M_r$. Nothing is extrapolated:
* ISR: $M_r = \{k : z^{\mathrm{ISR}}_{\min} \le h_k \le z^{\mathrm{ISR}}_{\max}\}$, excluding filled gates;
* ionosonde: $M_r = \{k : z^{\mathrm{iono}}_{\min} \le h_k \le \mathrm{hmF2}^{\mathrm{iono}}\}$.

**Model profiles:** $\mathrm{Ne}^{f}(h_k)$ and $\mathrm{Ne}^{a}(h_k)$, the forecast and analysis ensemble
means at the station (8.0c.6).

**Increment and correction:**
* the analysis increment $\delta(h_k) = \mathrm{Ne}^{a}(h_k) - \mathrm{Ne}^{f}(h_k)$, the change made by
  the analysis;
* the correction needed according to reference $r$: $d_r(h_k) = \mathrm{Ne}^{r}(h_k) - \mathrm{Ne}^{f}(h_k)$,
  for $k \in M_r$.

**Masked inner product and norm:** $\langle u, v\rangle_M = \sum_{k \in M} u_k v_k$,
$\lVert u\rVert_M = \langle u,u\rangle_M^{1/2}$, and the cosine
$\cos_M(u,v) = \langle u,v\rangle_M / (\lVert u\rVert_M \lVert v\rVert_M)$. The cosine is undefined if either
norm is 0. Without a mask, $M$ is the set of all levels.

**Bands:** every quantity below is also computed with $M$ restricted to a band of 8.0b.3 (E, F, topside).

Densities are linear (m$^{-3}$) in S10, as in the impact-vector files. S12 works in $\log_{10}$.

#### 8.0d.6 S10: impact attribution of RO profiles

**Input.** `impact_vectors/<station>/batchNNNN_data.nc`, written by runs since 2026-11-05 (`8619627`). It
holds, per RO (or IGS) entry $\ell$ of the batch, the impact profile $I_\ell(h_k)$: the part of the analysis
increment at the station attributable to entry $\ell$'s observations. The decomposition is approximate,
from a `centering="mean"` diagnostic pass (`Assimilation_Cycle/impact_vectors.py`). The file also holds the
forecast profile used. Their sum over entries is $\hat\delta = \sum_\ell I_\ell$.

**Per entry $\ell$:**

| Quantity | Definition | Meaning |
|---|---|---|
| `impact_total` $T_\ell$ | $\sum_k \lvert I_\ell(h_k)\rvert$ | size of the profile's influence at the station |
| `impact_share` | $T_\ell / \sum_{\ell'} T_{\ell'}$ | its share of all influence |
| `align_<r>` | $\cos_{M_r}(I_\ell,\, d_r)$, for each reference $r$ | $+1$: pushes the station profile exactly towards reference $r$; $-1$: exactly away from it; near 0: sideways, changing it where $r$ says nothing needs changing |
| `proj_<r>` | $\langle I_\ell, d_r\rangle_{M_r} / \lVert d_r\rVert_{M_r}$ (m$^{-3}$) | signed amount of the needed correction that the profile supplies (negative: it adds to the error) |
| `align_net` | $\cos(I_\ell,\, \hat\delta)$ | $+1$: pushes the same way as all profiles together; negative: **conflicts** with the net change of the other profiles |

`align_<r>` is computed for every available reference (`isr`, `isr_cal`, `iono`). A profile that pushes
towards the ionosonde but away from the raw ISR is then visible as such, rather than being judged by one
reference only.

**Per (batch, station), summarising the hour:**

| Quantity | Definition | Meaning |
|---|---|---|
| `top1_share`, `top3_share` | largest share; sum of the three largest | concentration of influence |
| `dominated` | `top1_share` $> 0.5$ | a single profile determines more than half of the change at the station |
| `cancellation` $\chi$ | $1 - \lVert\hat\delta\rVert \,/\, \sum_\ell \lVert I_\ell\rVert$ | 0: all profiles push the same way; close to 1: their pushes largely cancel |
| `conflict_share` | $\sum_{\ell:\, \langle I_\ell,\hat\delta\rangle < 0} \lvert\langle I_\ell,\hat\delta\rangle\rvert \,\big/\, \sum_\ell \lvert\langle I_\ell,\hat\delta\rangle\rvert$ | the share of influence, along the net direction, that opposes the net change |
| `n_toward_<r>`, `n_away_<r>` | number of profiles with `align_<r>` $> 0.3$ / $< -0.3$ | how many profiles help or hurt with respect to reference $r$ |
| `net_align_<r>` | $\cos_{M_r}(\hat\delta,\, d_r)$ | whether the total change moved towards reference $r$ |
| `closure` $\kappa$ | $\lVert \hat\delta - \delta\rVert / \lVert\delta\rVert$ | accuracy of the decomposition itself: do the parts add up to the actual analysis change? |
| `s10_reliable` | $\kappa \le 0.2$ | the per-profile numbers can be trusted for this batch |

**How to read the two checks**, which answer different questions:

* **`closure` is a check on the method.** The decomposition is linearised and approximate. If the parts do
  not add up to the actual analysis change ($\kappa > 0.2$), the per-profile numbers are not reliable for
  that batch. S10 is then reported with `s10_reliable = false` and left out of the Q7 cause tests. Such
  batches are themselves informative: strongly non-linear analyses.
* **`cancellation`, `conflict_share` and `align_net` describe the data.** They say whether the RO profiles
  agree with each other about how the station profile should change. A profile with negative `align_net`
  demands a change that the other profiles, taken together, oppose. In other words, it is outvoted by the
  rest. High cancellation means the profiles pull in opposite directions, which points to inconsistent RO
  data (cause C2) or to horizontal structure the parameterization cannot represent (C3). S11b (per-profile
  misfit at the best TEC fit) helps tell these apart.

**Parameters:**
* `s10.dominance_share`: 0.5 (confirmed);
* `s10.closure_max`: 0.2;
* `s10.align_threshold`: 0.3, for counting profiles towards or away.

**Availability:**
* runs from 2026-11-05 on;
* only at the query points configured in each run, normally the ISR station;
* references only where matched.

*As implemented (M6):* the impact profiles are copied into the Tier R product (version 3) and the query point
is matched to the validation station by its station name. First result (4,000 km SPLINE, 27 Aug 14 UT, Millstone
Hill): 65 entries, largest share 0.10, cancellation 0.78, conflict share 0.20, closure 0.209 (just above 0.2, so
`s10_reliable` = false); the net change moved towards the calibrated ISR (`net_align_isr_cal` 0.76) and the
ionosonde (0.59) but not towards the raw ISR (−0.01), as expected given the raw ISR's calibration error
at Millstone Hill (H8).

#### 8.0d.7 S12: consistency of ensemble spread, errors and references

The forecast or analysis error at the station can only be judged against a reference, and the references
themselves disagree. S12 therefore measures the model's errors **relative to how well the two references
agree with each other**.

Work in $\log_{10}$ Ne on the model heights, for $t \in \{f, a\}$ and reference $r$:

* model error: $e_{t,r}(h_k) = \log_{10}\mathrm{Ne}^{t}(h_k) - \log_{10}\mathrm{Ne}^{r}(h_k)$, for $k \in M_r$;
* ensemble spread: $s_t(h_k)$, the standard deviation over members of $\log_{10}$ of the decoded member
  densities at the station;
* reference disagreement on the common coverage $M_\cap = M_{\mathrm{isr}^*} \cap M_{\mathrm{iono}}$ (the
  bottomside):
  $D(h_k) = \log_{10}\mathrm{Ne}^{\mathrm{isr}^*}(h_k) - \log_{10}\mathrm{Ne}^{\mathrm{iono}}(h_k)$, where
  $\mathrm{isr}^*$ is `isr_cal` at sites with suspect calibration and `isr` otherwise.
  *M2 finding (8.0d.9):* over the whole bottomside the two references differ by 0.3–1 dex below about
  230 km at Millstone Hill, so $\Delta_{\mathrm{ref}}$ there is large and many model errors will read as
  "unresolvable" against it. That is the intended reading at a site whose ISR is not well calibrated. The
  band values of S12 show where the references agree.

All root-mean-squares below are over the stated mask: $\mathrm{rms}_M(u) = \lVert u\rVert_M / \sqrt{\lvert M\rvert}$.

| Quantity | Definition | Meaning |
|---|---|---|
| `ref_disagreement` $\Delta_{\mathrm{ref}}$ | $\mathrm{rms}_{M_\cap}(D)$ (dex) | how far apart the two references are; the resolution limit of any comparison on the bottomside |
| `resolvability_<t>_<r>` $Q_{t,r}$ | $\mathrm{rms}_{M_\cap}(e_{t,r}) / \Delta_{\mathrm{ref}}$ | $Q \le 1$: the model error is no larger than the disagreement between the references, so it cannot be resolved; $Q > 1$: the model is distinguishably off |
| `ref_agreement_of_change_<t>` | the signs of $\mathrm{rms}_{M_\cap}(e_{a,r}) - \mathrm{rms}_{M_\cap}(e_{f,r})$ for $r$ = isr\* and iono | **both negative:** the analysis improved according to both references; **both positive:** it got worse according to both; **mixed:** the references disagree on whether it improved |
| `change_resolvable` | $\lvert \mathrm{rms}(e_{a,r}) - \mathrm{rms}(e_{f,r})\rvert > \Delta_{\mathrm{ref}}$ for both $r$ | the change from prior to analysis exceeds the references' disagreement |
| `spread_ratio_<t>_<r>` $\mathrm{SR}_{t,r}$ | $\mathrm{rms}_{M_r}(e_{t,r}) \,/\, \big(\frac{1}{\lvert M_r\rvert}\sum_{k\in M_r} (s_t^2 + u_r^2)\big)^{1/2}$ | about 1: the spread plus the reference uncertainty explains the actual error; $> 1$: the ensemble is **overconfident**; $< 1$: underconfident |
| `coverage90_<t>_<r>` | the share of $k \in M_r$ where $\mathrm{Ne}^r(h_k)$ lies in the ensemble's 5–95% range | about 0.9 for a consistent ensemble, ignoring reference error |

* **Reference uncertainty** $u_r$ in $\mathrm{SR}$:
  * **ISR:** $u_{\mathrm{isr}}$ from 8.0d.1.
  * **Ionosonde:** the files carry no per-gate uncertainty, so $u_{\mathrm{iono}}$ is estimated from the
    reference disagreement, pooled over all matched hours of a site and campaign:
    $u_{\mathrm{iono}}^2 = \max\big(0,\ \overline{D^2} - \overline{u_{\mathrm{isr}}^2}\big)$, treating the
    two references as independent. If that is not positive, a floor of 0.05 dex is used and the row
    records `u_iono_floor`.
* **Per band** where the coverage allows; the ionosonde has no topside, so topside values exist only for the
  ISR.
* **Without one of the two references** in an hour, $\Delta_{\mathrm{ref}}$, $Q$ and the change agreement are
  unavailable. Only $\mathrm{SR}$ and the coverage against the remaining reference are reported, flagged
  `single_reference`.
* **Interpretation for Q7 (C4):** a forecast with $\mathrm{SR}_f \gg 1$ (overconfident prior) cannot be
  corrected much by the data, which goes with "prior-inherited" errors. An analysis with
  $\mathrm{SR}_a \gg 1$ claims more certainty than it has.

#### 8.0d.8 S13: physicality of the analysed field

Evaluated on the decoded density field $N^{t}_m(h_k, v)$ (members $m$) and its ensemble mean $\bar N^{t}$,
for $t \in \{f, a\}$. Two domains:
* the whole grid;
* the columns within 500 km of the ROI centre (parameter `s13.centre_radius_km`).

| Quantity | Definition |
|---|---|
| `nonfinite_frac` | the share of member values that are not finite |
| `nonpositive_mean_frac`, `nonpositive_member_frac` | the share of grid values with $\bar N \le 0$; the share of member values $\le 0$. Negative densities are non-physical. They are expected only from linear transforms, which is why there is no separate lower bound. |
| `extreme_mean_frac`, `extreme_member_frac` | the share of values above $N_{\max} = 2\times 10^{12}$ m$^{-3}$ (densities above this are rare) |
| `max_mean`, `p999_member` | largest mean value; 99.9th percentile of member values |
| `n_peaks` per column | the number of local maxima of $\log_{10}\max(\bar N, 10^{6})$ along the column with topographic prominence $\ge 0.1$ dex, counting maxima at the top or bottom level (as `count_peaks` in `Run_Scoring/extract_run_diagnostics.py`) |
| `wavy_mean_frac`, `wavy_member_frac` | the share of columns with `n_peaks` $\ge 3$; for members, over up to 200 randomly chosen members (fixed seed) |
| `physical_ok` | `nonfinite_frac` = 0, `nonpositive_mean_frac` = 0, `extreme_mean_frac` = 0, and `wavy_mean_frac` below 0.01, all in the centre domain |

* **Wavy columns.** Up to two peaks per column are physical (E and F). Three can occur in daytime (E, F1,
  F2), so the wavy share is reported together with the solar zenith angle (Section 7) and not treated as a
  hard failure.
* **Parameters:**
  * `s13.extreme_ne`: $2\times10^{12}$ m$^{-3}$, tightened from the $5\times10^{12}$ of the earlier
    scoring code;
  * `s13.waviness_prominence`: 0.1 dex;
  * `s13.wavy_peaks`: 3;
  * `s13.members`: 200;
  * `s13.centre_radius_km`: 500;
  * `s13.wavy_ok_frac`: 0.01;
  * `s13.skip_bottom_level`: true (the bottom level is left out of the non-positive test).
* **Gradients.** A vertical-gradient check (scale height) is not included for now.
* **As implemented (M6).** Member statistics are computed while the members are decoded for Tier R (version
  3: per-column counts and the peak counts of 200 sampled members), so S13 itself runs from the Tier R
  products. `p999_member` is the largest per-column 99.9th percentile, not one percentile over all values
  (the only difference from `field_stats`; all other quantities match it exactly on the 4,000 km SPLINE
  hour).
* **M6 finding: PowerLaw2 SPLINE is exactly zero at the lowest level.** In the 4,000 km PowerLaw2 run, the
  prior and analysis means are 0 at 60 km in every column (the basis's boundary condition), so
  `nonpositive_mean_frac` = 1/85 and `physical_ok` was false for every hour. *Decided (2026-12-01):* the real
  density at the bottom level is negligible, so a zero there is not a defect; the non-positive test (mean and
  members) leaves out the bottom model level (`s13.skip_bottom_level`, default true; Tier R version 4, S13
  version 2). A Tier R product counted with the other setting is reported unavailable by S13.

#### 8.0d.9 H8: ISR–ionosonde consistency and ISR calibration factor

H8 is an L2 characteristic per (station, hour), computed from the validation data alone. It is
independent of the runs and is computed once per hour, shared by all runs.

* **Calibration factor per hour:** $c_h = \mathrm{NmF2}^{\mathrm{iono}}_h / \mathrm{NmF2}^{\mathrm{ISR}}_h$,
  with the ISR NmF2 from S9 on the raw ISR profile and the ionosonde NmF2 from its file, matched within
  ±30 min.
* **Calibration factor per period.** The calibration is assumed **stable**, because no independent
  calibration information is available. The factor applied to form `isr_cal` (Section 6) is the median
  over all matched hours of the site and campaign:

  $$c = \operatorname{median}_h\, c_h .$$

  * **Stored:** the spread of $c_h$ (interquartile range in dex, and its trend over the period), as the
    check of the stability assumption.
  * **Unstable calibration:** if the interquartile range of $\log_{10} c_h$ exceeds 0.1 dex, the period is
    flagged `calibration_unstable`. Results that depend on `isr_cal` are then reported with that warning.
* **Peak height difference:** $\Delta\mathrm{hmF2}_h = \mathrm{hmF2}^{\mathrm{ISR}}_h - \mathrm{hmF2}^{\mathrm{iono}}_h$ (km).
* **Bottomside shape difference after calibration:** $\Delta_{\mathrm{ref},h} = \mathrm{rms}_{M^{\eta}_\cap}(D)$,
  with $D$ as in S12, using `isr_cal`, on the valid ISR gates (no interpolation of the ISR) of the common
  bottomside
  $M^{\eta}_\cap = \{ g \in G^* : z^{\mathrm{iono}}_{\min} \le z_g \le \mathrm{hmF2}^{\mathrm{iono}},\ \mathrm{Ne}^{\mathrm{iono}}(z_g) \ge \eta\, \mathrm{NmF2}^{\mathrm{iono}} \}$,
  $\eta$ = `h8.shape_min_peak_fraction`, **default 0 (the whole common bottomside, as agreed)**. The
  ionosonde profile is interpolated log-linearly to the ISR gates, never extrapolated. At least 3 gates are
  required.
  * *M2 finding (Millstone Hill, 61 matched hours, 25–30 Aug 2025).* The calibrated ISR and the ionosonde
    agree to 0.03–0.13 dex rms from 250 km to hmF2, but differ by 0.5–0.7 dex at 130–230 km and 1.5 dex
    below 110 km. Over the whole bottomside the median rms is 0.34 dex (1.1 dex at night) and **every hour
    exceeds 0.15 dex**, consistent with the ISR's calibration problem: one factor $c$ corrects the peak but
    not the shape. A restriction to the upper bottomside ($\eta = 0.3$: median 0.05 dex, 3 % of hours
    flagged) was evaluated and not adopted (2026-12-01); it remains available as a parameter for diagnosis.
* **Disagreement flag:** `ref_disagree` = $\Delta_{\mathrm{ref},h} > 0.15$ dex or
  $\lvert\Delta\mathrm{hmF2}_h\rvert > 20$ km. These thresholds are agreed for now.
  * *M2 finding.* At Millstone Hill the ISR hmF2 is systematically higher than the ionosonde's (median
    +16.8 km; +20.8 km at night), so the hmF2 criterion alone flags 34 % of hours. At Tromsø the median is
    +27 km in May and 0 km in October.
* **Calibration periods.** A period is one ionosonde file (one campaign), split where matched ISR profiles
  are more than `validation.period_gap_days` (7) apart. *M2 results:* Millstone Hill $c = 1.31$
  ($\log_{10} c = +0.12$), IQR 0.035 dex, no trend (61 hours); Tromsø $c = 1.01$ (May) and 1.04 (October),
  IQR 0.04 and 0.06 dex. The stable-calibration assumption holds at both sites for these campaigns. The flag marks hours
  whose reference is in doubt; it is used for the reference-side label V in Q7.
* **Inputs.** The paths of the ISR and ionosonde files are part of the post-processing configuration
  (`validation.yaml`, Section 6) and are set before the post-processing is run. H8 is recomputed whenever a
  validation file changes (content hash).

### 8.1 Implemented

| Name | Level | Content |
|---|---|---|
| `status` | L3 | run status and message, outputs complete, RO and ray counts, state size, wall time, initial EDP source, boost amplitude and log-space flag |
| `peaks` | L3 per batch | NmF2, hmF2, NmE and hmE of forecast, analysis and ISR on ISR gates (F-peak search top 450 km by default); ionosonde NmF2 and hmF2; ISR and ionosonde match-time offsets |

### 8.2 Candidate groups (placeholders; you will specify the entries)

Groups A, B and C are partly specified by S2–S8 in 8.0c.

* **A. Scalar errors against validation profiles:** bias and RMSE of log10 Ne, in E, valley, F and topside
  altitude bands; relative NmF2 and absolute hmF2 errors; analysis-versus-forecast improvement; skill
  relative to the IRI prior mean.
* **B. Profile-level statistics** (per altitude bin):
  * bias, RMSE and spread-to-error ratio against ISR, as an extension of `pooled_rmse.csv` and
    `dual_isr_errors.csv`;
  * the fraction of the ensemble covering the ISR value;
  * profile shape descriptors: scale heights, slab thickness, number of peaks.
* **C. Per-RO-profile performance:**
  * TEC fit: O−F and O−A TEC residuals per profile (RMS, bias, and as a function of tangent altitude);
  * comparison against the profile's own Abel Ne;
  * impact-vector magnitude at the validation sites;
  * Abel-consistency residual (`abel_consistency.py`);
  * context for each profile: distance to the validation site, `rec_id`, `occ_type`.
* **D. Ensemble diagnostics:** spread-skill, rank histograms against ISR and IGS, effective rank of the
  analysis ensemble, and the change in spread from forecast to analysis.
* **E. IGS / ground TEC:** O−F and O−A statistics for IGS rays. All IGS data were assimilated, so these
  measure fit quality, not independent skill. The same applies to the RO TEC residuals in group C.
* **F. Physicality:** negative or non-finite densities, number of F-layer peaks, unrealistic gradients;
  fraction of the domain affected.
* **G. Cost:** wall time per style, normalised by state size and number of rays.

## 9. Evaluation and analysis plan

Status: **draft for review** (2026-12-01). The questions in 9.1 come from the user; their detailed design
(9.3–9.5) is a proposal for review. The decision thresholds (9.2.5), the consensus-outlier definition (T2)
and the role of "worse than prior" (T3, descriptive only) were settled on 2026-12-01. The analyses run on the
database only. Scripts go in `Postprocessing/evaluation/`; queries use DuckDB or pandas.

### 9.1 Questions

| # | Question | Main comparison |
|---|---|---|
| Q1 | Is there an advantage in expanding the ROI from 2,000 km to 3,000 or 4,000 km radius? | same configuration, different `roi_radius_km` |
| Q2 | How critical is diagonal boosting, and which boost settings? | `boosted` vs `no_boost` within each run; 200 vs 500 km horizontal scale across runs |
| Q3 | Which parameterization style gives the most accurate and the most stable EDP at the centre of the ROI? | styles within a run; spline transforms across runs |
| Q4 | Effect of the other settings: observation error (5 vs 10 TECU), IRI sampling scale, PCA retention scale, LOS fraction required | one-setting contrasts where they exist (9.3) |
| Q5 | When does the analysis help or hurt? Dependence on data coverage, local time, geophysical conditions and site | regression or stratification of the analysis-minus-prior improvement on H- and context characteristics |
| Q6 | Does a better fit to the assimilated TEC mean a better EDP? Are some configurations over-fitting? | relation between S2–S5 (fit) and S7–S9 (independent validation) |
| Q7 | What causes the large EDP errors? | correlation of the errors and analysis increments with characteristics of the hour, observations and run (coverage, RO counts, receiver mix, RO misfit, impact attribution); consensus outliers reviewed as examples |

Further questions are added as rows. Each must name its comparison and its primary metric (9.2).

### 9.2 Common definitions

#### 9.2.1 Evaluation target and reference

* **Target.** The EDP at the **centre of the ROI**. For Millstone Hill- and Tromsø-centred runs the ROI centre is
  the ISR station, so the centre EDP is validated by S7–S9 at the centre station. Other stations inside the
  ROI (for example Svalbard in Tromsø runs) are secondary targets, analysed in the same way and reported
  separately.
* **Independent reference, by quantity.** ISR and ionosonde measure different things well, and an ISR can
  have a calibration problem in absolute density. The Millstone Hill ISR is suspected of one. The reference
  is therefore set per quantity and per site, in `validation.yaml` (Section 6):
  * **Peak density (NmF2) and absolute density:** the ionosonde where the site's ISR calibration is in
    doubt (`isr_calibration: suspect`, currently Millstone Hill); otherwise the ISR, cross-checked with the
    ionosonde.
  * **Profile shape (S8), hmF2, band structure:** the ISR. These do not depend on its absolute calibration.
  * **Absolute profile error (S7) at a site with suspect calibration:** reported against both the raw ISR
    and an **ionosonde-calibrated ISR** profile (Section 6). The calibrated version is the primary one.
  * **Ionosonde comparisons:** bottomside only.

  TEC fit (S2–S5) is not validation (Section 6). It is used only in Q6 and as a diagnostic.
* **Baseline.** The **prior**: the forecast of batch 1 of `no_boost`, the decoded IRI-sample ensemble mean.
  The improvement over the prior is reported for every configuration, measured against the reference
  designated for each quantity. A comparison with a mis-calibrated reference would make a low-biased prior
  look good: the IRI climatology gives lower peak densities than the ionosonde measures.

#### 9.2.2 Accuracy metrics

**Primary metrics**, one per aspect, all computed from the analysis at the centre station:

| Aspect | Metric | From |
|---|---|---|
| A1 profile | `rmse_log` over all valid ISR gates (dex); against the ionosonde-calibrated ISR at sites with suspect calibration | S7 |
| A2 F2 peak density | $\lvert$`dlogNmF2`$\rvert$ (dex) against the site's NmF2 reference (ionosonde at Millstone Hill) | S9 |
| A3 F2 peak height | $\lvert$`dhmF2`$\rvert$ (km) | S9 |
| A4 profile shape | `shape_rmse` over all valid gates | S8 |

**Secondary metrics:** band-wise S7/S8 (E, F, topside), E-peak parameters (only where `e_type_match`, and
reported with the warning that E retrievals are unreliable), ionosonde versions of A1–A3, and the forecast
versions.

**Skill relative to the prior,** for any metric $e$ (smaller is better):
$\mathrm{SS}_e = 1 - \overline{e}_{\mathrm{analysis}} / \overline{e}_{\mathrm{prior}}$, where the overbar is
the mean over the analysed hours. $\mathrm{SS} > 0$ means the analysis is better than the prior.

#### 9.2.3 Stability metrics

"Stable" is used in four measurable senses:

| # | Sense | Metric |
|---|---|---|
| T1 | Consistent across hours | the spread of the per-hour error: the interquartile range and the 90th percentile of the primary error over hours (smaller is more stable), and the worst hour |
| T2 | Few failures | the fraction of hours (per condition and style) with run failure or non-convergence (S6, `status`), with a missing F2 peak, or with a **consensus outlier**: the analysis NmF2 differs from **both** the ISR and the ionosonde NmF2 by more than 0.3 dex (factor 2), or its hmF2 from both by more than 50 km. Hours with only one reference are not flagged; they are counted as `single_reference`. |
| T3 | Change relative to the prior (descriptive) | the fraction of hours in which the analysis is better, unchanged or worse than the prior, against the reference designated for the quantity, with noise margins of 0.05 dex (about the ISR's relative uncertainty near the F peak) and 10 km (about two ISR gates). Reported, but **not** a stability criterion: "worse than the prior" is not by itself evidence of a failure, because the prior and the references have their own biases. |
| T4 | Insensitive to secondary settings | the change in the primary metric across settings that should not matter much (boost scale, ROI radius, observation error), measured as the spread of the configuration means for a fixed style |

A style is called more stable than another if it is not worse on T1 and T2 and is better on at least one,
with the uncertainty of 9.2.4. T3 and T4 are descriptive.

**Outliers are not removed.** Consensus outliers stay in all performance statistics. They enter only T2 and
the selection of cases for detailed review (Q7). Excluding them would hide exactly the instability the
evaluation is meant to measure.

**Possible additions** that would sharpen "stable", to be specified as new characteristics if wanted:
* physicality checks: negative or non-finite densities, more than one F-layer peak, unrealistic vertical
  gradients (group F of 8.2);
* ensemble spread vs actual error at the station: is the analysis uncertainty honest? (group D)

#### 9.2.4 Pairing and uncertainty

* **Pairing.** Configurations are compared on the **same hours**, and the per-hour paired difference is the
  basic quantity, for example
  $\Delta_h = e_h^{(B)} - e_h^{(A)}$ for configurations A and B in hour $h$. An hour enters a comparison
  only if both configurations have a valid value for it. The number of hours used and the hours excluded
  (with the reason) are reported.
* **Summary of a comparison:**
  * mean and median of $\Delta_h$;
  * the win rate, the fraction of hours with $\Delta_h < 0$ (B better);
  * a 95% confidence interval for the mean, by a **paired bootstrap over hours** (10,000 resamples).
* **Bootstrap blocks.** Errors in consecutive hours are correlated: the same geophysical day, overlapping
  data. The bootstrap therefore resamples **blocks of one UT day** (block bootstrap). With 4–5 days per
  period this gives wide intervals. That is the honest answer for the current data volume, and the reports
  say so.
* **Exploratory runs.** For run groups with fewer than about 15 hours (the 27 August exploratory runs have
  8–10), results are labelled exploratory and no "advantage" is claimed from them alone.
* **Multiple comparisons.** Many contrasts are computed. The primary contrasts listed in 9.3 are fixed in
  advance. Everything else is reported as exploratory, with intervals but no claims of significance.

#### 9.2.5 Decision rule

B has an **advantage** over A on a primary metric if:

1. the 95% interval of the mean $\Delta_h$ lies below 0 (B better), and
2. the mean improvement exceeds a practical threshold, and
3. B is not less stable on T2 (9.2.3).

Practical thresholds (confirmed 2026-12-01):

| Metric | Threshold |
|---|---|
| A1 `rmse_log` | 0.02 dex |
| A2 $\lvert$`dlogNmF2`$\rvert$ | 0.02 dex (about 5% in NmF2) |
| A3 $\lvert$`dhmF2`$\rvert$ | 5 km |
| A4 `shape_rmse` | 0.02 |

If condition 1 holds but condition 2 does not, the result is "statistically detectable but practically
equivalent". If the interval contains 0, the result is "not distinguishable with the available hours", not
"no effect".

### 9.3 Analyses per question

#### Q1 — ROI radius

* **Contrasts.** These are pairs of run groups identical except for `roi_radius_km`, found from the registry
  by matching all other configuration fields. Primary contrasts:
  * spline power-law runs (α = 1.1 and α = 2; boost scale 200 and 500 km): 2,000 vs 3,000 vs 4,000 km;
  * PCA pow runs (`R2k…` vs `R3k…`, PCA retention 1 and 100): 2,000 vs 3,000 km;
  * the original four-style runs (`…ROI2000kmRadius_Op3Boost` vs `…ROI3000kmRadius_Op3Boost`).
  * Each contrast is done per style and per condition.
* **Primary metrics:** A1–A4 at the centre station, and their skill relative to the prior.
* **How it works.** A larger ROI changes two things: more and differently placed observations, and a larger
  domain with possibly different grid geometry. To tell these apart:
  1. Report the hour characteristics for each radius: H2 and H3 (counts), H4 and H4a (centre coverage
     overall and per band), H7 (distance of the nearest RO tangent points to the centre), and H9a
     (effective rank and DFS of the centre region at 250, 500 and 1,000 km, the same region for every
     radius).
  2. Relate the per-hour change in error between radii to the change in centre coverage, in centre-region
     rank and DFS, and in nearest-RO distance. Does a larger ROI help only when it adds observations near the centre?
  3. Check the earlier finding that the Millstone Hill 2,000 km degradation came from `rec_id 8`
     occultations: stratify the per-hour error by the number of profiles per receiver (H-context,
     Section 7).
* **Cost side.** Report the wall time (S1, `status`) and state dimension per radius, since a larger ROI
  costs more.
* **Reported:** the per-radius means with intervals, the paired differences 3,000−2,000 and 4,000−2,000
  with their decisions (9.2.5), and the coverage-mediation plot.

#### Q2 — Diagonal boosting

* **Boost on/off.** This is the cleanest contrast in the database: `boosted` and `no_boost` share the run,
  hour, observations and style. It is done for **every** run group and style, with A1–A4, T2, and T3 as
  description.
  * Output: a table of boost effect (paired mean difference and decision) by style × run group, showing
    where boosting matters and where it does not.
  * Earlier findings to confirm or revise at scale: boosting helps PCA_3D_10ex at amplitude 0.3–0.5, and
    should not be applied to ANCHOR.
* **Horizontal scale, 200 vs 500 km.** This compares run groups that differ only in
  `boost_horizontal_scale_km`: the spline α = 1.1 and α = 2 runs at 2,000, 3,000 and 4,000 km, and log10 at
  2,000 km. It uses the `boosted` condition. The `no_boost` condition of the same pairs must show no
  difference and serves as a control.
* **Amplitude.** All current runs use amplitude 0.3, so the amplitude effect cannot be assessed from this
  database. It is noted as a gap.
* **Interactions.** Is the boost effect different for different radii or styles? This is shown as
  boost-effect means by radius × style with intervals, not tested formally given the sample size.

#### Q3 — Parameterization style: accuracy and stability at the ROI centre

* **Within-run comparisons.** Styles in the same run share hours and observations exactly, so they are
  compared first within each run group:
  * ANCHOR, PCA_1D_10ex, PCA_3D_10ex, PCA_1D_10ex_ISR;
  * PCA_1D/3D (linear);
  * PCA_1D/3D_pow, PCA_3D_10ex.
* **Across runs.** Spline transforms (linear, log10, α = 1.1, α = 2) are separate run groups with otherwise
  identical configuration, compared pairwise across runs. Identical observations are checked through
  H2/H3/H4.
* **Accuracy:** A1–A4 and skill relative to the prior, per condition.
* **Stability:** T1 and T2 per style; T3 and T4 as description.
* **Ranking.** A style is ranked only against styles it was compared with on the same hours. The overall
  summary is a set of pairwise decisions (9.2.5), not a single score, because not all styles share hours.
* **Independence caveat.** PCA_1D_10ex_ISR uses ISR data to build its basis, so its ISR comparison is not
  independent (Section 6). It is reported separately and compared on the ionosonde where possible.
* **Earlier findings to confirm at scale:** PCA_3D_pow was recommended over the other PCA styles,
  PCA_1D ≡ PCA_3D, the 10ex styles have extremes, and the linear styles produce negative densities.

#### Q4 — Other settings

These are one-setting contrasts from the registry: observation error (5 vs 10 TECU at 3,000 km for the
spline runs; R2k PCA linear runs), IRI sampling scale, PCA retention scale, and LOS fraction required. Most
have only 8–10 hours, so they are exploratory. They are reported with the same table layout as Q1, plus the
TEC-fit metrics, since the observation error directly changes the fit.

#### Q5 — When does the analysis help or hurt?

The unit is a (run, hour, condition, style) row. The response is the analysis-minus-prior change in A1, A2
and A3. Its dependence on the following is shown:

* centre coverage (H4, H4a);
* nearest-RO distance (H7);
* number of RO profiles (H2);
* the lowest-tangent distribution (H6);
* local time and solar zenith angle at the station; Kp and F10.7 (Section 7);
* site.

The analysis uses binned means with intervals and, as a summary, a regression of the change on these
variables, fitted per style group. The purpose is to identify the conditions under which the tomography adds
value, for example "only when at least N RO profiles have tangent points within 500 km of the centre".

#### Q6 — Fit versus validation

For each configuration, the TEC fit improvement (S4: $\mathrm{RMSE}^a / \mathrm{RMSE}^f$, total and by
region) is compared with the EDP improvement at the centre (A1, A2 skill). Configurations that reduce the TEC
misfit strongly without improving, or while degrading, the EDP are flagged as over-fitting candidates. The
same is done per hour within a configuration.

#### Q7 — Causes of large EDP errors

The aim is to find what drives the errors, not to count or remove outliers. Outliers are never excluded
from the performance statistics (9.2.3). The main tool is therefore **correlation of the errors with the
characteristics of the hour, the observations and the run**, over all rows. A small set of cases is reviewed
in detail as examples.

**Step 1: error measures (all rows).** Per (run, hour, condition, style, station) the following are taken
from S7–S9, each against the reference designated for that quantity (9.2.1):

* the signed and absolute errors of the analysis: `dlogNmF2`, `dhmF2`, A1, A4;
* the split into prior error and analysis increment. With $\mathrm{Ne}^{\mathrm{prior}}$,
  $\mathrm{Ne}^{a}$ and the reference on the valid gates (8.0c.6):

$$\underbrace{\mathrm{Ne}^{a} - \mathrm{Ne}^{\mathrm{ref}}}_{\text{analysis error}} = \underbrace{\mathrm{Ne}^{\mathrm{prior}} - \mathrm{Ne}^{\mathrm{ref}}}_{\text{prior error}} + \underbrace{\mathrm{Ne}^{a} - \mathrm{Ne}^{\mathrm{prior}}}_{\text{analysis increment}} .$$

  The increment does not depend on the reference, so it can be analysed even where the reference is in
  doubt.
* the **reference disagreement** (H8): ISR versus ionosonde, in NmF2 and on the bottomside, for the same
  hour.

**Step 2: candidate causes and their characteristics.**

| # | Candidate cause | Characteristics to relate to the errors and increments |
|---|---|---|
| C1 | Few or no observations near the centre | H2, H4/H4a (centre coverage), H9a/H9b (centre- and station-region rank and DFS), H7 (nearest tangent distance), H6 (whether profiles reach the F region near the centre) |
| C2 | One or a few RO profiles with bad TEC (levelling/DCB bias, a bad receiver such as `rec_id 8`) | S11b per-profile misfit flags; S10 impact of flagged profiles at the station; receiver mix of the hour (`rec_id`, `occ_type`) |
| C3 | Horizontal gradients or distant RO profiles with large influence | S10 for profiles with large H7 distance; H5 (path fraction inside the ROI) of the influential profiles |
| C4 | Ensemble spread at the station unsuited | S12 spread vs error |
| C5 | Diagonal boost artefacts | boosted minus no_boost increment; boost settings (effective configuration) |
| C6 | Algorithmic problems | S6 convergence; H1 code version and `has_<change>` flags (for example runs before `c20856e`) |
| C7 | The style cannot represent the true profile | S11 representation error |
| C8 | Reference problems | H8 ISR–ionosonde disagreement; ISR time offset; valid and filled gate counts; S7u (error relative to ISR uncertainty) |
| C9 | Region-specific failure | band-wise S7/S8, S7u |
| C10 | Geophysical conditions | local time and solar zenith angle at the station; Kp, F10.7 (Section 7) |

**Step 3: correlation analysis (all rows).**

1. **Rank correlations** (Spearman) between each error measure or increment and each characteristic, per
   style group and condition. Confidence intervals come from the day-block bootstrap (9.2.4).
2. **Conditional means:** the error binned by each characteristic (for example by tertiles of centre
   coverage), with intervals. This shows the shape of the dependence, not only its sign.
3. **Joint analysis:** a regression of each error measure on the characteristics together, per style group,
   so effects that share causes can be separated. Example: a larger ROI raises both the number of RO
   profiles and the share of `rec_id 8` profiles. The model is kept small, a few characteristics chosen
   from steps 1–2, because there are only about 40 hours per run group. Its main output is which
   characteristics carry independent explanatory power.
4. **Confounding.** Characteristics that change with the configuration (ROI radius changes coverage;
   boosting changes increments) are analysed within configuration as well as across, so a configuration
   effect is not mistaken for a cause, and the reverse.

**Step 4: cases for detailed review.** The examples selected for review are:

* **consensus outliers (9.2.3):** the analysis NmF2 differs from both ISR and ionosonde by more than
  0.3 dex, or its hmF2 from both by more than 50 km;
* the rows least explained by the joint model of step 3 (largest residuals);
* the largest analysis increments.

Each case is reviewed with:

* the per-hour profile PDFs;
* the impact-vector plots (S10);
* the S11b misfit of its RO profiles;
* a short label of where the error comes from. The labels use the noise margins of 9.2.3 (0.05 dex,
  10 km) to call a change "small":
  * **P, prior-inherited:** prior error large, increment small;
  * **A, analysis-induced:** the increment moved the profile away from the reference;
  * **U, under-corrected:** the increment moved the profile towards the reference, by less than half the
    prior error;
  * **V, reference-side:** ISR and ionosonde disagree.

**Step 5: confirmation experiments.** Where the evidence points to specific RO profiles (C2, C3), the hour is
re-run without them (leave-out experiment). This needs new assimilation runs and is outside the database;
Q7 produces the list of proposed re-runs.

**Proposed new characteristics needed by Q7** (definitions to be completed with the user, Section 8.0d):

* **S10 impact attribution.** Per RO profile $\ell$ and batch: the impact vector $I_\ell(h_k)$ at the
  station from `impact_vectors/<station>/batchNNNN_data.nc`. This is saved by runs since 2026-11-05
  (`8619627`) and is approximate: a `centering="mean"` diagnostic pass. From it, per profile:
  * the total $\sum_k \lvert I_\ell(h_k) \rvert$;
  * the projection onto the correction needed, $d(h_k) = \mathrm{Ne}^{\mathrm{obs}}(h_k) - \mathrm{Ne}^{f}(h_k)$,
    and the cosine of the angle between them (`rank_by_isr_alignment`). Positive means the profile pushed
    towards the ISR.

  Per L3 key:
  * the number of profiles pushing away from the ISR;
  * the share of the total absolute impact taken by the top profile and by the top 3;
  * the closure residual $\lVert \sum_\ell I_\ell - (\mathrm{Ne}^{a} - \mathrm{Ne}^{f}) \rVert / \lVert \mathrm{Ne}^{a} - \mathrm{Ne}^{f} \rVert$,
    which shows how far the approximate decomposition can be trusted.

  Earlier runs lack the data files; S10 is unavailable for them.
* **S11 representation error** (8.0d.3): the best achievable profile error at the station. It puts the ISR
  comparison into context (cause C7).
* **S11b best achievable TEC fit** (8.0d.4): per-RO misfit at the best fit of the measured TEC. This is the
  RO-data diagnostic for cause C2.
* **S12 spread–error consistency.** At the station, the ensemble standard deviation of
  $\log_{10}\mathrm{Ne}$ (forecast and analysis) compared with the actual error. The ratio of the mean
  error to the mean spread per band is about 1 for a well-calibrated ensemble.
* **ISR–ionosonde consistency** (an L2, station-hour characteristic): `rmse_log` between the ISR and
  ionosonde bottomside profiles, matched in time. It is used for class V.

### 9.4 Standard products

Each analysis run produces, from the database:

1. **Contrast tables** (CSV and formatted): per contrast, the metric, n hours, mean and median $\Delta$,
   95% interval, win rate, and decision.
2. **Forest plots** of paired differences with intervals, one panel per question.
3. **Run-summary matrix plots** in the layout of `Run_Summary_Template.xlsx`, coloured by any metric or
   skill, generated from the database instead of the current hand-coded run list.
4. **Per-hour detail:** the profile-comparison PDFs (as made so far) for the hours that drive a result, such
   as outliers, the largest wins and the largest losses.
5. **A written summary** per question, with the decision and its caveats (sample size, exploratory status,
   independence).

All products record the database snapshot, the parameter set and the registry version they were made from
(Section 4.5).

### 9.5 Analysis order

1. **Data checks:** coverage report, registry check, and `n_ro_profiles` consistency for runs compared
   across folders.
2. **Q2 boost on/off:** cleanest pairing; it also decides which condition the other questions focus on.
3. **Q3 within-run style comparisons.**
4. **Q1 ROI radius**, including the coverage analysis.
5. **Q3 across-run spline comparisons, and Q2 boost scale.**
6. **Q5 and Q6.**
7. **Q7 large-error diagnosis.** The case selection can start with step 2. The cause tests need S10–S12
   once specified.
8. **Q4 exploratory contrasts.**

Steps 2–3 need only the core characteristics (S7–S9, status, S6). They can start as soon as the first
staging batches are in the database.

## 10. Verification of the tool

* `peaks` versus `tabulate_nmf2_hmf2.py`: already shown identical for forecast and analysis. Repeat on one
  hour per run group.
* Tier R → Tier M versus direct raw computation: on a small test set, each Tier M metric computed from the
  reductions must match the same metric computed from the raw outputs within tolerance.
* `pooled_rmse.csv` and `dual_isr_errors.csv` written by the runs are an independent check on the profile
  statistics.
* Unit tests for the store (append, latest wins, compaction, concurrent sessions), the staleness logic, and
  the registry and validation hashing.

## 11. Phases

| Phase | Content | Depends on |
|---|---|---|
| 0 | Inventory of all run folders; completed registries (coworkers' completeness check); `validation.yaml` with canonical files; existing npz extracts copied into `<hour>/postproc/npz/`; server `git reflog` exported | your and your coworkers' review of the registries |
| 1 | Storage move to Parquet part files plus DuckDB; provenance columns; `plan`, `validate`, `compact` subcommands; `--workers` | — |
| 2 | Tier R reductions (validation-site profiles, RO tangent-point profiles, model TEC per ray); verification against raw | 1 |
| 3 | `hour_context` extractor (Section 7); re-express `peaks` as Tier M on reductions | 2 |
| 4 | Server campaign: stage all runs in batches and fill Tier R and the context tables | 2, 3 |
| 5 | Metric groups from Section 8 as you specify them, each as a Tier M extractor (no restaging) | 2, your lists |
| 6 | Evaluation layer: paired comparisons, stratification, matrix plots from the database | 3, 5 |
| 7 (rolling) | Revisions of the assimilation code to save the intermediate results identified in Section 12; the post-processing tool reads them when present and falls back to recomputing them | 2, then each new metric |

Phase 4 is the only phase that needs bulk staging. Placing it after Tier R exists means the archive is
staged once for the reductions, instead of once per new metric.

The software milestones that implement these phases (M0–M8), with their tests and acceptance checks, are in
Section 14. Phase 1 corresponds to M0; phases 2–3 to M3–M5; phase 5 to M5–M6; phase 6 to M8.

## 12. Intermediate results to save in future runs

All runs so far assimilated every RO and IGS observation, and some quantities can only be recomputed after the
fact at a cost (decoding ensembles, re-running the observation operator) or not at all. Future runs should
save what the metrics need. This list is built up while the post-processing tool is developed. Each Tier R
reduction or raw-only metric that proves expensive or impossible to recompute is a candidate.

**Design rule:** the assimilation code writes these products in **the same format as the Tier R reductions**,
for example `<condition>/<prefix>_<STYLE>_reductions.nc`. The post-processing tool then has one reader:
* new runs: it reads the saved products;
* old runs: it computes the same products from the raw outputs (where these exist) or marks them unavailable.

Agreement between the two paths, on a run where both are possible, is part of the verification (Section 10).

Initial candidates (to be confirmed as metrics are specified):

| Product | Why | Recomputable for old runs? |
|---|---|---|
| Model TEC per assimilated ray (RO and IGS), from the forecast and analysis ensemble means, plus the ensemble spread of predicted TEC | O−F and O−A per ray and per RO profile (groups C, E); spread-skill in observation space | Yes, by re-running the observation operator on decoded ensembles; expensive |
| Observation error actually used per ray (after any inflation or QC) | Normalised residuals; checks on the obs-error setting | Only from the configuration, if no per-ray adjustment was made |
| QC outcome per RO profile and ray (accepted / rejected and reason) | Context: what the analysis did and did not see | Partly (`accepted_ro_observations.nc` holds accepted profiles only) |
| Forecast and analysis mean, spread and quantiles at every validation station inside the ROI | Groups A, B, D without decoding | Yes, from saved ensembles |
| Decoded profiles at each RO tangent point | Per-RO comparison with Abel Ne (group C) | Yes, from saved ensembles |
| Complete run configuration (resolved parameters, including code defaults) and code commit, written as JSON in the run folder | Replaces hand-maintained registry entries for new runs; removes label ambiguity | No; old runs rely on the registry |
| Code version per hour: `git rev-parse HEAD`, branch, a dirty flag with a hash of `git diff`, and wall-clock start and end, written in `hourly_summary.csv` or as a NetCDF attribute | Exact code version; replaces the reconstruction of Section 5.1 for new runs | Approximately, by Section 5.1 |
| Convergence diagnostics per batch and style: `converged`, `n_iterations`, `residual_norm_history`, `alpha_history`, `stopped_nonfinite_linearization` (already returned by the analysis engine as `AnalysisDiagnostics`) | S6 (8.0c.5) | No |
| Per ray and batch: forecast and analysis predicted TEC (`y_forecast`, `y_analysis` of `BatchOutcome`, already computed) and, preferably, the ensemble-mean-density prediction and its spread (8.0c.2) | S2–S5 without decoding | Yes, by decoding saved ensembles; expensive |
| Forecast ensemble of each batch when inter-batch inflation is used | S2–S8 forecast side for $b > 1$ | No |
| Per RO profile: the limiting altitude used in ROI selection (`alt_limit_km_used`), the selection-time lowest tangent altitude, and per ray the selection ROI fraction | Lets H5 and H6 be compared with the selection exactly (Section 8.0b.8–9) | No; only approximately (8.0b.8) |
| Forecast (prior) ensemble in the state space, if it differs from what `edp_samples.nc` plus the basis reproduces | Forecast-side metrics | Yes, where the prior is the encoded IRI samples |

## 13. Decisions and open questions

Decided (2026-12-01):

* The database lives on the server's local disk and is backed up to the Google Drive by hand (Section 4.6.6).
* The staging root is an input argument of each post-processing session.
* The site of a run comes from the label (`MIL`, `TRO`) and is confirmed from the ROI centre.
* Missing intermediate products are computed from the npz extracts where the raw outputs are gone.
* Metrics exist at L1 and L2 as well as L3, and L1/L2 values are inherited by L3 rows.
* Boost settings belong to the `boosted` condition only, through the effective configuration (Section 3.1).
* The lists of characteristics in Section 8 are complete for now. More will be added as the analysis
  begins.
* The npz extracts and all other intermediate products are kept in a `postproc/` subfolder of each hour
  folder. They are archived with the run folder to network storage after post-processing (Section 4.6.3–4).
* Outliers are not excluded from statistics. A consensus outlier (NmF2 off by more than 0.3 dex from both ISR
  and ionosonde, or hmF2 off by more than 50 km from both) only enters T2 and the review cases. "Worse than
  the prior" is descriptive (T3), not a failure criterion. Causes are investigated by correlating errors
  with characteristics (Q7).
* S10, S12, S13 and H8 defined (8.0d.5–9). The ISR calibration is assumed stable; one factor per site and
  campaign.
* Reference per quantity: at Millstone Hill (ISR calibration suspected) NmF2 and absolute density are
  compared with the ionosonde and with an ionosonde-calibrated ISR; shape and hmF2 with the ISR (Section 6).

* Staging, archiving and clearing the staging area are done by hand by the team. The tool keeps the
  "to archive" list and offers an optional archive check. No network or backup paths are stored in its
  configuration; where a command needs one (`verify-archive`, `backup`), it is given at the time
  (Section 4.6.4, 4.6.6).

Open: none at present. New questions are added here as they come up.

## 14. Implementation plan

Status: **draft for review** (2026-12-01). Section 11 lists the operational phases (what is done with the
data, and when). This section describes how the software is built: package structure, the order of
construction, tests and acceptance criteria for each step, and how the work is reviewed.

### 14.1 Principles

1. **Build on what exists.** The extractor framework (`Postprocessing/feature_table/`, about 650 lines) and
   existing package code are reused rather than re-implemented:
   * observation operator: `EDPSamples.get_observation_operator`;
   * decoding: `GenericObservationOperator.decode`;
   * ISR matching: `isr_comparison`;
   * peak retrieval: `retrieve_peak`;
   * impact-vector loading: `impact_vectors.load_impact_vectors`;
   * the npz extracts: `extract_run_diagnostics.py`.

   Using the same code as the assimilation keeps the definitions identical to what the runs computed.
2. **One characteristic, one extractor module**, with the declarations of Section 4 (level, tier, inputs,
   parameters, version). A characteristic can then be added, corrected or re-run without touching the
   others.
3. **Every extractor is tested before it is used on real data:**
   * a unit test on a small synthetic case with a known answer;
   * an acceptance check on real data against an independent value, for example the run's own CSV
     outputs, the earlier tables, or the numbers quoted in this plan.
4. **Small, reviewable steps.** Each milestone (14.3) ends with:
   * the code on `chunming_dev`;
   * passing tests;
   * a short demonstration on real hours.

   The user reviews it before the next milestone starts, and merges into `develop` when satisfied.
5. **Nothing irreversible is automated.** The tool never deletes or moves run folders. Staging and archiving
   stay manual (Section 4.6).

### 14.2 Package structure

The scope has outgrown the name "feature table". The package becomes
`Postprocessing/run_evaluation/`. Its first milestone takes over `feature_table`, which is then removed. The
CSV results produced so far are imported once.

```
Postprocessing/run_evaluation/
  cli.py                 command line: init, params, registry, validation, inventory, plan, extract, report,
                         table, verify-postproc, verify-archive, mark-archived, backup, compact
  store/
    parquet_store.py     part-file writer, latest-row reader, lock file, compact
    config_store.py      hashed snapshots of parameters, registry, validation list; current pointers; logs
  config/
    params.py            parameter schema: names, defaults, units, which extractors depend on each
    registry.py          load, validate, `check` sheet, effective configuration per (run, condition)
    validation.py        validation.yaml, content hashes, site attributes (calibration, NmF2 reference)
  context.py             HourContext: finds inputs, loads lazily, caches per hour (observation operator,
                         decoded ensembles, station profiles, references)
  references/            ISR and ionosonde loading, filled-gate detection, uncertainty u_g,
                         calibration factor, time matching
  geometry/              coverage (H4), ray geometry (H5–H7), tangent points, operator in sparse form
  reductions/            Tier R products: computed from saved products, npz or raw outputs; written to
                         <hour>/postproc/ and mirrored to the store; manifest and checksums
  extractors/            one module per characteristic:
    L2:  code_version (H1), counts (H2, H3), coverage (H4–H4c), ray_geometry (H5–H7),
         references (H8), context (Section 7)
    L3:  status (S1), convergence (S6; saved values or plot reader), tec_residuals (S2–S5),
         edp (S7, S7u, S8), peaks (S9), impact (S10), representation (S11), tec_best_fit (S11b),
         spread_error (S12), physicality (S13)
  tests/                 unit tests with synthetic cases; acceptance tests marked to run on real data
Postprocessing/evaluation/   analysis layer of Section 9 (built last)
```

* **Dependencies to add:**
  * `pyarrow`, for Parquet; it is not in the local Anaconda environment today;
  * `duckdb`;
  * `openpyxl`, for the coworkers' registry sheet and Excel exports.

  They are added to `Documentation/requirements.txt` and must be installed on the server.
* **Memory.** The observation operator for a 4,000 km hour is about 2 GB as a dense float32 matrix, but it is
  mostly zeros. It is converted once per hour to a sparse matrix, which is enough for coverage (H4), the Gram
  matrices of H9 (about 0.9 GB dense for 10,700 rays), TEC
  predictions (S2–S5) and S11b. With decoded ensembles of about 200 MB per style, 3–4 hours can be processed
  in parallel on a 16 GB machine.

### 14.3 Milestones

Each milestone lists what is built, how it is tested, and the acceptance check on real data.

| # | Content | Tests and acceptance |
|---|---|---|
| **M0 Foundations** | Parquet store with lock and compaction; configuration stored in the database (parameters, logs, `params` commands); CLI skeleton with `init`, `plan`, `extract`, `report`, `table`; the existing `status` and `peaks` moved over; import of the existing CSV results | Unit tests: append, latest-row-wins, interruption and resume, lock, parameter change making rows stale. Acceptance: re-extracting 2 staged hours reproduces the current `status`/`peaks` values exactly; a second run does nothing; a parameter change re-extracts exactly the dependent rows. |
| **M1 Runs and registry** | `inventory`; registry import, `validate` against run metadata, `registry check` sheet for coworkers; effective configuration per (run, condition) | Acceptance: inventory of the Drive runs; check sheet listing the 10 TECU and 3,000/4,000 km spline runs as unregistered, and the known TODO values; boost settings null for `no_boost`. **The sheet goes to the coworkers at this point**, so registry completion runs in parallel with M2–M6. |
| **M2 Validation data** | `validation.yaml` import and hashing; ISR and ionosonde loaders; filled-gate detection; uncertainty $u_g$; calibration factor and H8 | Unit tests on synthetic profiles with known fills. Acceptance on the Millstone Hill file: about 1,346 filled cells detected; relative-σ table of 8.0d.1 reproduced; $c_h$ series and its spread reported, so the "stable calibration" assumption is checked on real data at this stage. **Done 2026-12-01:** 1,346 detected (equal to the file's count); table reproduced exactly; MIL $c = 1.31$, IQR 0.035 dex; Tromsø checked too (8.0d.9). |
| **M3 Hour-level characteristics** | H1 code version (file times, `server` branch history, fingerprints); H2–H3; H4–H4c coverage; H5–H7 ray geometry; H9–H9b effective rank and DFS (spectra stored); context of Section 7 | Unit tests: coverage on a small synthetic mesh with known rays, including centre on a vertex, on an edge and inside a triangle; band recombination; H9 on synthetic operators with known singular values, $\sigma$ scaling, and the bounds of 8.0b.14. Acceptance on 4,000 km, 27 Aug 14 UT: 65 profiles / 10,699 rays; tangent altitudes within $3\times10^{-5}$ km of the saved ones; 47 rays below 0.65; the code commits quoted in Section 5.1 (`4bde5b5`, `d67eb86`) reproduced; `edp_samples.nc` confirmed unboosted; leading singular values agree with `svds`; H9/H9a reported for the 2,000, 3,000 and 4,000 km runs at that hour. **Done 2026-12-01:** all reproduced (65 / 10,699; 3.1e-5 km; 47 rays; the commits corrected to launch starts, 5.1); hour `edp_samples.nc` identical to the `no_boost` samples, `boosted` 4 % wider; `svds` agreement 5e-8; results in 8.0b.15. |
| **M4 Intermediate products and archiving support** | Tier R from raw outputs and from npz; `<hour>/postproc/` with manifest; database mirror; `verify-postproc`; "to archive" list; `verify-archive`, `mark-archived` | Acceptance: where both exist (one batch per hour), raw and npz products agree, and match the run's `dual_isr_errors.csv` to rounding (the npz QC already showed ~1e-12); manifest checksums verified after a copy; a modified file is detected. **Done 2026-12-01** on `may2025_ROI3000kmRadius_0p3Boost`, 18 May 13 UT (staged `no_boost`, ANCHOR and PCA_3D_10ex): raw vs npz agree to 3e-15 (TEC per ray) and exactly (TRO profiles); final analysis vs `dual_isr_errors.csv` 5e-14 to 2e-12; `verify-archive` after an `rsync -a` copy marks the hour archived; a one-byte change is detected. A raw product is 0.8 MB, an npz-based one 0.15 MB. Cost is dominated by the styles' own decode (ANCHOR: 6.6 min per condition and style, 98 % in `Parameterization._find_hst_bisection`). |
| **M5 Core style-level characteristics** | S1; S6 from saved values or the plot reader; S2–S5; S7, S7u, S8; S9 peaks version 2 | Unit tests: peak rules on synthetic profiles (clear E layer, no layer giving `max_in_range`, edge maximum giving missing F2); relative TEC floor; shape normalisation. Acceptance: S9 forecast/analysis F2 values equal `tabulate_nmf2_hmf2.py` where the definitions agree; S7 analysis errors reproduce `pooled_rmse.csv`; the plot reader agrees with saved convergence once Phase 7 runs exist. **Done 2026-12-01** (may2025 3,000 km, 18 May 13 UT): S7 per-gate forecast and analysis errors reproduce `pooled_rmse.csv` to 1e-13 (36 gates, ANCHOR and PCA_3D_10ex); S9 F2 equals `retrieve_peak` (the `tabulate_nmf2_hmf2.py` definition) to 1e-14 on the same profiles; the plot reader reads all bars of real one- and four-style plots and of synthetic plots rendered with `plot_style_comparison_summary` (one failing style, fractional rates). Tier M extractors take 2 s per hour and also run from the database mirror alone (`extract --from-store`). |
| **M6 Diagnostic characteristics** | S10 impact attribution; S12; S13; S11; S11b (on demand) | Unit tests: S10 closure exact for a decomposition that adds up; S11b on a synthetic hour with one RO profile given a 5 TECU bias — that profile must be the one flagged; S13 on a field with planted negative and wavy columns. Acceptance: S10 on real hours with `closure` reported; S11 ≤ A1 in most rows; S13 matches the earlier `field_stats` where the definitions coincide. |
| **M7 Operations** | `backup` and restore; `compact`; CSV and Excel export; operator's guide completed (14.5); first server session | Acceptance: backup restored on another machine and queried; **a dry run on the server by a coworker**, following only the guide, on 2–3 runs: stage, plan, extract, report, archive, verify, clear. Problems found go back into the guide or the code. |
| **M8 Evaluation layer** | Section 9: paired contrasts with day-block bootstrap, decision rule, forest plots, matrix plots from the database; Q2 (boost on/off) and Q3 (within-run styles) first, then Q1, Q5–Q7, Q4 | Unit tests of the bootstrap and decision logic on synthetic data with a known effect. Acceptance: Q2 tables reviewed with the user on the first fully processed run groups. |

**Order and overlap.**
* M0–M2 come first, because everything rests on them.
* M3 and M4 can proceed in either order.
* The server campaign (Section 11, phase 4) can start after M5, with M6 added afterwards. Most of M6
  works from Tier R products and the saved impact-vector files, so it needs no new staging.
* Phase 7 (assimilation code changes, Section 12) runs alongside, starting with the cheapest and most
  valuable items:
  1. saving the convergence diagnostics;
  2. saving the per-ray TEC predictions;
  3. writing the run configuration as JSON with the code commit.

### 14.4 Testing and verification

* **Unit tests** go in `Postprocessing/run_evaluation/tests/`, with `pytest` as in `Assimilation_Cycle/tests/`.
  They use synthetic data only and run in seconds.
* **Acceptance tests** are marked `@pytest.mark.realdata` and read a small fixed set of real hours, given by
  an environment variable pointing at a staged copy. They are skipped when the data are absent. The numbers
  quoted in this plan become their expected values.
* **Cross-checks against independent outputs:** the run's own `dual_isr_errors.csv`, `pooled_rmse.csv`,
  `hourly_summary.csv` and `mode_timing.csv`, and the earlier tables (`nmf2_hmf2_table*.csv`). Any
  difference must be explained by a documented change of definition, for example the 450 km F-peak search
  top.
* **Section 10** (verification of the tool) is carried out as part of M4–M6.

### 14.5 Documentation

The design document (this plan) is not suitable as instructions. Four documents are written for their
readers. They grow milestone by milestone, so each milestone's demonstration includes the documentation of
what it added.

| Document | Reader | Content | Location | Written in |
|---|---|---|---|---|
| **Server operator's guide** | coworkers running post-processing on the server | installation (`pipenv install` or `pip install -r`); creating a database (`init`); the processing cycle as a step-by-step checklist (stage → plan → extract → report → archive → verify → clear → backup) with the exact commands; the "to archive" list and why a staged folder must not be deleted before archiving; changing parameters (with a reason); importing an updated registry or validation list; backup and restore; reading `report` output; troubleshooting (failed hours, lock left by a killed session, disk space, file times not preserved) | `Documentation/Run_Evaluation_Operator_Guide.md` | started in M0, completed and tested in M7 by a coworker following it alone |
| **Registry instructions** | coworkers completing the registry | what each registry field means, where to find its value (run scripts, the `server` branch pre-update commits, run metadata), how to fill in the `registry check` sheet and re-import it | `Documentation/Run_Registry_Guide.md` | M1, sent together with the first check sheet |
| **Analyst's guide and data dictionary** | anyone using the results: the user, coworkers, reports | how to open the database or its backup copy (pandas, DuckDB, CSV/Excel exports), with worked query examples; the tables and keys; for every column its definition (a reference to Sections 8–9), unit, level and status values. The column list is **generated from the extractor declarations**, so it cannot drift from the code. | `Documentation/Run_Evaluation_Data_Dictionary.md` (generated) plus a short guide | M0, extended with every extractor |
| **Developer README** | whoever adds or corrects an extractor | package structure; the extractor contract (declarations, versioning, tests); how to run unit and real-data tests; how to add a parameter; how to release a definition change (plan first, then code, then version bump) | `Postprocessing/run_evaluation/README.md` | M0, updated as needed |

The operator's guide is part of M7's acceptance: a coworker completes a cycle on the server following only
the guide, and every point where they needed help becomes a correction to the guide or to the tool.

### 14.6 Review and delivery

* After each milestone:
  * a short summary of what was built;
  * the documentation added (14.5);
  * the test results;
  * the acceptance numbers, with any surprises.

  Commits go to `chunming_dev`; merging into `develop` happens on the user's request.
* **Definition changes** discovered during implementation (as happened with the H5 limiting altitude) are
  written into Sections 8–9 of this plan first, agreed, then coded.
* **Code changes in the assimilation package** (Phase 7) are proposed separately, since they affect
  production runs on the server.

