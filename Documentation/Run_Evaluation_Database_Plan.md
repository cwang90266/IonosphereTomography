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
  * Concurrent sessions on different machines are safe.
  * Part files are typed and compressed, and are read as one table, for example with DuckDB
    `read_parquet('<store>/peaks/*.parquet')` or with pandas.
  * The latest row per key (by `extracted_utc`) wins.
  * A periodic `compact` step merges the part files and drops superseded rows.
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
  * **What they are:** compact intermediate products saved in the store per (L3 key), from which most
    metrics can later be computed without the raw run outputs.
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
    2. existing npz extracts written by `Run_Scoring/extract_run_diagnostics.py`, for runs whose ensembles
       are no longer available. These already hold the observed and forecast/analysis ensemble-mean TEC per
       ray (`y`, `Yf`, `Ya`, E-region parts `YEf`/`YEa`), tangent altitude and occultation index, and the
       forecast and analysis mean, std and log10 std at each ISR station. Tier R is computed from them where
       they exist.
    3. the raw run outputs: decoded ensembles plus the observation operator.

    Products the npz files lack are marked `unavailable` for those runs. Examples are the ionosonde-site
    and RO tangent-point profiles, and the spread of predicted TEC. Each Tier R row records its source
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
| `geometry.los_num_segments` ($N$) | 200 | H5 | Yes |
| `geometry.ray_endpoint_tol_km` | $10^{-6}$ | H5 | Yes |
| `h5.profile_mean_cut` | 0.9 | H5 hour summary | No (per-RO table) |
| `h6.tangent_thresholds_km` | 100, 150, 200, 300 | H6 hour summary | No (per-RO table) |
| `h7.distance_thresholds_km` | 250, 500, 1000 | H7 hour summary | No (per-RO table) |
| `summary.percentiles` | 10, 50, 90 | all hour summaries | No |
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

**Keeping threshold changes cheap.** Threshold and summary parameters act on the per-RO-profile table
`ro_geometry`, so changing them never needs staging. For the band-dependent H7 variant, `ro_geometry` also
stores, for each profile and reference point, the minimum distance per altitude bin. The bins are 10 km wide
from the lowest model height. Band minima for any edges at 10 km multiples then follow from the store.
Similarly, H4–H4c store per-hour, per-level counts of observed and total nonzero entries (8.0b.2). Any band
edges at model heights can then be re-aggregated without staging. Only the tolerances and the ray sampling
remain staging-dependent.

## 5. Run registry (L1)

The registry is maintained by hand, in YAML, keyed by run folder name.

* **Scope:** extend it from MIL Aug 2025 to all runs, including other sites, other periods such as
  `may2025_ROI3000kmRadius_0p3Boost`, and the SPLINE and 10 TECU observation-error runs added since the draft.
* **Split:** one file per campaign, `registry/<site>_<period>.yaml`, all loaded together.
* **Schema:** a fixed set of configuration keys, each with units and a code default:
  * `site`, `roi_center`, `roi_radius_km`, `obs_sigma_tecu`, `ro_los_fraction_required`,
    `iri_sampling_scale`, `pca_retention_scale`;
  * `boost_amplitude`, `boost_horizontal_scale_km`;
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
   * The library code an hour ran with is the last first-parent `server` commit before the hour's start
     time. For the two examples above, these are `4bde5b5` (merged 2026-11-22 22:20 UTC) and `d67eb86`
     (2026-11-27 22:28 UTC).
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

* the start and end time of the computation;
* the deployed `server` commit, and the `develop` commit it merged;
* the fingerprint lower bound;
* a confidence label:
  * `time+branch`: times and branch agree with the fingerprints;
  * `fingerprint-only`;
  * `inconsistent`: flagged for review.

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

$$N_c = \mathrm{nz}_{\varepsilon_F}\!\left(F_{c,\mathrm{sum}}\right), \qquad
  N^{J}_{\mathrm{obs}} = \mathrm{nz}_{\varepsilon_H}\!\left(F^{J}_{\mathrm{obs}}/\kappa\right).$$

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

$$F^{B}_{c,\mathrm{sum}} = \sum_{m \in M_B} F_c(h_m), \qquad
  N^{B}_c = \mathrm{nz}_{\varepsilon_F}\!\left(F^{B}_{c,\mathrm{sum}}\right), \qquad
  C^{J,B}_{c} = 100 \cdot \frac{|\,N^{B}_c \cap N^{J}_{\mathrm{obs}}\,|}{|\,N^{B}_c\,|}.$$

Bands are configurable options. The modelling grid spans $h_1 = 90$ km to $h_K = 900$ km, so the defaults
partition it into three bands:

| Band | Range (km) |
|---|---|
| `E` | $[h_1, 150) = [90, 150)$ |
| `F` | $[150, 450)$ |
| `topside` | $[450, h_K]$ |

The upper edge of the last band is inclusive. The 150 and 450 km edges are the same as the E-top and F-top
limits of the `peaks` extractor. A band with no model level ($M_B = \emptyset$) is recorded as missing. Since
the bands partition the levels, $C^{J}_{c}$ is the $|N^B_c|$-weighted mean of the $C^{J,B}_{c}$.

#### 8.0b.4 H4b: coverage of validation-station columns

For each validation station $q$ in `validation.yaml` (ISR or ionosonde, coordinates $p_q$) whose great-circle
distance from $c$ is at most the ROI radius, apply 8.0b.2 and 8.0b.3 with $c$ replaced by $p_q$:

$$C^{J}_{q} = 100 \cdot \frac{|\,N_q \cap N^{J}_{\mathrm{obs}}\,|}{|\,N_q\,|}, \qquad
  N_q = \mathrm{nz}_{\varepsilon_F}\!\left(\sum_{m=1}^{K} f(p_q, h_m)\right),$$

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

$$\hat y^{t}_j = H_j \cdot \bar N^{t,b(j)} \;=\; \frac{1}{M}\sum_m H_j \cdot D\!\left(x^{t,b(j)}_m\right) \quad [\mathrm{TECU}],
  \qquad d^{t}_j = \hat y^{t}_j - y_j .$$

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

$$\mathrm{RMSE}^{t,B}_o = \Big(\frac{1}{|J^B_o|}\sum_{j\in J^B_o} \big(d^t_j\big)^2\Big)^{1/2}, \qquad
  \mathrm{bias}^{t,B}_o = \frac{1}{|J^B_o|}\sum_{j\in J^B_o} d^t_j \qquad [\mathrm{TECU}].$$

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

$$r^t_j = \frac{d^t_j}{y_j}, \qquad
  \mathrm{relRMSE}^{t,B}_o = 100\,\Big(\frac{1}{|J^{B,*}_o|}\sum_{j \in J^{B,*}_o} (r^t_j)^2\Big)^{1/2} \quad [\%],$$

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

$$N^{\mathrm{peak}}_P = \mathrm{NmF2}_P, \qquad
  \nu_P(z_g) = \frac{\mathrm{Ne}_P(z_g)}{N^{\mathrm{peak}}_P}.$$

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

### 8.0d Proposed characteristics from the analysis plan — to be specified

These are needed by Section 9 (Q3 stability, Q7 diagnosis). Outlines are given in 9.2.3 and 9.3 (Q7). Full
definitions will follow the template above once agreed.

| # | Name | Purpose | Inputs | Status |
|---|---|---|---|---|
| S10 | `impact_attribution` | per-RO contribution to the analysis increment at each station; alignment with the ISR correction | `impact_vectors/<station>/batchNNNN_data.nc` (runs since 2026-11-05) | proposed |
| S7u | `edp_err_uncertainty` | S7 measured against the ISR's own uncertainty; reliable-gate RMSE (8.0d.2) | ISR `Ne_standard_deviation` | specified |
| S11 | `representation_error` | best achievable profile error of the style's parameterization at the station: context for S7 (8.0d.3) | `*_parameterized.nc`, validation profile | specified |
| S11b | `tec_best_fit` | best achievable fit to the measured TEC; per-RO misfit at that fit flags inconsistent RO data (8.0d.4) | $H$, ray data, `*_parameterized.nc`, ensembles | specified; on demand |
| S12 | `spread_error` | ensemble spread vs actual error at the station, per band | Tier R station profiles (mean, spread) | proposed |
| S13 | `physicality` | negative or non-finite densities, number of F-layer peaks, extreme gradients | decoded ensembles / Tier R | proposed |
| H8 | `isr_ionosonde_consistency` | bottomside agreement between ISR and ionosonde, per station and hour | validation data only | proposed |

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
profile, keeping the one gate nearest the run's valid source. They are excluded from $G^*$ (8.0c.6). The
number excluded is recorded. If the data provider can supply an explicit fill flag, it replaces the
heuristic. The Tromsø and Svalbard products remove profiles with two or more invalid gates, so this rarely
applies to them.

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

#### 8.0d.4 S11b: best achievable fit to the measured TEC (observation space)

**Question:** do the observations of the hour admit a consistent explanation within the style's
parameterization, and which RO profiles cannot be fitted together with the rest? A profile that stays badly
misfitted at the best achievable state points to a problem in that RO's data: levelling or DCB bias, a bad
receiver arc, or an inconsistent geometry. This is the main RO-data diagnostic behind unstable runs (Q7, cause
C2).

**Definition.** For L3 key (run, hour, condition, style) with assimilated rays $J$, measured TEC $y_j$ and
observation-error standard deviation $\sigma_j$:

$$x^{\star} = \arg\min_{x} \; \Phi(x), \qquad
  \Phi(x) = \sum_{j \in J} \rho_k\!\left(\frac{H_j \cdot D(x) - y_j}{\sigma_j}\right).$$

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
  * the flag `ro_inconsistent` if $z_o > z_{\max}$ (parameter `s11b.z_max`, 3.5).
* **Context of each flagged profile:** `rec_id`, `occ_type`, H5–H7, and its S10 impact at the station. These
  separate "bad data" from "far away, little influence" and from "strong gradients the style cannot
  represent". Gradients typically affect several neighbouring profiles; a data problem usually affects one
  profile, or one receiver across hours.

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
(9.3–9.5) is a proposal for review. The decision thresholds (9.2.5) were confirmed on 2026-12-01. The
outlier and "worse than prior" cutoffs of T2/T3 (9.2.3) are still proposals. The analyses run on the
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
| Q7 | What causes the large EDP errors? | large-error cases vs all other rows: classification by origin (prior, analysis, validation) and tests of candidate causes, including per-RO impact attribution |

Further questions are added as rows. Each must name its comparison and its primary metric (9.2).

### 9.2 Common definitions

#### 9.2.1 Evaluation target and reference

* **Target.** The EDP at the **centre of the ROI**. For Millstone Hill- and Tromsø-centred runs the ROI centre is
  the ISR station, so the centre EDP is validated by S7–S9 at the centre station. Other stations inside the
  ROI (for example Svalbard in Tromsø runs) are secondary targets, analysed in the same way and reported
  separately.
* **Independent reference.** ISR first, ionosonde second (bottomside only). TEC fit (S2–S5) is not
  validation (Section 6), and is used only in Q6 and as a diagnostic.
* **Baseline.** The **prior**: the forecast of batch 1 of `no_boost`, the decoded IRI-sample ensemble mean.
  Every configuration is also judged by its improvement over this baseline. A configuration that is
  "better than another" but not better than the prior has not shown value.

#### 9.2.2 Accuracy metrics

**Primary metrics**, one per aspect, all computed from the analysis at the centre station:

| Aspect | Metric | From |
|---|---|---|
| A1 profile | `rmse_log` over all valid ISR gates (dex) | S7 |
| A2 F2 peak density | $\lvert$`dlogNmF2`$\rvert$ (dex) | S9 |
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
| T2 | Few failures | the fraction of hours (per condition and style) with run failure or non-convergence (S6, `status`), with a missing F2 peak, or with an outlier, defined as $\lvert$`dlogNmF2`$\rvert > 0.3$ dex (factor 2) or $\lvert$`dhmF2`$\rvert > 50$ km |
| T3 | Rarely worse than the prior | the fraction of hours in which the analysis error exceeds the prior error by more than a margin (0.05 dex for A1/A2, 10 km for A3) |
| T4 | Insensitive to secondary settings | the change in the primary metric across settings that should not matter much (boost scale, ROI radius, observation error), measured as the spread of the configuration means for a fixed style |

A style is called more stable than another if it is not worse on T1–T3 and is better on at least one, with
the uncertainty of 9.2.4. T4 is descriptive.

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
3. B is not less stable on T2 and T3 (9.2.3).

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
     overall and per band), and H7 (distance of the nearest RO tangent points to the centre).
  2. Relate the per-hour change in error between radii to the change in centre coverage and in
     nearest-RO distance. Does a larger ROI help only when it adds observations near the centre?
  3. Check the earlier finding that the Millstone Hill 2,000 km degradation came from `rec_id 8`
     occultations: stratify the per-hour error by the number of profiles per receiver (H-context,
     Section 7).
* **Cost side.** Report the wall time (S1, `status`) and state dimension per radius, since a larger ROI
  costs more.
* **Reported:** the per-radius means with intervals, the paired differences 3,000−2,000 and 4,000−2,000
  with their decisions (9.2.5), and the coverage-mediation plot.

#### Q2 — Diagonal boosting

* **Boost on/off.** This is the cleanest contrast in the database: `boosted` and `no_boost` share the run,
  hour, observations and style. It is done for **every** run group and style, with A1–A4, T2 and T3.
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
* **Stability:** T1–T3 per style, and T4 across the settings each style was run with.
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

The aim is to explain the large errors, not only count them. The analysis has four steps.

**Step 1: select the cases.** A case is a (run, hour, condition, style, station) with a large error of the
analysis at the station, by any of:

* an outlier of T2: $\lvert$`dlogNmF2`$\rvert > 0.3$ dex or $\lvert$`dhmF2`$\rvert > 50$ km;
* A1 (`rmse_log`) above the 90th percentile of all analysed rows of the same station;
* analysis worse than the prior by more than the T3 margin.

Each case is recorded with the criteria it meets. The **control set** is all other rows of the same run
groups.

**Step 2: classify by origin.** The analysis error at the station is split into the prior error plus the
change made by the analysis. With $\mathrm{Ne}^{\mathrm{prior}}$, $\mathrm{Ne}^{a}$ and
$\mathrm{Ne}^{\mathrm{obs}}$ on the valid gates (8.0c.6):

$$\underbrace{\mathrm{Ne}^{a} - \mathrm{Ne}^{\mathrm{obs}}}_{\text{analysis error}}
 = \underbrace{\mathrm{Ne}^{\mathrm{prior}} - \mathrm{Ne}^{\mathrm{obs}}}_{\text{prior error}}
 + \underbrace{\mathrm{Ne}^{a} - \mathrm{Ne}^{\mathrm{prior}}}_{\text{analysis increment}} .$$

Each case gets one class:

| Class | Rule (on A1, in log space; margins as T3) | Meaning |
|---|---|---|
| P — prior-inherited | prior error large, and the analysis changed the station profile little (A1 of analysis within the T3 margin of the prior) | the data did not correct a bad prior |
| A — analysis-induced | analysis error exceeds prior error by more than the T3 margin | the assimilation made the profile worse |
| U — under-corrected | the analysis moved towards the observation but not enough (the error is reduced, but by less than half) | correction in the right direction, too weak |
| V — validation-side | the ISR profile is suspect: time offset near the ±30 min limit, few valid gates, or ISR and ionosonde disagreeing on the bottomside by more than 0.15 dex (when both exist) | the "error" may be in the reference |

V is checked first; a case can be V and one of P, A or U.

**Step 3: test candidate causes.** Each cause is tested with characteristics that already exist or are
proposed below:

| # | Candidate cause | Expected class | Evidence (characteristics) |
|---|---|---|---|
| C1 | Few or no observations near the centre | P, U | H2, H4/H4a (centre coverage), H7 (nearest tangent distance), H6 (whether profiles reach the F region near the centre) |
| C2 | One or a few RO profiles with bad TEC (levelling/DCB bias, a bad receiver such as `rec_id 8`) | A | S10 impact attribution (below): RO profiles with large impact pushing away from the ISR; their S4 per-profile TEC residuals; `rec_id`, `occ_type` |
| C3 | Horizontal gradients or distant RO profiles with large influence | A | S10 for profiles with large H7 distance; H5 (path fraction inside the ROI) of the influential profiles |
| C4 | Ensemble spread at the station unsuited: too small means no correction possible, too large means over-correction | P, U or A | S12 spread vs error (below) |
| C5 | Diagonal boost artefacts | A (boosted only) | same case absent or smaller in `no_boost`; boost horizontal scale |
| C6 | Algorithmic problems: non-convergence, non-finite linearisation, known code bugs | A | S6; H1 code version and `has_<change>` flags, for example runs before the IRI2020 NaN-propagation fix `c20856e` |
| C7 | The style cannot represent the true profile | P, U | S11 representation error (below); the error stays even with good coverage |
| C8 | Validation problems | V | ISR time offset, valid gate count, ISR–ionosonde bottomside disagreement |
| C9 | Region-specific failure (E region or topside) | any | band-wise S7/S8: the error concentrated in one band |

**Step 4: aggregate and review.**

1. **Triage table:** one row per case, with its class, the causes whose evidence is present, and the key
   values. The rules for "evidence present" are thresholds on the characteristics above, set after looking
   at the control distribution: for example "the centre coverage is below the control's 10th percentile".
2. **Case–control comparison:** for each characteristic, its distribution in the cases versus the controls
   (medians, rank test), per configuration group. This shows which causes are systematic, not anecdotal.
3. **Frequency of causes per configuration,** linking Q7 to Q1–Q3. For example: is the 2,000 km
   disadvantage at Millstone Hill mostly C1 or mostly C2?
4. **Manual review** of the largest cases with the per-hour PDFs (profiles plus impact-vector plots).
5. **Confirmation experiments.** Where the evidence points to specific RO profiles (C2, C3), the hour is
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
| 0 | Inventory of all run folders on the server; completed registries; `validation.yaml` with canonical files | your review of the registries |
| 1 | Storage move to Parquet part files plus DuckDB; provenance columns; `plan`, `validate`, `compact` subcommands; `--workers` | — |
| 2 | Tier R reductions (validation-site profiles, RO tangent-point profiles, model TEC per ray); verification against raw | 1 |
| 3 | `hour_context` extractor (Section 7); re-express `peaks` as Tier M on reductions | 2 |
| 4 | Server campaign: stage all runs in batches and fill Tier R and the context tables | 2, 3 |
| 5 | Metric groups from Section 8 as you specify them, each as a Tier M extractor (no restaging) | 2, your lists |
| 6 | Evaluation layer: paired comparisons, stratification, matrix plots from the database | 3, 5 |
| 7 (rolling) | Revisions of the assimilation code to save the intermediate results identified in Section 12; the post-processing tool reads them when present and falls back to recomputing them | 2, then each new metric |

Phase 4 is the only phase that needs bulk staging. Placing it after Tier R exists means the archive is
staged once for the reductions, instead of once per new metric.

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

* The database lives on the server's local disk and is backed up to the Google Drive by hand.
* The staging root is an input argument of each post-processing session.
* The site of a run comes from the label (`MIL`, `TRO`) and is confirmed from the ROI centre.
* Missing intermediate products are computed from the npz extracts where the raw outputs are gone.
* Metrics exist at L1 and L2 as well as L3, and L1/L2 values are inherited by L3 rows.

Open:

1. Initial lists of L1 and L2 characteristics, and later the L3 metrics (Section 8). You have offered a
   partial L1/L2 list.
2. Where the npz extracts for each run are kept, so the tool can be pointed at them (`--npz-root`).
