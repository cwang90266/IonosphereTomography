# Run evaluation database — data dictionary

Generated from the extractor declarations by `cli datadict`; do not edit by hand. Definitions are
in `Documentation/Run_Evaluation_Database_Plan.md` (Sections 8–9).

## Columns present in every table

| Column | Unit | Description |
|---|---|---|
| `run_label` |  | run folder name (run group, level L1) |
| `hour` |  | hour folder name YYYY-MM-DD_HHMMHHMM (level L2) |
| `extractor` |  | name of the extractor (table) that wrote the row |
| `extractor_version` |  | definition key: VERSION \| hash of its parameter values \| hash of its validation files |
| `params_hash` |  | hash of the complete parameter set in force (see `params history`) |
| `input_signature` |  | fingerprint of the hour folder's contents when extracted; a change makes the row stale |
| `validation_ids` |  | validation data used, as <id>@<content hash> |
| `code_commit` |  | git commit of the code that wrote the row ('-dirty': uncommitted changes present) |
| `extracted_utc` | UTC | time of extraction; the latest extraction of each (run_label, hour) is current |
| `session_id` |  | extraction session (time-host-pid) |
| `host` |  | computer that ran the extraction |
| `status` |  | ok \| empty (no rows) \| unavailable (a required input does not exist) \| error |
| `error` |  | error or unavailability message |

## Table `status` (level L3, version 1)

run status, observation counts, state size and wall time per condition and style (S1 core)

| Column | Unit | Description |
|---|---|---|
| `condition` |  | boosted or no_boost |
| `style` |  | parameterization style ('' when a failed condition has no style rows) |
| `run_status` |  | status of the condition in hourly_summary.csv (success / failure text) |
| `message` |  | failure message from hourly_summary.csv, truncated to 300 characters |
| `outputs_complete` |  | True if the style's parameterized file and saved ensemble batches exist |
| `n_ro_profiles` |  | RO profiles assimilated (mode_timing.csv, else hourly_summary.csv) |
| `n_tec_rays` |  | TEC rays assimilated |
| `n_state` |  | state vector dimension (mode_timing.csv) |
| `assimilation_wall_time_min` | min | assimilation wall time of the style |
| `condition_elapsed_s` | s | elapsed time of the whole condition (hourly_summary.csv) |
| `initial_edp_source` |  | source of the initial EDP samples |
| `boost_amplitude` |  | diagonal boost amplitude recorded by the run for this condition |
| `boost_log_space` |  | whether the boost was applied in log space |

## Table `peaks` (level L3, version 1)

NmF2, hmF2, NmE, hmE of forecast, analysis, ISR and ionosonde per condition, style and batch

Parameters: `peaks.e_bottom_km` (default 90.0 km), `peaks.e_top_km` (default 150.0 km), `peaks.f_top_km` (default 450.0 km), `peaks.e_valley_top_km` (default 200.0 km), `peaks.e_valley_ratio` (default 1.0).

Validation data: isr, ionosonde.

| Column | Unit | Description |
|---|---|---|
| `condition` |  | boosted or no_boost |
| `style` |  | parameterization style |
| `batch_index` |  | assimilation batch within the hour |
| `station_code` |  | validation station code at the run centre ('' if none) |
| `isr_time` | UTC | time of the ISR profile matched to the batch midpoint |
| `isr_time_delta_min` | min | \|ISR profile time - batch midpoint\| |
| `ionosonde_time_delta_min` | min | \|ionosonde time - reference time\| |
| `NmF2_ionosonde` | m-3 | ionosonde NmF2 nearest in time |
| `hmF2_ionosonde` | km | ionosonde hmF2 nearest in time |
| `NmF2_forecast` | m-3 | F2 peak density of the forecast ensemble mean (on ISR gates; model grid if no ISR) |
| `hmF2_forecast` | km | F2 peak height of the forecast ensemble mean |
| `NmE_forecast` | m-3 | E peak density of the forecast ensemble mean (version-1 valley criterion) |
| `hmE_forecast` | km | E peak height of the forecast ensemble mean |
| `NmF2_analysis` | m-3 | F2 peak density of the analysis ensemble mean (on ISR gates; model grid if no ISR) |
| `hmF2_analysis` | km | F2 peak height of the analysis ensemble mean |
| `NmE_analysis` | m-3 | E peak density of the analysis ensemble mean (version-1 valley criterion) |
| `hmE_analysis` | km | E peak height of the analysis ensemble mean |
| `NmF2_isr` | m-3 | F2 peak density of the ISR profile (on ISR gates; model grid if no ISR) |
| `hmF2_isr` | km | F2 peak height of the ISR profile |
| `NmE_isr` | m-3 | E peak density of the ISR profile (version-1 valley criterion) |
| `hmE_isr` | km | E peak height of the ISR profile |

## Validation-level tables (version 1)

Computed from the validation files alone (`validation derive`; automatically after `validation import`
and before `extract` when stale). Shared by all runs. Parameters: `bands.edges_km`, `isr.rel_sigma_floor`, `isr.fill_interior_policy`, `peaks.e_top_km`, `peaks.f_top_km`, `validation.iono_match_max_dt_min`, `validation.isr_calibration_mode`, `validation.period_gap_days`, `h8.unstable_iqr_dex`, `h8.ref_disagree_dex`, `h8.ref_disagree_hmf2_km`, `h8.shape_min_peak_fraction`.

### Table `validation_isr` (latest derivation per isr_id)

per ISR file and reporting band: filled gates and relative standard deviation (plan 8.0d.1)

| Column | Unit | Description |
|---|---|---|
| `station_code` |  | station code |
| `isr_id` |  | id of the ISR entry in validation.yaml |
| `validation_id_isr` |  | <id>@<content hash> of the ISR file |
| `band` |  | reporting band |
| `band_lo_km` | km | band bottom |
| `band_hi_km` | km | band top |
| `n_gates_file` |  | gates with finite Ne and sigma in the band (filled and sigma = 0 included) |
| `rel_sigma_median_file` |  | median sigma/Ne over those gates (the plan's table) |
| `rel_sigma_p90_file` |  | 90th percentile sigma/Ne over those gates |
| `sigma_zero_share_file` |  | share of those gates with sigma = 0 (one raw profile) |
| `n_gates_valid` |  | valid gates G* in the band (filled and ambiguous gates excluded) |
| `rel_sigma_median_valid` |  | median sigma/Ne over valid gates with sigma > 0 |
| `rel_sigma_p90_valid` |  | 90th percentile sigma/Ne over valid gates with sigma > 0 |
| `sigma_unknown_share_valid` |  | share of valid gates with sigma = 0 or missing (flag sigma_unknown) |
| `u_median_dex` | dex | median log-space uncertainty u_g over the valid gates |
| `n_profiles` |  | profiles in the file |
| `n_gates_per_profile` |  | altitude gates per profile |
| `n_filled` |  | filled (copied) cells detected: sum over runs of identical gates of (length - 1) |
| `n_fill_runs` |  | runs of identical adjacent gates |
| `n_interior_runs` |  | runs between two valid gates, whose source end is unknown |
| `n_ambiguous_excluded` |  | additional gates excluded under isr.fill_interior_policy = drop_all |
| `file_filled_cells` |  | the file's own count of filled cells (attribute), if present |
| `n_sigma_unknown` |  | valid gates with sigma = 0 or missing |
| `n_valid` |  | valid gates in the file |

### Table `validation_h8` (latest derivation per station_code)

H8 per ISR profile matched to an ionosonde record (plan 8.0d.9)

| Column | Unit | Description |
|---|---|---|
| `station_code` |  | station code |
| `isr_id` |  | ISR entry |
| `iono_id` |  | ionosonde entry |
| `isr_time` | UTC | ISR profile time |
| `iono_time` | UTC | matched ionosonde record time |
| `iono_dt_min` | min | \|ionosonde time - ISR time\| |
| `NmF2_isr` | m-3 | ISR NmF2 (S9 F2 peak on valid gates, before calibration) |
| `hmF2_isr` | km | ISR hmF2 (S9) |
| `f_peak_type_isr` |  | peak \| edge \| insufficient |
| `NmF2_iono` | m-3 | ionosonde NmF2 |
| `hmF2_iono` | km | ionosonde hmF2 |
| `iono_profile` |  | true if the ionosonde file has bottomside profiles |
| `c_h` |  | NmF2_iono / NmF2_isr |
| `log10_c_h` | dex | log10 c_h |
| `dhmF2_km` | km | hmF2_isr - hmF2_iono |
| `period` |  | calibration period: <ionosonde id>#<n> (split at gaps > validation.period_gap_days) |
| `log10_c_applied` | dex | calibration factor for this profile (per validation.isr_calibration_mode) |
| `c_applied` |  | 10 ** log10_c_applied |
| `calibration_applied` |  | true if the ISR is marked isr_calibration: suspect (isr_cal = c x ISR used) |
| `ref_shape_rms_dex` | dex | rms log10(isr*) - log10(ionosonde) on valid ISR gates where the ionosonde Ne >= h8.shape_min_peak_fraction x NmF2 |
| `n_shape_gates` |  | gates in ref_shape_rms_dex (missing below 3) |
| `ref_shape_rms_full_dex` | dex | the same over the whole common bottomside (equal to ref_shape_rms_dex at the default eta = 0) |
| `n_shape_gates_full` |  | gates in ref_shape_rms_full_dex |
| `ref_disagree` |  | ref_shape_rms_dex > h8.ref_disagree_dex or \|dhmF2_km\| > h8.ref_disagree_hmf2_km |

### Table `validation_h8_period` (latest derivation per station_code)

H8 per station and calibration period

| Column | Unit | Description |
|---|---|---|
| `station_code` |  | station code |
| `isr_id` |  | ISR entry |
| `iono_id` |  | ionosonde entry |
| `period` |  | calibration period |
| `start_utc` | UTC | first matched ISR profile |
| `end_utc` | UTC | last matched ISR profile |
| `n_matched` |  | matched ISR profiles |
| `n_with_c` |  | matched profiles with a c_h |
| `log10_c` | dex | median log10 c_h: the calibration factor of the period |
| `c` |  | 10 ** log10_c |
| `iqr_log10_c_dex` | dex | interquartile range of log10 c_h |
| `trend_dex_per_day` | dex/day | least-squares slope of log10 c_h over time |
| `calibration_unstable` |  | iqr_log10_c_dex > h8.unstable_iqr_dex |
| `calibration_mode` |  | validation.isr_calibration_mode used |
| `isr_calibration` |  | ok \| suspect (validation.yaml) |
| `nmf2_reference` |  | isr \| ionosonde |
| `dhmF2_median_km` | km | median hmF2_isr - hmF2_iono |
| `ref_shape_rms_median_dex` | dex | median ref_shape_rms_dex |
| `n_shape` |  | profiles with a shape difference |
| `ref_disagree_share` |  | share of matched profiles flagged ref_disagree |

## Parameters

| Parameter | Default | Unit | Changing it needs staging? | Description |
|---|---|---|---|---|
| `peaks.e_bottom_km` | 90.0 | km | yes | bottom of the E-peak search range (bottom of the modelling grid) |
| `peaks.e_top_km` | 150.0 | km | yes | top of the E-peak search range and bottom of the F-peak search range |
| `peaks.f_top_km` | 450.0 | km | yes | top of the F-peak search range (700 km picks night-time topside ISR artefacts at Millstone Hill) |
| `peaks.e_valley_top_km` | 200.0 | km | yes | top of the valley searched above an E-peak candidate |
| `peaks.e_valley_ratio` | 1.0 |  | yes | peaks version 1 E-layer criterion (peak >= ratio x valley minimum); replaced by a prominence in version 2 |
| `bands.edges_km` | [150.0, 450.0] | km | yes | altitude band edges (bands E below the first, F between, topside above the last); used for the band medians of the ISR uncertainty and, from M3 on, H4a-c |
| `isr.rel_sigma_floor` | 0.05 |  | no | floor rho_min of the ISR relative standard deviation in the log-space uncertainty u_g |
| `isr.fill_interior_policy` | drop_all |  | no | filled-gate runs between two valid gates, whose source end cannot be identified: drop_all (exclude every gate of the run), keep_lower or keep_upper |
| `validation.iono_match_max_dt_min` | 30.0 | min | no | maximum time difference between an ISR profile and the matched ionosonde record |
| `validation.isr_calibration_mode` | per_period |  | no | how the ISR calibration factor is formed from the per-profile c_h: per_period (stable calibration, default), per_day or per_hour (diagnosis only) |
| `validation.period_gap_days` | 7.0 | day | no | a calibration period is one ionosonde file, split where matched profiles are more than this far apart |
| `h8.unstable_iqr_dex` | 0.1 | dex | no | a period is flagged calibration_unstable when the interquartile range of log10 c_h exceeds this |
| `h8.ref_disagree_dex` | 0.15 | dex | no | ref_disagree when the bottomside rms log difference of calibrated ISR and ionosonde exceeds this |
| `h8.ref_disagree_hmf2_km` | 20.0 | km | no | ref_disagree when |hmF2 ISR - hmF2 ionosonde| exceeds this |
| `h8.shape_min_peak_fraction` | 0.0 |  | no | the ISR-ionosonde shape difference uses the bottomside gates where the ionosonde density is at least this fraction of its NmF2; 0 = the whole common bottomside (the agreed definition); e.g. 0.3 restricts it to the upper bottomside (diagnosis only) |
