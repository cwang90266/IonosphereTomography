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

## Parameters

| Parameter | Default | Unit | Changing it needs staging? | Description |
|---|---|---|---|---|
| `peaks.e_bottom_km` | 90.0 | km | yes | bottom of the E-peak search range (bottom of the modelling grid) |
| `peaks.e_top_km` | 150.0 | km | yes | top of the E-peak search range and bottom of the F-peak search range |
| `peaks.f_top_km` | 450.0 | km | yes | top of the F-peak search range (700 km picks night-time topside ISR artefacts at Millstone Hill) |
| `peaks.e_valley_top_km` | 200.0 | km | yes | top of the valley searched above an E-peak candidate |
| `peaks.e_valley_ratio` | 1.0 |  | yes | peaks version 1 E-layer criterion (peak >= ratio x valley minimum); replaced by a prominence in version 2 |
