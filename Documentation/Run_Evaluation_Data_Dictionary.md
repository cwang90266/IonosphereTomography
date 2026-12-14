# Run evaluation database — data dictionary

Generated from the extractor declarations by `cli datadict`; do not edit by hand. Definitions are
in `Documentation/Run_Evaluation_Database_Plan.md` (Sections 5, 7, 8–9). A `*` or `<...>` in a column
name stands for a family of columns (e.g. `_median`, `_p90`; one per band or threshold).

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

## Table `status` (level L3, tier raw, version 1)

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

## Table `code_version` (level L2, tier raw, version 1)

H1: computation time of the hour, deployed server commit, fingerprint lower bound, has_<change> flags

Parameters: `h1.launch_gap_min` (default 60.0 min).

| Column | Unit | Description |
|---|---|---|
| `computed_start_utc` | UTC | start of the hour's computation: min(mtime of accepted_ro_observations.nc, end - sum of elapsed_seconds) |
| `launch_start_utc` | UTC | start of the launch (chain of overlapping hour computations) the hour belongs to |
| `launch_index` |  | 0-based launch number within the run, in time order |
| `launch_n_hours` |  | hours computed in that launch |
| `server_commit_at_hour_start` |  | deployed commit at the hour's own start |
| `computed_end_utc` | UTC | end of the computation: mtime of hourly_summary.csv |
| `elapsed_seconds_total` | s | sum of elapsed_seconds over the conditions (hourly_summary.csv) |
| `server_commit` |  | last first-parent commit of the server branch before the launch start (the code the process loaded) |
| `server_commit_utc` | UTC | commit time of server_commit |
| `develop_commit` |  | the develop commit server_commit merged (its second parent), if it is a merge |
| `server_commit_at_end` |  | deployed commit at the end of the computation |
| `deployment_during_hour` |  | true if the server branch moved between the launch start and the hour's end |
| `fingerprints_present` |  | JSON list of the output fingerprints found |
| `fingerprint_lower_bound` |  | newest commit among the fingerprints present (the code is at least this new) |
| `confidence` |  | time+branch \| ambiguous (commit at launch != at hour start) \| fingerprint-only \| inconsistent (plan 5.1) |
| `code_changes_hash` |  | hash of config/code_changes.yaml used |
| `has_diagonal_boost` |  | the hour's code includes 35d49b6: diagonal covariance boosting of the IRI ensemble |
| `has_progressive_boost` |  | the hour's code includes ee9a706: altitude-tapered (progressive) diagonal boosting |
| `has_spline_style` |  | the hour's code includes 16ceafe: SPLINE parameterization style with optimized knots |
| `has_boost_nan_fix` |  | the hour's code includes c20856e: fix of NaN propagation from IRI2020 sentinel densities in the diagonal boost |

## Table `counts` (level L2, tier raw, version 1)

H2-H3: RO profiles and TEC rays assimilated in the hour (RO, IGS), and the RO set's composition

| Column | Unit | Description |
|---|---|---|
| `n_ro_profiles` |  | H2: RO profiles assimilated in the hour (accepted_ro_observations.nc) |
| `n_tec_ro` |  | H3: RO TEC rays assimilated |
| `n_tec_igs` |  | H3: ground (IGS) TEC rays assimilated (0 when none) |
| `n_tec` |  | H3: n_tec_ro + n_tec_igs |
| `n_igs_arcs` |  | IGS receiver-satellite arcs (0 when none) |
| `summary_consistent` |  | true if hourly_summary.csv n_ro_profiles and n_tec_rays agree with the files for every condition |
| `summary_message` |  | the disagreements, if any |
| `ro_by_occ_type` |  | JSON {occ_type: number of RO profiles} |
| `ro_by_rec_id` |  | JSON {rec_id: number of RO profiles} |
| `ro_by_obs_source` |  | JSON {obs_source: number of RO profiles} |
| `n_receivers` |  | distinct RO receivers (rec_id) |
| `max_receiver_share` |  | largest share of the RO profiles from one receiver |
| `max_receiver` |  | that receiver |

## Table `convergence` (level L3, tier raw, version 1)

S6: fraction of batches converged per style (from the style-comparison plot for existing runs)

| Column | Unit | Description |
|---|---|---|
| `condition` |  |  |
| `style` |  |  |
| `n_batches` |  | saved ensemble batches of the style |
| `converged_rate` |  | fraction of batches converged (one batch: 0 or 1) |
| `converged_rate_relative` |  | for several batches: rate relative to the best style (axis scale unknown) |
| `bar_height` |  | measured bar height as a fraction of the axes height (1/1.05 = the largest bar) |
| `n_bars` |  | bars found in the panel |
| `source` |  | plot (one batch) \| plot_relative (several batches) |
| `style_order` |  | mode_timing (slot order taken from mode_timing.csv) |

## Table `ray_geometry` (level L2, tier raw, version 1)

H5-H7 hour summaries: ROI path fraction, lowest tangent altitude, tangent check

Parameters: `geometry.los_num_segments` (default 200), `geometry.ray_endpoint_tol_km` (default 1e-06 km), `h5.profile_mean_cut` (default 0.9), `h6.tangent_thresholds_km` (default [100.0, 150.0, 200.0, 300.0] km), `h7.distance_thresholds_km` (default [250.0, 500.0, 1000.0] km), `h7.bin_km` (default 10.0 km), `bands.edges_km` (default [150.0, 450.0] km), `summary.percentiles` (default [10.0, 50.0, 90.0] %).

| Column | Unit | Description |
|---|---|---|
| `roi_path_fraction_ro_*` |  | H5 over all RO rays (n, min, p10, median, mean, p90, max) |
| `roi_path_fraction_all_*` |  | H5 over RO and IGS rays (n, min, p10, median, mean, p90, max); equal to _ro when no IGS |
| `roi_path_fraction_ro_full_share` |  | share of RO rays whose path below the LEO lies entirely in the ROI |
| `ro_profiles_mean_fraction_ge_cut_share` |  | share of RO profiles whose mean path fraction >= h5.profile_mean_cut |
| `lowest_tangent_alt_km_*` | km | H6 over the RO profiles (n, min, p10, median, mean, p90, max) |
| `n_profiles_tangent_le_<z>km` |  | RO profiles whose lowest tangent altitude <= z (h6.tangent_thresholds_km) |
| `tangent_check_max_abs_km` | km | max \|recomputed - saved tangent_alt_km\| over the RO rays |

### Detail table `ray_geometry_reference` (written by `ray_geometry`)

H7 hour summaries per reference point (ROI centre, validation stations in the ROI)

| Column | Unit | Description |
|---|---|---|
| `reference` |  | center or station code |
| `ref_lat` | deg |  |
| `ref_lon` | deg |  |
| `tangent_distance_km_*` | km | H7 D_o(q) over the RO profiles (n, min, p10, median, mean, p90, max); the min is the nearest profile |
| `n_profiles_within_<d>km` |  | RO profiles with D_o(q) <= d (h7.distance_thresholds_km) |
| `tangent_distance_F_km_*` | km | D^F_o(q): tangent points in the F band only (n, min, p10, median, mean, p90, max) |

### Detail table `ro_geometry` (written by `ray_geometry`)

H5-H6 per RO profile

| Column | Unit | Description |
|---|---|---|
| `obs_label` |  | RO profile label |
| `rec_id` |  |  |
| `occ_type` |  |  |
| `obs_source` |  |  |
| `n_rays` |  | assimilated rays |
| `roi_path_fraction_*` |  | H5 over the profile's rays (n, min, p10, median, mean, p90, max) |
| `lowest_tangent_alt_km` | km | H6 z_min over the assimilated rays |
| `tangent_check_max_abs_km` | km | max \|recomputed - saved tangent altitude\| of the profile |

### Detail table `ro_reference_distance` (written by `ray_geometry`)

H7 per RO profile and reference point

| Column | Unit | Description |
|---|---|---|
| `obs_label` |  | RO profile label |
| `reference` |  | center or station code |
| `tangent_distance_km` | km | D_o(q): closest great-circle distance of the profile's tangent points |
| `tangent_alt_at_min_km` | km | tangent altitude of the closest ray |
| `tangent_distance_F_km` | km | the same over rays with tangent altitude in the F band |
| `tecmax_tangent_distance_km` | km | distance of the product's TEC-maximum tangent point (extra_lat/lon_tecmax_tangent) |
| `min_distance_by_bin_km` |  | JSON {bin bottom km: min distance km} per h7.bin_km tangent-altitude bin (bins at multiples of h7.bin_km) |

### Detail table `igs_geometry` (written by `ray_geometry`)

H5 per IGS receiver-satellite arc

| Column | Unit | Description |
|---|---|---|
| `obs_label` |  | arc label |
| `rec_id` |  |  |
| `n_rays` |  |  |
| `roi_path_fraction_*` |  | H5 over the arc's rays (n, min, p10, median, mean, p90, max) |

## Table `context` (level L2, tier raw, version 1)

Context: F10.7, ap/Kp, IRI sampling ranges; per reference point solar time, zenith angle and prior spread

Parameters: `context.sza_day_max_deg` (default 85.0 deg), `context.sza_night_min_deg` (default 100.0 deg), `bands.edges_km` (default [150.0, 450.0] km), `coverage.eps_weight` (default 1e-09).

Validation data: isr, ionosonde.

| Column | Unit | Description |
|---|---|---|
| `window_mid_utc` | UTC | middle of the assimilation window |
| `f107` | sfu | daily F10.7 (apf107.dat of the run) |
| `f107_81` | sfu | 81-day mean F10.7 |
| `f107_365` | sfu | 365-day mean F10.7 |
| `Ap_daily` |  | daily Ap |
| `ap_3h` |  | 3-hourly ap of the interval containing the window middle |
| `kp_3h` |  | Kp equivalent of ap_3h (standard ap-Kp table, nearest lower step) |
| `<range>` |  | IRI sampling ranges (attributes of edp_samples.nc: hour, ap, f107, ig, rz) and nSample |

### Detail table `context_reference` (written by `context`)

Context per reference point (ROI centre, validation stations in the ROI)

| Column | Unit | Description |
|---|---|---|
| `reference` |  | center or station code |
| `ref_lat` | deg |  |
| `ref_lon` | deg |  |
| `solar_local_time_h` | h | local solar time at the window middle |
| `sza_deg` | deg | solar zenith angle at the window middle |
| `light_class` |  | day (SZA <= context.sza_day_max_deg), night (>= context.sza_night_min_deg) or terminator |
| `prior_log_std_F_median_dex` | dex | median over F-band levels of the std (over IRI samples) of log10 Ne |
| `prior_log_std_E_median_dex` | dex | the same over E-band levels |
| `prior_NmF2_median` | m-3 | median over samples of the F-band maximum |
| `prior_log_NmF2_std_dex` | dex | std over samples of log10 of the F-band maximum |
| `prior_hmF2_median_km` | km | median over samples of the height of the F-band maximum |
| `message` |  |  |

## Table `coverage` (level L2, tier raw, version 1)

H4-H4c: coverage of the ROI-centre and validation-station columns, overall and per band

Parameters: `operator.num_segments` (default 1000), `coverage.eps_weight` (default 1e-09), `coverage.eps_path_m` (default 0.001 m), `bands.edges_km` (default [150.0, 450.0] km).

Validation data: isr, ionosonde.

| Column | Unit | Description |
|---|---|---|
| `reference` |  | center (H4) or a validation station code inside the ROI (H4b) |
| `obs_set` |  | ro (RO rays) or all (RO and IGS rays) |
| `ref_lat` | deg |  |
| `ref_lon` | deg |  |
| `n_vertices` |  | \|V_p\|: vertices carrying interpolation weight (1 vertex, 2 edge, 3 triangle interior) |
| `n_entries` |  | \|N_p\| = K \|V_p\| |
| `coverage_pct` | % | H4/H4b: share of the column's grid entries crossed by at least one ray |
| `weighted_coverage_pct` | % | H4c: share of the column's interpolation weight on observed entries |
| `coverage_<band>_pct` | % | H4a: coverage restricted to the band (E, F, topside; bands.edges_km) |
| `weighted_coverage_<band>_pct` | % | H4c per band |
| `message` |  | e.g. reference outside the mesh |

### Detail table `coverage_levels` (written by `coverage`)

H4 per-level counts (re-aggregation of bands without staging)

| Column | Unit | Description |
|---|---|---|
| `reference` |  |  |
| `obs_set` |  |  |
| `level` |  | 0-based model level k |
| `alt_km` | km | h_k |
| `n_entries` |  | \|N_{p,k}\| |
| `n_observed` |  | \|N_{p,k} ∩ N_obs\| |
| `weight_total` |  | sum of g_v(p) over N_{p,k} |
| `weight_observed` |  | the same over observed entries |

## Table `hour_rank` (level L2, tier raw, version 2)

H9-H9b: effective rank and DFS of the noise-scaled observation operator (whole grid, centre and station regions and columns; conditional and marginal)

Parameters: `operator.num_segments` (default 1000), `rank.thresholds` (default [1.0]), `rank.center_radii_km` (default [0.0, 250.0, 500.0, 1000.0] km), `rank.spectrum_rel_floor` (default 1e-07), `rank.noise_model` (default run), `rank.noise_sigma_ref_tecu` (default None TECU), `rank.noise_path_ref_km` (default 4000.0 km), `rank.noise_path_exponent` (default 1.0), `rank.noise_sigma_min_tecu` (default 0.5 TECU), `rank.noise_top_alt_km` (default None km), `rank.marginal_max_rows` (default 12000).

Validation data: isr, ionosonde.

| Column | Unit | Description |
|---|---|---|
| `region` |  | roi (whole grid, H9), center (H9a) or a validation station code (H9b) |
| `radius_km` | km | region radius R_c (empty for roi); 0 = the single column at the nearest mesh vertex |
| `method` |  | conditional (state outside the region known) or marginal (integrated out with its prior spread) |
| `obs_set` |  | ro or all |
| `n_rows` |  | n_J, rays of the set |
| `n_rows_nonzero` |  | rays crossing the region |
| `n_cols` |  | \|A\|, grid entries of the region (K x vertices) |
| `n_cols_active` |  | entries with nonzero prior spread |
| `n_vertices` |  | \|V_A\|, mesh vertices of the region |
| `vertex_offset_km` | km | column regions: distance from the point to the column's vertex |
| `disk_in_mesh_frac` |  | share of the region's disk area inside the mesh (column: 1 if the point is inside) |
| `noise_model` |  | rank.noise_model used: run \| constant \| path_length |
| `sigma_tecu` | TECU | median observation error sigma_j over the set's rays |
| `sigma_min_tecu` | TECU | smallest sigma_j |
| `sigma_max_tecu` | TECU | largest sigma_j |
| `sigma_source` |  | where sigma_j came from: run config \| registry \| folder name \| path_length (...) \| unknown |
| `sv1_tecu` | TECU | conditional, one sigma for all rays: largest singular value of H_J S |
| `sv1` |  | largest noise-scaled singular value |
| `rank_ge_<t>` |  | number of noise-scaled singular values >= t (rank.thresholds) |
| `dfs` |  | degrees of freedom for signal, sum s^2/(1+s^2) |
| `n_sv_stored` |  | singular values stored (>= rank.spectrum_rel_floor x sv1) |
| `n_sv_below_floor` |  | singular values below the floor (not resolved, not stored) |
| `message` |  |  |

### Detail table `hour_spectrum` (written by `hour_rank`)

H9 spectra: noise-scaled singular values per region and method

| Column | Unit | Description |
|---|---|---|
| `region` |  |  |
| `radius_km` | km |  |
| `method` |  |  |
| `obs_set` |  |  |
| `singular_values` |  | descending noise-scaled s_i >= the floor (empty when sigma is unknown) |
| `singular_values_tecu` | TECU | conditional with one sigma for all rays (or sigma unknown): singular values of H_J S; else empty |

## Table `s11` (level L3, tier raw, version 1)

S11: best representation of each station reference profile within the style (R, R_u, excess error)

Parameters: `s11.r_max_dex` (default 0.1 dex), `s11.max_iter` (default 50), `s11.rtol` (default 1e-06), `bands.edges_km` (default [150.0, 450.0] km), `edp.isr_max_dt_min` (default 30.0 min), `edp.iono_bottomside_only` (default True), `isr.fill_interior_policy` (default drop_all), `isr.rel_sigma_floor` (default 0.05), `peaks.e_top_km` (default 150.0 km), `peaks.f_top_km` (default 450.0 km), `validation.iono_match_max_dt_min` (default 30.0 min), `validation.isr_calibration_mode` (default per_period), `validation.period_gap_days` (default 7.0 day).

Validation data: isr, ionosonde.

| Column | Unit | Description |
|---|---|---|
| `condition` |  |  |
| `style` |  |  |
| `batch_index` |  |  |
| `station` |  |  |
| `reference` |  | isr \| isr_cal \| iono |
| `local_style` |  | fit restricted to the station triangle |
| `n_params` |  | fitted coefficients |
| `n_gates` |  |  |
| `R_dex` | dex | rms log10 misfit of the best fit (equal weights) |
| `R_<band>_dex` | dex | the same restricted to the band |
| `R_u_chi` |  | uncertainty-weighted best fit: rms of (misfit / u_g), ISR references |
| `start` |  | start that gave the best fit: prior \| analysis |
| `rmse_log_a` | dex | S7 analysis rmse_log on the same gates (from the Tier R product when present) |
| `excess_error_dex` | dex | rmse_log_a - R |
| `representable` |  | R <= s11.r_max_dex |
| `nfev` |  | function evaluations |
| `message` |  |  |

## Table `s11b` (level L3, tier raw, version 2) — on demand: run only when named in `--extractors`

S11b (on demand): best robust TEC fit, per-profile misfit, ro_inconsistent flags

Parameters: `operator.num_segments` (default 1000), `s11b.huber_k` (default 2.0), `s11b.z_max` (default 3.5), `s11b.rms_min` (default 1.0), `s11b.max_iter` (default 20), `bands.edges_km` (default [150.0, 450.0] km), `peaks.e_bottom_km` (default 90.0 km).

| Column | Unit | Description |
|---|---|---|
| `condition` |  |  |
| `style` |  |  |
| `sigma_tecu` | TECU |  |
| `sigma_source` |  |  |
| `bestfit_rmse_{ro,igs}` | TECU | best-fit (Huber) TEC RMSE |
| `bestfit_rmse_ro_<band>` | TECU | by tangent band E/F/topside |
| `bestfit_rmse_ls_ro` | TECU | least-squares best fit |
| `chi2_per_obs` |  | mean squared normalised residual (Huber fit) |
| `analysis_rmse_ro` | TECU | final analysis TEC RMSE (Tier R Y_final, else mean state) |
| `analysis_to_bestfit` |  | analysis_rmse_ro / bestfit_rmse_ro |
| `n_inconsistent` |  | flagged RO profiles |
| `n_iter` |  |  |
| `message` |  |  |

### Detail table `s11b_profiles` (written by `s11b`)

S11b per RO profile

| Column | Unit | Description |
|---|---|---|
| `condition` |  |  |
| `style` |  |  |
| `obs_label` |  |  |
| `rec_id` |  |  |
| `prn_id` |  |  |
| `occ_type` |  |  |
| `n_rays` |  |  |
| `rms_resid` |  | RMS of normalised residuals at the best fit |
| `mean_resid` |  | their mean (bias) |
| `z` |  | robust z-score of rms_resid |
| `ro_inconsistent` |  | z > s11b.z_max and rms_resid > s11b.rms_min |

## Table `reductions` (level L3, tier R, version 4)

Tier R products per condition and style (postproc/reductions/*.nc): source, size, checks

Parameters: `operator.num_segments` (default 1000), `bands.edges_km` (default [150.0, 450.0] km), `reductions.quantiles` (default [5.0, 50.0, 95.0] %), `s13.extreme_ne` (default 2000000000000.0 m-3), `s13.waviness_prominence` (default 0.1 dex), `s13.members` (default 200), `s13.skip_bottom_level` (default True).

Validation data: isr, ionosonde.

| Column | Unit | Description |
|---|---|---|
| `condition` |  | boosted or no_boost |
| `style` |  | parameterization style |
| `source` |  | raw (decoded ensembles) \| npz (extract_run_diagnostics.py extract) |
| `n_batches` |  | assimilation batches of the hour |
| `n_rays` |  | rays in the product |
| `references` |  | JSON list of the reference points (centre, stations) |
| `file` |  | postproc/ path of the product |
| `sha256` |  | checksum of the product file |
| `bytes` |  | size of the product file |
| `mirrored` |  | true if copied to the database's reductions/ mirror |
| `qc_dual_isr_max_rel` |  | max relative difference of the final-analysis ISR error vs dual_isr_errors.csv |
| `qc_npz` |  | JSON {variable: max relative difference} raw vs npz product, where both exist |
| `unavailable` |  | JSON list of the products the source could not provide |

### Detail table `postproc_files` (written by `reductions`)

Files written to postproc/ (for the 'to archive' list)

| Column | Unit | Description |
|---|---|---|
| `path` |  | path below postproc/ |
| `sha256` |  |  |
| `bytes` |  |  |

## Table `ensemble_info` (level L3, tier M, version 1)

S1: state dimension, ensemble size, number of batches

| Column | Unit | Description |
|---|---|---|
| `condition` |  |  |
| `style` |  |  |
| `n_state` |  | dimension of the style's state vector (missing for npz-based products) |
| `n_members` |  | ensemble size (missing for npz-based products) |
| `n_batches` |  | assimilation batches in the hour |
| `source` |  | source of the Tier R product: raw \| npz |

## Table `tec_stats` (level L3, tier M, version 1)

S2-S5: TEC residual summaries, pooled RMSE/bias/relative errors by tangent-altitude region

Parameters: `bands.edges_km` (default [150.0, 450.0] km), `peaks.e_bottom_km` (default 90.0 km), `tec.rel_floor_tecu` (default 1.0 TECU), `summary.percentiles` (default [10.0, 50.0, 90.0] %).

| Column | Unit | Description |
|---|---|---|
| `condition` |  |  |
| `style` |  |  |
| `source` |  | raw \| npz |
| `n_batches` |  |  |
| `prediction` |  | own_batch (Y_f/Y_a) \| prior_final (npz: Y_prior/Y_final) |
| `resid_{f,a}_*` | TECU | S2/S3 summary of d over the RO rays (n, min, p10, median, mean, p90, max) |
| `{n,rmse,bias}_{f,a}_<region>` | TECU | S4 pooled over the RO rays of the region (E, F, total) |
| `rmse_ratio_<region>` |  | rmse_a / rmse_f |
| `relrmse_{f,a}_<region>` | % | S5 relative RMSE (absolute-TEC rays with y >= tec.rel_floor_tecu) |
| `relbias_{f,a}_<region>` | % | S5 relative bias |
| `nrmse_{f,a}_<region>` | % | S5 normalised RMSE: 100 rmse / rms(y) |
| `n_below_floor_<region>` |  | rays excluded from relrmse by the floor |
| `spread_{f,a}_median` | TECU | median ensemble spread of the predicted TEC (raw products only) |
| `{n,rmse,bias}_{f,a}_igs` | TECU | IGS rays, pooled (total only) |
| `ro_profile_rmse_{f,a}_total_*` | TECU | summary over RO profiles of the per-profile total RMSE |

### Detail table `ro_tec_stats` (written by `tec_stats`)

S4/S5 per RO profile and region

| Column | Unit | Description |
|---|---|---|
| `condition` |  |  |
| `style` |  |  |
| `obs_label` |  |  |
| `region` |  | E, F, total |
| `n` |  | rays |
| `rmse_f` | TECU |  |
| `rmse_a` | TECU |  |
| `bias_f` | TECU |  |
| `bias_a` | TECU |  |
| `relrmse_f` | % |  |
| `relrmse_a` | % |  |
| `nrmse_f` | % |  |
| `nrmse_a` | % |  |
| `n_below_floor` |  |  |

## Table `edp_stats` (level L3, tier M, version 2)

S7/S7u/S8: EDP errors vs ISR, calibrated ISR and ionosonde, per band (batch-reduced)

Parameters: `bands.edges_km` (default [150.0, 450.0] km), `peaks.e_top_km` (default 150.0 km), `peaks.f_top_km` (default 450.0 km), `edp.isr_max_dt_min` (default 30.0 min), `edp.iono_bottomside_only` (default True), `edp.gate_weighting` (default none), `summary.batch_reduce` (default mean), `isr.reliable_rel_sigma` (default 0.3), `isr.rel_sigma_floor` (default 0.05), `isr.fill_interior_policy` (default drop_all), `validation.iono_match_max_dt_min` (default 30.0 min), `validation.isr_calibration_mode` (default per_period), `validation.period_gap_days` (default 7.0 day).

Validation data: isr, ionosonde.

| Column | Unit | Description |
|---|---|---|
| `condition` |  |  |
| `style` |  |  |
| `station` |  | validation station code |
| `reference` |  | isr \| isr_cal \| iono |
| `band` |  | all, E, F, topside |
| `source` |  | raw \| npz (Tier R source) |
| `n_batches_used` |  | batches with a matched reference profile |
| `n` |  | gates (mean over batches) |
| `<measure>_f` |  | forecast: bias_log, rmse_log (dex), rmse_lin (m-3), relrmse (%), chi_log, frac_within_2u, rmse_log_reliable (ISR only), shape_bias, shape_rmse, shape_rmse_log (S8) |
| `<measure>_a` |  | analysis: bias_log, rmse_log (dex), rmse_lin (m-3), relrmse (%), chi_log, frac_within_2u, rmse_log_reliable (ISR only), shape_bias, shape_rmse, shape_rmse_log (S8) |
| `d_<measure>` |  | analysis minus forecast |
| `rmse_log_ratio` |  | rmse_log_a / rmse_log_f |

### Detail table `edp_stats_batch` (written by `edp_stats`)

S7/S7u/S8 per batch

| Column | Unit | Description |
|---|---|---|
| `condition` |  |  |
| `style` |  |  |
| `station` |  | validation station code |
| `reference` |  | isr \| isr_cal \| iono |
| `band` |  | all, E, F, topside |
| `source` |  | raw \| npz (Tier R source) |
| `batch_index` |  |  |
| `ref_time` | UTC | time of the reference profile |
| `ref_dt_min` | min | \|reference time - batch midpoint\| |
| `calibration_factor` |  | c applied (isr_cal) |
| `n` |  | gates |
| `<measure>_f` |  | forecast: bias_log, rmse_log (dex), rmse_lin (m-3), relrmse (%), chi_log, frac_within_2u, rmse_log_reliable (ISR only), shape_bias, shape_rmse, shape_rmse_log (S8) |
| `<measure>_a` |  | analysis: bias_log, rmse_log (dex), rmse_lin (m-3), relrmse (%), chi_log, frac_within_2u, rmse_log_reliable (ISR only), shape_bias, shape_rmse, shape_rmse_log (S8) |

## Table `peaks` (level L3, tier M, version 2)

S9: NmF2, hmF2, NmE, hmE of forecast, analysis and references (ISR, calibrated ISR, ionosonde), errors

Parameters: `peaks.e_bottom_km` (default 90.0 km), `peaks.e_top_km` (default 150.0 km), `peaks.f_top_km` (default 450.0 km), `peaks.e_valley_top_km` (default 200.0 km), `peaks.e_min_prominence_dex` (default 0.05 dex), `edp.isr_max_dt_min` (default 30.0 min), `edp.iono_bottomside_only` (default True), `isr.fill_interior_policy` (default drop_all), `isr.rel_sigma_floor` (default 0.05), `validation.iono_match_max_dt_min` (default 30.0 min), `validation.isr_calibration_mode` (default per_period), `validation.period_gap_days` (default 7.0 day).

Validation data: isr, ionosonde.

| Column | Unit | Description |
|---|---|---|
| `condition` |  |  |
| `style` |  |  |
| `batch_index` |  |  |
| `station` |  |  |
| `reference` |  | isr \| isr_cal \| iono |
| `ref_time` | UTC |  |
| `ref_dt_min` | min |  |
| `source` |  | raw \| npz |
| `NmF2_obs` | m-3 / km / - | S9 NmF2 of the reference profile |
| `NmF2_f` | m-3 / km / - | S9 NmF2 of the forecast mean on the reference gates |
| `NmF2_a` | m-3 / km / - | S9 NmF2 of the analysis mean on the reference gates |
| `hmF2_obs` | m-3 / km / - | S9 hmF2 of the reference profile |
| `hmF2_f` | m-3 / km / - | S9 hmF2 of the forecast mean on the reference gates |
| `hmF2_a` | m-3 / km / - | S9 hmF2 of the analysis mean on the reference gates |
| `f_peak_type_obs` | m-3 / km / - | S9 f_peak_type of the reference profile |
| `f_peak_type_f` | m-3 / km / - | S9 f_peak_type of the forecast mean on the reference gates |
| `f_peak_type_a` | m-3 / km / - | S9 f_peak_type of the analysis mean on the reference gates |
| `NmE_obs` | m-3 / km / - | S9 NmE of the reference profile |
| `NmE_f` | m-3 / km / - | S9 NmE of the forecast mean on the reference gates |
| `NmE_a` | m-3 / km / - | S9 NmE of the analysis mean on the reference gates |
| `hmE_obs` | m-3 / km / - | S9 hmE of the reference profile |
| `hmE_f` | m-3 / km / - | S9 hmE of the forecast mean on the reference gates |
| `hmE_a` | m-3 / km / - | S9 hmE of the analysis mean on the reference gates |
| `e_peak_type_obs` | m-3 / km / - | S9 e_peak_type of the reference profile |
| `e_peak_type_f` | m-3 / km / - | S9 e_peak_type of the forecast mean on the reference gates |
| `e_peak_type_a` | m-3 / km / - | S9 e_peak_type of the analysis mean on the reference gates |
| `e_prominence_dex_obs` | m-3 / km / - | S9 e_prominence_dex of the reference profile |
| `e_prominence_dex_f` | m-3 / km / - | S9 e_prominence_dex of the forecast mean on the reference gates |
| `e_prominence_dex_a` | m-3 / km / - | S9 e_prominence_dex of the analysis mean on the reference gates |
| `dhmF2_f` | km / dex / % | error vs the reference |
| `dhmF2_a` | km / dex / % | error vs the reference |
| `dlogNmF2_f` | km / dex / % | error vs the reference |
| `dlogNmF2_a` | km / dex / % | error vs the reference |
| `relNmF2_f` | km / dex / % | error vs the reference |
| `relNmF2_a` | km / dex / % | error vs the reference |
| `dhmE_f` | km / dex / % | error vs the reference |
| `dhmE_a` | km / dex / % | error vs the reference |
| `dlogNmE_f` | km / dex / % | error vs the reference |
| `dlogNmE_a` | km / dex / % | error vs the reference |
| `relNmE_f` | km / dex / % | error vs the reference |
| `relNmE_a` | km / dex / % | error vs the reference |
| `e_type_match_{f,a}` |  | e_peak_type of model and reference agree |

### Detail table `peaks_grid` (written by `peaks`)

S9 grid peaks: model profiles on the model heights at each reference point

| Column | Unit | Description |
|---|---|---|
| `condition` |  |  |
| `style` |  |  |
| `batch_index` |  |  |
| `reference` |  | center or station code |
| `NmF2_f` |  |  |
| `NmF2_a` |  |  |
| `hmF2_f` |  |  |
| `hmF2_a` |  |  |
| `f_peak_type_f` |  |  |
| `f_peak_type_a` |  |  |
| `NmE_f` |  |  |
| `NmE_a` |  |  |
| `hmE_f` |  |  |
| `hmE_a` |  |  |
| `e_peak_type_f` |  |  |
| `e_peak_type_a` |  |  |
| `e_prominence_dex_f` |  |  |
| `e_prominence_dex_a` |  |  |

## Table `s10` (level L3, tier M, version 1)

S10: impact attribution of RO profiles at the stations (per batch and station)

Parameters: `s10.dominance_share` (default 0.5), `s10.closure_max` (default 0.2), `s10.align_threshold` (default 0.3), `edp.isr_max_dt_min` (default 30.0 min), `edp.iono_bottomside_only` (default True), `isr.fill_interior_policy` (default drop_all), `isr.rel_sigma_floor` (default 0.05), `peaks.e_top_km` (default 150.0 km), `peaks.f_top_km` (default 450.0 km), `validation.iono_match_max_dt_min` (default 30.0 min), `validation.isr_calibration_mode` (default per_period), `validation.period_gap_days` (default 7.0 day).

Validation data: isr, ionosonde.

| Column | Unit | Description |
|---|---|---|
| `condition` |  |  |
| `style` |  |  |
| `batch_index` |  |  |
| `station` |  |  |
| `n_entries` |  | entries with an impact profile |
| `top1_share` |  |  |
| `top3_share` |  |  |
| `dominated` |  | top1_share > s10.dominance_share |
| `cancellation` |  | 1 - \|sum I\| / sum \|I\| |
| `conflict_share` |  | share of influence opposing the net change |
| `closure` |  | \|sum I - delta\| / \|delta\| (delta = analysis - forecast at the station) |
| `s10_reliable` |  | closure <= s10.closure_max |
| `n_toward_<r>` |  | entries with align_<r> > s10.align_threshold (r = isr, isr_cal, iono) |
| `n_away_<r>` |  | entries with align_<r> < -s10.align_threshold |
| `net_align_<r>` |  | cos(sum I, d_r) on the reference's coverage |

### Detail table `s10_entries` (written by `s10`)

S10 per RO/IGS entry

| Column | Unit | Description |
|---|---|---|
| `condition` |  |  |
| `style` |  |  |
| `batch_index` |  |  |
| `station` |  |  |
| `entry` |  | entry label |
| `impact_total` | m-3 | sum_k \|I(h_k)\| |
| `impact_share` |  |  |
| `align_net` |  | cos(I, sum I) |
| `align_<r>` |  | cos(I, d_r) on M_r |
| `proj_<r>` | m-3 | <I, d_r> / \|d_r\| on M_r |

## Table `s12` (level L3, tier M, version 1)

S12: model errors relative to the ISR-ionosonde disagreement; spread ratio and ensemble coverage

Parameters: `bands.edges_km` (default [150.0, 450.0] km), `edp.isr_max_dt_min` (default 30.0 min), `edp.iono_bottomside_only` (default True), `isr.fill_interior_policy` (default drop_all), `isr.rel_sigma_floor` (default 0.05), `peaks.e_top_km` (default 150.0 km), `peaks.f_top_km` (default 450.0 km), `validation.iono_match_max_dt_min` (default 30.0 min), `validation.isr_calibration_mode` (default per_period), `validation.period_gap_days` (default 7.0 day).

Validation data: isr, ionosonde.

| Column | Unit | Description |
|---|---|---|
| `condition` |  |  |
| `style` |  |  |
| `batch_index` |  |  |
| `station` |  |  |
| `band` |  | all, E, F, topside |
| `isr_star` |  | isr_cal or isr |
| `n_common` |  | model heights in both references' coverage |
| `ref_disagreement` | dex | Delta_ref = rms(D) on the common coverage |
| `resolvability_{f,a}_{isr,iono}` |  | Q = rms(e) / Delta_ref on the common coverage |
| `ref_agreement_of_change` |  | both_improved \| both_worse \| mixed (rms(e_a) - rms(e_f) for isr* and iono) |
| `change_resolvable` |  | \|rms(e_a) - rms(e_f)\| > Delta_ref for both references |
| `spread_ratio_{f,a}_{isr,iono}` |  | rms(e) / sqrt(mean(s^2 + u^2)) on the reference's coverage |
| `coverage90_{f,a}_{isr,iono}` |  | share of heights where the reference is inside the ensemble 5-95 % range |
| `u_iono_dex` | dex | ionosonde uncertainty used |
| `u_iono_floor` |  |  |
| `single_reference` |  | only one reference matched (no Delta_ref, Q, agreement) |

## Table `s13` (level L3, tier M, version 2)

S13: non-finite, non-positive and extreme densities, wavy columns, physical_ok (whole grid, centre)

Parameters: `s13.wavy_peaks` (default 3), `s13.centre_radius_km` (default 500.0 km), `s13.wavy_ok_frac` (default 0.01), `s13.skip_bottom_level` (default True).

| Column | Unit | Description |
|---|---|---|
| `condition` |  |  |
| `style` |  |  |
| `field` |  | f (prior) or a (final analysis) |
| `domain` |  | grid or centre |
| `n_columns` |  |  |
| `nonfinite_frac` |  | share of member values not finite |
| `nonpositive_mean_frac` |  | share of mean values <= 0 (above the bottom level when s13.skip_bottom_level) |
| `nonpositive_member_frac` |  |  |
| `extreme_mean_frac` |  | share of mean values > s13.extreme_ne (Tier R attribute) |
| `extreme_member_frac` |  |  |
| `max_mean` | m-3 |  |
| `p999_member` | m-3 | largest per-column 99.9th percentile of the member values |
| `wavy_mean_frac` |  | share of mean columns with >= s13.wavy_peaks log10 peaks |
| `wavy_member_frac` |  | the same over sampled member columns |
| `physical_ok` |  | centre domain: no non-finite, non-positive or extreme mean values and wavy share < s13.wavy_ok_frac |

## Validation-level tables (version 2)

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
| `u_isr_ms_full` | dex2 | mean squared ISR log uncertainty u_g^2 on those gates (for u_iono, S12) |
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
| `u_iono_dex` | dex | S12 ionosonde log uncertainty: sqrt(max(0, mean D^2 - mean u_isr^2)), floor 0.05 |
| `u_iono_floor` |  | true when the floor was used |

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
| `operator.num_segments` | 1000 |  | yes | segments per ray in the observation operator (EDPSamples.get_observation_operator; the assimilation's default) |
| `coverage.eps_weight` | 1e-09 |  | yes | epsilon_F, barycentric weights at or below this are round-off (H4-H4c) |
| `coverage.eps_path_m` | 0.001 | m | yes | epsilon_H, a grid entry counts as observed when the accumulated path length of the rays exceeds this (H4-H4c) |
| `geometry.los_num_segments` | 200 |  | yes | points per ray for the ROI path fraction (H5; as los_within_roi) |
| `geometry.ray_endpoint_tol_km` | 1e-06 | km | yes | tolerance on the receiver altitude test at the ray end point (H5) |
| `h5.profile_mean_cut` | 0.9 |  | no | hour summary - share of RO profiles whose mean ROI path fraction is at least this |
| `h6.tangent_thresholds_km` | [100.0, 150.0, 200.0, 300.0] | km | no | hour summary - number of RO profiles whose lowest tangent altitude is at or below each threshold |
| `h7.distance_thresholds_km` | [250.0, 500.0, 1000.0] | km | no | hour summary - number of RO profiles whose closest tangent point is within each distance of a reference point |
| `h7.bin_km` | 10.0 | km | yes | altitude bins (from the lowest model height) of the per-profile minimum tangent distance, for band re-aggregation |
| `summary.percentiles` | [10.0, 50.0, 90.0] | % | no | percentiles of the hour summaries (the 50th is named median) |
| `rank.thresholds` | [1.0] |  | no | H9 - a pattern counts when its noise-scaled singular value is at least this |
| `rank.center_radii_km` | [0.0, 250.0, 500.0, 1000.0] | km | yes | H9a/H9b - radii of the regions around the ROI centre and each validation station; 0 = the single column (all heights) at the mesh vertex nearest the point |
| `rank.spectrum_rel_floor` | 1e-07 |  | yes | H9 - singular values below this fraction of the largest are not resolved and not stored (counted) |
| `rank.noise_model` | run |  | yes | H9 - observation error sigma_j per ray. run = as the run's assimilation built R (its *_config.json - flat obs_sigma, altitude profile, receiver table; runs without one use the registry sigma); constant = the registry's single sigma; path_length = sigma_ref (L_j / rank.noise_path_ref_km)^rank.noise_path_exponent, at least rank.noise_sigma_min_tecu, L_j the path length below rank.noise_top_alt_km |
| `rank.noise_sigma_ref_tecu` | None | TECU | yes | H9 path_length model - sigma at the reference path length; null = the run's single sigma (registry, else folder name) |
| `rank.noise_path_ref_km` | 4000.0 | km | yes | H9 path_length model - reference path length L_ref (an RO ray from a 550 km LEO has about 4,900 km below the LEO with a 100 km tangent point, 3,700 km with 300 km) |
| `rank.noise_path_exponent` | 1.0 |  | yes | H9 path_length model - exponent p of (L_j / L_ref) |
| `rank.noise_sigma_min_tecu` | 0.5 | TECU | yes | H9 path_length model - lower bound of sigma_j (rays with little or no path below the top height) |
| `rank.noise_top_alt_km` | None | km | yes | H9 path_length model - top height of the path length (spherical Earth); null = each ray's receiver height (RO, below the LEO), the hour's median RO receiver height for ground receivers |
| `rank.marginal_max_rows` | 12000 |  | yes | H9 marginal - largest ray count for which the dense n_J x n_J Cholesky factor (8 n_J^2 bytes) is formed; above it the marginal values are left empty with a message |
| `context.sza_day_max_deg` | 85.0 | deg | no | context - day when the solar zenith angle is at most this |
| `context.sza_night_min_deg` | 100.0 | deg | no | context - night when the solar zenith angle is at least this (terminator in between) |
| `h1.launch_gap_min` | 60.0 | min | no | H1 - an hour starting more than this after all earlier hours of the run ended begins a new launch (driver process) |
| `reductions.quantiles` | [5.0, 50.0, 95.0] | % | yes | Tier R - ensemble quantiles stored for the profiles at each reference point |
| `peaks.e_min_prominence_dex` | 0.05 | dex | no | S9 - minimum prominence of a local maximum in the E range above the valley (up to peaks.e_valley_top_km) to count as an E layer |
| `edp.isr_max_dt_min` | 30.0 | min | no | S7-S9 - maximum time difference between a batch midpoint and the matched reference profile |
| `edp.iono_bottomside_only` | True |  | no | S7-S9 - use only ionosonde gates at or below the profile's hmF2 |
| `edp.gate_weighting` | none |  | no | S7 - gate weighting (none = equal weights) |
| `summary.batch_reduce` | mean |  | no | S7/S8 L3 scalars from per-batch values: mean or last |
| `isr.reliable_rel_sigma` | 0.3 |  | no | S7u - gates with 0 < sigma/Ne <= this are reliable (rmse_log_reliable) |
| `tec.rel_floor_tecu` | 1.0 | TECU | no | S5 - rays with measured TEC below this are excluded from the relative error |
| `s13.extreme_ne` | 2000000000000.0 | m-3 | yes | S13 - densities above this are extreme (tightened from 5e12 of the earlier scoring code) |
| `s13.waviness_prominence` | 0.1 | dex | yes | S13 - minimum prominence of a log10-density peak along a column |
| `s13.members` | 200 |  | yes | S13 - members sampled (fixed seed) for the member waviness |
| `s13.skip_bottom_level` | True |  | yes | S13 - leave the bottom model level out of the non-positive test (some bases are 0 there by construction) |
| `s13.wavy_peaks` | 3 |  | no | S13 - a column with at least this many peaks is wavy |
| `s13.centre_radius_km` | 500.0 | km | no | S13 - radius of the centre domain |
| `s13.wavy_ok_frac` | 0.01 |  | no | S13 - physical_ok needs a wavy share of mean columns below this (centre domain) |
| `s10.dominance_share` | 0.5 |  | no | S10 - dominated when the largest impact share exceeds this |
| `s10.closure_max` | 0.2 |  | no | S10 - per-profile numbers reliable when the closure error is at most this |
| `s10.align_threshold` | 0.3 |  | no | S10 - profiles with align > this count towards, < -this away from a reference |
| `s11.r_max_dex` | 0.1 | dex | no | S11 - representability flag when the best fit still misses by more than this |
| `s11.max_iter` | 50 |  | yes | S11 - iteration limit of the representation fit |
| `s11.rtol` | 1e-06 |  | yes | S11 - relative tolerance of the representation fit |
| `s11b.huber_k` | 2.0 |  | yes | S11b - Huber threshold (in observation-error units) |
| `s11b.z_max` | 3.5 |  | no | S11b - a profile is ro_inconsistent when its robust z-score exceeds this |
| `s11b.rms_min` | 1.0 |  | no | S11b - a profile is flagged only when its RMS normalised residual also exceeds this (observation-error units) |
| `s11b.max_iter` | 20 |  | yes | S11b - outer (Gauss-Newton / IRLS) iterations |
