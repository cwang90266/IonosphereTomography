#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
``CycleConfig`` (Assimilation_Cycle_Integration_Plan.md Section 4.1):
everything needed to reproduce one assimilation cycle -- time window, ROI,
grid, style, batching, observation sources, precomputed-file paths, and
the OSSE toggle.

Design note not spelled out in the plan doc: ``IRI_Sample_Inputs`` has two
ensemble-generation methods, ``quantileSamples`` (spread specified via
range parameters, ensemble size an emergent combinatorial product -- no
direct size control) and ``randomSamples`` (spread via the same range
parameters, but ``nSample`` picks the ensemble size directly). Since the
plan's ``n_ensemble`` field implies direct control, ``iri_selection.py``
uses ``randomSamples``, not ``quantileSamples`` -- flagged here since nothing
in the plan doc named this choice explicitly.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np

ObsSource = Literal["RO", "IGS", "both"]
RoMissionSource = Literal["piq", "cosmic2", "both"]
_EARTH_RADIUS_KM = 6371.0


def git_provenance() -> dict:
    """``git_commit`` (full SHA)/``git_branch``/``git_dirty``/
    ``git_diff_hash`` for the repo containing this file -- an unambiguous
    code-version reference for a run's saved config record (per
    ``Documentation/Run_Evaluation_Database_Plan.md`` Section 12), not a
    ``CycleConfig`` field itself (it isn't something a caller configures,
    just metadata captured at run time -- see ``CycleConfig.to_json``'s
    ``extra`` argument and ``package_run.py``).

    ``git_dirty`` is True whenever `git status --porcelain` reports
    anything at all (modified, staged, *or* untracked files) -- a
    conservative definition, since an untracked new module could still
    affect behavior. ``git_diff_hash`` is a sha256 of `git diff HEAD`'s
    output (staged + unstaged changes to tracked files), set only when
    dirty; it stays ``None`` if the only dirtiness is untracked files,
    since `git diff` doesn't see those -- a best-effort fingerprint, not
    a full content hash of the working tree.

    Best-effort throughout: if git itself is unavailable or this isn't a
    git checkout, every field is ``None`` rather than raising -- a run
    should never fail just because provenance couldn't be captured."""
    repo_root = Path(__file__).resolve().parent.parent

    def _git(*args: str) -> str | None:
        try:
            result = subprocess.run(
                ["git", *args], cwd=repo_root, capture_output=True, text=True, timeout=10,
            )
        except Exception:
            return None
        return result.stdout.strip() if result.returncode == 0 else None

    commit = _git("rev-parse", "HEAD")
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    status = _git("status", "--porcelain")
    dirty = bool(status) if status is not None else None

    diff_hash = None
    if dirty:
        diff = _git("diff", "HEAD")
        if diff:
            diff_hash = hashlib.sha256(diff.encode("utf-8")).hexdigest()

    return {
        "git_commit": commit,
        "git_branch": branch,
        "git_dirty": dirty,
        "git_diff_hash": diff_hash,
    }


def _json_safe(value):
    """Recursively convert a ``CycleConfig`` field value into something
    ``json.dump`` can serialize on its own (``Path`` -> ``str``,
    ``np.ndarray`` -> ``list``), leaving every other value untouched."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _validate_altitude_profile(value, name: str) -> float | np.ndarray:
    """Validate a ``CycleConfig`` field that may be given as either a flat
    scalar (unchanged behavior) or a per-altitude-level 1-D array
    (2026-12-09 generalization of ``obs_sigma``/
    ``diagonal_boost_vertical_scale_km``/
    ``diagonal_boost_horizontal_scale_km`` from flat scalars to
    altitude-dependent profiles).

    Deliberately does *not* force-broadcast a scalar into a full array,
    and does *not* check an array's length against ``altitude_grid``:
    the grid that actually matters at the point of use isn't always
    ``altitude_grid`` (precomputed-file mode can load an ``EDPSamples``
    file whose native altitude array has a different length -- an
    existing mismatch this codebase already tolerates, see
    ``ensemble_init.py``). Every consumer of these three fields
    (``diagonal_boost.py``'s smoothing-matrix builder,
    ``observation_stream.py``'s per-ray sigma resolution) already
    broadcasts a scalar against whichever altitude array it actually has
    in hand, so a scalar config value needs no eager conversion here --
    only validation that whatever was given is physically sane."""
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 0:
        if arr <= 0:
            raise ValueError(f"{name} must be > 0")
        return float(arr)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a scalar or a 1-D array")
    if np.any(arr <= 0):
        raise ValueError(f"{name} must be > 0 everywhere")
    return arr


def default_altitude_grid() -> np.ndarray:
    """90-900 km at 10 km spacing (Final_Packaging.docx's default; 82
    levels) -- the real production standard confirmed this session,
    superseding the plan doc's original 0-900km placeholder."""
    return np.arange(90.0, 901.0, 10.0)


def default_styles() -> list[str]:
    """Confirmed with the user 2026-10-06 (ISR_Integration_Plan.md Section
    4.1.3): adds 'PCA_1D_10ex_ISR' as a fourth default alongside the three
    established styles, not a replacement for any of them. Running this
    default set end to end requires ``CycleConfig.isr_pca_basis_path`` to
    be set (or an explicit 'PCA' in ``hyper_params_by_style['PCA_1D_10ex_ISR']``)
    -- 'PCA_1D_10ex_ISR' never fits a basis from the ensemble it's given
    (see ``Parameterization.Parameterized_EDPSamples``), so a bare default
    ``CycleConfig`` with no ISR basis configured will raise when this style
    is reached, by design (fail loudly, not silently skip)."""
    return ["ANCHOR", "PCA_3D_10ex", "PCA_1D_10ex", "PCA_1D_10ex_ISR"]


def default_hyper_params_by_style() -> dict:
    """Removal thresholds 1e-4/1e-5 (Final_Packaging.docx) ->
    retaining_threshold = 1 - removal_threshold, same reading confirmed
    with the user for the earlier real-data style comparison. ANCHOR
    needs no hyper_params."""
    return {
        "PCA_3D_10ex": {"retaining_threshold": 1 - 1e-4},
        "PCA_1D_10ex": {"retaining_threshold": 1 - 1e-5},
        "PCA_3D_pow": {"retaining_threshold": 1 - 1e-4, "alpha": 2.0},
        "PCA_1D_pow": {"retaining_threshold": 1 - 1e-5, "alpha": 2.0},
    }


def default_iri_spread_kwargs() -> dict:
    """Real-window defaults, confirmed with the user 2026-09-29 after
    directly inspecting the underlying IRI2020 input files (previously
    defaulted to `{}` -- no spread at all on any index, a real bug found
    the same day: a fresh-build ensemble with this left unset is
    2000 identical IRI2020 runs, see
    `Assimilation_Cycle_Integration_Plan.md` Section 21/22).

    Each `*_sample_range` is a window of *table rows*, not a fixed real
    time span -- the two input files have different native cadences, so
    the same integer means a different real span depending on which
    index it's applied to:
      - `apf107.dat` (`f107`/`ap`) is indexed one row per *calendar day*
        (confirmed via its `yr`/`mn`/`dy` fields) -- `ap`'s value within
        each row is itself 8 genuinely 3-hourly sub-values, but the
        *window* steps in whole days. `f107_sample_range=30`/
        `ap_sample_range=30` -> +/-30 real days.
      - `ig_rz.dat` (`ig12`/`rz12`) is indexed one row per *calendar
        month* (confirmed via its own `Start_end_month` header) --
        `ig_sample_range=12`/`rz_sample_range=12` -> +/-12 real months.
        These are 12-month *smoothed* indices by construction, so even a
        wide window changes them slowly -- 12 is a real month-scale
        window, not a narrow one, despite the smaller number.
      - `hour` indexes local time-of-day directly in whole hours (no
        separate file/cadence question) -- `hour_sample_range=3` ->
        +/-3 real hours, exactly as stated.
    """
    return {
        "hour_sample_range": 3,
        "f107_sample_range": 30,
        "ap_sample_range": 30,
        "ig_sample_range": 12,
        "rz_sample_range": 12,
    }


@dataclass
class CycleConfig:
    # --- Time window and ROI (Section 4.1) ---
    start_time: str
    end_time: str
    center_lat: float
    center_lon: float
    radius_km: float
    """Observation ROI capture radius, in km -- forwarded as-is to
    ``prepare_ro_observations``/``prepare_igs_observations`` (Section 4.2),
    whose own ``radius_km`` convention this matches. Deliberately NOT
    reused for the assimilation grid's radius below -- a wide observation
    catchment (e.g. 2000 km, generous enough to catch occultations whose
    LOS passes near the ROI even when the tangent point itself is
    farther out) is a different physical quantity from how large a region
    you actually want to model/assimilate over."""

    # --- Grid (Section 4.1, 8.4): vertical grid is always an explicit
    # array (supports a non-uniform grid later); horizontal resolution is
    # an angular spacing in degrees. ---
    altitude_grid: np.ndarray = field(default_factory=default_altitude_grid)
    horizontal_resolution_deg: float = 2.5
    grid_radius_deg: float | None = None
    """Angular radius (degrees) of the ``EDPSamples`` ``geo_type="Regional"``
    grid (Section 4.4) -- ``EDPSamples.genRegionalArea``'s own native unit,
    intentionally not km, so no earth-radius conversion constant needs to
    live here. Distinct from ``radius_km`` above (see its docstring); a
    real cycle should set this explicitly, sized to the region you
    actually want to assimilate over (typically much smaller than the
    observation ROI's capture radius). Defaults to ``radius_km``'s bare
    numeric value (i.e. re-read as degrees) only for backward-compatible
    convenience when both happen to be small test-grid numbers -- not a
    real unit conversion, don't rely on this default for a real cycle."""
    grid_margin_km: float = 0.0
    """Extra radius (km) added on top of ``grid_radius_deg`` when building
    the assimilation grid (see ``effective_grid_radius_deg`` below),
    without changing ``grid_radius_deg`` itself or the observation
    capture radius (``radius_km``). Motivated by a real finding: RO
    occultations whose line of sight stays close to the grid boundary fit
    noticeably worse than ones that reach near the center, plausibly
    because the state has less room/support to adjust near the edge
    (mesh-boundary/nearest-neighbor effects in ray integration). Default
    ``0.0`` -- no margin, unchanged behavior."""

    # --- Parameterization (Section 4.1) --- single-style fields, used by
    # cycle_driver.run_cycle/style_sweep.run_style_sweep directly. A
    # packaged run (package_run.py) instead uses `styles`/
    # `hyper_params_by_style` below to run + compare several at once. ---
    style: str = "density_10ex"
    hyper_params: dict | None = None

    label: str = ""
    """Assimilation cycle label (Final_Packaging.docx) -- used in output
    filenames (e.g. the saved IRI_Sample_Inputs pickle) so artifacts from
    different cycles in the same output_dir don't collide."""
    styles: list[str] = field(default_factory=default_styles)
    """Styles run and cross-compared by a packaged run (`package_run.py`)
    -- distinct from the single `style` field above, which existing
    single-style callers (`cycle_driver.run_cycle`, tests) keep using
    unchanged."""
    hyper_params_by_style: dict = field(default_factory=default_hyper_params_by_style)
    """Per-style hyper_params for `styles` above (keyed by style name;
    a style absent here gets `hyper_params=None`) -- the packaged run's
    analogue of `style_sweep.run_style_sweep`'s own parameter of the same
    name."""

    # --- Ensemble size / IRI spread (Section 4.3-4.4) ---
    n_ensemble: int = 2000
    iri_spread_kwargs: dict = field(default_factory=default_iri_spread_kwargs)
    """Forwarded to ``IRI_Sample_Inputs.randomSamples`` as
    ``hour_sample_range``/``f107_sample_range``/``ap_sample_range``/
    ``ig_sample_range``/``rz_sample_range`` (all optional; a key left out
    of an explicit override means no spread on that specific index, not a
    fallback to the default below -- see ``IRI_Sample_Inputs``). Default
    is ``default_iri_spread_kwargs()`` (+/-3 hours, +/-30 days for
    `f107`/`ap`, +/-12 months for `ig12`/`rz12`) -- see that function's
    docstring for why those numbers, and note they're table-row windows
    at two different native cadences, not a single uniform unit. Only
    matters for a *fresh* IRI2020 build (``edp_samples_path`` unset);
    has no effect in precomputed-``edp_samples_path`` mode, since the
    real ensemble there comes from the cached file, not a fresh draw."""
    iri_rng_seed: int | None = None
    """Seeds ``IRI_Sample_Inputs.randomSamples``'s ensemble draw (hour/
    F10.7/Ap/IG12/Rz12 indices) via ``iri_selection.sampling_parameters_
    for_cycle``. ``None`` (default): unchanged behavior, a fresh unseeded
    generator every call. **A real, previously-undocumented gotcha found
    2026-10-18** (the same class of bug as ``analysis_rng_seed``'s own
    gotcha above, independently discovered here): two otherwise-identical
    back-to-back runs (same config, same ``analysis_rng_seed``) produced
    materially different per-style RMSE-vs-ISR results and even flipped
    which run's ``converged`` flag was True, purely because each *fresh*
    IRI2020 ensemble build (``edp_samples_path`` unset) silently drew a
    different random ensemble -- this briefly looked like a real styles-
    vs-boost effect until traced back here. Set and hold this fixed
    across any compared conditions for the comparison to be valid, same
    rule as ``analysis_rng_seed``. Only matters for a *fresh* IRI2020
    build, same scope as ``iri_spread_kwargs`` above."""

    # --- Batching and observation error (Section 4.2, 8.1, 8.2) ---
    batch_size: int = 200
    """Pure compute-chunking parameter (Section 8, decision 1) -- there is
    no state-transition model in this filter, so batch boundaries have no
    physical meaning. Entry-count based; used by `observation_stream.batch_entries`
    when `max_tec_per_batch` is not the active policy (see below)."""
    max_tec_per_batch: int | None = None
    """TEC/ray-count batching cap (Final_Packaging.docx default 300),
    replacing `batch_size`'s entry-count semantics for a packaged run:
    entries accumulate into the current batch until adding the next one
    would exceed this many total rays, then a new batch starts. An entry
    larger than the cap on its own still gets its own batch (never split
    -- keeps "one entry = one physical occultation/arc" intact for the
    per-entry TEC/EDP comparison plots). `None` (default) keeps
    `batch_size`'s entry-count behavior; set this to switch policies."""
    min_tangent_alt_km: float | None = None
    """RO-only per-ray filter (Final_Packaging.docx): rays with
    `tangent_alt_km` below this are dropped before batching; an RO entry
    with no rays left is dropped entirely. IGS entries are unaffected.
    `None` (default) disables the filter."""
    obs_sigma: float | list[float] | np.ndarray = 1.0
    """Observation-error standard deviation (TECU), observations assumed
    independent (Section 8, decision 2). A scalar (unchanged behavior --
    the same value for every observation) or a 1-D array with one value
    per `altitude_grid` level, defining sigma as a function of each
    ray's tangent altitude on the model's own altitude grid (RO rays:
    `np.interp`'d from their `tangent_alt_km`; IGS rays, and any RO ray
    with no tangent altitude, fall back to the profile's mean -- there is
    no tangent-point concept for those). See
    `observation_stream._resolve_obs_sigma_profile`.
    Used as-is for every observation when `receiver_sigma_table_path` is
    unset; when it is set, this (or its altitude-resolved value) is the
    fallback used for IGS and for any RO ray whose receiver or tangent
    altitude the table doesn't cover."""
    receiver_sigma_table_path: str | Path | None = None
    """Optional CSV table of per-receiver, per-tangent-altitude-bin TEC
    sigma (TECU), for RO receivers (e.g. YM08) known to carry different
    uncertainty than others. First two columns are each row's tangent-
    altitude bin `[alt_min_km, alt_max_km]` (inclusive both ends);
    remaining columns are receiver codes (e.g. `GN04`, `GN05`, `YM08`)
    matched against an RO entry's `label`/`rec_id`/`obs_source`. `None`
    (default) keeps `obs_sigma` as a flat constant for every observation.
    See `observation_preparation.load_receiver_sigma_table`."""

    # --- Observation source selection (Section 4.15) ---
    obs_sources: ObsSource = "both"
    ro_kwargs: dict = field(default_factory=dict)
    """Source-specific pass-through to ``prepare_ro_observations`` (e.g.
    ``podtc_dir``, ``roi_mode``, ``alt_limit_km``) -- kept out of
    ``CycleConfig``'s own fields since RO/IGS take mostly-disjoint
    parameter sets; only the cycle-level concepts (time window, ROI,
    source selection) are promoted to top-level fields."""
    igs_kwargs: dict = field(default_factory=dict)
    """Source-specific pass-through to ``prepare_igs_observations`` (e.g.
    ``stations``, ``cache_dir``, ``local_obs_by_station``)."""

    ro_mission_sources: RoMissionSource = "piq"
    """Which RO mission(s) to pull observations from, when ``obs_sources``
    includes RO. ``"piq"`` (default) reproduces today's only behavior
    exactly -- PlanetiQ's own podTc2 products, read via ``ro_kwargs``.
    ``"cosmic2"`` reads COSMIC-2 podTc2 products via ``cosmic2_kwargs``
    instead. ``"both"`` reads both missions and merges their entries into
    one observation set. ``ro_kwargs`` is unchanged in name/shape/meaning
    by this field -- it remains specifically the piq source's kwargs."""
    cosmic2_kwargs: dict = field(default_factory=dict)
    """Pass-through to ``prepare_ro_observations`` for the COSMIC-2 RO
    source (e.g. ``podtc_dir``), used only when ``ro_mission_sources`` is
    ``"cosmic2"`` or ``"both"``. Same shape/role as ``ro_kwargs``, which
    remains the piq source's kwargs."""

    # --- Precomputed-file mode (Section 4.9): None means compute fresh;
    # a path means load from there instead. The matching *_output_path
    # (below) says where to save a freshly computed result, if anywhere. ---
    ro_observations_path: str | Path | None = None
    igs_observations_path: str | Path | None = None
    iri_sample_inputs_path: str | Path | None = None
    edp_samples_path: str | Path | None = None
    parameterized_edp_samples_path: str | Path | None = None

    ro_observations_output_path: str | Path | None = None
    igs_observations_output_path: str | Path | None = None
    iri_sample_inputs_output_path: str | Path | None = None
    edp_samples_output_path: str | Path | None = None
    parameterized_edp_samples_output_path: str | Path | None = None

    # --- Cross-run EDP ensemble cache (refactoring plan Phase 4, opt-in) ---
    reuse_cached_edp_samples: bool = False
    """Opt in to `edp_cache.py`'s cross-run cache: before a fresh
    IRI2020 build, check `edp_cache_dir`'s registry for an *unboosted*
    base ensemble already built with the exact same geometry/time/
    sampling (`edp_cache.cache_key`); on a hit, load it instead of
    rebuilding. After a fresh build that gets saved (`edp_samples_output_path`
    set), register it for later runs to reuse. `False` (default): no
    behavior change -- this project's ensemble draw is unseeded by
    default, so reuse changes "fresh random draw every run" into "fixed
    draw shared across a trade study," a conscious choice, not
    something to opt into silently. Has no effect when `edp_samples_path`
    is already set (precomputed-file mode takes priority) or when
    `edp_cache_dir` is unset."""
    edp_cache_dir: str | Path | None = None
    """Where `edp_cache.py`'s registry (and the ensembles it tracks)
    live -- deliberately **outside** any run's own `output_dir`, so it
    survives that run folder being archived off and cleared from local
    disk per this project's staging workflow (`Documentation/
    Run_Evaluation_Database_Plan.md`). `None` (default): caching
    disabled regardless of `reuse_cached_edp_samples`. Every lookup
    verifies the registered file still physically exists before trusting
    it -- an entry whose target was already archived off is treated as
    a cache miss and pruned, not a dangling-path error."""

    # --- Intermediate ensemble persistence (Section 4.10) ---
    save_intermediate_ensembles: bool = False
    ensemble_output_dir: str | Path | None = None

    # --- OSSE mode (Section 4.11) ---
    osse_mode: bool = False
    osse_rng_seed: int | None = None

    analysis_rng_seed: int | None = None
    """Seeds ``GeneralEnKFDriver``'s ``AnalysisConfig.rng`` (via
    ``cycle_driver.run_cycle``) -- the generator actually used for the
    stochastic perturbed-obs noise inside ``assimilate_one_cycle``/
    ``analyze()``. ``None`` (default): unchanged behavior, a fresh
    unseeded generator every call. **A real, previously-undocumented
    gotcha confirmed twice in this project's history** (see
    `Assimilation_Cycle_Integration_Plan.md` Section 13/14): this is a
    *different* generator from ``run_batch_loop``'s own ``rng`` parameter
    (which only covers OSSE noise synthesis and rank-histogram
    tie-breaking) -- any comparison across nonlinear-EnKF runs (different
    styles, different hyperparameters, different seeds) needs this one
    explicitly set and held fixed across the compared conditions, or the
    comparison is not valid (an unseeded run is a different random draw
    every time, confounded with whatever is actually being compared)."""

    # --- Inter-batch covariance inflation (opt-in; Section 8.3's
    # "persistence, no inflation" default is unchanged unless this is set) ---
    inter_batch_inflation_factor: float | None = None
    """Multiplicative ensemble-spread inflation applied to the analysis
    ensemble at the end of every batch (via
    ``Ensemble_Kalman_Engine.perturbation.SelectiveInflation``, the same
    hook the analysis engine already exposes -- see ``cycle_driver.py``),
    before it's carried forward as the next batch's prior. Motivated by a
    real finding: pure persistence (the original Section 8.3 default) may
    let ensemble spread shrink batch over batch with nothing replacing it,
    progressively limiting the filter's ability to respond to new/
    boundary observations. `None` (default) keeps pure persistence, no
    behavior change; `1.0` is also a no-op (explicit but pointless);
    values `> 1.0` inflate, e.g. `1.05` re-inflates spread by 5% after
    every batch."""

    # --- Diagonal covariance boosting (opt-in; user-proposed 2026-09-27) ---
    diagonal_boost_amplitude: float | None = None
    """Adds a smoothed, per-point-std-scaled random field to the raw
    IRI2020 ensemble (see ``diagonal_boost.py``), applied once at
    ensemble-construction time, *before* any style's parameterization is
    fit -- manufactures less-correlated spread directions the
    climatological draw's own low effective rank otherwise lacks.
    `None`/`0` (default): no change, the original ensemble is used as-is.
    A value like `0.3` injects, at every (height, geo) point, independent
    spread with standard deviation 30% of that point's own ensemble std
    (after vertical/horizontal smoothing per
    ``diagonal_boost_vertical_scale_km``/``diagonal_boost_horizontal_scale_km``
    -- purely white/uncorrelated noise would be both unphysical and
    numerically risky for the observation operator's ray integration).
    Real-data held-out sweep found this is only safe with `log_space=True`
    for `log10`-based styles (`density_10ex`/`PCA_*_10ex`) -- see
    `diagonal_boost_log_space` and the README."""
    diagonal_boost_log_space: bool = False
    """`False` (default): perturb linear density directly (validated to
    genuinely help for the `raw` style, real held-out RMSE improvement
    around amplitude~0.2 with no pathology). `True`: perturb
    `log10(density)` instead (see `diagonal_boost.py`) -- required for
    `density_10ex`/`PCA_*_10ex`, since those styles fit `log10(density)`
    and linear-space perturbation's positivity clip creates an 8-12
    order-of-magnitude discontinuity in the space they actually fit,
    which caused catastrophic/non-convergent real-data results. Has no
    effect when `diagonal_boost_amplitude` is unset."""
    diagonal_boost_vertical_scale_km: float | list[float] | np.ndarray = 30.0
    """Gaussian smoothing length (km) applied to the raw noise field along
    the altitude coordinate before it's added -- only used when
    ``diagonal_boost_amplitude`` is set. A scalar (uniform at every
    altitude, unchanged behavior) or a 1-D array with one value per
    altitude level of the ensemble actually being boosted (its own
    ``EDPSamples.altitude``, not necessarily ``CycleConfig.altitude_grid``
    -- see ``diagonal_boost.py``'s ``_gaussian_smoothing_matrix``, which
    broadcasts either shape against whatever altitude array it's given at
    call time)."""
    diagonal_boost_horizontal_scale_km: float | list[float] | np.ndarray = 500.0
    """Gaussian smoothing length (km, great-circle) applied to the raw
    noise field over the horizontal point cloud before it's added -- only
    used when ``diagonal_boost_amplitude`` is set. Works directly on the
    unstructured/mesh-based horizontal grid (no regular-grid assumption).
    Scalar or per-altitude-level array, same convention as
    ``diagonal_boost_vertical_scale_km``.

    **Changed from 200 to 500 (2026-10-07/08), a real reversal finding**:
    a full-scale real-data run (ISR_Integration_Plan.md's evaluation,
    amplitude=0.5/log_space=True/h=200) looked like a clean win against
    held-out RO+IGS TEC (the only metric this value was originally tuned
    against) but was a 1-3 order-of-magnitude *regression* against real
    ISR ground-truth density in the ~95-440km band (E-region through
    F2-peak/lower-topside) -- for every parameterization style tested,
    including the previously most-validated one. A follow-up real
    3-parameter sweep (amplitude x this x `diagonal_boost_vertical_scale_km`,
    scored directly against real ISR) found the damage is driven by this
    parameter, not amplitude: at `h=500`, every amplitude in 0.1-0.5
    improves *both* the TEC fit and the real ISR match simultaneously
    (best found: amplitude=0.1, vertical=30, horizontal=500 -- ISR RMSE
    *below* the no-boost baseline). Interpretation: a wider horizontal
    correlation length makes the injected perturbation look like a
    genuine broad-scale density anomaly rather than small-scale,
    geographically-incoherent noise the filter can exploit to fit TEC via
    locally-implausible vertical-shape distortions. `amplitude` itself is
    still `None` (off) by default -- only this smoothing-scale default
    changed, since boosting remains opt-in."""
    diagonal_boost_rng_seed: int | None = None
    """Seeds the random field draw for reproducible comparisons. `None`
    (default): a fresh unseeded generator every call -- fine for a single
    production run, but any *comparison* across boost settings needs this
    set and held fixed, the same standing lesson as
    ``AnalysisConfig.rng`` elsewhere in this project."""
    save_boosted_edp_samples: bool = True
    """Whether `ensemble_init.load_or_build_edp_samples` writes the
    *boosted* ensemble to `edp_samples_output_path` (refactoring plan
    Phase 1, 2026-12-09). `True` (default): save it, same behavior as
    before this field existed. The boosted ensemble is a genuinely
    different random draw from the unboosted base (not a deterministic
    transform of it), and the diagonal-boosting scheme itself is still
    being actively generalized (altitude-dependent smoothing scales) --
    both make reconstruction fidelity too uncertain, for now, to default
    to skipping the save. Set `False` once `diagonal_boost.py`'s
    `reconstruct_boosted_edp_samples(base_path, cfg)` has been validated
    end to end against real saved files for your actual settings, to
    save disk (the boosted ensemble is exactly as large as the unboosted
    base, so this halves storage for a boosted condition). Has no effect
    when `diagonal_boost_amplitude` is unset -- there's nothing boosted
    to (not) save, and the *unboosted* ensemble is always saved to
    `edp_samples_output_path` when that path is set, unaffected by this
    field."""
    diagonal_boost_taper_start_km: float = 400.0
    diagonal_boost_taper_end_km: float = 700.0
    diagonal_boost_taper_floor: float = 0.1
    """Altitude taper on `diagonal_boost_amplitude` (confirmed with the
    user 2026-09-29, after a real-data finding: `diagonal_boost_amplitude`
    is a flat fraction of each point's own std, but TEC is a line
    integral dominated by the F2-peak region (~250-350km) -- a
    perturbation well above that has almost no effect on TEC, so the
    EnKF has little power to constrain whatever the boost injects there.
    With `iri_spread_kwargs` widened (Section 22), this showed up as
    visibly wavy analysis EDPs at high altitude with no corresponding
    TEC-residual improvement. Full amplitude at/below
    `diagonal_boost_taper_start_km`, linearly down to
    `diagonal_boost_amplitude * diagonal_boost_taper_floor` by
    `diagonal_boost_taper_end_km`, held at that floor above -- see
    `diagonal_boost.py`'s module docstring for the full reasoning. Only
    matters when `diagonal_boost_amplitude` is set."""

    # --- ISR comparison (ISR_Integration_Plan.md Section 4.3) ---
    isr_file_path: str | Path | None = None
    """Path to a preprocessed ISR netCDF (e.g. ``TROISR2025_nonan.nc``'s
    schema: ``altitude``/``Ne``/``time_utc`` data variables,
    ``station_name``/``station_latitude``/``station_longitude`` global
    attrs -- see ``isr_comparison.load_isr_dataset``). ``None`` (default):
    no ISR comparison is run. Station-agnostic by construction -- any ISR
    station's file with this schema works, nothing here is Tromso-specific.
    Note this is the *raw* (or ISR-adaptive-filtered) ISR file, not the
    IRI2020-topside-extended one -- the comparison tooling interpolates
    the model profile down onto the ISR instrument's own native altitude
    gates rather than the other way around, so it has no need for (and no
    dependency on) the topside extension used by the ISR-PCA
    parameterization style."""
    ionosonde_file_path: str | Path | None = None
    """Path to a preprocessed ionosonde netCDF, same ``station_name``/
    ``station_latitude``/``station_longitude`` global-attrs convention as
    ``isr_file_path`` -- see ``isr_comparison.load_ionosonde_dataset``.
    Two schemas: ``nmF2``/``hmF2``/``time_utc`` data variables (e.g.
    ``MILIONO_Aug2530_2025.nc``), or the full vertical-profile schema
    (``altitude``/``Ne``/``time_utc``, e.g.
    ``MILIonosonde_Ne_Aug2530_2025.nc``, 2026-11-25 user request), from
    which ``nmF2``/``hmF2`` are derived automatically. An independent,
    different-instrument calibration check on the primary ISR profile's
    F2-peak density/height, plotted as red ``(nmF2, hmF2)`` dots on the
    ``isr_file_path`` comparison plots -- plus, for the profile schema, a
    median-EDP curve and min/max range band pooled over the comparison
    window (one batch's hour for the per-batch plots, the whole cycle's
    window for the cycle-wide range plot). ``None`` (default): no
    ionosonde overlay. Paired with the *primary* ``isr_file_path``
    station only -- additional stations are paired via
    ``additional_ionosonde_file_paths`` below (2026-12-09, refactoring
    plan Phase 2)."""
    additional_ionosonde_file_paths: dict[str, str | Path] = field(default_factory=dict)
    """Optional additional ionosonde files, keyed by the *same* tag used
    in ``additional_isr_file_paths`` -- parity with how multi-station ISR
    already works (2026-12-09, refactoring plan Phase 2: "the use of
    independent validation data is ISR-centric for historic reasons... it
    would be better to place [ionosonde and multiple ISR stations] at the
    same level"). A tag present here but not in ``additional_isr_file_paths``
    has no ISR comparison to overlay onto and is never read -- ionosonde
    is an overlay on an ISR station's own plots, not a standalone
    comparison (same relationship as ``ionosonde_file_path`` to
    ``isr_file_path``). Same two schemas as ``ionosonde_file_path`` (see
    there). An empty dict (default) means no additional ionosonde
    stations -- no behavior change for existing configs."""
    additional_isr_file_paths: dict[str, str | Path] = field(default_factory=dict)
    """Optional additional ISR validation files, keyed by a short output tag.

    Each entry is processed by the exact same ``isr_comparison`` collector,
    plotting, and pooled-RMSE routines used for ``isr_file_path``. For example,
    ``{"svl": "/path/to/SVLISR2025_nonan.nc"}`` produces
    ``<label>_svl_isr_comparison/...`` and
    ``<label>_svl_isr_comparison_cross_style/...``.

    ``isr_file_path`` remains the backward-compatible primary ISR and keeps
    the historical untagged output names ``<label>_isr_comparison`` and
    ``<label>_isr_comparison_cross_style``. An empty dict means no additional
    ISR stations."""
    isr_pca_basis_path: str | Path | None = None
    """Path to a precomputed :class:`isr_pca_basis.IsrPcaBasis` netCDF
    (``isr_pca_basis.save_isr_pca_basis``'s output) -- supplies
    ``hyper_params['PCA']``/``['PCA_mean']`` for the ``'PCA_1D_10ex_ISR'``
    style wherever it's resolved (``ensemble_init.py``, ``package_run.py``,
    ``style_sweep.py``, via ``isr_pca_basis.resolve_hyper_params_for_style``),
    unless ``hyper_params``/``hyper_params_by_style`` already supplies
    ``'PCA'`` explicitly (that takes priority). ``None`` (default): no
    effect on any other style; using ``'PCA_1D_10ex_ISR'`` without this set
    and without an explicit ``'PCA'`` raises (see ``default_styles``).

    **Real pitfall, found while smoke-testing this wiring**: the basis
    (``isr_pca_basis.build_isr_pca_basis``) must be built on the *same*
    altitude grid the cycle's actual ``EDPSamples`` ends up using --
    ``cfg.altitude_grid`` only when building fresh; a precomputed
    ``edp_samples_path`` file's *own* altitude grid otherwise, which can
    silently differ (e.g. a coarse test grid saved earlier). A mismatch
    raises deep inside ``Parameterization.EDP2PCA_1D`` ("density and PCA
    dimensions are inconsistent") -- the same class of gotcha as this
    project's documented 17-vs-82-level and ``radius_km``-vs-
    ``grid_radius_deg`` mismatches (see ``Documentation/Assimilation_Cycle_README.md``)."""
    isr_range_percentile: float = 0.0
    """Passed through to ``isr_comparison``'s cycle-wide-range plots:
    ``0.0`` (default) shades the literal min-max range of ISR profiles
    over the cycle's window; a value in ``(0, 50)`` shades the
    ``[p, 100-p]`` percentile band instead (less sensitive to a single
    outlier scan, at the cost of no longer being a literal bound)."""
    save_batch_reductions: bool = False
    """Write `{label}_{style}_reductions.nc` -- forecast/analysis
    density mean/std/log10-std/quantiles at every configured ISR/
    ionosonde station, plus real per-batch convergence diagnostics --
    via `batch_reduction_fields.py` (refactoring plan Phase 3, narrowed
    scope, 2026-12-09). `False` (default): no behavior change, nothing
    new written. This is a new, lightweight, additive artifact (no
    existing code reads it yet) -- opt in once you have a consumer for
    it. **Honest scope limit**: does not cover the ROI-centre reference
    point, grid-wide fields, impact vectors, or S13 statistics that the
    *separate*, more comprehensive `Postprocessing/run_evaluation`
    Tier R product computes post-hoc -- see
    `batch_reduction_fields.py`'s module docstring for why those aren't
    covered here yet."""
    save_observation_operator: bool = False
    """Persist each batch's observation operator (`H`, mapping the flat
    EDP state to simulated ray TEC) as a sparse `.npz`
    (`{label}_{style}_obs_operator/batchNNNN.npz`, refactoring plan
    Phase 5, 2026-12-09) -- post-processing that needs `H` (e.g.
    `extract_run_diagnostics.py`, which notes rebuilding it is "the slow
    step, ~1 min" per hour) can load it directly instead. `False`
    (default): no behavior change. Converts the operator's existing
    dense `H_grid` to `scipy.sparse.csr_matrix` purely for compact
    storage -- the live analysis itself is completely unaffected and
    keeps using the dense array exactly as before; nothing here changes
    the EnKF forward/analysis math path. See
    `EDPSamples.get_observation_operator_sparse`'s docstring for why a
    sparse `H` is not (yet) wired into the live analysis itself:
    `GenericObservationOperator.linearized()`
    (`compose_observation_jacobian`) isn't sparse-compatible, so doing
    that would silently break every nonlinear style's analysis step --
    correctly left as unfinished follow-on work, not attempted here.
    Unlike the Tier R reduction product, these `.npz` files carry no
    per-file git-commit stamp of their own (`scipy.sparse.save_npz`'s
    format has no attribute slot for it) -- the run's single
    `{label}_config.json` (Phase 0) already records that for every
    artifact the run produced, so rely on that sibling file instead."""
    spline_grid_file_path: str | Path | None = None
    """Path to a cubic B-spline knot-grid file (``Spline_Basis.
    knot_optimization.save_grid_file``'s JSON output, e.g. produced by
    ``Driver_Scripts/optimize_vertical_grid.py``) -- supplies
    ``hyper_params['grid_file_path']`` for the literal ``'SPLINE'`` style
    wherever it's resolved (``isr_pca_basis.resolve_hyper_params_for_style``),
    unless ``hyper_params``/``hyper_params_by_style`` already supplies
    ``'grid_file_path'`` explicitly (that takes priority). ``None``
    (default): no effect on any other style; using ``'SPLINE'`` without
    this set and without an explicit ``'grid_file_path'`` raises (see
    ``Parameterization.Parameterized_EDPSamples``).

    **Named flavor aliases, for combining several spline flavors in one
    run (2026-12-02 user request)**: ``cfg.styles`` can also include any of
    ``'SPLINE_Linear'``/``'SPLINE_log10'``/``'SPLINE_pow1p1'``/
    ``'SPLINE_pow_2'`` (``Parameterization.SPLINE_STYLE_ALIASES``) --
    mechanically identical to ``'SPLINE'`` (same
    ``EDP_Parameterization(style='SPLINE', ...)`` code path), but each
    resolves its *own* default grid file automatically
    (``isr_pca_basis.SPLINE_FLAVOR_DEFAULT_GRID_FILES`` -- the same 4
    files the single-flavor ``run_hourly_spline_*_boost_compare.py``
    driver scripts already each point one ``'SPLINE'`` run at), so this
    field doesn't need to be set at all just to use them, and
    ``cfg.styles = ['SPLINE_Linear', 'SPLINE_pow1p1']`` works in one call.
    The distinct names exist only to avoid a style-keyed-dict collision
    (``parameterizations[style]`` etc. in ``package_run.py``) if two
    flavors shared the bare name ``'SPLINE'`` -- they do NOT need a
    different ``cfg.altitude_grid``: all 4 flavors' own internal knot
    grids share the same ``h0=60``/``h1=900``/``n=14``, so one shared
    sample altitude grid already covers every flavor (see below).

    **Same altitude-grid gotcha as ``isr_pca_basis_path`` above**: the
    grid file's own ``h0``/``h1`` (currently 60-900 km, deliberately below
    the production default of 90-900 km -- see
    ``Documentation/Spline_Basis_Knot_Optimization_Plan.md`` §1.3a) must be
    covered by whatever ``EDPSamples`` altitude range the cycle actually
    uses; a run using ``'SPLINE'`` (or any flavor alias) needs
    ``cfg.altitude_grid`` extended down to the grid file's ``h0`` (e.g.
    ``np.arange(60.0, 901.0, 10.0)``), not left at
    ``default_altitude_grid()``'s 90 km floor -- one such grid already
    works for every flavor at once."""

    # --- Per-RO/IGS impact vectors (on by default; Impact_Vector_Plan.md Section 10) ---
    compute_impact_vectors: bool = True
    """``True`` (default): adds, per batch per style, a second
    ``centering="mean"``-forced diagnostic ``AnalysisEngine.analyze()``
    pass over the exact same forecast ensemble/observations/``R`` the
    production batch already used (one more full Gauss-Newton solve --
    the same cost class as the production analysis itself, not a
    multiplier on everything else -- see ``Impact_Vector_Plan.md``
    Section 7), purely to attribute the analysis change at each
    configured query point back to the individual RO/IGS entries that
    produced it. That pass's own result is discarded except for what
    ``impact_vectors.ImpactVectorAccumulator`` extracts from it -- it
    never alters the production analysis. Set ``False`` to skip this
    extra pass entirely (no behavior change, no extra compute) -- e.g.
    for a quick run with no query points configured and no ISR file, or
    when minimizing wall time matters more than the attribution plots."""
    impact_vector_query_points: list[tuple[str, float, float]] | None = None
    """Explicit ``(name, lat, lon)`` query points for the impact-vector
    feature above (altitudes default to ``edp_samples.altitude``, the
    full model grid -- plan Decision 3). ``None``/empty (default): no
    explicit points. When ``isr_file_path`` is also set, that station's
    ``(name, lat, lon)`` is added to the list automatically (plan Section
    7) -- set this field only for *additional* points, or when no ISR
    file is in use. Only has any effect when ``compute_impact_vectors`` is
    ``True``."""

    # --- Output (Section 4.7/4.14) ---
    output_dir: str | Path | None = None

    def __post_init__(self) -> None:
        self.altitude_grid = np.asarray(self.altitude_grid, dtype=float)
        if self.altitude_grid.ndim != 1:
            raise ValueError("altitude_grid must be 1-D")
        if self.obs_sources not in ("RO", "IGS", "both"):
            raise ValueError(f"obs_sources must be 'RO', 'IGS', or 'both', got {self.obs_sources!r}")
        if self.ro_mission_sources not in ("piq", "cosmic2", "both"):
            raise ValueError(
                f"ro_mission_sources must be 'piq', 'cosmic2', or 'both', got {self.ro_mission_sources!r}"
            )
        if not isinstance(self.additional_isr_file_paths, dict):
            raise ValueError("additional_isr_file_paths must be a dict of tag -> path")
        for tag in self.additional_isr_file_paths:
            tag = str(tag)
            if not tag or any(ch in tag for ch in "/\\"):
                raise ValueError(
                    "additional_isr_file_paths keys must be non-empty filename-safe tags"
                )
        if not isinstance(self.additional_ionosonde_file_paths, dict):
            raise ValueError("additional_ionosonde_file_paths must be a dict of tag -> path")
        for tag in self.additional_ionosonde_file_paths:
            tag = str(tag)
            if not tag or any(ch in tag for ch in "/\\"):
                raise ValueError(
                    "additional_ionosonde_file_paths keys must be non-empty filename-safe tags"
                )
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if self.max_tec_per_batch is not None and self.max_tec_per_batch < 1:
            raise ValueError("max_tec_per_batch must be >= 1")
        if self.diagonal_boost_amplitude is not None and self.diagonal_boost_amplitude < 0:
            raise ValueError("diagonal_boost_amplitude must be >= 0")

        self.obs_sigma = _validate_altitude_profile(self.obs_sigma, "obs_sigma")
        self.diagonal_boost_vertical_scale_km = _validate_altitude_profile(
            self.diagonal_boost_vertical_scale_km, "diagonal_boost_vertical_scale_km",
        )
        self.diagonal_boost_horizontal_scale_km = _validate_altitude_profile(
            self.diagonal_boost_horizontal_scale_km, "diagonal_boost_horizontal_scale_km",
        )

        if self.diagonal_boost_taper_end_km <= self.diagonal_boost_taper_start_km:
            raise ValueError("diagonal_boost_taper_end_km must be > diagonal_boost_taper_start_km")
        if not 0.0 <= self.diagonal_boost_taper_floor <= 1.0:
            raise ValueError("diagonal_boost_taper_floor must be in [0, 1]")

    @property
    def resolved_grid_radius_deg(self) -> float:
        """``grid_radius_deg`` if set, else ``radius_km``'s bare number
        reinterpreted as degrees (see ``grid_radius_deg``'s docstring --
        convenience fallback only, not a unit conversion)."""
        return self.grid_radius_deg if self.grid_radius_deg is not None else self.radius_km

    @property
    def effective_grid_radius_deg(self) -> float:
        """``resolved_grid_radius_deg`` plus ``grid_margin_km`` (converted
        to degrees) -- what ``ensemble_init.py`` actually builds the grid
        at. Equal to ``resolved_grid_radius_deg`` when ``grid_margin_km``
        is 0 (the default)."""
        margin_deg = np.degrees(self.grid_margin_km / _EARTH_RADIUS_KM)
        return self.resolved_grid_radius_deg + margin_deg

    def to_dict(self) -> dict:
        """Every field, JSON-serializable as-is (``Path`` -> ``str``,
        ``np.ndarray`` -> ``list``) -- the full, systematically-saved
        parameter record for one run, including fields no caller
        explicitly set (their dataclass default, same as what the run
        actually used). See ``to_json``/``from_dict``/``from_json``."""
        return {f.name: _json_safe(getattr(self, f.name)) for f in dataclasses.fields(self)}

    def to_json(self, path: str | Path, extra: dict | None = None) -> None:
        """Write ``to_dict()`` to ``path`` as indented JSON. ``extra``, if
        given, is merged on top -- e.g. ``git_provenance()``'s code
        -version fields, which aren't themselves ``CycleConfig`` fields
        (nothing to configure, just metadata captured at run time) but
        still belong in the same saved record. ``from_dict``/``from_json``
        silently ignore any key that isn't a dataclass field when reading
        such a file back, so this round-trips cleanly either way."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = self.to_dict()
        if extra:
            data.update(extra)
        with open(path, "w") as fh:
            json.dump(data, fh, indent=2)

    @classmethod
    def from_dict(cls, data: dict) -> "CycleConfig":
        """Inverse of ``to_dict()``. ``altitude_grid`` (a list in the
        dict) is converted back to an ``np.ndarray`` by ``__post_init__``
        as usual; path fields stay plain ``str`` (every path field's type
        already allows ``str | Path | None``, so no conversion back to
        ``Path`` is needed). Keys that aren't a ``CycleConfig`` field
        (e.g. ``to_json``'s ``extra`` provenance fields) are silently
        ignored, so a combined config+provenance file round-trips back
        to just the config."""
        field_names = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in field_names})

    @classmethod
    def from_json(cls, path: str | Path) -> "CycleConfig":
        """Inverse of ``to_json()``."""
        with open(path) as fh:
            data = json.load(fh)
        return cls.from_dict(data)

    @property
    def center_time_str(self) -> str:
        """Midpoint of [start_time, end_time), for IRI driving-index
        selection (Section 4.3) and the ``EDPSamples``/``Parameterized_EDPSamples``
        ``DateTime`` argument."""
        import pandas as pd

        t0 = pd.Timestamp(self.start_time)
        t1 = pd.Timestamp(self.end_time)
        mid = t0 + (t1 - t0) / 2
        return mid.isoformat()
