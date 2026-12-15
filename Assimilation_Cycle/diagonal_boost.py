#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Diagonal covariance boosting (user-proposed, 2026-09-27): the raw
IRI2020-driven ensemble is a climatological draw whose member-to-member
variability is dominated by a handful of smooth, broadly-correlated modes
(driving indices like f107/ap/ig varying together across the whole
column/region) -- confirmed independently by how few PCA modes are needed
to explain nearly all of a real ensemble's variance (`PCA_3D_10ex`, ~110
of 13202 nominal dimensions). That low *effective* rank limits the EnKF's
reachable correction subspace to directions the climatological ensemble
happens to already vary along, which can leave genuine small-scale
structure (seen as large TEC/EDP residuals on specific real occultations)
unreachable no matter how much data is assimilated.

This module manufactures new, less-correlated directions of spread by
adding a smoothed random field to every ensemble member's raw density
profile, *before* any parameterization (PCA or otherwise) is fit --
critical, since fitting PCA to the un-boosted ensemble and adding noise
afterward would just have `retaining_threshold` discard most of it.

Design (as specified by the user):
  1. Draw one i.i.d. standard-normal field per ensemble member, on the
     same (height, geo) grid as the raw ``EDPs`` array.
  2. Smooth each field vertically and horizontally (Gaussian-kernel
     weighted local averaging -- a distance-based kernel along the real
     altitude coordinate, and a haversine-distance-based kernel over the
     (generally unstructured) horizontal point cloud) to introduce a
     configurable local correlation length, rather than leaving them pure
     white noise.
  3. Renormalize each (height, geo) point's smoothed field to exactly
     zero mean / unit standard deviation across members (smoothing both
     shifts the sample mean at finite ensemble size and shrinks the
     variance; the renormalization guarantees the *injected* perturbation
     has precisely the requested scale regardless of the smoothing
     kernel's own variance-reduction, and never shifts the forecast
     mean).
  4. Scale by ``amplitude * per-point ensemble std`` and add to the
     original samples (linear space) or to ``log10`` of the original
     samples (log space -- see below).

**Linear vs. log10 space (``log_space`` parameter), found the hard way
(2026-09-27 real-data sweep):** adding noise directly to linear-space
density, scaled by that point's own linear-space std, can push individual
members' density below zero at points/members where the local
std/mean ratio is high (observed up to >2 in a real ensemble) --
requiring a clip to a positive floor (``_DENSITY_FLOOR``, 1e6 m^-3 --
raised 2026-11-16 from a 1.0 m^-3 no-op-sized floor, still physically
negligible next to real EDP values of >= ~1e8, but large enough to
shrink the magnitude of the discontinuity described next). That's fine
for the ``raw`` style (confirmed on real data: a genuine, modest, robust
held-out RMSE improvement, no pathology) since ``raw`` consumes density
directly. But ``density_10ex``/``PCA_*_10ex`` take ``log10`` of density
before fitting anything -- a value clipped to the floor becomes
``log10(1e6) = 6`` next to typical surrounding values around
``log10 ~ 9-12``, still a multi-order-of-magnitude discontinuity in the
space those styles actually fit (smaller than the old floor's 8-12
orders, but not eliminated), which caused catastrophic (RMSE into the
millions) or non-convergent real-data results for those styles at
exactly this amplitude range. The same reasoning applies to the
``PCA_*_pow`` styles' own fit space (``density^(1/alpha)``). For any of
these non-``raw`` styles, ``log_space=True`` (below) remains the
recommended way to avoid this discontinuity entirely, not reliance on
the floor's exact value.
``log_space=True`` avoids the mechanism entirely: the perturbation is
added to ``log10(density)`` instead, which has no positivity constraint
(so no clipping is ever needed), and converted back via ``10**(...)`` --
matches what ``density_10ex``/``PCA_*_10ex`` themselves operate on, and
is also a more physically apt (multiplicative-in-linear-space) way to
perturb a field spanning multiple orders of magnitude. Not yet validated
for ``PCA_3D_10ex`` at the time this was written -- see
``Assimilation_Cycle_Integration_Plan.md`` §17 for the latest result.

**Altitude taper (``taper_start_km``/``taper_end_km``/``taper_floor``),
added 2026-09-29:** TEC is a line integral dominated by the F2-peak
region (roughly 250-350km, already the reference window used throughout
this project's EDP-profile plots) -- a density perturbation well above
that has very little effect on TEC, so the EnKF has almost no
observational leverage to correct or constrain whatever the boost injects
up there. User noticed exactly this after `iri_spread_kwargs` widened
(Section 22): analysis EDPs got visibly wavy at high altitude without
any corresponding TEC-residual improvement -- consistent with the boost
injecting spread the data can't meaningfully act on at those heights
(and which may itself be larger there, since topside density is more
sensitive to the now-wider driving-index spread). The taper scales
``amplitude`` down by height: full strength at/below ``taper_start_km``,
linearly down to ``taper_floor`` (a fraction of the base amplitude, not
necessarily zero) by ``taper_end_km``, held at the floor above that --
confirmed with the user (default 400/700km, floor 0.1).
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np

_EARTH_RADIUS_KM = 6371.0
_DENSITY_FLOOR = 1.0e6   # m^-3; real EDP values are >= ~1e8, still physically negligible (linear space only)


def _haversine_km(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """(n, n) great-circle distance matrix in km, from degree-valued
    ``lon``/``lat`` arrays of shape (n,)."""
    lon_r = np.radians(lon)
    lat_r = np.radians(lat)
    dlat = lat_r[:, None] - lat_r[None, :]
    dlon = lon_r[:, None] - lon_r[None, :]
    a = (np.sin(dlat / 2.0) ** 2
         + np.cos(lat_r[:, None]) * np.cos(lat_r[None, :]) * np.sin(dlon / 2.0) ** 2)
    a = np.clip(a, 0.0, 1.0)
    return 2.0 * _EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def _altitude_taper(altitude: np.ndarray, start_km: float, end_km: float, floor: float) -> np.ndarray:
    """``1.0`` at/below ``start_km``, ``floor`` at/above ``end_km``, linear
    ramp between -- scales the boost amplitude down at altitudes TEC has
    little sensitivity to (see module docstring)."""
    if end_km <= start_km:
        raise ValueError(f"_altitude_taper: end_km ({end_km}) must be > start_km ({start_km})")
    frac = np.clip((altitude - start_km) / (end_km - start_km), 0.0, 1.0)
    return 1.0 - frac * (1.0 - floor)


def _gaussian_smoothing_matrix(distance: np.ndarray, scale: float | np.ndarray) -> np.ndarray:
    """Row-normalized Gaussian-kernel smoothing matrix from a pairwise
    ``distance`` matrix and a length ``scale`` (same units) -- a scalar
    (uniform scale for every row) or a 1-D array of length
    ``distance.shape[0]`` (one scale per target/row point, e.g. an
    altitude-dependent smoothing length). A row with ``scale <= 0`` gets
    no smoothing at all (that row becomes a one-hot identity row, exactly
    reproducing the old scalar behavior's ``np.eye`` short-circuit)."""
    scale = np.broadcast_to(np.asarray(scale, dtype=float), (distance.shape[0],))
    identity_rows = scale <= 0
    with np.errstate(divide="ignore", invalid="ignore"):
        K = np.exp(-0.5 * (distance / scale[:, None]) ** 2)
    if identity_rows.any():
        K[identity_rows] = np.eye(distance.shape[0])[identity_rows]
    return K / K.sum(axis=1, keepdims=True)


def _smoothed_normalized_noise(
    shape: tuple[int, int, int],
    altitude: np.ndarray,
    geo: np.ndarray,
    vertical_scale_km: float | np.ndarray,
    horizontal_scale_km: float | np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """i.i.d. per-member noise, vertically+horizontally Gaussian-smoothed,
    then renormalized per (height, geo) point to exact zero-mean/unit-std
    across members (see module docstring, point 3).

    ``vertical_scale_km``/``horizontal_scale_km`` may each be a scalar or
    a 1-D array of length ``shape[0]`` (one value per altitude level --
    the altitude-dependent smoothing-length generalization). The vertical
    kernel already varies naturally by row (each row of ``dh`` *is* one
    altitude level), so a vector there costs nothing extra. The
    horizontal kernel operates on the (geo, geo) point cloud, which has
    no height axis of its own, so an altitude-dependent horizontal scale
    needs one (geo, geo) matrix per *distinct* value actually used --
    built once per unique value (a single matrix in the common constant
    -profile case, identical cost to before)."""
    W = rng.standard_normal(size=shape)

    dh = np.abs(altitude[:, None] - altitude[None, :])
    K_v = _gaussian_smoothing_matrix(dh, vertical_scale_km)
    W_v = np.einsum('ij,jgm->igm', K_v, W)

    dist_h = _haversine_km(geo[:, 0], geo[:, 1])
    horizontal_scale_km = np.broadcast_to(np.asarray(horizontal_scale_km, dtype=float), (shape[0],))
    W_hv = np.empty_like(W_v)
    for scale in np.unique(horizontal_scale_km):
        mask = horizontal_scale_km == scale
        K_h = _gaussian_smoothing_matrix(dist_h, float(scale))
        W_hv[mask] = np.einsum('ij,hjm->him', K_h, W_v[mask])

    mean_pt = W_hv.mean(axis=2, keepdims=True)
    centered = W_hv - mean_pt
    std_pt = centered.std(axis=2, keepdims=True)
    std_pt = np.where(std_pt < 1e-12, 1.0, std_pt)
    return centered / std_pt


def apply_diagonal_boost(
    edp_samples,
    amplitude: float | None,
    vertical_scale_km: float | np.ndarray = 30.0,
    horizontal_scale_km: float | np.ndarray = 200.0,
    rng: np.random.Generator | None = None,
    log_space: bool = False,
    taper_start_km: float = 400.0,
    taper_end_km: float = 700.0,
    taper_floor: float = 0.1,
):
    """
    Return a copy of ``edp_samples`` with a smoothed, per-point-std-scaled
    random field added to every member's raw ``EDPs``, before any
    parameterization is fit.

    Parameters
    ----------
    edp_samples : EDPSamples
        The raw (un-parameterized) ensemble -- must be applied before
        ``Parameterized_EDPSamples`` is built (see module docstring).
    amplitude : float or None
        The injected perturbation's per-point standard deviation, as a
        fraction of that point's own ensemble standard deviation in
        whichever space it's applied (linear density, or ``log10``
        density if ``log_space=True``) (``0``/``None`` -- returns
        ``edp_samples`` unchanged, a no-op).
    vertical_scale_km : float or np.ndarray
        Gaussian smoothing length along the altitude coordinate (km) --
        a scalar (uniform at every altitude), or a 1-D array of length
        ``edp_samples.altitude`` (one value per altitude level, i.e. an
        altitude-dependent smoothing length).
    horizontal_scale_km : float or np.ndarray
        Gaussian smoothing length over the horizontal point cloud (km,
        great-circle distance) -- handles the unstructured/mesh-based
        horizontal grid directly, no regular-grid assumption. Scalar or
        per-altitude-level array, same shape convention as
        ``vertical_scale_km``.
    rng : numpy.random.Generator, optional
        Defaults to an unseeded generator; pass one explicitly for
        reproducible comparisons (this codebase's standing lesson from
        the inter-batch-inflation and batch-order investigations).
    log_space : bool
        ``False`` (default): perturb linear density directly, clipped to
        stay positive -- validated to genuinely help for ``raw``, but
        causes severe corruption for ``log10``-based styles (see module
        docstring). ``True``: perturb ``log10(density)`` instead and
        convert back via ``10**(...)`` -- no clipping ever needed, matches
        what ``density_10ex``/``PCA_*_10ex`` actually fit.
    taper_start_km, taper_end_km, taper_floor : float
        Altitude taper on ``amplitude`` (see module docstring) --
        ``amplitude`` applies at full strength at/below
        ``taper_start_km``, linearly falls to ``amplitude * taper_floor``
        by ``taper_end_km``, and stays at that floor above. Defaults
        (400km/700km/0.1) target TEC's F2-peak-dominated sensitivity;
        pass ``taper_floor=0.0`` for no boosting at all above
        ``taper_end_km``, or ``taper_start_km`` larger than the grid's own
        max altitude for effectively no taper (full amplitude everywhere).

    Notes
    -----
    IRI2020 marks heights/members it can't compute a valid density for
    (confirmed on real data: below ~80km, scattered member-by-member --
    not a clean per-altitude cutoff) with a ``-1.0`` sentinel rather than
    omitting them. Found 2026-11-21: with ``log_space=True``,
    ``np.log10(-1.0)`` is NaN, which then propagates through the
    parameterization fit into the EnKF analysis step and surfaces there
    as ``LinAlgError: SVD did not converge`` -- far from this function,
    and only when a style's grid reaches down into IRI2020's invalid
    range (e.g. SPLINE's ``h0=60km`` grids), which is why ``raw``-style,
    higher-floor-grid runs never hit it. Those entries are excluded
    entirely here: never contributing to a point's std, never perturbed,
    and passed through to the output completely unchanged (not even
    re-clipped), so this function never needs to know IRI2020's exact
    valid range or sentinel value beyond "not positive".

    Returns
    -------
    EDPSamples
        A deep copy with boosted ``EDPs``; ``edp_samples`` itself is left
        untouched. Returned as-is (no copy) when ``amplitude`` is falsy.
    """
    if not amplitude:
        return edp_samples

    rng = rng or np.random.default_rng()

    X = edp_samples.edps                      # (n_height, n_geo, n_members)
    altitude = edp_samples.altitude            # (n_height,)
    geo = edp_samples.geolocation              # (n_geo, 2) == [lon, lat] degrees

    valid = X > 0                              # False at IRI2020's invalid/sentinel entries (see Notes)

    base = np.log10(np.where(valid, X, 1.0)) if log_space else X
    masked_base = np.where(valid, base, np.nan)
    with warnings.catch_warnings(), np.errstate(invalid="ignore"):
        # A point with zero valid members (e.g. IRI2020's real-data 60km
        # level, where every member is invalid) hits nanstd's own
        # "Degrees of freedom <= 0" warning -- expected and handled by
        # the nan_to_num below, not a sign of a problem.
        warnings.filterwarnings("ignore", message="Degrees of freedom <= 0 for slice")
        std_hg = np.nanstd(masked_base, axis=2)   # (n_height, n_geo); NaN only where a point has zero valid members
    std_hg = np.nan_to_num(std_hg, nan=0.0)        # no valid members at that point -> no perturbation there

    normalized = _smoothed_normalized_noise(
        X.shape, altitude, geo, vertical_scale_km, horizontal_scale_km, rng,
    )

    taper = _altitude_taper(altitude, taper_start_km, taper_end_km, taper_floor)   # (n_height,)
    effective_amplitude = amplitude * taper                                        # (n_height,)
    perturbation = effective_amplitude[:, None, None] * std_hg[:, :, None] * normalized
    base_boosted = base + perturbation
    X_boosted_candidate = (
        10.0 ** base_boosted if log_space else np.clip(base_boosted, a_min=_DENSITY_FLOOR, a_max=None)
    )
    X_boosted = np.where(valid, X_boosted_candidate, X)   # invalid entries pass through untouched

    boosted = edp_samples.copy(deep=True)
    var_name = boosted.VAR_EDPS
    boosted[var_name] = (boosted[var_name].dims, X_boosted.astype(boosted[var_name].dtype))
    return boosted


def reconstruct_boosted_edp_samples(base_path: str | Path, cfg_or_params):
    """Reconstruct a boosted ensemble from its *unboosted* base file plus
    the exact boost parameters used, instead of re-saving the full
    boosted netCDF every run (refactoring plan Phase 1 -- the
    "save live OR recompute from recorded parameters" pattern, same
    shape as the Tier R versioned-fallback principle elsewhere in this
    plan).

    Parameters
    ----------
    base_path : str or Path
        The *unboosted* ``EDPSamples`` file this boost was applied on top
        of (e.g. the hour folder's canonical ``edp_samples.nc``).
    cfg_or_params : CycleConfig, or any object/mapping with the same
        attribute/key names
        Read generically by attribute (or by key, for a plain ``dict`` --
        e.g. one loaded straight from a saved ``{label}_config.json``):
        ``diagonal_boost_amplitude``, ``diagonal_boost_vertical_scale_km``,
        ``diagonal_boost_horizontal_scale_km``, ``diagonal_boost_log_space``,
        ``diagonal_boost_taper_start_km``, ``diagonal_boost_taper_end_km``,
        ``diagonal_boost_taper_floor``, ``diagonal_boost_rng_seed``.
        Deliberately **not** a fixed positional/keyword signature of its
        own -- if ``CycleConfig``'s boost parameterization grows (e.g. the
        scalar -> altitude-dependent-array generalization
        ``diagonal_boost_vertical_scale_km``/``diagonal_boost_horizontal_scale_km``
        already support), whatever value is recorded for that field is
        just passed through unchanged to ``apply_diagonal_boost`` (which
        already accepts either shape), with no change needed here.

    Returns
    -------
    EDPSamples
        The base ensemble, unmodified, if ``diagonal_boost_amplitude`` is
        falsy (no boost was applied) -- same no-op convention as
        ``apply_diagonal_boost``. Otherwise the reconstructed boosted
        ensemble.

    Notes
    -----
    Only bit-exact when run under the **same code version** that produced
    the original boosted file and with the identical
    ``diagonal_boost_rng_seed`` -- an unseeded original (``rng_seed=None``)
    can never be exactly reproduced, by construction. See
    ``cycle_config.git_provenance()`` for a way to detect (not prevent) a
    code-version mismatch between the base file's run and a
    reconstruction attempt.
    """
    import edp_samples as E

    def _get(name, default=None):
        if isinstance(cfg_or_params, dict):
            return cfg_or_params.get(name, default)
        return getattr(cfg_or_params, name, default)

    amplitude = _get("diagonal_boost_amplitude")
    base = E.EDPSamples.fromNetCDF(str(base_path))
    if not amplitude:
        return base

    rng = np.random.default_rng(_get("diagonal_boost_rng_seed"))
    return apply_diagonal_boost(
        base, amplitude,
        vertical_scale_km=_get("diagonal_boost_vertical_scale_km", 30.0),
        horizontal_scale_km=_get("diagonal_boost_horizontal_scale_km", 200.0),
        rng=rng,
        log_space=_get("diagonal_boost_log_space", False),
        taper_start_km=_get("diagonal_boost_taper_start_km", 400.0),
        taper_end_km=_get("diagonal_boost_taper_end_km", 700.0),
        taper_floor=_get("diagonal_boost_taper_floor", 0.1),
    )
