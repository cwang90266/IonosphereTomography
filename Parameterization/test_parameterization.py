# -*- coding: utf-8 -*-
"""
Pytest suite for Parameterization.py.

Organized to mirror the module verification plan (Module_Verification_Plan.md,
section 4.3): round trips, finite-difference Jacobian checks per parameterization
style, and Parameterized_EDPSamples wiring (construction, error diagnostics,
NetCDF round trip). Several tests are explicit regressions for bugs found only
by running the code (not by reading it):

- the ANCHOR forward model silently treating log10(NmF2)/log10(NmE) as if they
  were already linear densities (~10 orders of magnitude off);
- the PCA maps never re-applying the mean get_PCA subtracts internally, so even
  full-rank reconstruction silently dropped the ensemble mean;
- get_PCA's retaining_threshold direction and the .shape()/.keys() typos that
  made every PCA/ANCHOR code path raise before it could even run.

Run with:  /opt/anaconda3/bin/python3 -m pytest Parameterization/ -q
(the project's numpy/xarray/scipy/tqdm/pyproj/cartopy stack lives in the
base conda environment, not the system python3 -- see conftest.py).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import brentq

import Parameterization as P
from edp_samples import EDPSamples


# ===========================================================================
# Shared helpers and fixtures
# ===========================================================================

def relative_error(analytic: np.ndarray, numeric: np.ndarray, floor: float = 1e-8) -> np.ndarray:
    """Elementwise |analytic - numeric| / max(|analytic|, |numeric|, floor)."""
    denom = np.maximum(np.maximum(np.abs(analytic), np.abs(numeric)), floor)
    return np.abs(analytic - numeric) / denom


@pytest.fixture(scope="module")
def altitude_full_span() -> np.ndarray:
    """Altitude grid spanning all four ANCHOR regions (E-layer through topside)."""
    return np.linspace(80.0, 700.0, 200)


@pytest.fixture(scope="module")
def single_anchor_params() -> np.ndarray:
    """
    One hand-picked, well-separated ANCHOR parameter vector (order matches
    ANCHOR_PARAM_LABELS): log10_NmF2, hmF2, H0, gamma, B0, B1, log10_NmE, hmE.
    """
    return np.array([11.0, 300.0, 60.0, 0.5, 90.0, 1.5, 10.0, 105.0])


@pytest.fixture(scope="module")
def rng() -> np.random.Generator:
    return np.random.default_rng(12345)


@pytest.fixture(scope="module")
def small_anchor_ensemble(rng):
    """
    (8, n_geo, n_sample) ensemble of random-but-physical ANCHOR parameter
    vectors, small enough that per-profile ANCHOR fitting stays fast.
    """
    n_geo, n_sample = 2, 3
    params = np.empty((8, n_geo, n_sample))
    for ig in range(n_geo):
        for isamp in range(n_sample):
            params[:, ig, isamp] = [
                rng.uniform(10.5, 11.5), rng.uniform(250, 350), rng.uniform(40, 80),
                rng.uniform(0.3, 0.8), rng.uniform(60, 120), rng.uniform(1.0, 2.5),
                rng.uniform(9.5, 10.5), rng.uniform(95, 115),
            ]
    return params


@pytest.fixture(scope="module")
def synthetic_edpsamples(small_anchor_ensemble):
    """
    A small, self-consistent EDPSamples built without the Fortran driver:
    EDPs are generated analytically by the ANCHOR forward model itself, so
    downstream ANCHOR fits have a known, in-family ground truth to recover.
    """
    n_alt = 50
    altitude = np.linspace(100.0, 700.0, n_alt)
    geo, mesh = EDPSamples.genRectangularArea(-10, 10, 5, 0, 10, 5)
    n_geo = geo.shape[0]
    n_sample = small_anchor_ensemble.shape[2]

    # Broadcast the (8, 2, 3) fixture ensemble out to the actual mesh's n_geo
    # by tiling/truncating -- keeps the fixture's params reusable regardless
    # of exactly how many vertices genRectangularArea produces.
    reps = int(np.ceil(n_geo / small_anchor_ensemble.shape[1]))
    params = np.tile(small_anchor_ensemble, (1, reps, 1))[:, :n_geo, :]

    edps = P._ne_profile_derivatives(altitude, params, partial=False)
    feature_edps = np.zeros((len(EDPSamples.FEATURE_LABEL), n_geo, n_sample))

    sp = pd.DataFrame({
        "hour": [12] * n_sample, "f107": [120.0] * n_sample,
        "ap": [10.0] * n_sample, "ig12": [80.0] * n_sample, "rz12": [70.0] * n_sample,
    })
    sp.attrs = {}

    return EDPSamples(
        DateTime="2026-01-01T12:00:00", geo_type="Rectangle",
        altitude=altitude, sampling_parameters=sp,
        minLon=-10, maxLon=10, dLon=5, minLat=0, maxLat=10, dLat=5,
        edps=edps, feature_edps=feature_edps,
    )


ALL_STYLES = ["density_10ex", "ANCHOR", "PCA_1D", "PCA_1D_10ex", "PCA_3D", "PCA_3D_10ex",
              "PCA_1D_pow", "PCA_3D_pow"]
PCA_STYLES = ["PCA_1D", "PCA_1D_10ex", "PCA_3D", "PCA_3D_10ex", "PCA_1D_pow", "PCA_3D_pow"]
POW_STYLES = ["PCA_1D_pow", "PCA_3D_pow"]
TEST_ALPHA = 2.0   # fixed unit-test alpha; independent of whatever default the
                    # real-data sweep eventually settles on for production use.


def _hyper_params_for(style: str) -> dict | None:
    if style in POW_STYLES:
        return {"retaining_threshold": 0.999, "alpha": TEST_ALPHA}
    if style in PCA_STYLES:
        return {"retaining_threshold": 0.999}
    return None


@pytest.fixture(scope="module")
def parameterized_by_style(synthetic_edpsamples):
    """One Parameterized_EDPSamples per style, built once and reused read-only."""
    return {
        style: P.Parameterized_EDPSamples(
            synthetic_edpsamples, style=style, hyper_params=_hyper_params_for(style)
        )
        for style in ALL_STYLES
    }


# ===========================================================================
# density_10ex
# ===========================================================================

class TestDensity10ex:
    def test_round_trip_above_floor(self):
        density = np.array([1e5, 1e8, 1e10, 1e11, 3.7e11])
        recon = P.density_10ex(P.log10_param(density.copy()))
        assert np.allclose(recon, density, rtol=1e-10)

    def test_clamps_below_floor(self):
        density = np.array([1.0, 100.0, 1e3])   # all below 10**4
        recon = P.density_10ex(P.log10_param(density.copy()))
        assert np.allclose(recon, 1e4)

    def test_does_not_mutate_input(self):
        density = np.array([1.0, 1e5, 1e10])
        original = density.copy()
        _ = P.log10_param(density)
        assert np.array_equal(density, original), "log10_param mutated its input array"

        log10_density = np.array([1.0, 4.0, 10.0])
        original = log10_density.copy()
        _ = P.density_10ex(log10_density)
        assert np.array_equal(log10_density, original), "density_10ex mutated its input array"

    def test_jacobian_matches_finite_difference(self):
        p = np.array([4.5, 8.0, 11.0])   # strictly above the floor
        eps = 1e-6
        fd = (P.density_10ex(p + eps) - P.density_10ex(p - eps)) / (2 * eps)
        analytic = P.Jacobian_density_10ex(p)
        assert np.allclose(fd, analytic, rtol=1e-4)

    def test_jacobian_is_zero_below_floor(self):
        # density_10ex is constant (clamped) below the floor, so its true
        # local derivative there is zero -- not ln(10)*floor.
        p = np.array([1.0, 3.0, 3.9999])
        jac = P.Jacobian_density_10ex(p, minlog10Density=4.0)
        assert np.allclose(jac, 0.0)


# ===========================================================================
# density_pow
# ===========================================================================

class TestDensityPow:
    @pytest.mark.parametrize("alpha", [1.2, 1.5, 2.0, 3.0])
    def test_round_trip_nonnegative_branch(self, alpha):
        density = np.array([0.0, 1e5, 1e8, 1e10, 1e11, 3.7e11])
        x = P.pow_param(density.copy(), alpha)
        recon = P.density_pow(x, alpha)
        assert np.allclose(recon, density, rtol=1e-10)

    @pytest.mark.parametrize("alpha", [1.2, 1.5, 2.0, 3.0])
    def test_always_nonnegative_for_mixed_sign_x(self, alpha, rng):
        # The core motivating property: unlike the linear PCA styles,
        # density_pow can never go negative, however negative x is.
        x = rng.normal(scale=1e6, size=1000)
        x = np.concatenate([x, [-1e12, 0.0, 1e12]])
        density = P.density_pow(x, alpha)
        assert np.all(density >= 0.0)

    def test_does_not_mutate_input(self):
        x = np.array([-2.0, 0.0, 3.0])
        original = x.copy()
        _ = P.density_pow(x, 2.0)
        assert np.array_equal(x, original), "density_pow mutated its input array"

    @pytest.mark.parametrize("alpha", [1.2, 1.5, 2.0, 3.0])
    def test_jacobian_matches_finite_difference(self, alpha):
        # Mixed-sign x, away from 0 (checked separately below).
        x = np.array([-11.0, -3.5, -0.5, 0.5, 3.5, 11.0])
        eps = 1e-6
        fd = (P.density_pow(x + eps, alpha) - P.density_pow(x - eps, alpha)) / (2 * eps)
        analytic = P.Jacobian_density_pow(x, alpha)
        assert np.allclose(fd, analytic, rtol=1e-4)

    @pytest.mark.parametrize("alpha", [1.2, 1.5, 2.0, 3.0])
    def test_differentiable_at_zero(self, alpha):
        """
        The property that motivates alpha > 1 over plain alpha = 1 (i.e.
        plain ``|x|``, not differentiable at 0): the one-sided finite
        differences approaching x=0 from above and below must converge to
        the *same* limit (0), and that limit must match the analytic
        Jacobian evaluated exactly at x=0.
        """
        analytic_at_zero = P.Jacobian_density_pow(np.array([0.0]), alpha)[0]
        assert analytic_at_zero == 0.0

        for eps in (1e-2, 1e-4, 1e-6):
            fd_right = (P.density_pow(np.array([eps]), alpha)[0] - 0.0) / eps
            fd_left = (0.0 - P.density_pow(np.array([-eps]), alpha)[0]) / eps
            # Both one-sided slopes -> 0 as eps -> 0 (alpha > 1 means
            # |eps|^(alpha-1) -> 0), and they agree with each other to
            # within the slopes' own shrinking magnitude.
            assert abs(fd_right) < eps ** (alpha - 1.0) * 10
            assert abs(fd_left) < eps ** (alpha - 1.0) * 10


# ===========================================================================
# ANCHOR forward model
# ===========================================================================

class TestAnchorForwardModel:
    def test_shape_single_profile(self, altitude_full_span, single_anchor_params):
        Ne = P._ne_profile_derivatives(altitude_full_span, single_anchor_params, partial=False)
        assert Ne.shape == altitude_full_span.shape

    def test_shape_ensemble(self, altitude_full_span, small_anchor_ensemble):
        Ne = P._ne_profile_derivatives(altitude_full_span, small_anchor_ensemble, partial=False)
        assert Ne.shape == (len(altitude_full_span),) + small_anchor_ensemble.shape[1:]

    def test_density_is_nonnegative(self, altitude_full_span, small_anchor_ensemble):
        Ne = P._ne_profile_derivatives(altitude_full_span, small_anchor_ensemble, partial=False)
        assert np.all(Ne >= 0.0)

    def test_magnitude_matches_log10_nmf2(self, altitude_full_span, single_anchor_params):
        """
        Regression: NmF2/NmE are stored as log10(density); the forward model
        must exponentiate them before use. A prior version of this function
        used the raw stored value directly, giving Ne ~ 11 instead of ~1e11
        for log10_NmF2 = 11.0.
        """
        Ne = P._ne_profile_derivatives(altitude_full_span, single_anchor_params, partial=False)
        expected_order = 10.0 ** single_anchor_params[0]   # ~1e11
        assert Ne.max() > 0.1 * expected_order
        assert Ne.max() < 10.0 * expected_order

    def test_continuous_across_region_boundaries(self, single_anchor_params):
        hmE, h_ST, hmF2 = P.anchor_region_boundaries(single_anchor_params)
        fine_alt = np.linspace(80.0, 700.0, 5000)
        Ne = P._ne_profile_derivatives(fine_alt, single_anchor_params, partial=False)
        jumps = np.abs(np.diff(Ne))
        step_scale = np.median(np.abs(Ne)) * 0.05 + 1.0
        # No single altitude step should produce a discontinuous jump far
        # larger than neighbouring steps -- catches a mismatched region
        # formula at hmE/h_ST/hmF2 without requiring an exact tolerance.
        assert jumps.max() < 50 * np.median(jumps) + step_scale

    def test_partial_false_returns_density_only(self, altitude_full_span, single_anchor_params):
        result = P._ne_profile_derivatives(altitude_full_span, single_anchor_params, partial=False)
        assert isinstance(result, np.ndarray)

    def test_partial_true_returns_density_and_jacobian(self, altitude_full_span, single_anchor_params):
        Ne, dNe_dP = P._ne_profile_derivatives(altitude_full_span, single_anchor_params, partial=True)
        assert Ne.shape == altitude_full_span.shape
        assert dNe_dP.shape == (len(altitude_full_span), 8)
        # Regression: a prior version left Ne all-zero on this code path
        # (the real Jacobian was computed but the density fill was skipped).
        assert np.any(Ne > 0)

    def test_invalid_leading_dimension_raises(self, altitude_full_span):
        with pytest.raises(ValueError):
            P._ne_profile_derivatives(altitude_full_span, np.zeros(7), partial=False)


# ===========================================================================
# ANCHOR Jacobian: finite-difference checks, one region-spanning case per parameter
# ===========================================================================

# Per-parameter step size and looseness tuned to each parameter's natural scale.
_ANCHOR_FD_EPS = {
    "log10_NmF2": 1e-4, "hmF2": 1e-3, "H0": 1e-3, "gamma": 1e-4,
    "B0": 1e-3, "B1": 1e-4, "log10_NmE": 1e-4, "hmE": 1e-3,
}


class TestAnchorJacobian:
    @pytest.mark.parametrize("label", P.ANCHOR_PARAM_LABELS)
    def test_matches_finite_difference(self, altitude_full_span, single_anchor_params, label):
        k = P.ANCHOR_PARAM_LABELS.index(label)
        eps = _ANCHOR_FD_EPS[label]

        _, dNe_dP = P._ne_profile_derivatives(altitude_full_span, single_anchor_params, partial=True)
        analytic = dNe_dP[:, k]

        p_plus = single_anchor_params.copy(); p_plus[k] += eps
        p_minus = single_anchor_params.copy(); p_minus[k] -= eps
        Ne_plus = P._ne_profile_derivatives(altitude_full_span, p_plus, partial=False)
        Ne_minus = P._ne_profile_derivatives(altitude_full_span, p_minus, partial=False)
        fd = (Ne_plus - Ne_minus) / (2 * eps)

        err = relative_error(analytic, fd, floor=1.0)
        # A handful of points sit exactly on a region boundary, where the
        # piecewise model's derivative is only continuous, not smooth,
        # inflating the two-sided finite difference; require agreement
        # almost everywhere rather than at the single worst point.
        assert np.percentile(err, 99) < 0.01, (
            f"{label}: 99th-percentile relative error {np.percentile(err, 99):.4g} "
            f"(max {err.max():.4g} at altitude {altitude_full_span[np.argmax(err)]:.1f} km)"
        )

    @pytest.mark.parametrize("label", ["log10_NmF2", "log10_NmE", "B1"])
    def test_bounded_and_matches_fd_when_nme_exceeds_nmf2(self, altitude_full_span, single_anchor_params, label):
        """
        Regression: with NmE >= NmF2 the h_ST bisection pins h_ST at hmF2
        (x_ST == 0, so d ln f/dx == 0 there) and the implicit-derivative
        terms used to divide by a 1e-30 guard, giving entries ~1e30x the
        profile's own peak density -- enough to overflow the Kalman gain
        on real data (2025-10-16 09-10 UTC, ROI 4000 km).
        """
        p = single_anchor_params.copy()
        p[6] = p[0] + 0.5                       # log10_NmE > log10_NmF2
        k = P.ANCHOR_PARAM_LABELS.index(label)
        eps = _ANCHOR_FD_EPS[label]

        Ne, dNe_dP = P._ne_profile_derivatives(altitude_full_span, p, partial=True)
        assert np.all(np.isfinite(dNe_dP))
        assert np.abs(dNe_dP).max() < 100.0 * Ne.max()

        p_plus = p.copy(); p_plus[k] += eps
        p_minus = p.copy(); p_minus[k] -= eps
        fd = (P._ne_profile_derivatives(altitude_full_span, p_plus, partial=False)
              - P._ne_profile_derivatives(altitude_full_span, p_minus, partial=False)) / (2 * eps)
        err = relative_error(dNe_dP[:, k], fd, floor=1.0)
        assert np.percentile(err, 99) < 0.01

    def test_bounded_across_default_bounds(self, altitude_full_span):
        rng = np.random.default_rng(0)
        lo = np.array([P.ANCHOR_DEFAULT_BOUNDS[k][0] for k in P.ANCHOR_PARAM_LABELS])
        hi = np.array([P.ANCHOR_DEFAULT_BOUNDS[k][1] for k in P.ANCHOR_PARAM_LABELS])
        params = lo[:, None] + (hi - lo)[:, None] * rng.random((8, 500))
        Ne, dNe_dP = P._ne_profile_derivatives(altitude_full_span, params, partial=True)
        assert np.all(np.isfinite(dNe_dP))
        ratio = np.abs(dNe_dP).max(axis=(0, 1)) / np.maximum(Ne.max(axis=0), 1.0)
        assert ratio.max() < 1e6


class TestAnchorBoundsClipping:
    def test_density_and_jacobian_evaluated_inside_bounds(self, altitude_full_span, single_anchor_params):
        """Assimilation steps can leave the fit bounds; the ANCHOR style
        evaluates at the bound-projected point."""
        ep = P.EDP_Parameterization(style="ANCHOR", hyper_params=None)
        out = single_anchor_params.copy()
        out[5] = -3.0                           # B1 below its 0.5 lower bound
        out[0] = 20.0                           # log10_NmF2 above its 13.0 upper bound
        projected = out.copy()
        projected[5] = P.ANCHOR_DEFAULT_BOUNDS["B1"][0]
        projected[0] = P.ANCHOR_DEFAULT_BOUNDS["log10_NmF2"][1]

        np.testing.assert_allclose(
            ep.get_density(out, alt=altitude_full_span),
            P._ne_profile_derivatives(altitude_full_span, projected, partial=False),
        )
        _, jac = ep.get_Jacobian(out, alt=altitude_full_span)
        _, jac_ref = P._ne_profile_derivatives(altitude_full_span, projected, partial=True)
        np.testing.assert_allclose(jac, jac_ref)


# ===========================================================================
# ANCHOR region boundaries / bisection
# ===========================================================================

class TestAnchorRegionBoundaries:
    def test_hst_matches_independent_root_finder(self, single_anchor_params):
        NmF2 = 10.0 ** single_anchor_params[0]
        hmF2 = single_anchor_params[1]
        B0 = single_anchor_params[4]
        B1 = single_anchor_params[5]
        NmE = 10.0 ** single_anchor_params[6]

        def g(x):
            return NmF2 * np.exp(-(x ** B1)) / np.cosh(x) - NmE

        x_ref = brentq(g, 1e-6, 100.0)
        h_ST_ref = hmF2 - x_ref * B0

        _, h_ST, _ = P.anchor_region_boundaries(single_anchor_params)
        assert h_ST == pytest.approx(h_ST_ref, abs=0.05)

    def test_boundaries_ordered(self, small_anchor_ensemble):
        hmE, h_ST, hmF2 = P.anchor_region_boundaries(small_anchor_ensemble)
        assert np.all(hmE <= h_ST + 1e-9)
        assert np.all(h_ST <= hmF2 + 1e-9)

    def test_scalar_params_return_python_floats(self, single_anchor_params):
        hmE, h_ST, hmF2 = P.anchor_region_boundaries(single_anchor_params)
        assert all(isinstance(v, float) for v in (hmE, h_ST, hmF2))


# ===========================================================================
# ANCHOR inversion (_fit_iri_params / _fit_iri_params_ensemble)
# ===========================================================================

class TestAnchorFit:
    def test_recovers_profile_within_tolerance(self, altitude_full_span, single_anchor_params):
        """
        Fit-then-forward round trip: the fitted parameters need not match the
        truth exactly (the fit is a heuristic nonlinear optimization with
        weakly-identifiable parameters like B0/gamma), but regenerating a
        profile from them should closely reproduce the original in log10-space.
        """
        Ne_true = P._ne_profile_derivatives(altitude_full_span, single_anchor_params, partial=False)
        fitted = P._fit_iri_params(Ne_true, altitude_full_span, P.ANCHOR_DEFAULT_BOUNDS)
        Ne_fit = P._ne_profile_derivatives(altitude_full_span, fitted, partial=False)

        log_rmse = np.sqrt(np.nanmean(
            (np.log10(np.maximum(Ne_true, 1.0)) - np.log10(np.maximum(Ne_fit, 1.0))) ** 2
        ))
        assert log_rmse < 0.1

    def test_ensemble_wrapper_shape(self, altitude_full_span, small_anchor_ensemble):
        Ne = P._ne_profile_derivatives(altitude_full_span, small_anchor_ensemble, partial=False)
        fitted = P._fit_iri_params_ensemble(Ne, altitude_full_span, P.ANCHOR_DEFAULT_BOUNDS,
                                             show_progress=False)
        assert fitted.shape == small_anchor_ensemble.shape

    def test_fitted_params_respect_bounds(self, altitude_full_span, small_anchor_ensemble):
        Ne = P._ne_profile_derivatives(altitude_full_span, small_anchor_ensemble, partial=False)
        fitted = P._fit_iri_params_ensemble(Ne, altitude_full_span, P.ANCHOR_DEFAULT_BOUNDS,
                                             show_progress=False)
        for k, label in enumerate(P.ANCHOR_PARAM_LABELS):
            lo, hi = P.ANCHOR_DEFAULT_BOUNDS[label]
            assert np.all(fitted[k] >= lo - 1e-9) and np.all(fitted[k] <= hi + 1e-9)


# ===========================================================================
# PCA machinery
# ===========================================================================

class TestGetPCA:
    def test_retains_dominant_modes_by_cumulative_variance(self, rng):
        # A rank-3 ensemble embedded in 40-D state space: three orthogonal
        # directions carrying essentially all the variance, plus tiny noise.
        n_state, n_sample = 40, 12
        basis = np.linalg.qr(rng.normal(size=(n_state, 3)))[0]
        coeffs = rng.normal(scale=10.0, size=(3, n_sample))
        edps = basis @ coeffs + rng.normal(scale=1e-6, size=(n_state, n_sample))

        PCA, mean, diag = P.get_PCA(edps, 0.999)
        assert diag.n_retained <= 4   # 3 real modes (+ maybe 1 for the noise floor)
        assert diag.cumulative_variance_ratio[diag.n_retained - 1] >= 0.999

    def test_more_components_never_increase_reconstruction_error(self, rng):
        edps = rng.normal(size=(30, 20)) + 500.0
        errs = []
        for thr in (0.3, 0.6, 0.9, 0.99, 0.999):
            PCA, mean, diag = P.get_PCA(edps, thr)
            recon = P.PCA2EDP_1D(P.EDP2PCA_1D(edps, PCA, mean=mean), PCA, mean=mean)
            errs.append(float(np.sqrt(np.mean((edps - recon) ** 2))))
        assert all(errs[i] >= errs[i + 1] - 1e-9 for i in range(len(errs) - 1))

    def test_full_retention_round_trip_preserves_mean(self, rng):
        """
        Regression: PCA2EDP_1D/EDP2PCA_1D previously ignored the mean
        get_PCA subtracts internally, so even full-rank reconstruction
        silently dropped the ensemble's mean profile.
        """
        edps = rng.normal(size=(25, 15)) + 500.0   # mean far from zero
        PCA, mean, diag = P.get_PCA(edps, 1.0)
        recon = P.PCA2EDP_1D(P.EDP2PCA_1D(edps, PCA, mean=mean), PCA, mean=mean)
        assert recon.mean() == pytest.approx(edps.mean(), abs=1e-6)
        assert np.sqrt(np.mean((edps - recon) ** 2)) < 1e-6

    def test_mean_none_is_backward_compatible(self, rng):
        """mean=None (the default) must reproduce the pre-mean-fix behaviour
        exactly -- a caller that already handles centering itself, or an
        externally-fit zero-mean basis, shouldn't be forced to pass one.
        Uses a full-rank basis so the round trip is exact regardless of mean
        handling (a truncated basis would lose information on its own,
        independent of the mean question this test targets)."""
        edps_zero_mean = np.array([[1.0, -1.0], [2.0, -2.0], [0.5, -0.5]])
        PCA = np.eye(3)   # full rank: lossless for any input, mean or not
        state = P.EDP2PCA_1D(edps_zero_mean, PCA, mean=None, linear=True)
        recon = P.PCA2EDP_1D(state, PCA, mean=None, linear=True)
        assert np.allclose(recon, edps_zero_mean)


class TestPCAJacobians1D:
    @pytest.mark.parametrize("linear", [True, False])
    def test_matches_finite_difference(self, rng, linear):
        n_alt, nPCA, nPts = 40, 4, 3
        PCA = rng.normal(size=(n_alt, nPCA))
        mean = rng.normal(scale=5.0, size=n_alt)
        state = rng.normal(size=(nPCA, nPts))

        jac = P.PCA2EDP_1D_map(state, PCA, mean=mean, linear=linear)
        eps = 1e-6
        max_err = 0.0
        for k in range(nPCA):
            for j in range(nPts):
                sp = state.copy(); sp[k, j] += eps
                sm = state.copy(); sm[k, j] -= eps
                fd = (P.PCA2EDP_1D(sp, PCA, mean=mean, linear=linear)[:, j]
                      - P.PCA2EDP_1D(sm, PCA, mean=mean, linear=linear)[:, j]) / (2 * eps)
                max_err = max(max_err, np.max(relative_error(jac[:, k, j], fd)))
        assert max_err < 1e-5

    @pytest.mark.parametrize("alpha", [1.2, 2.0, 3.0])
    def test_matches_finite_difference_pow(self, rng, alpha):
        """
        Regression target: the pow-branch Jacobian must be evaluated at the
        *signed* pre-abs x (recovered via the linear decode), not at the
        already-|.|-ed density -- reusing density the way the log10 branch
        does would silently flatten this to a wrong, always-nonnegative
        Jacobian. ``state`` is plain ``rng.normal`` so ``x = PCA@state+mean``
        naturally lands on both sides of zero -- this test would fail on
        that wrong implementation for roughly half the (k, j) entries.
        """
        n_alt, nPCA, nPts = 40, 4, 3
        PCA = rng.normal(size=(n_alt, nPCA))
        mean = rng.normal(scale=5.0, size=n_alt)
        state = rng.normal(size=(nPCA, nPts))

        jac = P.PCA2EDP_1D_map(state, PCA, mean=mean, alpha=alpha)
        eps = 1e-6
        max_err = 0.0
        for k in range(nPCA):
            for j in range(nPts):
                sp = state.copy(); sp[k, j] += eps
                sm = state.copy(); sm[k, j] -= eps
                fd = (P.PCA2EDP_1D(sp, PCA, mean=mean, alpha=alpha)[:, j]
                      - P.PCA2EDP_1D(sm, PCA, mean=mean, alpha=alpha)[:, j]) / (2 * eps)
                max_err = max(max_err, np.max(relative_error(jac[:, k, j], fd)))
        assert max_err < 1e-5

    def test_pow_density_always_nonnegative(self, rng):
        n_alt, nPCA, nPts = 40, 4, 200
        PCA = rng.normal(size=(n_alt, nPCA))
        mean = rng.normal(scale=5.0, size=n_alt)
        state = rng.normal(scale=10.0, size=(nPCA, nPts))
        density = P.PCA2EDP_1D(state, PCA, mean=mean, alpha=2.0)
        assert np.all(density >= 0.0)


class TestPCAJacobians3D:
    @pytest.mark.parametrize("linear", [True, False])
    def test_matches_finite_difference(self, rng, linear):
        n_alt, n_geo, nPCA, nSample = 15, 6, 3, 2
        PCA = rng.normal(size=(n_alt, n_geo, nPCA))
        mean = rng.normal(scale=5.0, size=(n_alt, n_geo))
        state = rng.normal(size=(nPCA, nSample))

        jac = P.PCA2EDP_3D_map(state, PCA, mean=mean, linear=linear)
        eps = 1e-6
        max_err = 0.0
        for k in range(nPCA):
            for j in range(nSample):
                sp = state.copy(); sp[k, j] += eps
                sm = state.copy(); sm[k, j] -= eps
                fd = (P.PCA2EDP_3D(sp, PCA, mean=mean, linear=linear)[:, :, j]
                      - P.PCA2EDP_3D(sm, PCA, mean=mean, linear=linear)[:, :, j]) / (2 * eps)
                max_err = max(max_err, np.max(relative_error(jac[:, :, k, j], fd)))
        assert max_err < 1e-5

    @pytest.mark.parametrize("alpha", [1.2, 2.0, 3.0])
    def test_matches_finite_difference_pow(self, rng, alpha):
        """3D analogue of TestPCAJacobians1D's same-named test -- see its
        docstring for what this specifically guards against."""
        n_alt, n_geo, nPCA, nSample = 15, 6, 3, 2
        PCA = rng.normal(size=(n_alt, n_geo, nPCA))
        mean = rng.normal(scale=5.0, size=(n_alt, n_geo))
        state = rng.normal(size=(nPCA, nSample))

        jac = P.PCA2EDP_3D_map(state, PCA, mean=mean, alpha=alpha)
        eps = 1e-6
        max_err = 0.0
        for k in range(nPCA):
            for j in range(nSample):
                sp = state.copy(); sp[k, j] += eps
                sm = state.copy(); sm[k, j] -= eps
                fd = (P.PCA2EDP_3D(sp, PCA, mean=mean, alpha=alpha)[:, :, j]
                      - P.PCA2EDP_3D(sm, PCA, mean=mean, alpha=alpha)[:, :, j]) / (2 * eps)
                max_err = max(max_err, np.max(relative_error(jac[:, :, k, j], fd)))
        assert max_err < 1e-5

    def test_pow_density_always_nonnegative(self, rng):
        n_alt, n_geo, nPCA, nSample = 15, 6, 3, 200
        PCA = rng.normal(size=(n_alt, n_geo, nPCA))
        mean = rng.normal(scale=5.0, size=(n_alt, n_geo))
        state = rng.normal(scale=10.0, size=(nPCA, nSample))
        density = P.PCA2EDP_3D(state, PCA, mean=mean, alpha=2.0)
        assert np.all(density >= 0.0)


# ===========================================================================
# EDP_Parameterization registry
# ===========================================================================

class TestEDPParameterizationRegistry:
    def test_density_10ex_default_hyper_params(self):
        ep = P.EDP_Parameterization(style="density_10ex", hyper_params=None)
        assert ep.hyper_params["minlog10Density"] == 4.0

    def test_density_10ex_empty_dict_also_gets_defaults(self):
        """Regression: hyper_params={} (falsy, not None) previously skipped
        default-filling entirely, raising KeyError deep inside get_density."""
        ep = P.EDP_Parameterization(style="density_10ex", hyper_params={})
        assert ep.hyper_params["minlog10Density"] == 4.0

    def test_anchor_default_bounds(self):
        ep = P.EDP_Parameterization(style="ANCHOR", hyper_params=None)
        assert ep.hyper_params == P.ANCHOR_DEFAULT_BOUNDS

    def test_anchor_partial_override_merges_with_defaults(self):
        ep = P.EDP_Parameterization(style="ANCHOR", hyper_params={"hmF2": [150.0, 500.0]})
        assert ep.hyper_params["hmF2"] == [150.0, 500.0]
        assert ep.hyper_params["B0"] == P.ANCHOR_DEFAULT_BOUNDS["B0"]  # untouched default

    @pytest.mark.parametrize("style", PCA_STYLES)
    def test_pca_style_requires_pca_in_hyper_params(self, style):
        with pytest.raises(ValueError):
            P.EDP_Parameterization(style=style, hyper_params={})

    def test_pca_1d_wrong_ndim_raises(self, rng):
        with pytest.raises(ValueError):
            P.EDP_Parameterization(style="PCA_1D", hyper_params={"PCA": rng.normal(size=(5, 3, 2))})

    def test_pca_3d_wrong_ndim_raises(self, rng):
        with pytest.raises(ValueError):
            P.EDP_Parameterization(style="PCA_3D", hyper_params={"PCA": rng.normal(size=(5, 3))})

    @pytest.mark.parametrize("style", POW_STYLES)
    def test_pow_style_missing_alpha_raises(self, style, rng):
        ndim = 2 if style == "PCA_1D_pow" else 3
        pca_shape = (5, 3) if ndim == 2 else (5, 4, 3)
        with pytest.raises(ValueError):
            P.EDP_Parameterization(style=style, hyper_params={"PCA": rng.normal(size=pca_shape)})

    @pytest.mark.parametrize("style", POW_STYLES)
    @pytest.mark.parametrize("alpha", [1.0, 0.5, -2.0, "2.0", True])
    def test_pow_style_invalid_alpha_raises(self, style, alpha, rng):
        ndim = 2 if style == "PCA_1D_pow" else 3
        pca_shape = (5, 3) if ndim == 2 else (5, 4, 3)
        with pytest.raises(ValueError):
            P.EDP_Parameterization(
                style=style, hyper_params={"PCA": rng.normal(size=pca_shape), "alpha": alpha})

    @pytest.mark.parametrize("style", POW_STYLES)
    def test_pow_style_valid_alpha_accepted(self, style, rng):
        ndim = 2 if style == "PCA_1D_pow" else 3
        pca_shape = (5, 3) if ndim == 2 else (5, 4, 3)
        ep = P.EDP_Parameterization(
            style=style, hyper_params={"PCA": rng.normal(size=pca_shape), "alpha": 2.0})
        assert ep.hyper_params["alpha"] == 2.0

    def test_unknown_style_raises(self):
        with pytest.raises(ValueError):
            P.EDP_Parameterization(style="not_a_style", hyper_params=None)

    def test_density_10ex_reconstruction_error_near_zero(self):
        ep = P.EDP_Parameterization(style="density_10ex")
        density = np.array([1e5, 1e8, 1e10, 1e11])
        residual, density_hat = ep.reconstruction_error(density)
        assert np.allclose(residual, 0.0, atol=1e-3)
        assert np.allclose(density_hat, density, rtol=1e-6)


# ===========================================================================
# Parameterized_EDPSamples
# ===========================================================================

class TestParameterizedEDPSamples:
    @pytest.mark.parametrize("style", ALL_STYLES)
    def test_construction_produces_expected_param_vec_dims(self, parameterized_by_style, style):
        pe = parameterized_by_style[style]
        assert "param_vec" in pe.EDPSamples.data_vars
        assert pe.style == style

    def test_does_not_mutate_original_edpsamples(self, synthetic_edpsamples):
        original_vars = set(synthetic_edpsamples.data_vars)
        _ = P.Parameterized_EDPSamples(synthetic_edpsamples, style="density_10ex")
        assert set(synthetic_edpsamples.data_vars) == original_vars, (
            "Parameterized_EDPSamples must not add variables to the caller's "
            "original EDPSamples object"
        )

    @pytest.mark.parametrize("style", ALL_STYLES)
    def test_error_summary_has_expected_keys(self, parameterized_by_style, style):
        summary = parameterized_by_style[style].error_summary()
        for key in ("style", "rmse_overall", "rmse_by_altitude", "max_abs_error"):
            assert key in summary
        if style == "ANCHOR":
            assert "rmse_by_region" in summary
            for region in ("topside", "bottomside", "intermediate", "E_layer"):
                assert region in summary["rmse_by_region"]
        if style in PCA_STYLES:
            assert "n_retained_components" in summary

    @pytest.mark.parametrize("style", ["density_10ex", "PCA_1D", "PCA_3D", "PCA_1D_pow"])
    def test_netcdf_round_trip_preserves_param_vec(self, parameterized_by_style, style, tmp_path):
        pe = parameterized_by_style[style]
        path = tmp_path / f"{style}.nc"
        pe.saveNetCDF(str(path))
        pe2 = P.Parameterized_EDPSamples.fromNetCDF(str(path))

        assert pe2.style == style
        pv1 = pe.EDPSamples["param_vec"].to_numpy()
        pv2 = pe2.EDPSamples["param_vec"].to_numpy()
        assert pv1.shape == pv2.shape
        assert np.allclose(pv1, pv2, rtol=1e-5)
        if style == "PCA_1D_pow":
            # Confirms the generic hyper_params netCDF round-trip (no
            # PCA_*_pow-specific save/load code) actually carries 'alpha'
            # through, since get_density/get_parameter are meaningless
            # without it.
            assert pe2.Parameterization.hyper_params["alpha"] == pe.Parameterization.hyper_params["alpha"]

    def test_anchor_netcdf_round_trip_reuses_param_vec_without_refitting(self, synthetic_edpsamples, tmp_path, monkeypatch):
        """Regression for a real bug: from_xarray/fromNetCDF used to call
        the full constructor unconditionally, which for 'ANCHOR' re-fits
        the entire per-profile Chapman model from scratch even though the
        file already has param_vec saved -- a confirmed real cost
        (doubled full-scale ANCHOR runtime in a sibling bug,
        reconstruction_error()'s now-fixed version of the same mistake).
        Fixed via Parameterized_EDPSamples.__init__'s new param_vec=
        passthrough; this test confirms the fit function is never called
        during the round trip, not just that the numbers happen to match."""
        pe = P.Parameterized_EDPSamples(synthetic_edpsamples, style="ANCHOR")
        path = tmp_path / "anchor.nc"
        pe.saveNetCDF(str(path))

        def _boom(*args, **kwargs):
            raise AssertionError("_fit_iri_params_ensemble should not be called when loading "
                                  "a Parameterized_EDPSamples that already has a saved param_vec")
        monkeypatch.setattr(P, "_fit_iri_params_ensemble", _boom)

        pe2 = P.Parameterized_EDPSamples.fromNetCDF(str(path))
        assert pe2.style == "ANCHOR"
        pv1 = pe.EDPSamples["param_vec"].to_numpy()
        pv2 = pe2.EDPSamples["param_vec"].to_numpy()
        np.testing.assert_array_equal(pv1, pv2)

    def test_reuses_prefit_pca_basis_without_recomputing(self, synthetic_edpsamples):
        pe1 = P.Parameterized_EDPSamples(synthetic_edpsamples, style="PCA_1D",
                                          hyper_params={"retaining_threshold": 0.999})
        pca = pe1.Parameterization.hyper_params["PCA"]
        mean = pe1.Parameterization.hyper_params["PCA_mean"]

        pe2 = P.Parameterized_EDPSamples(synthetic_edpsamples, style="PCA_1D",
                                          hyper_params={"PCA": pca, "PCA_mean": mean})
        assert np.array_equal(pe2.Parameterization.hyper_params["PCA"], pca)
        pv1 = pe1.EDPSamples["param_vec"].to_numpy()
        pv2 = pe2.EDPSamples["param_vec"].to_numpy()
        assert np.allclose(pv1, pv2, rtol=1e-8)

    def test_pca_style_without_threshold_or_pca_raises(self, synthetic_edpsamples):
        with pytest.raises(ValueError):
            P.Parameterized_EDPSamples(synthetic_edpsamples, style="PCA_1D", hyper_params={})


# ===========================================================================
# PCA_1D_10ex_ISR (ISR_Integration_Plan.md Section 4.1.2): mechanically
# identical to PCA_1D_10ex, except it always requires a pre-fit PCA/PCA_mean
# and never fits a basis from the ensemble it's given -- kept out of
# ALL_STYLES/PCA_STYLES above since those parametrized tests assume every
# PCA style accepts a bare 'retaining_threshold', which this one
# deliberately rejects.
# ===========================================================================

class TestPCA1D10exISRStyle:
    def test_matches_pca_1d_10ex_given_the_same_basis(self, synthetic_edpsamples):
        """Not a new parameterization -- same math, different basis
        provenance. Given literally the same PCA/mean, PCA_1D_10ex_ISR
        must reproduce PCA_1D_10ex's param_vec/density exactly."""
        baseline = P.Parameterized_EDPSamples(
            synthetic_edpsamples, style="PCA_1D_10ex", hyper_params={"retaining_threshold": 0.999},
        )
        pca = baseline.Parameterization.hyper_params["PCA"]
        mean = baseline.Parameterization.hyper_params["PCA_mean"]

        isr_style = P.Parameterized_EDPSamples(
            synthetic_edpsamples, style="PCA_1D_10ex_ISR", hyper_params={"PCA": pca, "PCA_mean": mean},
        )
        pv_baseline = baseline.EDPSamples["param_vec"].to_numpy()
        pv_isr = isr_style.EDPSamples["param_vec"].to_numpy()
        assert np.allclose(pv_baseline, pv_isr, rtol=1e-10)

        density_baseline = baseline.Parameterization.get_density(pv_baseline)
        density_isr = isr_style.Parameterization.get_density(pv_isr)
        assert np.allclose(density_baseline, density_isr, rtol=1e-10)

    def test_param_vec_dims_match_pca_1d_10ex(self, synthetic_edpsamples):
        baseline = P.Parameterized_EDPSamples(
            synthetic_edpsamples, style="PCA_1D_10ex", hyper_params={"retaining_threshold": 0.999},
        )
        pca = baseline.Parameterization.hyper_params["PCA"]
        isr_style = P.Parameterized_EDPSamples(
            synthetic_edpsamples, style="PCA_1D_10ex_ISR", hyper_params={"PCA": pca},
        )
        assert isr_style.EDPSamples["param_vec"].shape == baseline.EDPSamples["param_vec"].shape

    def test_rejects_retaining_threshold_alone(self, synthetic_edpsamples):
        """The defining behavioral difference from every other PCA_* style:
        a bare 'retaining_threshold' (no 'PCA') is accepted by
        PCA_1D_10ex/PCA_3D_10ex (fits a basis from this dataset's own
        ensemble) but must be rejected here -- this style exists
        specifically so an ISR-derived basis is never silently replaced by
        one fit from the IRI2020 ensemble it's handed."""
        with pytest.raises(ValueError, match="pre-fit 'PCA'"):
            P.Parameterized_EDPSamples(
                synthetic_edpsamples, style="PCA_1D_10ex_ISR", hyper_params={"retaining_threshold": 0.999},
            )

    def test_rejects_empty_hyper_params(self, synthetic_edpsamples):
        with pytest.raises(ValueError):
            P.Parameterized_EDPSamples(synthetic_edpsamples, style="PCA_1D_10ex_ISR", hyper_params={})

    def test_bare_edp_parameterization_also_requires_pca(self, rng):
        with pytest.raises(ValueError):
            P.EDP_Parameterization(style="PCA_1D_10ex_ISR", hyper_params={})

    def test_wrong_ndim_pca_raises(self, rng):
        with pytest.raises(ValueError):
            P.EDP_Parameterization(style="PCA_1D_10ex_ISR", hyper_params={"PCA": rng.normal(size=(5, 3, 2))})


# ===========================================================================
# Diagnostic plots: smoke tests only (headless backend via conftest.py)
# ===========================================================================

class TestDiagnosticPlots:
    @pytest.mark.parametrize("style", ALL_STYLES)
    def test_plot_reconstruction_profile(self, parameterized_by_style, style):
        import matplotlib.pyplot as plt
        axes = parameterized_by_style[style].plot_reconstruction_profile(sample_idx=0, geo_idx=0)
        assert axes is not None
        plt.close("all")

    @pytest.mark.parametrize("style", ALL_STYLES)
    def test_plot_reconstruction_error_statistics(self, parameterized_by_style, style):
        import matplotlib.pyplot as plt
        axes = parameterized_by_style[style].plot_reconstruction_error_statistics()
        assert axes is not None
        plt.close("all")

    @pytest.mark.parametrize("style", PCA_STYLES)
    def test_plot_pca_spectrum(self, parameterized_by_style, style):
        import matplotlib.pyplot as plt
        axes = parameterized_by_style[style].plot_pca_spectrum()
        assert axes is not None
        plt.close("all")

    def test_plot_pca_spectrum_without_diagnostics_raises(self, rng):
        PCA = rng.normal(size=(10, 3))
        ep = P.EDP_Parameterization(style="PCA_1D", hyper_params={"PCA": PCA})
        with pytest.raises(ValueError):
            ep.plot_pca_spectrum()


# ===========================================================================
# 'SPLINE' style (Documentation/Spline_Basis_Knot_Optimization_Plan.md
# Phase 6) -- a dedicated fixture/class rather than folding into
# ALL_STYLES/parameterized_by_style above, since its hyper_params shape
# (a grid file, not retaining_threshold/alpha) and its one real behavioral
# quirk (the h0 boundary sample reconstructs as exactly 0 by construction,
# see error_summary's docstring) don't fit that shared harness cleanly.
# ===========================================================================

import json

from knot_optimization import GRID_FILE_VERSION


def _write_spline_grid_file(path, grid_km, fit_space="linear", alpha=None,
                             minlog10Density=4.0, degree=3, n_top_H=3):
    payload = {
        "grid_file_version": GRID_FILE_VERSION,
        "grid_km": list(grid_km),
        "degree": degree,
        "representation": "ratio",
        "fit_space": fit_space,
        "alpha": alpha,
        "minlog10Density": minlog10Density,
        "boundary_conditions": {
            "lower": "Ne(h0)=0", "upper": "dNe/dh(h1)=0",
            "reference_mean": "column", "n_top_H": n_top_H,
        },
    }
    path.write_text(json.dumps(payload))
    return path


def _chapman_like_edpsamples(rng, n_alt=85, n_sample=60, h0=60.0, h1=900.0, hm=300.0, H=100.0,
                              noise_std=0.02):
    """A smooth, always-positive, boundary-respecting (near-zero at h0,
    smoothly decaying at h1) synthetic ensemble -- unlike ANCHOR's
    bottomside-heavy profile (synthetic_edpsamples above), this actually
    satisfies the SPLINE grid's Ne(h0)~0 assumption, so round-trip error
    isn't dominated by the expected, documented h0 artifact. dLon=dLat=5
    matches _make_rectangle_with_mesh's own convention (test_output.py) --
    genRectangularArea's 3rd/6th args are the grid *spacing* in degrees,
    not a vertex count, so this must match the EDPSamples(...) call below
    exactly or the two independently-derived n_geo values disagree."""
    altitude = np.linspace(h0, h1, n_alt)
    geo, _ = EDPSamples.genRectangularArea(-10, 10, 5, 0, 10, 5)
    n_geo = geo.shape[0]
    z = (altitude - hm) / H
    base = (1e11 * np.exp(0.5 * (1 - z - np.exp(-z))))[:, None, None]
    noise = rng.normal(0.0, noise_std, size=(n_alt, n_geo, n_sample))
    edps = np.clip(base * (1 + noise), 1e6, None)
    feature_edps = np.zeros((len(EDPSamples.FEATURE_LABEL), n_geo, n_sample))

    sp = pd.DataFrame({
        "hour": [12] * n_sample, "f107": [120.0] * n_sample,
        "ap": [10.0] * n_sample, "ig12": [80.0] * n_sample, "rz12": [70.0] * n_sample,
    })
    sp.attrs = {}
    return EDPSamples(
        DateTime="2026-01-01T12:00:00", geo_type="Rectangle",
        altitude=altitude, sampling_parameters=sp,
        minLon=-10, maxLon=10, dLon=5, minLat=0, maxLat=10, dLat=5,
        edps=edps, feature_edps=feature_edps,
    )


SPLINE_GRID_KM = [60.0, 100.0, 150.0, 200.0, 300.0, 450.0, 650.0, 900.0]


class TestSplineStyleValidation:
    def test_missing_everything_raises(self, rng):
        edp = _chapman_like_edpsamples(rng, n_sample=5)
        with pytest.raises(ValueError, match="grid_file_path"):
            P.Parameterized_EDPSamples(edp, style="SPLINE", hyper_params={})

    def test_edp_parameterization_alone_requires_resolved_hyper_params(self):
        with pytest.raises(ValueError, match="Spline_B"):
            P.EDP_Parameterization(style="SPLINE", hyper_params={})


class TestSplineStyleRoundTrip:
    @pytest.mark.parametrize("fit_space,alpha", [("linear", None), ("pow", 2.0), ("log10", None)])
    def test_reconstruction_error_small_excluding_h0(self, rng, tmp_path, fit_space, alpha):
        edp = _chapman_like_edpsamples(rng, n_sample=80)
        grid_file = _write_spline_grid_file(tmp_path / "grid.json", SPLINE_GRID_KM,
                                            fit_space=fit_space, alpha=alpha)
        pes = P.Parameterized_EDPSamples(
            edp, style="SPLINE", hyper_params={"grid_file_path": str(grid_file)},
        )
        residual, _ = pes.reconstruction_error(in_log10=True)
        rmse_excl_h0 = float(np.sqrt(np.nanmean(residual[1:] ** 2)))
        # fit_space='log10' combined with the grid file's lower_bc=True
        # (Ne(h0)=0) is a documented upstream characteristic, not a bug:
        # KnotOptimizationConfig.__post_init__ warns that "the lower value
        # is the log10 floor ... which makes the spline overshoot near
        # h0. Consider lower_bc=False for log10." -- that overshoot
        # elevates nearby-h0 error even after excluding h0 itself, so
        # log10 gets a looser tolerance here than linear/pow.
        assert rmse_excl_h0 < (0.3 if fit_space == "log10" else 0.1)

    def test_n_free_equals_grid_points_for_cubic(self, rng, tmp_path):
        edp = _chapman_like_edpsamples(rng, n_sample=20)
        grid_file = _write_spline_grid_file(tmp_path / "grid.json", SPLINE_GRID_KM)
        pes = P.Parameterized_EDPSamples(edp, style="SPLINE", hyper_params={"grid_file_path": str(grid_file)})
        n_free = pes.EDPSamples["param_vec"].shape[0]
        assert n_free == len(SPLINE_GRID_KM)   # K-2 = n+m-3 = n for cubic (m=3)


class TestSplineStyleBasisVariesPerColumn:
    def test_different_columns_get_different_basis(self, rng, tmp_path):
        """The constrained basis depends on each column's own topside
        scale height (plan §1.3a) -- confirms Spline_B actually varies
        across geo columns rather than silently sharing one basis
        (the bug this per-column design is most exposed to)."""
        n_sample = 60
        altitude = np.linspace(60.0, 900.0, 85)
        geo, _ = EDPSamples.genRectangularArea(-10, 10, 5, 0, 10, 5)
        n_geo = geo.shape[0]
        z = (altitude[:, None] - 300.0) / np.linspace(60.0, 160.0, n_geo)[None, :]   # H varies per column
        base = (1e11 * np.exp(0.5 * (1 - z - np.exp(-z))))[:, :, None]
        noise = rng.normal(0.0, 0.02, size=(85, n_geo, n_sample))
        edps = np.clip(base * (1 + noise), 1e6, None)
        feature_edps = np.zeros((len(EDPSamples.FEATURE_LABEL), n_geo, n_sample))
        sp = pd.DataFrame({
            "hour": [12] * n_sample, "f107": [120.0] * n_sample,
            "ap": [10.0] * n_sample, "ig12": [80.0] * n_sample, "rz12": [70.0] * n_sample,
        })
        sp.attrs = {}
        edp = EDPSamples(
            DateTime="2026-01-01T12:00:00", geo_type="Rectangle",
            altitude=altitude, sampling_parameters=sp,
            minLon=-10, maxLon=10, dLon=5, minLat=0, maxLat=10, dLat=5,
            edps=edps, feature_edps=feature_edps,
        )
        grid_file = _write_spline_grid_file(tmp_path / "grid.json", SPLINE_GRID_KM)
        pes = P.Parameterized_EDPSamples(edp, style="SPLINE", hyper_params={"grid_file_path": str(grid_file)})

        B = pes.EDPSamples["Spline_B"].to_numpy()   # (n_height, n_free, n_geo)
        assert not np.allclose(B[:, :, 0], B[:, :, -1])


class TestSplineStyleJacobian:
    @pytest.mark.parametrize("fit_space,alpha", [("linear", None), ("pow", 2.0), ("log10", None)])
    def test_matches_finite_difference(self, rng, tmp_path, fit_space, alpha):
        edp = _chapman_like_edpsamples(rng, n_sample=30)
        grid_file = _write_spline_grid_file(tmp_path / "grid.json", SPLINE_GRID_KM,
                                            fit_space=fit_space, alpha=alpha)
        pes = P.Parameterized_EDPSamples(edp, style="SPLINE", hyper_params={"grid_file_path": str(grid_file)})
        param = pes.Parameterization

        a0 = pes.EDPSamples["param_vec"].to_numpy()[:, :, 0]   # (n_free, n_geo), single member
        kind, jac = param.get_Jacobian(a0)
        assert kind == "block_diagonal"

        n_free, n_geo = a0.shape
        eps = 1e-5
        max_err = 0.0
        # Mixed-sign check at a handful of (k, g) entries -- for 'pow'/'log10'
        # the scale factor must be evaluated at the signed ratio y = B@a,
        # not at the already-mean-scaled density (same class of bug the
        # PCA_*_pow styles' own Jacobian tests guard against).
        rng2 = np.random.default_rng(1)
        checks = [(rng2.integers(0, n_free), rng2.integers(0, n_geo)) for _ in range(6)]
        for k, g in checks:
            ap = a0.copy(); ap[k, g] += eps
            am = a0.copy(); am[k, g] -= eps
            fd = (param.get_density(ap)[:, g] - param.get_density(am)[:, g]) / (2 * eps)
            max_err = max(max_err, np.max(relative_error(jac[:, k, g], fd)))
        assert max_err < 1e-4


class TestSplineStyleNetCDFRoundTrip:
    def test_spline_arrays_and_decode_survive_round_trip(self, rng, tmp_path):
        edp = _chapman_like_edpsamples(rng, n_sample=20)
        grid_file = _write_spline_grid_file(tmp_path / "grid.json", SPLINE_GRID_KM)
        pes = P.Parameterized_EDPSamples(edp, style="SPLINE", hyper_params={"grid_file_path": str(grid_file)})

        nc_path = tmp_path / "pes.nc"
        pes.saveNetCDF(str(nc_path))
        pes2 = P.Parameterized_EDPSamples.fromNetCDF(str(nc_path))

        np.testing.assert_array_equal(
            pes.EDPSamples["Spline_B"].to_numpy(), pes2.EDPSamples["Spline_B"].to_numpy(),
        )
        np.testing.assert_array_equal(
            pes.EDPSamples["Spline_mean"].to_numpy(), pes2.EDPSamples["Spline_mean"].to_numpy(),
        )
        np.testing.assert_array_equal(
            pes.EDPSamples["Spline_grid"].to_numpy(), pes2.EDPSamples["Spline_grid"].to_numpy(),
        )

        d1 = pes.Parameterization.get_density(pes.EDPSamples["param_vec"].to_numpy())
        d2 = pes2.Parameterization.get_density(pes2.EDPSamples["param_vec"].to_numpy())
        np.testing.assert_array_equal(d1, d2)   # no recompute-from-edps on reload

    def test_pow_alpha_round_trips_and_log10_alpha_stays_absent(self, rng, tmp_path):
        edp = _chapman_like_edpsamples(rng, n_sample=10)
        grid_file = _write_spline_grid_file(tmp_path / "grid.json", SPLINE_GRID_KM,
                                            fit_space="pow", alpha=3.0)
        pes = P.Parameterized_EDPSamples(edp, style="SPLINE", hyper_params={"grid_file_path": str(grid_file)})
        pes.saveNetCDF(str(tmp_path / "pes.nc"))
        pes2 = P.Parameterized_EDPSamples.fromNetCDF(str(tmp_path / "pes.nc"))
        assert pes2.Parameterization.hyper_params["Spline_alpha"] == 3.0
        assert pes2.Parameterization.hyper_params["Spline_fit_space"] == "pow"


class TestSplineStyleFlavorAliases:
    """2026-12-02 user request: named aliases (SPLINE_Linear/SPLINE_log10/
    SPLINE_pow1p1/SPLINE_pow_2) so several spline flavors can share one
    cfg.styles list/run without colliding on the bare 'SPLINE' name --
    each alias must behave identically to 'SPLINE' (same underlying
    EDP_Parameterization(style='SPLINE', ...) code path), while keeping
    its own distinct name for display/attrs/output file naming."""

    def test_is_spline_style_recognizes_every_alias_and_the_base_style(self):
        assert P.is_spline_style("SPLINE")
        for alias in P.SPLINE_STYLE_ALIASES:
            assert P.is_spline_style(alias)
        assert not P.is_spline_style("ANCHOR")
        assert not P.is_spline_style("PCA_3D_10ex")

    @pytest.mark.parametrize("alias", list(P.SPLINE_STYLE_ALIASES))
    def test_alias_reconstructs_identically_to_bare_spline(self, rng, tmp_path, alias):
        edp = _chapman_like_edpsamples(rng, n_sample=20)
        grid_file = _write_spline_grid_file(tmp_path / "grid.json", SPLINE_GRID_KM)

        pes_base = P.Parameterized_EDPSamples(
            edp, style="SPLINE", hyper_params={"grid_file_path": str(grid_file)},
        )
        pes_alias = P.Parameterized_EDPSamples(
            edp, style=alias, hyper_params={"grid_file_path": str(grid_file)},
        )

        np.testing.assert_array_equal(
            pes_base.EDPSamples["param_vec"].to_numpy(), pes_alias.EDPSamples["param_vec"].to_numpy(),
        )
        d_base = pes_base.Parameterization.get_density(pes_base.EDPSamples["param_vec"].to_numpy())
        d_alias = pes_alias.Parameterization.get_density(pes_alias.EDPSamples["param_vec"].to_numpy())
        np.testing.assert_array_equal(d_base, d_alias)

    @pytest.mark.parametrize("alias", list(P.SPLINE_STYLE_ALIASES))
    def test_alias_name_preserved_for_display_and_attrs(self, rng, tmp_path, alias):
        edp = _chapman_like_edpsamples(rng, n_sample=10)
        grid_file = _write_spline_grid_file(tmp_path / "grid.json", SPLINE_GRID_KM)
        pes = P.Parameterized_EDPSamples(edp, style=alias, hyper_params={"grid_file_path": str(grid_file)})

        assert pes.style == alias
        assert pes.Parameterization.style == "SPLINE"   # translated at the EDP_Parameterization boundary
        assert pes.EDPSamples.attrs["Parameterization_style"] == alias

    @pytest.mark.parametrize("alias", list(P.SPLINE_STYLE_ALIASES))
    def test_alias_missing_grid_file_path_raises_with_its_own_name(self, rng, alias):
        edp = _chapman_like_edpsamples(rng, n_sample=5)
        with pytest.raises(ValueError, match=alias):
            P.Parameterized_EDPSamples(edp, style=alias, hyper_params={})

    def test_two_flavors_coexist_from_the_same_edp_samples(self, rng, tmp_path):
        """The actual scenario motivating these aliases: two different
        spline flavors built from the SAME shared EDPSamples/altitude
        grid in what would be one run's style loop, without either one's
        hyper_params/attrs bleeding into the other."""
        edp = _chapman_like_edpsamples(rng, n_sample=15)
        grid_linear = _write_spline_grid_file(tmp_path / "grid_linear.json", SPLINE_GRID_KM, fit_space="linear")
        grid_log10 = _write_spline_grid_file(tmp_path / "grid_log10.json", SPLINE_GRID_KM, fit_space="log10")

        pes_linear = P.Parameterized_EDPSamples(
            edp, style="SPLINE_Linear", hyper_params={"grid_file_path": str(grid_linear)},
        )
        pes_log10 = P.Parameterized_EDPSamples(
            edp, style="SPLINE_log10", hyper_params={"grid_file_path": str(grid_log10)},
        )

        assert pes_linear.style == "SPLINE_Linear"
        assert pes_log10.style == "SPLINE_log10"
        assert pes_linear.Parameterization.hyper_params["Spline_fit_space"] == "linear"
        assert pes_log10.Parameterization.hyper_params["Spline_fit_space"] == "log10"
        assert not np.allclose(
            pes_linear.EDPSamples["param_vec"].to_numpy(), pes_log10.EDPSamples["param_vec"].to_numpy(),
        )

    def test_round_trips_through_netcdf_keeping_its_alias(self, rng, tmp_path):
        edp = _chapman_like_edpsamples(rng, n_sample=12)
        grid_file = _write_spline_grid_file(tmp_path / "grid.json", SPLINE_GRID_KM)
        pes = P.Parameterized_EDPSamples(
            edp, style="SPLINE_pow1p1", hyper_params={"grid_file_path": str(grid_file)},
        )
        pes.saveNetCDF(str(tmp_path / "pes.nc"))
        pes2 = P.Parameterized_EDPSamples.fromNetCDF(str(tmp_path / "pes.nc"))

        assert pes2.style == "SPLINE_pow1p1"
        np.testing.assert_array_equal(
            pes.EDPSamples["param_vec"].to_numpy(), pes2.EDPSamples["param_vec"].to_numpy(),
        )
