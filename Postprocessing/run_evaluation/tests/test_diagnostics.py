"""Milestone M6: S10 attribution, S11/S11b fits, S13 waviness, sparse Jacobian composition."""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from Postprocessing.run_evaluation import fitting as F
from Postprocessing.run_evaluation.extractors.s10 import attribution
from Postprocessing.run_evaluation.extractors.s11b import inconsistent, robust_z
from Postprocessing.run_evaluation.reductions import count_peaks

P10 = {"s10.align_threshold": 0.3, "s10.dominance_share": 0.5, "s10.closure_max": 0.2}


# ---- S10 ----------------------------------------------------------------------------------------------
def test_s10_closure_exact_and_alignment():
    rng = np.random.default_rng(0)
    K = 20
    I = rng.normal(size=(5, K)) * 1e10
    I[0] *= 10                                                     # one dominant entry
    delta = I.sum(axis=0)                                          # the parts add up exactly
    d = {"isr": (I[0].copy(), np.ones(K, bool)), "iono": (-I[0].copy(), np.arange(K) < 10)}
    s, ent = attribution(I, list("abcde"), delta, d, P10)
    assert s["closure"] == pytest.approx(0.0, abs=1e-12) and s["s10_reliable"]
    assert s["dominated"] and s["top1_share"] > 0.5
    assert ent[0]["align_isr"] == pytest.approx(1.0) and ent[0]["align_iono"] == pytest.approx(-1.0)
    assert s["n_toward_isr"] >= 1 and s["n_away_iono"] >= 1
    s2, _ = attribution(I, list("abcde"), 2 * delta, d, P10)       # parts add up to half the change
    assert s2["closure"] == pytest.approx(0.5) and not s2["s10_reliable"]


def test_s10_cancellation_and_conflict():
    K = 10
    v = np.ones(K)
    I = np.stack([v, v, -0.5 * v])
    s, ent = attribution(I, ["a", "b", "c"], I.sum(axis=0), {}, P10)
    assert s["cancellation"] == pytest.approx(1 - 1.5 / 2.5)
    assert s["conflict_share"] == pytest.approx(0.5 / 2.5) and ent[2]["align_net"] == pytest.approx(-1.0)


# ---- sparse Jacobian composition ------------------------------------------------------------------------
@pytest.mark.parametrize("case", ["diagonal", "block", "dense"])
def test_compose_sparse_matches_engine(case):
    from Ensemble_Kalman_Engine.jacobian_utils import compose_observation_jacobian
    rng = np.random.default_rng(1)
    K, V, n_obs = 6, 7, 9
    H = sp.random(n_obs, K * V, density=0.3, random_state=2, format="csr")
    if case == "diagonal":
        ps, jac = (K, V), rng.normal(size=(K, V))
    elif case == "block":
        ps, jac = (3, V), rng.normal(size=(K, 3, V))
    else:
        ps, jac = (5,), rng.normal(size=(K, V, 5))
    ref = compose_observation_jacobian(H.toarray(), jac, ps, K, V)
    got = F.compose_sparse(H, jac, ps, K, V)
    got = got.toarray() if sp.issparse(got) else got
    assert np.allclose(got, ref)


def test_gate_interp_matrix():
    L, inside = F.gate_interp_matrix([50.0, 65.0, 100.0, 950.0], np.array([60.0, 70.0, 100.0, 900.0]))
    assert inside.tolist() == [False, True, True, False]
    assert np.allclose(L, [[0.5, 0.5, 0, 0], [0, 0, 1, 0]])


# ---- S11 / S11b with a synthetic style -------------------------------------------------------------------
class LogStyle:
    """Synthetic style: state = log10 density on the grid, param_shape (K, V) (local, diagonal Jacobian)."""

    def __init__(self, K, V):
        self.n_height, self.n_geo, self.param_shape = K, V, (K, V)

    def decode(self, x):
        return 10.0 ** np.asarray(x, dtype=float)

    def get_jacobian_array(self, x):
        X = np.asarray(x, dtype=float).reshape(self.param_shape)
        return "diagonal", np.log(10.0) * 10.0 ** X


def test_s11_exact_representation_gives_zero_misfit():
    K, V = 15, 4
    z = np.linspace(100, 800, K)
    op = LogStyle(K, V)
    truth = 11.5 - ((z - 300) / 300) ** 2
    obs_z = np.linspace(120, 780, 40)
    obs = 10 ** np.interp(obs_z, z, truth)
    x0 = np.full(K * V, 11.0)
    fit = F.station_fit(op, (K, V), [x0], [1], [1.0], z, obs_z, obs, np.ones(obs_z.size))
    assert fit["ok"] and np.sqrt(np.mean(fit["resid_log"] ** 2)) < 1e-6
    assert fit["n_params"] == K                                     # local: only the station vertex's column


def test_s11b_flags_the_biased_profile():
    rng = np.random.default_rng(3)
    K, V = 10, 6
    op = LogStyle(K, V)
    n_prof, rays_per = 12, 15
    H = sp.random(n_prof * rays_per, K * V, density=0.4, random_state=4, format="csr") * 1e-5
    x_true = 11 + 0.3 * rng.normal(size=K * V)
    y = H @ 10 ** x_true + rng.normal(scale=0.5, size=H.shape[0])
    obs = np.repeat(np.arange(n_prof), rays_per)
    y[obs == 7] += 5.0                                              # one profile with a 5 TECU bias
    fit = F.tec_fit(op, (K, V), H, y, np.full(y.shape, 1.0), np.full(K * V, 11.0), k=2.0, max_iter=30)
    rms = np.array([np.sqrt(np.mean(fit["resid"][obs == o] ** 2)) for o in range(n_prof)])
    z = robust_z(rms)
    assert int(np.nanargmax(z)) == 7 and z[7] > 3.5 and (np.delete(z, 7) < 3.5).all()
    assert np.flatnonzero(inconsistent(rms, z, 3.5, 1.0)).tolist() == [7]


def test_s11b_no_flag_within_observation_error():
    rms = np.array([0.02, 0.021, 0.019, 0.02, 0.022, 0.3])        # near-interpolating fit: an outlier, but 0.3 sigma
    z = robust_z(rms)
    assert z[-1] > 3.5 and not inconsistent(rms, z, 3.5, 1.0).any()
    assert inconsistent(rms * 10, robust_z(rms * 10), 3.5, 1.0).tolist() == [False] * 5 + [True]


# ---- S13 -------------------------------------------------------------------------------------------------
def test_s13_planted_wavy_and_negative_columns():
    z = np.arange(60, 901, 10.0)
    base = 1e12 * np.exp(-((z - 300) / 120) ** 2) + 1e9
    N = np.repeat(base[:, None], 4, axis=1)
    N[:, 1] *= 1 + 0.9 * np.sin(z / 25) ** 2                         # wavy column
    N[5, 2] = -1e10                                                 # negative value
    peaks = count_peaks(N, 0.1)
    assert peaks[0] == 1 and peaks[1] >= 3
    assert (N[:, 2] <= 0).sum() == 1
