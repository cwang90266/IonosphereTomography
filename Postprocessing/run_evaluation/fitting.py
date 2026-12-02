"""Fits through a style's own decoding (milestone M6): S11 (best representation of a station profile, plan 8.0d.3)
and S11b (best robust fit of the hour's measured TEC, plan 8.0d.4).

Both use the engine's analytic decode Jacobian (``GenericObservationOperator.get_jacobian_array``), composed with a
linear operator: the station-column interpolation for S11, the sparse ray operator for S11b.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

LN10 = np.log(10.0)


# ---- linear pieces ------------------------------------------------------------------------------------
def gate_interp_matrix(z_gates, z_model) -> tuple[np.ndarray, np.ndarray]:
    """(L, inside): L (n_inside, K) linear-interpolation weights from the model heights to the gates inside
    [h_1, h_K]; inside marks those gates."""
    z_gates, z_model = np.asarray(z_gates, dtype=float), np.asarray(z_model, dtype=float)
    inside = (z_gates >= z_model[0]) & (z_gates <= z_model[-1])
    zg = z_gates[inside]
    k = np.clip(np.searchsorted(z_model, zg, side="right") - 1, 0, z_model.size - 2)
    t = (zg - z_model[k]) / (z_model[k + 1] - z_model[k])
    L = np.zeros((zg.size, z_model.size))
    L[np.arange(zg.size), k] = 1 - t
    L[np.arange(zg.size), k + 1] += t
    return L, inside


def column_operator(verts, weights, K: int, V: int) -> np.ndarray:
    """G (K, K*V): the station column of a field on the grid, s = k*V + v."""
    G = np.zeros((K, K * V))
    for v, w in zip(verts, weights):
        G[np.arange(K), np.arange(K) * V + v] += w
    return G


def compose_sparse(H, jac_array: np.ndarray, param_shape, K: int, V: int):
    """W = H @ dD/dx for a sparse (or dense) H (n_obs, K*V); same three Jacobian layouts as
    Ensemble_Kalman_Engine.jacobian_utils.compose_observation_jacobian, without forming dense intermediates for
    sparse H. Returns a sparse matrix (cases 1-2) or a dense array (case 3)."""
    jac = np.asarray(jac_array, dtype=float)
    H = sp.csr_matrix(H)
    n_state = int(np.prod(param_shape))
    if tuple(param_shape) == (K, V) and jac.shape == (K, V):
        return H @ sp.diags(jac.reshape(-1))
    if len(param_shape) == 2 and param_shape[1] == V and jac.shape == (K, param_shape[0], V):
        kc = param_shape[0]
        h, k, g = np.meshgrid(np.arange(K), np.arange(kc), np.arange(V), indexing="ij")
        J = sp.csr_matrix((jac.reshape(-1), ((h * V + g).reshape(-1), (k * V + g).reshape(-1))), shape=(K * V, kc * V))
        return H @ J
    if jac.shape[:2] == (K, V):
        jd = jac.reshape(K * V, -1)
        if jd.shape[1] != n_state:
            raise ValueError(f"dense Jacobian has {jd.shape[1]} components, expected {n_state}")
        return np.asarray(H @ jd)
    raise ValueError(f"unrecognised Jacobian shape {jac.shape} for param_shape {param_shape}")


def is_local(param_shape, V: int) -> bool:
    return len(param_shape) == 2 and param_shape[1] == V


# ---- S11 ------------------------------------------------------------------------------------------------
def station_fit(op, param_shape, x_starts: list[np.ndarray], verts, weights, z_model, z_gates, obs, w,
                max_iter: int = 50, rtol: float = 1e-6) -> dict:
    """Best representation of an observed profile at a station: minimise sum_g w_g (log10 Ne_q(z_g; x) -
    log10 obs_g)^2 over the coefficients affecting the station column (local styles: those of the triangle's
    vertices; global styles: all), the rest fixed at the start state. Returns x*, the residuals and diagnostics of
    the best of the starts."""
    from scipy.optimize import least_squares
    from Ensemble_Kalman_Engine.ensemble_state import unflatten_to_param_shape
    K, V = z_model.size, op.n_geo
    G = column_operator(verts, weights, K, V)
    L, inside = gate_interp_matrix(z_gates, z_model)
    lo = np.log10(np.asarray(obs, dtype=float)[inside])
    sw = np.sqrt(np.asarray(w, dtype=float)[inside])
    if is_local(param_shape, V):
        kc = param_shape[0]
        idx = np.array([k * V + v for k in range(kc) for v in verts])
    else:
        idx = np.arange(int(np.prod(param_shape)))

    def profile(x):
        D = np.asarray(op.decode(unflatten_to_param_shape(x, param_shape)), dtype=float).reshape(-1)
        return np.clip(G @ D, 1.0, None)

    best = None
    for x0 in x_starts:
        base = np.asarray(x0, dtype=float).copy()

        def fun(xs):
            x = base.copy()
            x[idx] = xs
            return sw * (L @ np.log10(profile(x)) - lo)

        def jac(xs):
            x = base.copy()
            x[idx] = xs
            P = profile(x)
            kind, ja = op.get_jacobian_array(x)
            Jq = compose_sparse(G, ja, param_shape, K, V)
            Jq = Jq.toarray() if sp.issparse(Jq) else np.asarray(Jq)
            return sw[:, None] * (L @ (Jq[:, idx] / (P * LN10)[:, None]))

        method = "lm" if lo.size >= idx.size else "trf"
        try:
            res = least_squares(fun, base[idx], jac=jac, method=method, max_nfev=max_iter, xtol=rtol, ftol=rtol)
        except Exception as exc:                         # a failing start is recorded, the other may succeed
            if best is None:
                best = dict(ok=False, message=f"{type(exc).__name__}: {exc}"[:200])
            continue
        cost = float(np.sum(res.fun ** 2))
        if best is None or not best.get("ok") or cost < best["cost"]:
            x = base.copy()
            x[idx] = res.x
            best = dict(ok=True, cost=cost, x=x, nfev=int(res.nfev), status=int(res.status), n_params=int(idx.size),
                        resid_log=L @ np.log10(profile(x)) - lo, z=np.asarray(z_gates)[inside],
                        start=next(i for i, s in enumerate(x_starts) if s is x0))
    return best


# ---- S11b -----------------------------------------------------------------------------------------------
def huber_weights(r: np.ndarray, k: float) -> np.ndarray:
    a = np.abs(r)
    return np.where(a <= k, 1.0, k / np.maximum(a, 1e-300))


def huber_loss(r: np.ndarray, k: float) -> float:
    a = np.abs(r)
    return float(np.sum(np.where(a <= k, 0.5 * a * a, k * a - 0.5 * k * k)))


def tec_fit(op, param_shape, H, y, sigma, x0, k: float = 2.0, max_iter: int = 20, tol: float = 1e-4,
            log=lambda *a: None) -> dict:
    """Robust best fit of the measured TEC: minimise sum_j rho_k((H_j D(x) - y_j) / sigma_j) by Gauss-Newton with
    iteratively reweighted least squares (LSQR, damped) and a backtracking line search; no prior term. k = inf gives
    least squares."""
    from scipy.sparse.linalg import lsqr
    from Ensemble_Kalman_Engine.ensemble_state import unflatten_to_param_shape
    K, V = op.n_height, op.n_geo
    H = sp.csr_matrix(H)

    def predict(x):
        return H @ np.asarray(op.decode(unflatten_to_param_shape(x, param_shape)), dtype=float).reshape(-1)

    def phi(r):
        return huber_loss(r, k) if np.isfinite(k) else 0.5 * float(r @ r)

    x = np.asarray(x0, dtype=float).copy()
    r = (predict(x) - y) / sigma
    f = phi(r)
    hist = [f]
    for it in range(max_iter):
        kind, ja = op.get_jacobian_array(x)
        J = compose_sparse(H, ja, param_shape, K, V)
        J = J.multiply(1.0 / sigma[:, None]).tocsr() if sp.issparse(J) else J / sigma[:, None]
        w = huber_weights(r, k) if np.isfinite(k) else np.ones_like(r)
        sw = np.sqrt(w)
        A = sp.diags(sw) @ J if sp.issparse(J) else sw[:, None] * J
        dx = lsqr(A, -sw * r, damp=1e-3, atol=1e-8, btol=1e-8, iter_lim=500)[0]
        step, f_new = 1.0, np.inf
        while step > 1e-3:
            xn = x + step * dx
            rn = (predict(xn) - y) / sigma
            f_new = phi(rn)
            if np.isfinite(f_new) and f_new < f:
                break
            step /= 2
        if not np.isfinite(f_new) or f_new >= f:
            break
        x, r, rel = xn, rn, (f - f_new) / max(f, 1e-300)
        f = f_new
        hist.append(f)
        log(f"[s11b] iteration {it + 1}: Phi = {f:.6g} (step {step:g})")
        if rel < tol:
            break
    return dict(x=x, resid=r, phi=f, n_iter=len(hist) - 1, phi_history=hist)


# ---- loading a style's decoding and saved states -----------------------------------------------------------
def load_style(ctx, condition: str, style: str) -> dict:
    """The style's decode-only operator, param_shape, the prior mean state and each batch's analysis mean state."""
    from Assimilation_Cycle.ensemble_io import load_ensemble_netcdf
    from Ensemble_Kalman_Engine import EnsembleState
    from Ensemble_Kalman_Engine.observation_operator import GenericObservationOperator
    from Parameterization import Parameterized_EDPSamples
    from .reductions import batch_files
    pre = ctx.prefix(condition)
    pes = Parameterized_EDPSamples.fromNetCDF(ctx.hour_dir / condition / f"{pre}_{style}_parameterized.nc")
    alt = np.asarray(pes.EDPSamples.altitude, dtype=float)
    K, V = alt.size, pes.EDPSamples.edps.shape[1]
    prior = EnsembleState.from_parameterized_edp_samples(pes)
    op = GenericObservationOperator(parameterization=pes.Parameterization, H_grid=np.zeros((0, K * V)),
                                    param_shape=prior.param_shape, n_height=K, n_geo=V, altitude=alt)
    xa, metas = [], []
    for f in batch_files(ctx, condition, style):
        ens, meta = load_ensemble_netcdf(f)
        xa.append(ens.X.mean(axis=1))
        metas.append(meta)
    return dict(op=op, param_shape=tuple(prior.param_shape), alt=alt, K=K, V=V, xf=prior.X.mean(axis=1), xa=xa,
                metas=metas)
