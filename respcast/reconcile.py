"""Hierarchical reconciliation: US = sum of the 52 jurisdictions.

S is the 53x52 summing matrix. A reconciled forecast is y~ = S G y^, with
    G = (S' W^-1 S)^-1 S' W^-1                                        (MinT)
where W is the covariance of base-forecast errors, estimated from the model's
own *past* errors (median forecast vs data visible at the forecast date) and
shrunk toward its diagonal (Schaefer-Strimmer, as in Wickramasuriya et al. 2019).

Quantile forecasts are reconciled level by level (each quantile vector is
projected), then re-sorted. This is exact for the median under any error
distribution and corresponds to comonotone dependence in the tails; the
backtest tests whether it helps rather than assuming it does.
"""
from __future__ import annotations

import numpy as np


def summing_matrix(cols: list[str], national="US"):
    states = [c for c in cols if c != national]
    S = np.vstack([np.eye(len(states))[[states.index(c)]] if c != national else np.ones((1, len(states)))
                   for c in cols])
    return S, states


def shrink_cov(E: np.ndarray):
    """Schaefer-Strimmer shrinkage of the error covariance toward its diagonal."""
    n = E.shape[0]
    E = E - E.mean(0)
    Wsam = E.T @ E / n
    sd = np.sqrt(np.diag(Wsam)) + 1e-9
    Z = E / sd
    R = Z.T @ Z / n
    Rv = np.zeros_like(R)
    for i in range(R.shape[0]):                       # variance of correlation estimates
        Rv[i] = ((Z[:, [i]] * Z - R[i]) ** 2).sum(0) * n / (n - 1) ** 3
    off = ~np.eye(R.shape[0], dtype=bool)
    lam = np.clip(Rv[off].sum() / (R[off] ** 2).sum(), 0, 1)
    Rs = (1 - lam) * R; np.fill_diagonal(Rs, 1.0)
    return Rs * np.outer(sd, sd), lam


def mint_G(S, W):
    Wi = np.linalg.pinv(W)
    return np.linalg.solve(S.T @ Wi @ S, S.T @ Wi)


def reconcile_quantiles(q: np.ndarray, cols: list[str], errors: np.ndarray | None, method="mint"):
    """q: (n_loc, H, n_q) in `cols` order. errors: (n_obs, n_loc) past median errors
    (same order) or None. Returns reconciled q."""
    S, states = summing_matrix(cols)
    n_loc = len(cols)
    if method == "bu":
        G = np.zeros((len(states), n_loc))
        for i, s in enumerate(states):
            G[i, cols.index(s)] = 1
    else:
        if errors is None or errors.shape[0] < 8:
            W = np.diag(np.maximum(np.median(q[:, 0, :], 1), 1.0))   # structural/WLS fallback
        elif method == "mint":
            W, _ = shrink_cov(errors)
        else:                                                         # "wls": diagonal only
            W = np.diag(errors.var(0) + 1e-6)
        G = mint_G(S, W)
    P = S @ G
    out = np.einsum("ij,jhq->ihq", P, q)
    return np.sort(np.maximum(out, 0), -1)
