"""Quantile ensembles, built strictly out-of-sample.

At reference date R a component's track record is computed only from its own past
forecasts whose target weeks are already in the vintage visible at R (data as of
R's deadline). Weights never see the final, revised data.

  equal  quantile-wise mean of all components (Vincent averaging), as in the CDC hubs
  perf   weights proportional to 1 / (trailing mean log-WIS)^2
  stack  weights on the simplex that minimise trailing mean log-WIS of the combined
         quantiles (quantile-regression-averaging style; convex, solved with SLSQP)

Log-scale WIS (Bosse et al. 2023) is used for weighting so that California and the
national series don't dominate the fit; reported scores are on the count scale.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from .config import QUANTILES

Q = np.asarray(QUANTILES)
TRAIL = 10          # origins in the trailing window
MIN_HIST = 3        # need this many scored origins before trusting weights


def _wis_log(q, y):
    q = np.log1p(np.maximum(q, 0)); y = np.log1p(np.maximum(y, 0))[..., None]
    d = y - q
    return 2 * np.maximum(Q * d, (Q - 1) * d).mean(-1)


def combine(stack: np.ndarray, w: np.ndarray) -> np.ndarray:
    """stack: (M, n_loc, H, nq); w: (M,)"""
    return np.sort(np.tensordot(w, stack, axes=1), -1)


def weights(kind: str, past: list[tuple[np.ndarray, np.ndarray]], M: int) -> np.ndarray:
    """past: [(stack (M,L,H,nq), y (L,H) with NaN for not-yet-observed)] for trailing origins."""
    eq = np.full(M, 1.0 / M)
    past = [(s, y) for s, y in past[-TRAIL:] if np.isfinite(y).any()]
    if kind == "equal" or len(past) < MIN_HIST:
        return eq
    S = np.concatenate([s[:, np.isfinite(y)] for s, y in past], axis=1)     # (M, N, nq)
    Y = np.concatenate([y[np.isfinite(y)] for s, y in past])               # (N,)
    if kind == "perf":
        sc = _wis_log(S, Y[None]).mean(1)                                  # (M,)
        w = 1 / np.maximum(sc, 1e-6) ** 2
        return w / w.sum()
    if kind == "stack":
        def obj(w):
            return _wis_log(np.tensordot(w, S, axes=1), Y).mean()
        r = minimize(obj, eq, method="SLSQP", bounds=[(0, 1)] * M,
                     constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
                     options={"maxiter": 200, "ftol": 1e-7})
        w = np.clip(r.x, 0, None)
        return w / w.sum() if w.sum() > 0 else eq
    raise ValueError(kind)
