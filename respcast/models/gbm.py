"""Global LightGBM quantile regression on lagged features.

One model per quantile level, shared across all locations and horizons
(horizon is a feature). Target = log growth from the last observed week,
so the model learns dynamics, not state size. Trained only on the vintage
visible at the forecast date. Refits are cached and reused for `refit_every`
weeks; predictions always use the current vintage's features.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .common import H, Q, clean, finalize, seasonal_week

LAGS = 8
_CACHE: dict = {}


def _features(lw: np.ndarray, sw: np.ndarray, t: int, logpop: np.ndarray, nat: int):
    """Features for all locations at time index t (last observed)."""
    x = lw[t]
    f = [lw[t - k] - x for k in range(1, LAGS)]            # shape of recent trajectory
    f += [x, lw[t - 52] - x if t >= 52 else np.full_like(x, np.nan)]
    f += [lw[t, nat] - lw[t - 1, nat] + 0 * x, lw[t, nat] - lw[t - 3, nat] + 0 * x]  # national momentum
    s = sw[t]
    f += [np.sin(2 * np.pi * s / 52) + 0 * x, np.cos(2 * np.pi * s / 52) + 0 * x]
    f += [logpop, x - logpop]                               # level and per-capita level
    return np.stack(f, 1)


def _design(w: pd.DataFrame, logpop: np.ndarray, train: bool):
    lw = np.log1p(clean(w).values)
    sw = seasonal_week(w.index)
    nat = list(w.columns).index("US") if "US" in w.columns else 0
    X, y = [], []
    T = lw.shape[0]
    rng_t = range(LAGS, T - 1) if train else [T - 1]
    for t in rng_t:
        base = _features(lw, sw, t, logpop, nat)
        for h in range(1, H + 1):
            if train and t + h >= T:
                continue
            Xi = np.column_stack([base, np.full(len(base), h)])
            X.append(Xi)
            if train:
                y.append(lw[t + h] - lw[t])
    X = np.vstack(X)
    return (X, np.concatenate(y)) if train else (X, None)


def gbm(w: pd.DataFrame, ref_date=None, pathogen=None, pop=None, refit_every=6, **_):
    import lightgbm as lgb
    logpop = np.log(pop.reindex(w.columns).values)
    key = pathogen
    c = _CACHE.get(key)
    if c is None or (pd.Timestamp(ref_date) - c["date"]).days >= 7 * refit_every or c["cols"] != list(w.columns):
        X, y = _design(w.iloc[-160:], logpop, train=True)
        models = []
        for q in Q:
            m = lgb.LGBMRegressor(objective="quantile", alpha=float(q), n_estimators=150,
                                  learning_rate=0.05, num_leaves=15, min_child_samples=40,
                                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                  verbose=-1, n_jobs=1, max_bin=63)
            m.fit(X, y)
            models.append(m)
        c = dict(date=pd.Timestamp(ref_date), models=models, cols=list(w.columns))
        _CACHE[key] = c
    X, _ = _design(w, logpop, train=False)
    pred = np.column_stack([m.predict(X) for m in c["models"]])     # (n_loc*H, 23)
    # rows are stacked horizon-major: [h=1: all locs], [h=2: all locs], ...
    pred = np.sort(pred, 1).reshape(H, w.shape[1], len(Q)).transpose(1, 0, 2)
    last = np.log1p(clean(w).values[-1])
    return finalize(np.expm1(last[:, None, None] + pred))
