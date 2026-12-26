"""Two baselines.

flat      Re-implementation of the hub baseline: median = last value, uncertainty from
          the empirical, symmetrised distribution of past weekly changes, propagated by
          bootstrapping h changes.
seasonal  Growth-rate climatology: for the same time of year in *earlier* seasons, the
          distribution of h-week log growth (pooled over states, recency-weighted),
          applied to the current level. Encodes "what usually happens next at this
          point in the season" - strong near the start of a season, weak at peaks.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .common import H, Q, clean, finalize, seasonal_week


def flat(w: pd.DataFrame, rng: np.random.Generator, n=4000, **_) -> np.ndarray:
    w = clean(w)
    out = np.zeros((w.shape[1], H, len(Q)))
    for j, c in enumerate(w.columns):
        x = w[c].values[-60:]
        d = np.diff(x)
        d = np.concatenate([d, -d])
        last = x[-1]
        draws = rng.choice(d, size=(n, H)).cumsum(1) + last
        out[j] = np.quantile(draws, Q, axis=0).T
    return finalize(out)


def seasonal(w: pd.DataFrame, rng: np.random.Generator, window=3, **_) -> np.ndarray:
    w = clean(w)
    lw = np.log1p(w)
    idx = w.index
    sw = seasonal_week(idx)
    now_sw = sw[-1]
    t_now = len(idx) - 1
    out = np.zeros((w.shape[1], H, len(Q)))
    level = lw.values[-1]
    # bias toward states with similar current incidence by pooling all states
    for h in range(1, H + 1):
        g, wt = [], []
        for t in range(len(idx) - h):
            if t > t_now - 26:                 # only earlier seasons
                break
            dsw = min(abs(sw[t] - now_sw), 52 - abs(sw[t] - now_sw))
            if dsw > window:
                continue
            growth = lw.values[t + h] - lw.values[t]
            ok = (w.values[t] >= 5)               # growth from tiny counts is noise
            age = (t_now - t) / 52.0
            g.append(growth[ok]); wt.append(np.full(ok.sum(), 0.6 ** age))
        if not g or sum(len(x) for x in g) < 30:
            g = [np.zeros(1)]; wt = [np.ones(1)]
        g = np.concatenate(g); wt = np.concatenate(wt); wt /= wt.sum()
        o = np.argsort(g); cw = np.cumsum(wt[o])
        qs = np.interp(Q, cw - wt[o] / 2, g[o])
        out[:, h - 1, :] = np.expm1(level[:, None] + qs[None, :])
    return finalize(out)
