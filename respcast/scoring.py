"""Proper scoring for quantile forecasts.

WIS follows Bracher et al. (2021) exactly as implemented in scoringutils /
hubEvals: with K central intervals plus the median,

    WIS = (0.5*|y - m| + sum_k (alpha_k/2) * IS_alpha_k(y)) / (K + 0.5)

which, for a symmetric quantile set, equals 2 * mean pinball loss. We use the
pinball form (vectorised) and unit-test it against the interval form.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import QUANTILES

Q = np.asarray(QUANTILES)


def wis(qvals: np.ndarray, y: np.ndarray, taus: np.ndarray = Q) -> np.ndarray:
    """qvals: (..., n_q); y: (...). Returns WIS per row."""
    y = np.asarray(y, float)[..., None]
    diff = y - qvals
    pin = np.maximum(taus * diff, (taus - 1) * diff)
    return 2 * pin.mean(-1)


def wis_decomposed(qvals, y, taus=Q):
    """Return (dispersion, overprediction, underprediction) that sum to WIS."""
    qvals = np.asarray(qvals, float); y = np.asarray(y, float)
    med = qvals[..., np.argmin(np.abs(taus - 0.5))]
    lo_idx = [i for i, t in enumerate(taus) if t < 0.5]
    K = len(lo_idx)
    disp = 0.0; over = 0.0; under = 0.0
    for i in lo_idx:
        j = len(taus) - 1 - i
        a = 2 * taus[i]
        l, u = qvals[..., i], qvals[..., j]
        disp = disp + a / 2 * (u - l)
        over = over + a / 2 * (2 / a) * np.maximum(l - y, 0)
        under = under + a / 2 * (2 / a) * np.maximum(y - u, 0)
    over = over + 0.5 * np.maximum(med - y, 0)
    under = under + 0.5 * np.maximum(y - med, 0)
    return disp / (K + .5), over / (K + .5), under / (K + .5)


def coverage(qvals, y, level, taus=Q):
    lo = np.argmin(np.abs(taus - (1 - level) / 2)); hi = np.argmin(np.abs(taus - (1 + level) / 2))
    y = np.asarray(y)
    return (qvals[..., lo] <= y) & (y <= qvals[..., hi])


def score_frame(fc: pd.DataFrame, tr: pd.DataFrame) -> pd.DataFrame:
    """fc: long hub-format frame [model, reference_date, location, horizon, target_end_date,
    output_type_id, value]; tr: wide truth (date x location). Returns one row per forecast."""
    piv = fc.pivot_table(index=["model", "reference_date", "location", "horizon", "target_end_date"],
                         columns="output_type_id", values="value")
    piv = piv[[q for q in QUANTILES if q in piv.columns]]
    piv = piv.dropna()
    if piv.shape[1] != len(QUANTILES):
        raise ValueError("incomplete quantile set")
    idx = piv.index.to_frame(index=False)
    tl = tr.stack().rename("y").reset_index()
    tl.columns = ["target_end_date", "location", "y"]
    idx = idx.merge(tl, on=["target_end_date", "location"], how="left")
    ok = idx["y"].notna().values
    qv = np.sort(piv.values[ok], axis=1)
    out = idx[ok].reset_index(drop=True)
    y = out["y"].values
    out["wis"] = wis(qv, y)
    d, o, u = wis_decomposed(qv, y)
    out["dispersion"], out["overpred"], out["underpred"] = d, o, u
    out["ae_median"] = np.abs(qv[:, QUANTILES.index(0.5)] - y)
    out["cov50"] = coverage(qv, y, .5); out["cov95"] = coverage(qv, y, .95)
    out["wis_log"] = wis(np.log1p(np.maximum(qv, 0)), np.log1p(y))
    return out


def pairwise_relative(scores: pd.DataFrame, baseline: str, metric: str = "wis",
                      keys=("reference_date", "location", "horizon")) -> pd.DataFrame:
    """Pairwise-tournament relative skill (Cramer et al. 2022, PNAS).

    theta_ij = mean_i / mean_j on the forecasts both models made; a model's
    skill is the geometric mean of theta_ij over all j; then scaled so the
    baseline = 1. Robust to teams that skipped weeks or locations.
    """
    keys = list(keys)
    w = scores.pivot_table(index=keys, columns="model", values=metric)
    models = list(w.columns)
    M = w.values
    n = len(models)
    logtheta = np.full((n, n), np.nan)
    for i in range(n):
        mi = ~np.isnan(M[:, i])
        for j in range(n):
            if i == j:
                logtheta[i, j] = 0.0; continue
            both = mi & ~np.isnan(M[:, j])
            if both.sum() == 0:
                continue
            a, b = M[both, i].mean(), M[both, j].mean()
            if a > 0 and b > 0:
                logtheta[i, j] = np.log(a / b)
    gm = np.exp(np.nanmean(logtheta, axis=1))
    res = pd.DataFrame({"model": models, "theta": gm})
    b = res.loc[res.model == baseline, "theta"]
    res["rel_" + metric] = res["theta"] / (b.iloc[0] if len(b) else 1.0)
    res["n_forecasts"] = (~np.isnan(M)).sum(0)
    return res.drop(columns="theta")
