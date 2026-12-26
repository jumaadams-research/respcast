"""AutoARIMA and AutoETS (statsforecast), fitted per location on log1p counts."""
from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd

from .common import H, Q, clean, finalize

os.environ.setdefault("NIXTLA_ID_AS_COL", "1")
LEVELS = sorted({int(round(100 * (1 - 2 * q))) for q in Q if q < 0.5})


def _run(w: pd.DataFrame, model_cls, train_weeks=104, **kw):
    from statsforecast import StatsForecast
    w = clean(w).iloc[-train_weeks:]
    lw = np.log1p(w)
    long = lw.stack().rename("y").reset_index()
    long.columns = ["ds", "unique_id", "y"]
    sf = StatsForecast(models=[model_cls(**kw)], freq="7D", n_jobs=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fc = sf.forecast(df=long, h=H, level=LEVELS)
    name = [c for c in fc.columns if c not in ("unique_id", "ds") and "-" not in c][0]
    out = np.zeros((w.shape[1], H, len(Q)))
    for j, c in enumerate(w.columns):
        f = fc[fc.unique_id == c].sort_values("ds")
        for k, q in enumerate(Q):
            if abs(q - 0.5) < 1e-9:
                col = name
            elif q < 0.5:
                col = f"{name}-lo-{int(round(100 * (1 - 2 * q)))}"
            else:
                col = f"{name}-hi-{int(round(100 * (1 - 2 * (1 - q))))}"
            out[j, :, k] = np.expm1(f[col].values)
    return finalize(out)


def arima(w, **_):
    from statsforecast.models import AutoARIMA
    return _run(w, AutoARIMA, train_weeks=60, season_length=1, max_p=2, max_q=1, max_d=1, approximation=True, nmodels=8)


def ets(w, **_):
    from statsforecast.models import AutoETS
    return _run(w, AutoETS, season_length=1, model="ZZN")
