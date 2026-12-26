"""Global N-HiTS (Darts) trained jointly on all 159 series (3 pathogens x 53 locations).

One network learns epidemic shapes across pathogens and places, so RSV (short
history) borrows from COVID and flu. Series are log1p-transformed and
instance-normalised (RevIN); the head outputs the 23 hub quantiles directly
via quantile (pinball) loss. Refits on the vintages visible at the refit date
and is reused for `REFIT_EVERY` weeks. The same code runs on a Kaggle GPU
(see kaggle/) - set RESPCAST_ACCEL=gpu there.
"""
from __future__ import annotations

import logging
import os
import warnings

import numpy as np
import pandas as pd

from .common import H, Q, clean, finalize

REFIT_EVERY = int(os.environ.get("RESPCAST_NHITS_REFIT", 8))
_STATE: dict = {}
logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)
logging.getLogger("lightning").setLevel(logging.ERROR)
logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)


def _series(w: pd.DataFrame, pathogen: str):
    from darts import TimeSeries
    w = clean(w).iloc[-156:]
    out = {}
    for c in w.columns:
        s = np.log1p(w[c].values.astype(np.float32))
        out[(pathogen, c)] = TimeSeries.from_times_and_values(w.index, s)
    return out


def _fit(ref_date, seed):
    import torch
    from darts.models import NHiTSModel
    from darts.utils.likelihood_models import QuantileRegression
    from .. import data
    torch.set_num_threads(1)
    train = {}
    for p in ("flu", "covid", "rsv"):
        if data.vintage_date(p, ref_date) is None:
            continue
        train.update(_series(data.vintage(p, ref_date), p))
    train = {k: v for k, v in train.items() if len(v) >= 40}
    accel = os.environ.get("RESPCAST_ACCEL", "cpu")
    m = NHiTSModel(input_chunk_length=26, output_chunk_length=H, num_stacks=3, num_blocks=1,
                   num_layers=2, layer_widths=256, dropout=0.1,
                   likelihood=QuantileRegression(quantiles=list(Q)),
                   use_reversible_instance_norm=True, batch_size=256, n_epochs=12,
                   optimizer_kwargs={"lr": 1e-3}, random_state=seed,
                   pl_trainer_kwargs={"accelerator": accel, "enable_progress_bar": False,
                                      "enable_model_summary": False, "logger": False})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(list(train.values()), max_samples_per_ts=60, verbose=False)
    return m


def nhits(w: pd.DataFrame, ref_date=None, pathogen=None, seed=0, **_):
    ref_date = pd.Timestamp(ref_date)
    st = _STATE.get("m")
    if st is None or (ref_date - st["date"]).days >= 7 * REFIT_EVERY or ref_date < st["date"]:
        _STATE["m"] = st = dict(date=ref_date, model=_fit(ref_date, seed))
    ser = _series(w, pathogen)
    keys = list(ser)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        preds = st["model"].predict(n=H, series=[ser[k] for k in keys],
                                    predict_likelihood_parameters=True, verbose=False)
    out = np.zeros((len(keys), H, len(Q)))
    for j, pr in enumerate(preds):
        out[j] = pr.values()                                     # (H, 23)
    return finalize(np.expm1(out))
