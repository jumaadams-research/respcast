"""Rolling-origin backtest. For every reference date, every component model sees
only the data vintage available at that week's submission deadline.

    python scripts/backtest.py flu [covid rsv]

Writes results/forecasts/<pathogen>/<YYYY-MM-DD>.parquet (resumable).
"""
from __future__ import annotations

import logging
import sys
import time
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from respcast import data                                   # noqa: E402
from respcast.config import HORIZONS, QUANTILES, RESULTS, SEED  # noqa: E402
from respcast.models import baselines, bayes, deep, gbm, stat   # noqa: E402

warnings.filterwarnings("ignore")
for n in ("lightning", "pytorch_lightning", "lightning.pytorch", "lightning.pytorch.utilities.rank_zero"):
    logging.getLogger(n).setLevel(logging.ERROR)

MODELS = {
    "flat-baseline": baselines.flat,
    "seasonal-baseline": baselines.seasonal,
    "arima": stat.arima,
    "ets": stat.ets,
    "lgbm-quantile": gbm.gbm,
    "bayes-hier": bayes.bayes,
    "nhits-global": deep.nhits,
}


def to_long(model, ref, cols, q):
    n_loc, H, nq = q.shape
    loc = np.repeat(cols, H * nq)
    hz = np.tile(np.repeat(HORIZONS, nq), n_loc)
    qq = np.tile(QUANTILES, n_loc * H)
    return pd.DataFrame(dict(model=model, reference_date=ref, location=loc, horizon=hz,
                             output_type_id=qq, value=q.ravel()))


def jobs(pathogens, only=None):
    """(date, pathogen) pairs in date order, so the global N-HiTS fit is shared."""
    js = sorted((r, p) for p in pathogens for r in data.ref_dates(p))
    return [j for j in js if only is None or j in only]


def run(pathogens, models, tag, only=None):
    pop = data.population()
    for ref, pathogen in jobs(pathogens, only):
        out = RESULTS / "backtest" / pathogen
        out.mkdir(parents=True, exist_ok=True)
        f = out / f"{ref.date()}__{tag}.parquet"
        if f.exists():
            continue
        w = data.vintage(pathogen, ref)
        rng = np.random.default_rng(SEED + ref.toordinal())
        frames, timing = [], {}
        for m in models:
            t = time.time()
            q = MODELS[m](w, rng=rng, ref_date=ref, pathogen=pathogen, pop=pop, seed=SEED)
            timing[m] = round(time.time() - t, 1)
            frames.append(to_long(m, ref, list(w.columns), q))
        d = pd.concat(frames)
        d["target_end_date"] = d.reference_date + pd.to_timedelta(7 * d.horizon, "D")
        d["as_of"] = w.attrs["as_of"]; d["stale_weeks"] = w.attrs["stale_weeks"]
        d.to_parquet(f, index=False)
        print(pathogen, ref.date(), "as_of", w.attrs["as_of"].date(), timing, flush=True)


GROUPS = {"A": ["flat-baseline", "seasonal-baseline", "ets", "bayes-hier", "lgbm-quantile"],
          "B": ["arima", "nhits-global"]}

if __name__ == "__main__":
    # python scripts/backtest.py A|B [pathogens...]   (two groups run in parallel on 2 cores)
    tag = sys.argv[1]
    run(sys.argv[2:] or ["flu", "covid", "rsv"], GROUPS[tag], tag)
