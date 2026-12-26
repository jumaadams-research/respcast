"""Build ensembles + reconciled variants from the backtest, score everything (ours and
every hub team) against final data, and write the tables the report and site use.

    python scripts/evaluate.py
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from respcast import data, hub                                   # noqa: E402
from respcast.config import HORIZONS, PATHOGENS, QUANTILES, RESULTS  # noqa: E402
from respcast.ensemble import combine, weights                   # noqa: E402
from respcast.reconcile import reconcile_quantiles               # noqa: E402
from respcast.scoring import pairwise_relative      # noqa: E402

warnings.filterwarnings("ignore")
COMPONENTS = ["flat-baseline", "seasonal-baseline", "arima", "ets", "lgbm-quantile",
              "bayes-hier", "nhits-global"]
PRIMARY = "RespCast"
# Our entries in the team tournament (reconciled variants are compared separately, paired)
TOURNAMENT = [PRIMARY, "ens-equal", "ens-stack", "ens-median"] + COMPONENTS            # pre-registered: perf-weighted ensemble + MinT reconciliation
OUT = RESULTS / "eval"


def load_components(p, last_n=None):
    fs = sorted((RESULTS / "backtest" / p).glob("*.parquet"))
    if last_n:
        keep = sorted({f.name.split("__")[0] for f in fs})[-last_n:]
        fs = [f for f in fs if f.name.split("__")[0] in keep]
    d = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    d["reference_date"] = pd.to_datetime(d["reference_date"])
    refs = sorted(d.reference_date.unique())
    cols = sorted(c for c in d.location.unique() if c != "US") + ["US"]
    arr = {}
    for (m, r), g in d.groupby(["model", "reference_date"]):
        a = g.set_index(["location", "horizon", "output_type_id"])["value"]
        a = a.reindex(pd.MultiIndex.from_product([cols, HORIZONS, QUANTILES])).values
        arr[(m, pd.Timestamp(r))] = a.reshape(len(cols), len(HORIZONS), len(QUANTILES))
    refs = [pd.Timestamp(r) for r in refs if all((m, pd.Timestamp(r)) in arr for m in COMPONENTS)]
    return arr, refs, cols


_KT: dict = {}


def known_truth(p, ref, past_ref, cols):
    """Values for past_ref's targets as visible in ref's vintage (NaN if not yet observed).
    Padded (unreleased) weeks are NaN, so they never count as known."""
    key = (p, ref, past_ref)
    if key not in _KT:
        if (p, ref) not in _KT:
            _KT[(p, ref)] = data.vintage(p, ref)[cols]
        w = _KT[(p, ref)]
        y = np.full((len(cols), len(HORIZONS)), np.nan)
        for h in HORIZONS:
            t = past_ref + pd.Timedelta(days=7 * h)
            if t in w.index:
                y[:, h] = w.loc[t].values
        _KT[key] = y
    return _KT[key]


def build_variants(p, live=False):
    """live=True: load only the recent track record and reconcile only the newest date."""
    arr, refs, cols = load_components(p, last_n=45 if live else None)
    M = len(COMPONENTS)
    out = {}                     # (model, ref) -> (L,H,Q)
    wlog = []
    for i, r in enumerate(refs):
        stack = np.stack([arr[(m, r)] for m in COMPONENTS])
        past = []
        for pr in refs[max(0, i - 14):i]:
            y = known_truth(p, r, pr, cols)
            past.append((np.stack([arr[(m, pr)] for m in COMPONENTS]), y))
        # POST-HOC (added after diagnosing the decline-phase losses): quantile-wise median,
        # the CDC hubs' own combination rule. Reported separately from the pre-registered PRIMARY.
        out[("ens-median", r)] = np.sort(np.median(stack, 0), -1)
        for kind in ("equal", "perf", "stack"):
            w = weights(kind, past, M)
            out[(f"ens-{kind}", r)] = combine(stack, w)
            wlog.append(dict(pathogen=p, reference_date=r, ensemble=kind,
                             **{m: float(x) for m, x in zip(COMPONENTS, w)}))
        for m in COMPONENTS:
            out[(m, r)] = arr[(m, r)]
    # reconciliation, using each model's own past median errors (as known at r)
    models = list(dict.fromkeys(k[0] for k in out))
    rec = {}
    rec_idx = [len(refs) - 1] if live else range(len(refs))
    if live:
        models = ["ens-perf"]
    for m in models:
        for i in rec_idx:
            r = refs[i]
            q = out[(m, r)]
            res = np.empty_like(q)
            for meth, tag in (("mint", "+MinT"), ("bu", "+BU")):
                for h in HORIZONS:
                    errs = []
                    for pr in refs[max(0, i - 30):i]:
                        y = known_truth(p, r, pr, cols)[:, h]
                        if np.isfinite(y).all():
                            errs.append(y - out[(m, pr)][:, h, QUANTILES.index(0.5)])
                    E = np.array(errs) if len(errs) else None
                    res[:, [h], :] = reconcile_quantiles(q[:, [h], :], cols, E, method=meth)
                rec[(m + tag, r)] = res.copy()
    out.update(rec)
    for i in rec_idx:
        out[(PRIMARY, refs[i])] = out[("ens-perf+MinT", refs[i])]
    return out, refs, cols, pd.DataFrame(wlog)


def to_long(out, cols):
    rows = []
    L, H, nq = len(cols), len(HORIZONS), len(QUANTILES)
    loc = np.repeat(cols, H * nq); hz = np.tile(np.repeat(HORIZONS, nq), L); qq = np.tile(QUANTILES, L * H)
    for (m, r), q in out.items():
        rows.append(pd.DataFrame(dict(model=m, reference_date=r, location=loc, horizon=hz,
                                      output_type_id=qq, value=q.ravel())))
    d = pd.concat(rows, ignore_index=True)
    d["target_end_date"] = d.reference_date + pd.to_timedelta(7 * d.horizon, "D")
    return d


def score_arrays(out, cols, tr):
    """Score every (model, ref) array against final truth without a long-format detour."""
    from respcast.scoring import coverage, wis, wis_decomposed
    rows = []
    for (m, r), q in out.items():
        for h in HORIZONS:
            t = r + pd.Timedelta(days=7 * h)
            if t not in tr.index:
                continue
            y = tr.loc[t, cols].values.astype(float)
            ok = np.isfinite(y)
            if not ok.any():
                continue
            qv = np.sort(q[ok, h, :], 1); yy = y[ok]
            d, o, u = wis_decomposed(qv, yy)
            rows.append(pd.DataFrame(dict(
                model=m, reference_date=r, location=np.asarray(cols)[ok], horizon=h, target_end_date=t, y=yy,
                wis=wis(qv, yy), dispersion=d, overpred=o, underpred=u,
                ae_median=np.abs(qv[:, 11] - yy), cov50=coverage(qv, yy, .5), cov95=coverage(qv, yy, .95),
                wis_log=wis(np.log1p(np.maximum(qv, 0)), np.log1p(yy)))))
    return pd.concat(rows, ignore_index=True)


def score_teams(p, refs, tr):
    glob = hub.load_teams(p)
    tl = tr.stack().rename("y").reset_index(); tl.columns = ["target_end_date", "location", "y"]
    con = duckdb.connect(); con.execute("SET memory_limit='2GB'; SET threads=2")
    con.register("truth", tl)
    con.register("refs", pd.DataFrame({"reference_date": refs}))
    q = f"""
    WITH f AS (SELECT t.* FROM '{glob}' t JOIN refs r ON t.reference_date = CAST(r.reference_date AS DATE)),
    j AS (SELECT f.*, CAST(f.reference_date AS TIMESTAMP) + INTERVAL 7 DAY * f.horizon AS ted FROM f),
    s AS (SELECT j.model, j.reference_date, j.location, j.horizon, j.ted AS target_end_date, t.y,
                 count(*) AS nq,
                 2*avg(greatest(j.output_type_id*(t.y-j.value), (j.output_type_id-1)*(t.y-j.value))) AS wis,
                 2*avg(greatest(j.output_type_id*(ln(1+t.y)-ln(1+greatest(j.value,0))),
                                (j.output_type_id-1)*(ln(1+t.y)-ln(1+greatest(j.value,0))))) AS wis_log,
                 abs(max(CASE WHEN j.output_type_id=0.5 THEN j.value END) - t.y) AS ae_median,
                 (max(CASE WHEN j.output_type_id=0.25 THEN j.value END) <= t.y AND
                  t.y <= max(CASE WHEN j.output_type_id=0.75 THEN j.value END)) AS cov50,
                 (max(CASE WHEN j.output_type_id=0.025 THEN j.value END) <= t.y AND
                  t.y <= max(CASE WHEN j.output_type_id=0.975 THEN j.value END)) AS cov95
          FROM j JOIN truth t ON t.location = j.location AND t.target_end_date = j.ted
          GROUP BY j.model, j.reference_date, j.location, j.horizon, j.ted, t.y)
    SELECT * FROM s WHERE nq = 23"""
    s = con.execute(q).df()
    s["reference_date"] = pd.to_datetime(s["reference_date"])
    # per-quantile calibration (share of y below each quantile) for the hub ensemble
    calib = con.execute(f"""
        SELECT f.output_type_id AS tau, f.horizon, avg(CAST(t.y <= f.value AS DOUBLE)) AS share_below
        FROM '{glob}' f JOIN refs r ON f.reference_date = CAST(r.reference_date AS DATE)
        JOIN truth t ON t.location=f.location AND
             t.target_end_date = CAST(f.reference_date AS TIMESTAMP) + INTERVAL 7 DAY * f.horizon
        WHERE f.model = '{PATHOGENS[p]['hub_ensemble']}' GROUP BY ALL""").df()
    return s, calib


def phases(tr: pd.DataFrame, pop: pd.Series) -> pd.DataFrame:
    """Label every (location, week) of final data: peak window, growth, decline, low."""
    rows = []
    lw = np.log1p(tr.rolling(3, center=True, min_periods=1).mean())
    g = lw.diff()
    season = (tr.index - pd.Timedelta(days=212)).year          # Aug-Jul seasons
    for c in tr.columns:
        for s in np.unique(season):
            m = season == s
            x = tr[c][m]
            if x.isna().all():
                continue
            pk = x.idxmax()
            lo = x.quantile(0.3)
            for t in x.index:
                if abs((t - pk).days) <= 14:
                    ph = "peak (±2 wk)"
                elif x[t] <= lo:
                    ph = "low incidence"
                elif g.loc[t, c] > 0:
                    ph = "growth"
                else:
                    ph = "decline"
                rows.append((c, t, ph))
    d = pd.DataFrame(rows, columns=["location", "target_end_date", "phase"])
    q = pop.drop("US").rank(pct=True)
    size = pd.cut(q, [0, 1 / 3, 2 / 3, 1], labels=["small states", "mid states", "large states"])
    d["size"] = d.location.map(size).astype(object).fillna("national")
    return d


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pop = data.population()
    allscores, rel_tables, calibs, wlogs, fc_all = [], [], [], [], []
    for p in PATHOGENS:
        print("==", p, flush=True)
        out, refs, cols, wlog = build_variants(p)
        tr = data.truth(p)
        keep = {k: v for k, v in out.items() if k[0] in (PRIMARY, "ens-equal", "ens-perf", "ens-stack", "ens-median",
                                                           "bayes-hier", "nhits-global", "lgbm-quantile")}
        fc_all.append(to_long(keep, cols).assign(pathogen=p))
        s_ours = score_arrays(out, cols, tr)
        del out, keep
        s_teams, calib = score_teams(p, refs, tr)
        calibs.append(calib.assign(pathogen=p)); wlogs.append(wlog)
        s = pd.concat([s_ours, s_teams], ignore_index=True)
        s["pathogen"] = p
        # evaluation set: reference dates where the hub ensemble forecast (comparable window)
        hub_refs = set(s.loc[s.model == PATHOGENS[p]["hub_ensemble"], "reference_date"])
        s["in_hub_window"] = s.reference_date.isin(hub_refs)
        allscores.append(s)
        ev = s[s.in_hub_window]
        n_ref = ev.reference_date.nunique()
        cov = ev.groupby("model").agg(n_ref=("reference_date", "nunique"), n_loc=("location", "nunique"))
        ok = cov[(cov.n_ref >= 0.5 * n_ref) & (cov.n_loc >= 50)].index      # hub-style inclusion
        ours_all = set(s_ours.model)
        ev = ev[ev.model.isin(ok) & (~ev.model.isin(ours_all) | ev.model.isin(TOURNAMENT))]
        if ev.empty:
            continue
        for metric in ("wis", "wis_log"):
            rt = pairwise_relative(ev, PATHOGENS[p]["hub_baseline"], metric)
            rt["pathogen"] = p; rt["metric"] = metric
            rel_tables.append(rt)
    S = pd.concat(allscores, ignore_index=True)
    S["is_ours"] = ~S.model.isin(set().union(*[set(duckdb.sql(f"select distinct model from '{hub.load_teams(p)}'").df().model) for p in PATHOGENS]))
    S.to_parquet(OUT / "scores.parquet", index=False)
    R = pd.concat(rel_tables, ignore_index=True)
    R.to_csv(OUT / "relative_wis.csv", index=False)
    pd.concat(calibs).to_csv(OUT / "hub_calibration.csv", index=False)
    pd.concat(wlogs).to_csv(OUT / "ensemble_weights.csv", index=False)
    F = pd.concat(fc_all, ignore_index=True)
    F["value"] = F["value"].astype("float32")
    F.to_parquet(OUT / "our_forecasts.parquet", index=False)
    del F
    ph = pd.concat([phases(data.truth(p), pop).assign(pathogen=p) for p in PATHOGENS])
    ph.to_parquet(OUT / "phases.parquet", index=False)
    print(R[R.metric == "wis"].sort_values(["pathogen", "rel_wis"]).groupby("pathogen").head(12).to_string())


if __name__ == "__main__":
    main()
