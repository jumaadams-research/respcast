"""Weekly live run (called by .github/workflows/weekly.yml every Thursday).

1. Refresh the three hubs' target data (already pulled by the workflow) and rebuild
   the vintage store.
2. Forecast the next reference date with all 7 components using the newest vintage.
3. Build the RespCast ensemble (perf-weighted + MinT) with weights from the stored
   track record, and write hub-format CSVs to model-output/<pathogen>/RespCast/.
4. Score every past live forecast whose truth has arrived, against the hub ensemble
   and baseline, and write the scorecard consumed by the Quarto site.

    python scripts/live_weekly.py [--ref YYYY-MM-DD]
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from respcast import data, hub                                   # noqa: E402
from respcast.config import PATHOGENS, RESULTS, SEED              # noqa: E402
import backtest                                                   # noqa: E402
import evaluate                                                   # noqa: E402

warnings.filterwarnings("ignore")


def next_reference_date(today=None) -> pd.Timestamp:
    """Reference date = the Saturday after the coming Wednesday deadline."""
    t = pd.Timestamp(today or pd.Timestamp.now(tz="America/New_York").date())
    wed = t + pd.Timedelta(days=(2 - t.weekday()) % 7)
    return wed + pd.Timedelta(days=3)


def forecast(pathogen, ref):
    pop = data.population()
    w = data.vintage(pathogen, ref)
    rng = np.random.default_rng(SEED + ref.toordinal())
    frames = []
    for m, f in backtest.MODELS.items():
        q = f(w, rng=rng, ref_date=ref, pathogen=pathogen, pop=pop, seed=SEED)
        frames.append(backtest.to_long(m, ref, list(w.columns), q))
    d = pd.concat(frames)
    d["target_end_date"] = d.reference_date + pd.to_timedelta(7 * d.horizon, "D")
    d["as_of"] = w.attrs["as_of"]; d["stale_weeks"] = w.attrs["stale_weeks"]
    out = RESULTS / "backtest" / pathogen
    out.mkdir(parents=True, exist_ok=True)
    d.to_parquet(out / f"{ref.date()}__live.parquet", index=False)
    return w


HISTORY = 40     # trailing reference dates the live ensemble and MinT need


def ensure_history(ref):
    """Rebuild any missing recent backtest forecasts (e.g. on a fresh clone, where
    results/backtest/ is not yet committed). Uses only vintages, like the backtest."""
    need = set()
    for p in PATHOGENS:
        past = [r for r in data.ref_dates(p) if r < ref][-HISTORY:]
        have = {f.name.split("__")[0] for f in (RESULTS / "backtest" / p).glob("*.parquet")}
        need |= {(r, p) for r in past if str(r.date()) not in have}
    if need:
        print(f"rebuilding {len(need)} missing history forecasts", flush=True)
        for tag, models in backtest.GROUPS.items():
            backtest.run(list(PATHOGENS), models, tag, only=need)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref"); ap.add_argument("--no-refresh", action="store_true")
    ap.add_argument("--force", action="store_true", help="re-forecast even if a submission exists")
    a = ap.parse_args()
    if not a.no_refresh:
        data.build_store(force=True)
    ref = pd.Timestamp(a.ref) if a.ref else next_reference_date()
    done = [p for p in PATHOGENS
            if (ROOT / "model-output" / p / "RespCast" / f"{ref.date()}-RespCast.csv").exists()]
    if len(done) == len(PATHOGENS) and not a.force:
        # A submitted forecast is a record: never silently overwrite it. Rebuild the site only.
        print(f"forecasts for {ref.date()} already exist; rebuilding site only")
        subprocess_site()
        return
    ensure_history(ref)
    log = {"reference_date": str(ref.date()), "generated": str(pd.Timestamp.now(tz="UTC")), "pathogens": {}}
    for p in PATHOGENS:
        if data.vintage_date(p, ref) is None:
            continue
        w = forecast(p, ref)
        out, refs, cols, wl = evaluate.build_variants(p, live=True)
        long = evaluate.to_long({k: v for k, v in out.items() if k == (evaluate.PRIMARY, ref)}, cols)
        f = hub.write_submission(long, p, "RespCast", ROOT / "model-output")
        wts = wl[(wl.reference_date == ref) & (wl.ensemble == "perf")].iloc[0][evaluate.COMPONENTS].to_dict()
        log["pathogens"][p] = dict(file=str(Path(f).relative_to(ROOT)), data_as_of=str(w.attrs["as_of"].date()),
                                   last_observed=str(w.dropna(how="all").index[-1].date()),
                                   stale_weeks=w.attrs["stale_weeks"], weights=wts)
        print(p, "->", f)
    (RESULTS / "live").mkdir(parents=True, exist_ok=True)
    (RESULTS / "live" / f"run_{ref.date()}.json").write_text(json.dumps(log, indent=2))
    subprocess_site()


def subprocess_site():
    import subprocess
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_site_assets.py")], check=False)


if __name__ == "__main__":
    main()
