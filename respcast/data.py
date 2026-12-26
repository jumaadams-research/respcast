"""Revision-aware data access.

The hubs publish every weekly snapshot of the NHSN target data with an `as_of`
column. A forecast for reference date R (a Saturday) is due the Wednesday
before (R - 3 days), so the only honest training data is the latest snapshot
with as_of <= R - 3. `vintage()` returns exactly that, and nothing later.
"""
from __future__ import annotations

import functools

import duckdb
import numpy as np
import pandas as pd

from .config import DATA, HUBS, NATIONAL, PATHOGENS, TRUTH_AS_OF

_DB = DATA / "vintages.duckdb"
MAX_STALE = 2   # skip origins whose newest data is >2 weeks old (2025 shutdown)


def _read_ts(pathogen: str) -> pd.DataFrame:
    """A hub's snapshot file. Hubs have moved between .csv and .parquet, so accept both."""
    base = (HUBS / PATHOGENS[pathogen]["hub"] / PATHOGENS[pathogen]["ts"]).with_suffix("")
    for ext in (".parquet", ".csv"):
        f = base.with_suffix(ext)
        if f.exists():
            d = pd.read_parquet(f) if ext == ".parquet" else pd.read_csv(f, dtype={"location": str})
            d["location"] = d["location"].astype(str)
            return d
    raise FileNotFoundError(f"no time-series file at {base}.parquet or .csv")


def _git_vintage_files():
    """Materialise the recovered flu releases listed in data/git_vintages.json from the
    hub's git history (cached as CSVs in data/git_vintages/)."""
    import json
    import subprocess
    spec = json.loads((DATA / "git_vintages.json").read_text())
    out_dir = DATA / "git_vintages"
    out_dir.mkdir(parents=True, exist_ok=True)
    hub = HUBS / PATHOGENS["flu"]["hub"]
    files = []
    for as_of, sha in sorted(spec["commits"].items()):
        f = out_dir / f"flu_{as_of}.csv"
        if not f.exists():
            subprocess.run(["git", "-C", str(hub), "fetch", "-q", "origin", sha], check=False)
            blob = subprocess.run(["git", "-C", str(hub), "show", f"{sha}:{spec['path']}"],
                                  check=True, capture_output=True).stdout
            f.write_bytes(blob)
        files.append(f)
    return files


def build_store(force: bool = False) -> None:
    """Load every snapshot of every pathogen into one DuckDB table."""
    if _DB.exists() and not force:
        return
    _DB.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(_DB))
    con.execute("DROP TABLE IF EXISTS obs")
    frames = []
    for p, cfg in PATHOGENS.items():
        d = _read_ts(p)
        d = d[d["target"] == cfg["target"]].copy()
        d["pathogen"] = p
        frames.append(d[["pathogen", "as_of", "target_end_date", "location", "observation"]])
    # Weekly releases missing from the hub's as_of file, recovered from the hub's git
    # history (the commit of target-hospital-admissions.csv before each Wednesday deadline).
    for f in _git_vintage_files():
        g = pd.read_csv(f, dtype={"location": str})
        g = g.rename(columns={"date": "target_end_date", "value": "observation"})
        g["as_of"] = f.stem.split("_")[1]; g["pathogen"] = "flu"
        frames.append(g[["pathogen", "as_of", "target_end_date", "location", "observation"]])
    allobs = pd.concat(frames, ignore_index=True)
    allobs["as_of"] = pd.to_datetime(allobs["as_of"])
    allobs["target_end_date"] = pd.to_datetime(allobs["target_end_date"])
    con.register("allobs", allobs)
    con.execute("CREATE TABLE obs AS SELECT * FROM allobs")
    # Population, recovered from the flu file's per-100k rate column.
    fl = _read_ts("flu")
    fl = fl[(fl.target == "wk inc flu hosp") & (fl.weekly_rate > 0)]
    pop = (fl.observation / fl.weekly_rate * 1e5).groupby(fl.location).median().round()
    con.register("pop", pop.rename("population").reset_index())
    con.execute("CREATE OR REPLACE TABLE population AS SELECT * FROM pop")
    con.close()


@functools.lru_cache(maxsize=1)
def _con():
    build_store()
    return duckdb.connect(str(_DB), read_only=True)


@functools.lru_cache(maxsize=None)
def as_of_dates(pathogen: str) -> tuple:
    q = "SELECT DISTINCT as_of FROM obs WHERE pathogen=? ORDER BY as_of"
    return tuple(pd.to_datetime(_con().execute(q, [pathogen]).df()["as_of"]))


def vintage_date(pathogen: str, ref_date) -> pd.Timestamp | None:
    """Latest snapshot published on/before the Wednesday deadline for ref_date."""
    ref_date = pd.Timestamp(ref_date)
    deadline = ref_date - pd.Timedelta(days=3)
    cands = [a for a in as_of_dates(pathogen) if a <= deadline]
    return cands[-1] if cands else None


@functools.lru_cache(maxsize=512)
def _vintage_cached(pathogen: str, as_of: pd.Timestamp) -> pd.DataFrame:
    q = """SELECT target_end_date, location, observation FROM obs
           WHERE pathogen=? AND as_of=?"""
    d = _con().execute(q, [pathogen, as_of]).df()
    w = d.pivot_table(index="target_end_date", columns="location", values="observation")
    w = w.sort_index().asfreq("7D")
    return w


def vintage(pathogen: str, ref_date) -> pd.DataFrame:
    """Wide (week x location) frame exactly as it looked at the submission deadline.

    The last row is ref_date - 7 days (the hub's horizon -1). Missing early values
    are left as NaN; trailing values are never imputed from later snapshots.
    """
    a = vintage_date(pathogen, ref_date)
    if a is None:
        raise ValueError(f"no vintage for {pathogen} {ref_date}")
    w = _vintage_cached(pathogen, a).copy()
    last = pd.Timestamp(ref_date) - pd.Timedelta(days=7)
    w = w.loc[:last]
    stale = int((last - w.index[-1]).days // 7)
    if stale:   # no release that week (holiday / 2025 shutdown): pad with NaN; models carry
        w = w.reindex(pd.date_range(w.index[0], last, freq="7D"))   # the last value forward
    w.attrs["stale_weeks"] = stale
    w.attrs["as_of"] = a
    return w


def truth(pathogen: str, live: bool = False) -> pd.DataFrame:
    """Final values used only for scoring: the frozen benchmark snapshot, or the newest (live)."""
    ds = as_of_dates(pathogen)
    a = ds[-1] if live else [x for x in ds if x <= pd.Timestamp(TRUTH_AS_OF)][-1]
    return _vintage_cached(pathogen, a).copy()


@functools.lru_cache(maxsize=1)
def population() -> pd.Series:
    d = _con().execute("SELECT * FROM population").df()
    s = d.set_index("location")["population"]
    states = [l for l in s.index if l != NATIONAL]
    s[NATIONAL] = s[states].sum() if NATIONAL not in s or np.isnan(s.get(NATIONAL, np.nan)) else s[NATIONAL]
    return s


def ref_dates(pathogen: str) -> list[pd.Timestamp]:
    out = []
    for a, b in PATHOGENS[pathogen]["windows"]:
        out += list(pd.date_range(a, b, freq="7D"))
    keep = []
    for r in out:
        a = vintage_date(pathogen, r)
        if a is None:
            continue
        lastobs = _vintage_cached(pathogen, a).index[-1]
        if (r - pd.Timedelta(days=7) - lastobs).days // 7 <= MAX_STALE:
            keep.append(r)
    return keep


def states_of(w: pd.DataFrame) -> list[str]:
    return [c for c in w.columns if c != NATIONAL]
