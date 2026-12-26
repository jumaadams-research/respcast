"""Read every team's published forecasts from a hub's model-output/ folder, and
write our own forecasts in the hub's submission format."""
from __future__ import annotations

import duckdb
import pandas as pd

from .config import DATA, HORIZONS, HUBS, PATHOGENS


def load_teams(pathogen: str, force=False):
    """Extract quantile forecasts of every team into data/teams/<pathogen>/*.parquet.

    Streams team-by-team through DuckDB so memory stays flat (the flu hub alone is
    ~18M rows). Returns the glob of the parquet dataset."""
    cfg = PATHOGENS[pathogen]
    out = DATA / "teams" / pathogen
    glob = str(out / "*.parquet")
    if out.exists() and list(out.glob("*.parquet")) and not force:
        return glob
    out.mkdir(parents=True, exist_ok=True)
    root = HUBS / cfg["hub"] / "model-output"
    con = duckdb.connect()
    con.execute("SET memory_limit='1500MB'; SET threads=1; SET enable_progress_bar=false; SET preserve_insertion_order=false")
    hz = ",".join(str(h) for h in HORIZONS)
    sel = f"""SELECT regexp_extract(filename, 'model-output/([^/]+)/', 1) AS model,
                TRY_CAST(reference_date AS DATE) AS reference_date,
                CASE WHEN CAST(location AS VARCHAR)='US' THEN 'US' ELSE lpad(CAST(location AS VARCHAR), 2, '0') END AS location,
                TRY_CAST(horizon AS INTEGER) AS horizon,
                round(TRY_CAST(output_type_id AS DOUBLE), 3) AS output_type_id,
                CAST(TRY_CAST(value AS DOUBLE) AS FLOAT) AS value
              FROM {{src}}
              WHERE target = '{cfg['target']}' AND output_type = 'quantile'
                AND TRY_CAST(horizon AS INTEGER) IN ({hz}) AND TRY_CAST(value AS DOUBLE) IS NOT NULL"""
    for i, team in enumerate(sorted(p for p in root.iterdir() if p.is_dir())):
        for ext, reader in (("csv", "read_csv('{g}', union_by_name=true, all_varchar=true, filename=true)"),
                            ("parquet", "read_parquet('{g}', union_by_name=true, filename=true)")):
            if not list(team.glob(f"*.{ext}")):
                continue
            f = out / f"{i:03d}_{ext}.parquet"
            try:
                con.execute(f"COPY ({sel.format(src=reader.format(g=f'{team}/*.{ext}'))}) TO '{f}' (FORMAT parquet)")
            except Exception as e:                       # malformed team file: skip and report
                print("skip", team.name, ext, str(e)[:100])
    return glob


def write_submission(fc: pd.DataFrame, pathogen: str, model_name: str, out_dir) -> str:
    """fc: long frame for ONE reference date. Writes <date>-<team-model>.csv in hub format."""
    cfg = PATHOGENS[pathogen]
    ref = pd.Timestamp(fc.reference_date.iloc[0])
    s = pd.DataFrame(dict(
        reference_date=ref.date(), location=fc.location.values, horizon=fc.horizon.values,
        target=cfg["target"], target_end_date=(ref + pd.to_timedelta(7 * fc.horizon.values, "D")).date,
        output_type="quantile", output_type_id=fc.output_type_id.values,
        value=fc.value.round(1).values))
    out = __import__("pathlib").Path(out_dir) / pathogen / model_name
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"{ref.date()}-{model_name}.csv"
    s.to_csv(f, index=False)
    return str(f)
