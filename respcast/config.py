"""Project-wide constants. Everything that defines the benchmark lives here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
HUBS = Path(__import__("os").environ.get("RESPCAST_HUBS", ROOT.parent / "hubs"))

# The 23 quantile levels required by FluSight / CovidHub / RSVHub.
QUANTILES = [0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5,
             0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.975, 0.99]
HORIZONS = [0, 1, 2, 3]          # hub horizons; 0 = 1 week ahead of the last observed week
NATIONAL = "US"

PATHOGENS = {
    "flu": dict(
        hub="FluSight-forecast-hub", target="wk inc flu hosp",
        ts="target-data/time-series.csv",
        hub_ensemble="FluSight-ensemble", hub_baseline="FluSight-baseline",
        # Two complete seasons + the current season to date.
        windows=[("2024-11-23", "2025-05-31"), ("2025-11-22", "2026-05-30"),
                 ("2026-10-17", "2026-11-28")],
    ),
    "covid": dict(
        hub="covid19-forecast-hub", target="wk inc covid hosp",
        ts="target-data/time-series.parquet",
        hub_ensemble="CovidHub-ensemble", hub_baseline="CovidHub-baseline",
        windows=[("2024-11-30", "2026-11-28")],          # year-round hub
    ),
    "rsv": dict(
        hub="rsv-forecast-hub", target="wk inc rsv hosp",
        ts="target-data/time-series.parquet",
        hub_ensemble="RSVHub-ensemble", hub_baseline="RSVHub-baseline",
        windows=[("2024-11-30", "2025-05-31"), ("2025-09-20", "2026-05-30"),
                 ("2026-09-19", "2026-11-28")],
    ),
}

SEED = 20261206
# Truth snapshot for the retrospective benchmark (frozen so results are reproducible).
# Live scoring uses the newest snapshot instead.
TRUTH_AS_OF = "2026-12-02"
