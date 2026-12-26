# RespCast

**Can a solo-built ensemble forecast weekly respiratory hospitalisations across US states as well as the
professional teams in the CDC forecast hubs?**

RespCast forecasts weekly hospital admissions for **influenza, COVID-19 and RSV** in all 50 states, DC,
Puerto Rico and the US, 1–4 weeks ahead, as the 23 quantiles the hubs require. It is scored
retrospectively against **every team** in the
[FluSight](https://github.com/cdcepi/FluSight-forecast-hub),
[COVID-19](https://github.com/CDCgov/covid19-forecast-hub) and
[RSV](https://github.com/CDCgov/rsv-forecast-hub) forecast hubs. Every forecast in the backtest uses
only the data snapshot that existed at that week's submission deadline.

**Site:** https://jumaadams-research.github.io/respcast · [Benchmark report](site/benchmark.qmd) · [Methods](METHODS.md)

## Result (pre-registered model, Nov 2024 – Nov 2026)

| | Influenza | COVID-19 | RSV |
|---|---:|---:|---:|
| **RespCast** relative WIS (hub baseline = 1) | **0.805** | **0.859** | **0.858** |
| Hub ensemble | 0.649 | 0.722 | 0.809 |
| Best solo component (LightGBM quantile) | 0.683 | 0.850 | 0.806 |
| RespCast rank among hub models | 23 / 43 | 6 / 13 | 4 / 7 |
| 95% interval coverage, RespCast (hub ensemble) | 92% (87%) | 93% (94%) | 90% (91%) |

**Short answer: not yet.** RespCast beats the hub baselines by 14–20% and is well calibrated, but its
error is 6–24% higher than the hubs' own ensembles. A single solo component, the global LightGBM
quantile model, ties the RSV hub ensemble (0.806 vs 0.809).

**Where it loses:** after epidemic peaks. Trend-extrapolating members (ARIMA, ETS, the Bayesian model)
keep projecting growth past the turn, and a *mean* of quantiles inherits their excess. On the influenza
decline phase RespCast's error is 2.24× the hub ensemble's, while at the peak it is level (0.94×).
A quantile-*median* ensemble (the hubs' own rule, added post-hoc and labelled as such) closes about
two-fifths of that gap.

**Reconciliation (MinT):** large national gains for incoherent models (Bayesian −29%, N-HiTS −9%,
LightGBM −3%), but nothing for ensembles that are already nearly coherent.

## What is in the repo

```
respcast/
  data.py          revision-aware vintages: data exactly as published by each Wednesday deadline
  models/          flat + seasonal baselines, AutoARIMA/AutoETS, LightGBM quantile,
                   NumPyro hierarchical Bayesian, Darts N-HiTS (global, cross-pathogen)
  ensemble.py      equal / performance-weighted / stacked quantile ensembles (strictly out of sample)
  reconcile.py     MinT-shrink and bottom-up reconciliation (US = sum of 52 jurisdictions)
  scoring.py       WIS (unit-tested against the interval form), coverage, pairwise relative WIS
  hub.py           read every team's forecasts; write hub-format submissions
scripts/
  backtest.py      rolling-origin backtest (233 reference dates × 53 locations × 7 models)
  evaluate.py      ensembles + reconciliation + scoring of ours and every hub team
  report_tables.py figures, tables and the report text, all generated from results
  live_weekly.py   the weekly live run
  make_site_assets.py
.github/workflows/weekly.yml   Wednesdays 20:00 UTC: pull data, forecast, score, deploy site
kaggle/            run N-HiTS on a Kaggle GPU with weekly refits
model-output/      live hub-format submissions, written by the weekly Action
results/backtest/  backtest forecasts; the first Action run rebuilds the recent history the
                   live ensemble needs (scripts/backtest.py regenerates the full set)
site/              Quarto website (GitHub Pages)
tests/             scoring tests
```

## Reproduce

```bash
pip install -r requirements.txt
# clone the three hubs next to this repo (target-data + model-output), or set RESPCAST_HUBS
python scripts/backtest.py A & python scripts/backtest.py B    # ~1 h on 2 CPU cores
python scripts/evaluate.py                                      # ~2 min
python scripts/make_site_assets.py && quarto render site
pytest -q
```

## Honesty rules this project follows

- **No look-ahead.** Each forecast uses the snapshot published by that week's Wednesday deadline.
  Four missing 2024–25 flu snapshots were recovered from the hub's git history. Weeks CDC never
  published (holidays, the Oct–Nov 2025 shutdown) are carried forward, not back-filled.
- **Pre-registered headline.** RespCast = performance-weighted ensemble + MinT was fixed in code before
  any score was computed. Post-hoc variants are labelled wherever they appear.
- **Same rules as the hubs.** Same 23 quantiles, horizons, inclusion criteria and pairwise relative WIS.
  Ensemble weights are fitted only on data visible at the time, never on revised truth.

## Live operation

The pipeline was first run live for reference date 2026-12-12. On GitHub, the Action runs every
Wednesday at 20:00 UTC; the "Done when" criterion of six weeks of live, auto-updating forecasts is
met after six runs. The live scorecard on the site fills in as CDC publishes each target week.

On a fresh clone the first run rebuilds the last 40 weeks of backtest forecasts that the ensemble
weights and MinT need. The flat, seasonal, ARIMA, ETS and Bayesian components reproduce the
published backtest exactly; LightGBM and N-HiTS are refit on slightly different dates, so their
rebuilt forecasts differ a little.

Data: CDC National Healthcare Safety Network via the three hubs. Forecasts are experimental and are
not public-health guidance.
