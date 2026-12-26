
::: {.headline}
**Short answer: not yet.** The pre-registered solo ensemble (*RespCast*) beats the CDC hub
baselines by 20% (influenza), 14% (COVID-19) and
14% (RSV) in weighted interval score. That ranks it
23 of 43, 6 of 13 and
4 of 7 among the professional hub models. But its error is
still 24%, 19% and
6% higher than the hubs' own ensembles. One solo component
does match a hub: the global LightGBM quantile model ties the RSV hub ensemble (relative WIS
0.806 vs 0.809).
:::

## What was compared

- **48,442 RespCast forecasts** (location × week × horizon), each made using only the data
  snapshot available at that week's Wednesday deadline. Snapshots come from the hubs'
  `as_of` files, with four missing flu weeks recovered from git history.
- Benchmarked against **every team** in the FluSight (43 eligible models), COVID-19 (13 models) and RSV (7 models) hubs, on the same reference dates:
  influenza and COVID-19 Nov 2024 – Nov 2026, RSV Sep 2025 – Nov 2026.
- **Scores**: WIS on counts (primary) and on log counts (weighs small states fairly), with a
  pairwise tournament for relative skill (hub baseline = 1). Truth is the NHSN snapshot of
  2 Dec 2026.
- **Pre-registered headline model**: *RespCast* = performance-weighted ensemble + MinT
  reconciliation, fixed in code before any score was computed. The median ensemble was
  added after diagnosis and is labelled **post-hoc** everywhere.

![Relative WIS of every eligible hub model (grey), the hub ensemble (navy), the hub baseline and our models (orange ◆). Lower is better.](_generated/leaderboard.svg)

## Headline numbers

| | Influenza | COVID-19 | RSV |
|---|---:|---:|---:|
| RespCast relative WIS | **0.805** | **0.859** | **0.858** |
| Hub ensemble relative WIS | 0.649 | 0.722 | 0.809 |
| Best solo component (LightGBM) | 0.683 | 0.850 | 0.806 |
| Median ensemble (post-hoc) | 0.763 | 0.855 | 0.832 |
| RespCast rank among hub teams | 23 / 43 | 6 / 13 | 4 / 7 |
| Relative log-WIS, RespCast vs hub | 0.686 vs 0.604 | 0.683 vs 0.597 | 0.795 vs 0.711 |
| 50% interval coverage, RespCast (hub) | 46% (53%) | 49% (51%) | 47% (48%) |
| 95% interval coverage, RespCast (hub) | 92% (87%) | 93% (94%) | 90% (91%) |

RespCast is well calibrated: its 95% intervals cover 92% to 93% of outcomes,
better than the FluSight ensemble's 87% for influenza. It loses on sharpness and on
where its medians sit, not on honesty about uncertainty.

![National 2-week-ahead forecasts, made week by week out of sample.](_generated/us_tracks.svg)

## Where we win and where we lose

Each cell is RespCast's total WIS divided by the hub ensemble's on the same forecasts. Values below
1 favour RespCast. 🟢/🔴 mark ratios whose 95% block-bootstrap interval (resampling reference
dates) excludes 1.

| Stratum | Group | Influenza | COVID-19 | RSV | All |
|---|---|---:|---:|---:|---:|
| phase | decline | 2.24 🔴 | 1.07 | 1.38 🔴 | 1.76 🔴 |
| phase | growth | 0.92 | 1.29 🔴 | 1.20 | 1.01 |
| phase | low incidence | 1.27 🔴 | 1.21 🔴 | 0.91 | 1.21 🔴 |
| phase | peak (±2 wk) | 0.94 | 1.25 🔴 | 0.71 | 0.98 |
| size | large states | 1.20 🔴 | 1.16 🔴 | 1.06 | 1.18 🔴 |
| size | mid states | 1.25 🔴 | 1.13 🔴 | 1.11 | 1.21 🔴 |
| size | national | 1.24 🔴 | 1.23 🔴 | 1.04 | 1.22 🔴 |
| size | small states | 1.24 🔴 | 1.14 🔴 | 1.13 🔴 | 1.20 🔴 |
| weeks ahead | 1 | 1.10 🔴 | 1.22 🔴 | 1.09 | 1.13 🔴 |
| weeks ahead | 2 | 1.18 🔴 | 1.19 🔴 | 1.12 | 1.18 🔴 |
| weeks ahead | 3 | 1.24 🔴 | 1.16 🔴 | 1.02 | 1.21 🔴 |
| weeks ahead | 4 | 1.28 🔴 | 1.18 🔴 | 1.03 | 1.24 🔴 |

![](_generated/winloss.svg)

**The losses are concentrated after peaks.** On influenza's declining phase RespCast's error is
about twice the hub's. Around the peak itself it is level for influenza, better but not
significantly so for RSV, and worse for COVID-19, whose summer and winter waves are less regular. The table below explains why: trend-extrapolating members (ARIMA, ETS and above all
the Bayesian model) keep projecting growth after the turn. A *mean* of quantiles inherits their
excess, while every robust component (LightGBM, the seasonal baseline) stays close to the hub.

| Model | Influenza decline | Influenza peak | COVID-19 decline | COVID-19 peak | RSV decline | RSV peak |
|---|---:|---:|---:|---:|---:|---:|
| RespCast | 2.24 | 0.94 | 1.07 | 1.25 | 1.38 | 0.71 |
| ens-median | 1.76 | 0.99 | 0.97 | 1.31 | 1.15 | 0.81 |
| lgbm-quantile | 1.21 | 1.03 | 0.92 | 1.31 | 0.94 | 0.95 |
| seasonal-baseline | 1.41 | 1.02 | 0.99 | 1.24 | 1.05 | 1.01 |
| nhits-global | 1.71 | 1.30 | 1.58 | 1.54 | 1.14 | 1.13 |
| arima | 2.77 | 1.37 | 1.27 | 1.45 | 1.59 | 0.85 |
| ets | 3.28 | 1.31 | 1.17 | 1.36 | 1.98 | 1.01 |
| bayes-hier | 5.29 | 1.52 | 1.60 | 1.25 | 3.61 | 0.98 |

The CDC hubs combine with the quantile *median*, which ignores one runaway member. Adding a median
ensemble (post-hoc) closes about two-fifths of the influenza decline gap (2.24 → 1.76) and is the one combination
rule that significantly beats equal weighting (next section). Losses are spread evenly across
small, mid-sized and large states, and grow with horizon.

## Ensembles: does weighting help?

Mean WIS by pathogen; the last column is pooled WIS relative to the equal-weight ensemble, with a
95% bootstrap interval.

| Ensemble | Influenza | COVID-19 | RSV | All (pooled ratio to equal-weight) |
|---|---:|---:|---:|---:|
| ens-equal | 174.8 | 38.2 | 37.8 | 1.000 (1.000–1.000) |
| ens-perf | 171.8 | 37.7 | 37.7 | 0.986 (0.970–1.002) |
| ens-stack | 169.8 | 37.6 | 36.6 | 0.974 (0.894–1.058) |
| ens-equal+MinT | 175.4 | 39.3 | 37.1 | 1.006 (0.992–1.020) |
| ens-perf+MinT (= RespCast) | 172.2 | 38.8 | 36.9 | 0.990 (0.969–1.013) |
| ens-stack+MinT | 165.1 | 37.4 | 35.4 | 0.950 (0.878–1.027) |
| ens-median (post-hoc) | 163.8 | 38.4 | 33.6 | 0.945 (0.895–0.996) |
| ens-median+MinT (post-hoc) | 165.8 | 39.1 | 33.4 | 0.955 (0.906–1.011) |

Performance weighting and stacking barely move the needle; neither interval excludes 1. With
seven components of very uneven quality and only 10 weeks of track record, the weights are noisy
(see below). The robust median is the only rule with a clear gain.

![Performance weights through time.](_generated/weights.svg)

## Hierarchical reconciliation: does MinT improve accuracy?

Change in mean WIS from reconciling each model's forecasts so that the US equals the sum of the 52
jurisdictions. Negative is better; ✓ / ✗ mark a significant gain / loss.

| Model | Level | WIS (none) | MinT vs none | Bottom-up vs none |
|---|---|---:|---:|---:|
| ens-median | national | 1,626.2 | +1.8% (-0.1%, +4.0%) | +4.3% (+1.4%, +7.8%) ✗ |
| ens-median | states | 40.8 | +0.5% (-0.5%, +1.5%) | +0.0% (+0.0%, +0.0%) |
| ens-equal | national | 1,757.2 | +0.5% (-2.9%, +4.3%) | +1.7% (-2.0%, +6.0%) |
| ens-equal | states | 42.5 | +0.6% (+0.2%, +1.2%) ✗ | +0.0% (+0.0%, +0.0%) |
| ens-perf | national | 1,735.0 | +0.2% (-3.0%, +4.0%) | +1.3% (-2.4%, +5.5%) |
| ens-perf | states | 41.8 | +0.6% (+0.0%, +1.3%) ✗ | +0.0% (+0.0%, +0.0%) |
| ens-stack | national | 1,784.7 | -6.6% (-10.3%, -2.6%) ✓ | -7.3% (-11.5%, -3.1%) ✓ |
| ens-stack | states | 40.0 | +1.2% (+0.4%, +2.1%) ✗ | +0.0% (+0.0%, +0.0%) |
| flat-baseline | national | 2,123.7 | -2.1% (-2.7%, -1.3%) ✓ | -2.8% (-3.6%, -2.0%) ✓ |
| flat-baseline | states | 49.4 | +0.7% (+0.5%, +1.0%) ✗ | +0.0% (+0.0%, +0.0%) |
| seasonal-baseline | national | 1,594.8 | +0.2% (+0.1%, +0.3%) ✗ | +0.2% (+0.1%, +0.3%) ✗ |
| seasonal-baseline | states | 39.3 | +0.0% (-0.0%, +0.0%) | +0.0% (+0.0%, +0.0%) |
| arima | national | 2,183.4 | +4.0% (-9.2%, +20.6%) | +3.8% (-10.5%, +23.4%) |
| arima | states | 53.3 | +4.1% (+1.9%, +6.2%) ✗ | +0.0% (+0.0%, +0.0%) |
| ets | national | 2,346.2 | -6.1% (-12.5%, +2.0%) | -7.4% (-13.9%, +0.9%) |
| ets | states | 53.8 | +2.4% (+0.6%, +4.6%) ✗ | +0.0% (+0.0%, +0.0%) |
| lgbm-quantile | national | 1,604.9 | -3.4% (-5.2%, -1.8%) ✓ | -3.8% (-6.2%, -1.8%) ✓ |
| lgbm-quantile | states | 38.1 | +0.6% (+0.2%, +1.1%) ✗ | +0.0% (+0.0%, +0.0%) |
| bayes-hier | national | 3,783.4 | -29.0% (-33.2%, -22.8%) ✓ | -25.5% (-30.6%, -19.1%) ✓ |
| bayes-hier | states | 62.3 | -3.3% (-5.0%, -1.7%) ✓ | +0.0% (+0.0%, +0.0%) |
| nhits-global | national | 2,223.6 | -8.8% (-11.9%, -5.5%) ✓ | -11.6% (-15.7%, -7.3%) ✓ |
| nhits-global | states | 48.4 | +6.0% (+3.6%, +8.6%) ✗ | +0.0% (+0.0%, +0.0%) |

**Reconciliation fixes incoherent models, not good ones.** For models whose national forecast
disagrees with their own state forecasts it helps a lot at national level: the Bayesian model
improves by 29%, N-HiTS by 9% and LightGBM by
3%. For the ensembles, which are already nearly
coherent, MinT changes national WIS by less than 1% for the equal and performance-weighted
versions (the stacked ensemble, whose national weights drift, gains 7%) and makes state forecasts
slightly worse.
Bottom-up does about as well as MinT throughout.

## Calibration

![Interval coverage by horizon.](_generated/coverage.svg)

![Quantile calibration: share of outcomes below each forecast quantile. A well-calibrated forecast follows the diagonal.](_generated/calibration.svg)

## Component models

WIS relative to the hub baseline on matched forecasts, and the share of total WIS from over- and
under-prediction.

| Model | Influenza | COVID-19 | RSV | Overpred. share | Underpred. share |
|---|---:|---:|---:|---:|---:|
| RespCast | 0.80 | 0.85 | 0.85 | 19% | 37% |
| ens-median | 0.75 | 0.85 | 0.82 | 18% | 48% |
| ens-equal | 0.81 | 0.84 | 0.81 | 23% | 37% |
| ens-perf | 0.80 | 0.83 | 0.82 | 22% | 38% |
| ens-stack | 0.78 | 0.82 | 0.87 | 21% | 49% |
| flat-baseline | 0.99 | 0.92 | 1.03 | 25% | 56% |
| seasonal-baseline | 0.70 | 0.80 | 0.87 | 11% | 51% |
| arima | 1.03 | 1.00 | 0.98 | 25% | 31% |
| ets | 1.08 | 0.93 | 1.16 | 29% | 26% |
| lgbm-quantile | 0.70 | 0.84 | 0.78 | 14% | 64% |
| bayes-hier | 1.44 | 1.09 | 1.53 | 47% | 21% |
| nhits-global | 0.90 | 1.15 | 1.08 | 14% | 60% |

## Limitations

- **Truth is not final.** Scores use the 2 Dec 2026 snapshot; the latest weeks may still be revised.
- **RSV has one comparable season.** RSV hub forecasts start in September 2025, so that comparison
  covers one season plus the current one; COVID-19 and influenza cover two.
- **Two weak components.** The Bayesian and N-HiTS models are dominated. They are kept because the
  brief asks for them and because removing members after seeing test scores would bias the headline.
- **Post-hoc variants are labelled.** The median ensemble is an after-the-fact diagnosis, not a
  validated improvement. It needs to prove itself in live operation.
- **No external signals.** No emergency-department, wastewater or search-trend inputs, which many top
  hub teams use.

## Reproduce

```
python scripts/backtest.py A & python scripts/backtest.py B   # ~1 h on 2 CPU cores
python scripts/evaluate.py                                     # ensembles, reconciliation, scoring
python scripts/make_site_assets.py && quarto render site
```
