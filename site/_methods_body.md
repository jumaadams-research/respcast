## Question

Can one person, with open data and free compute, forecast weekly respiratory hospital
admissions across US states as well as the professional teams that submit to the CDC's
forecast hubs?

## Data and the revision problem

**Target.** Weekly new hospital admissions with laboratory-confirmed influenza, COVID-19
or RSV, from CDC's National Healthcare Safety Network (NHSN) Hospital Respiratory Data,
for 50 states, DC, Puerto Rico and the US total (53 series × 3 pathogens).

**Vintages.** NHSN counts are revised after first release, often upward as late reports
arrive. A backtest trained on today's cleaned data would quietly see the future. Each hub
publishes every weekly snapshot of its target data (`target-data/time-series.*`, column
`as_of`). For a reference date *R* (a Saturday), hub submissions are due the Wednesday
before, *R − 3 days*. Every model here sees only the latest snapshot with
`as_of ≤ R − 3 days`, so it works from exactly the data the teams had.

Four 2024–25 flu weeks were missing from the hub's snapshot file. They were recovered
from the hub's git history: the commit of `target-hospital-admissions.csv` just before
each Wednesday deadline. Where CDC published nothing (holiday weeks, and the
October–November 2025 federal shutdown), the missing week is carried forward from the
last value. Reference dates with more than two unreleased weeks are skipped, as the hubs
themselves largely paused.

**Truth for scoring** is the latest snapshot (as of 2 Dec 2026), the same convention the
hubs use for evaluation.

## Component models

All models output the hubs' 23 quantiles for horizons 0–3 (1–4 weeks after the last
observed week).

| Model | What it is | Why it is in the ensemble |
|---|---|---|
| `flat-baseline` | Last value; uncertainty bootstrapped from symmetrised past weekly changes | Reimplements the hub baseline as a sanity check |
| `seasonal-baseline` | Climatology of *h*-week log growth at the same week of earlier seasons (±3 weeks), pooled over states, recency-weighted | Knows when seasons usually turn |
| `arima` / `ets` | statsforecast AutoARIMA / AutoETS per location on log(1+y) | Strong local trend extrapolation |
| `lgbm-quantile` | Global LightGBM, one model per quantile, target = log growth over *h* weeks; features = lag shape, level, per-capita level, national momentum, week-of-season | Learns non-linear dynamics shared across states |
| `bayes-hier` | NumPyro/NUTS hierarchical AR(1) on weekly log growth with a latent national shock and partial pooling of every state parameter | Small states borrow strength; joint sample paths |
| `nhits-global` | Darts N-HiTS trained jointly on all 159 series (3 pathogens × 53 locations), RevIN, pinball loss on the 23 quantiles | Cross-pathogen deep model; RSV borrows from flu and COVID |

**Hierarchical Bayesian model.** On *x* = log(1 + *y*) over the last 20 weeks, weekly growth
*d*<sub>s,t</sub> follows
*d*<sub>s,t</sub> = μ<sub>s</sub> + φ<sub>s</sub>(*d*<sub>s,t−1</sub> − μ<sub>s</sub>) + λ<sub>s</sub>*f*<sub>t</sub> + ε<sub>s,t</sub>,
with *f*<sub>t</sub> ~ N(0, 1) a shared national shock, ε ~ Student-t(ν, 0, σ<sub>s</sub>), and
μ<sub>s</sub>, atanh φ<sub>s</sub>, log σ<sub>s</sub> and λ<sub>s</sub> each drawn from national hyper-priors. The
US forecast is the sum of the joint state sample paths, so it is coherent by construction.

The LightGBM and N-HiTS models are refit every 6 and 8 weeks respectively, always on the
vintage visible at the refit date. `kaggle/` runs N-HiTS on a Kaggle GPU with weekly
refits.

## Ensembles

All three are built out of sample. At reference date *R*, a component's track record uses
only its past forecasts whose target weeks are already in *R*'s vintage, with those
vintage values as truth. The ensembles never see revised data.

- **Equal-weight**: quantile-wise mean of the seven components (Vincent averaging, as the
  hub ensembles do).
- **Performance-weighted**: weights ∝ 1/(trailing mean log-WIS)², over the last 10 origins.
- **Stacked**: simplex weights minimising trailing mean log-WIS of the combined quantiles
  (convex; SLSQP). This is quantile-regression averaging with a non-negativity constraint.

Weights are fitted on log-scale WIS so that California and the national series do not
dominate. All three fall back to equal weights until three scored origins exist.

## Hierarchical reconciliation

The US total equals the sum of the 52 jurisdictions (to within ~4 admissions in the data).
With summing matrix **S** (53 × 52), a reconciled forecast is
**S G ŷ**, **G** = (**S**′**W**⁻¹**S**)⁻¹**S**′**W**⁻¹ (MinT; Wickramasuriya, Athanasopoulos and Hyndman, 2019).
**W** is each model's own past median-error covariance (trailing 30 origins, as known at
*R*), shrunk toward its diagonal (Schäfer–Strimmer). Each quantile level is projected
separately and then re-sorted. Bottom-up (US = sum of states) is tested alongside.
Significance comes from a block bootstrap over reference dates.

## Pre-registered headline model

**RespCast = performance-weighted ensemble + MinT reconciliation.** This was fixed in
code (`scripts/evaluate.py`, `PRIMARY`) before any scores were computed, so the headline
is not the best of many variants chosen after the fact. Every other variant is reported
alongside it.

## Scoring

- **WIS**: weighted interval score (Bracher et al. 2021), computed as 2 × mean pinball loss
  over the 23 quantiles. Unit tests check it against the interval form.
- **Relative WIS**: pairwise tournament (Cramer et al. 2022, PNAS). For every pair of models,
  the ratio of mean WIS on the forecasts both made; a model's score is the geometric mean of
  its ratios, scaled so the hub baseline = 1. This tolerates teams that skipped weeks or
  locations.
- **Inclusion** (hub convention): ≥ 50% of evaluation reference dates and ≥ 50 locations.
- **Evaluation window**: reference dates for which the hub ensemble forecast. Our models
  forecast every week; only overlapping weeks enter the comparison.
- **Coverage**: empirical 50% and 95% interval coverage, plus full quantile calibration.
- **Log-scale WIS** (Bosse et al. 2023) is reported as a secondary metric that weighs small
  states fairly.

## Live operation

`.github/workflows/weekly.yml` runs each Wednesday at 20:00 UTC, after the NHSN release:

1. Sparse-clones the hubs' target data and the hub ensemble/baseline forecasts.
2. Fits all seven components on the new vintage and builds RespCast.
3. Writes hub-format CSVs to `model-output/<pathogen>/RespCast/`.
4. Scores past live forecasts as their truth arrives.
5. Renders this Quarto site and deploys it to GitHub Pages.
