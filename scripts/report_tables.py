"""Benchmark figures + markdown tables for the report (called by make_site_assets.py)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                  # noqa: E402
import numpy as np                                               # noqa: E402
import pandas as pd                                              # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from respcast import data                                        # noqa: E402
from respcast.config import PATHOGENS, RESULTS        # noqa: E402

EV = RESULTS / "eval"
NAMES = {"flu": "Influenza", "covid": "COVID-19", "rsv": "RSV"}
OURS = ["RespCast", "ens-median", "ens-equal", "ens-perf", "ens-stack", "flat-baseline", "seasonal-baseline", "arima",
        "ets", "lgbm-quantile", "bayes-hier", "nhits-global"]
plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "respcast", "font.family": "DejaVu Sans"})
C_OURS, C_HUB, C_BASE, C_TEAM = "#E07A5F", "#3D5A80", "#8D99AE", "#CBD5E1"
rng = np.random.default_rng(1)


def boot_ratio(a: pd.Series, b: pd.Series, groups: pd.Series, n=2000):
    """Ratio of mean WIS (a/b) with a 95% block-bootstrap CI over reference dates."""
    g = pd.DataFrame({"a": a.values, "b": b.values, "g": groups.values}).groupby("g").sum()
    A, B = g.a.values, g.b.values
    idx = rng.integers(0, len(A), (n, len(A)))
    r = A[idx].sum(1) / B[idx].sum(1)
    return A.sum() / B.sum(), np.quantile(r, .025), np.quantile(r, .975)


def matched(S, m1, m2, cols=("pathogen", "reference_date", "location", "horizon")):
    a = S[S.model == m1].set_index(list(cols))
    b = S[S.model == m2].set_index(list(cols))
    j = a.join(b, how="inner", lsuffix="_a", rsuffix="_b")
    return j.reset_index()


def leaderboard(R, S, out):
    md, head = [], {}
    fig, axes = plt.subplots(1, 3, figsize=(14, 6.2))
    for ax, p in zip(axes, PATHOGENS):
        r = R[(R.pathogen == p) & (R.metric == "wis")].sort_values("rel_wis").reset_index(drop=True)
        rl = R[(R.pathogen == p) & (R.metric == "wis_log")].set_index("model")["rel_wis_log"]
        r["rel_wis_log"] = r.model.map(rl)
        r["rank"] = np.arange(1, len(r) + 1)
        ev = S[(S.pathogen == p) & S.in_hub_window]
        cov = ev.groupby("model")[["cov50", "cov95"]].mean()
        r = r.join(cov, on="model")
        hubE, hubB = PATHOGENS[p]["hub_ensemble"], PATHOGENS[p]["hub_baseline"]
        n_teams = (~r.model.isin(OURS)).sum()
        teams_only = r[~r.model.isin(OURS)].reset_index(drop=True)
        rc = r.set_index("model")
        rank_vs_teams = int((teams_only.rel_wis < rc.loc["RespCast", "rel_wis"]).sum() + 1)
        head[p] = dict(n_models=int(n_teams), respcast_rel=float(rc.loc["RespCast", "rel_wis"]),
                       hub_rel=float(rc.loc[hubE, "rel_wis"]), rank_among_teams=rank_vs_teams,
                       respcast_rel_log=float(rc.loc["RespCast", "rel_wis_log"]),
                       hub_rel_log=float(rc.loc[hubE, "rel_wis_log"]),
                       cov50=float(rc.loc["RespCast", "cov50"]), cov95=float(rc.loc["RespCast", "cov95"]),
                       hub_cov50=float(rc.loc[hubE, "cov50"]), hub_cov95=float(rc.loc[hubE, "cov95"]),
                       n_refs=int(ev[ev.model == hubE].reference_date.nunique()),
                       window=f"{ev.reference_date.min():%b %Y} – {ev.reference_date.max():%b %Y}")
        # table
        rows = ["| # | Model | Rel. WIS | Rel. log-WIS | 50% cov. | 95% cov. | Forecasts |",
                "|---:|---|---:|---:|---:|---:|---:|"]
        for _, x in r.iterrows():
            nm = x.model
            if nm in OURS:
                nm = f"**{nm}** ◆"
            elif nm in (hubE, hubB):
                nm = f"*{nm}*"
            rows.append(f"| {x['rank']} | {nm} | {x.rel_wis:.3f} | {x.rel_wis_log:.3f} | {x.cov50:.0%} | "
                        f"{x.cov95:.0%} | {x.n_forecasts:,} |")
        md.append((p, "\n".join(rows)))
        # figure: top 25 + all of ours
        show = pd.concat([r.head(25), r[r.model.isin(OURS)], r[r.model.isin([hubE, hubB])]]).drop_duplicates("model")
        show = show.sort_values("rel_wis", ascending=False)
        colors = [C_OURS if m in OURS else C_HUB if m == hubE else C_BASE if m == hubB else C_TEAM for m in show.model]
        ax.barh(range(len(show)), show.rel_wis, color=colors)
        ax.set_yticks(range(len(show)), [("◆ " if m in OURS else "") + m for m in show.model], fontsize=7)
        ax.axvline(1, color="#444", lw=.8, ls="--")
        ax.set_title(f"{NAMES[p]} — relative WIS (baseline = 1)")
        ax.set_xlim(0.4, max(1.6, show.rel_wis.max() * 1.02))
    fig.tight_layout(); fig.savefig(out / "leaderboard.svg"); plt.close(fig)
    for p, t in md:
        (out / f"leaderboard_{p}.md").write_text(t)
    return head


def coverage_fig(S, out):
    cal = pd.read_csv(EV / "hub_calibration.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    fig2, axes2 = plt.subplots(1, 3, figsize=(13, 3.6))
    axes = np.vstack([axes, axes2])
    for j, p in enumerate(PATHOGENS):
        ev = S[(S.pathogen == p) & S.in_hub_window]
        hubE = PATHOGENS[p]["hub_ensemble"]
        ax = axes[0, j]
        for m, c, ls in [("RespCast", C_OURS, "-"), (hubE, C_HUB, "-"), (PATHOGENS[p]["hub_baseline"], C_BASE, "--"),
                         ("ens-equal", "#81B29A", ":")]:
            g = ev[ev.model == m].groupby("horizon")[["cov50", "cov95"]].mean()
            ax.plot(g.index + 1, g.cov95, color=c, ls=ls, marker="o", label=m)
            ax.plot(g.index + 1, g.cov50, color=c, ls=ls, marker="s", alpha=.6)
        ax.axhline(.95, color="#444", lw=.7); ax.axhline(.5, color="#444", lw=.7)
        ax.set_ylim(0, 1); ax.set_xticks([1, 2, 3, 4]); ax.set_xlabel("weeks ahead")
        ax.set_title(f"{NAMES[p]}: 95% (●) and 50% (■) interval coverage")
        if j == 0:
            ax.legend(fontsize=7, frameon=False, loc="lower left")
        # quantile calibration: share of outcomes below each quantile
        ax = axes[1, j]
        fc = pd.read_parquet(EV / "our_forecasts.parquet", filters=[("pathogen", "==", p), ("model", "==", "RespCast")])
        tr = data.truth(p).stack().rename("y").reset_index(); tr.columns = ["target_end_date", "location", "y"]
        fc = fc.merge(tr, on=["target_end_date", "location"])
        fc = fc[fc.reference_date.isin(ev.reference_date.unique())]
        ours = fc.assign(b=fc.y <= fc.value).groupby("output_type_id").b.mean()
        hub = cal[cal.pathogen == p].groupby("tau").share_below.mean()
        ax.plot([0, 1], [0, 1], color="#444", lw=.7)
        ax.plot(ours.index, ours.values, color=C_OURS, marker="o", ms=3, label="RespCast")
        ax.plot(hub.index, hub.values, color=C_HUB, marker="o", ms=3, label=hubE)
        ax.set_xlabel("quantile level τ"); ax.set_ylabel("share of outcomes ≤ q_τ")
        ax.set_title(f"{NAMES[p]}: quantile calibration (all horizons)")
        ax.legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(out / "coverage.svg"); plt.close(fig)
    fig2.tight_layout(); fig2.savefig(out / "calibration.svg"); plt.close(fig2)


def recon_table(S, out):
    base = ["ens-median", "ens-equal", "ens-perf", "ens-stack", "flat-baseline", "seasonal-baseline", "arima", "ets",
            "lgbm-quantile", "bayes-hier", "nhits-global"]
    rows = ["| Model | Level | WIS (none) | MinT vs none | Bottom-up vs none |", "|---|---|---:|---:|---:|"]
    summ = {}
    for m in base:
        for lvl, sel in (("national", lambda d: d.location == "US"), ("states", lambda d: d.location != "US")):
            cells = []
            for tag in ("+MinT", "+BU"):
                j = matched(S, m + tag, m)
                j = j[sel(j)]
                r, lo, hi = boot_ratio(j.wis_a, j.wis_b, j.pathogen + j.reference_date.astype(str))
                cells.append(f"{(r - 1):+.1%} ({lo - 1:+.1%}, {hi - 1:+.1%})" + (" ✓" if hi < 1 else " ✗" if lo > 1 else ""))
                summ[(m, lvl, tag)] = r
            w0 = S[(S.model == m) & sel(S)].wis.mean()
            rows.append(f"| {m} | {lvl} | {w0:,.1f} | {cells[0]} | {cells[1]} |")
    (out / "reconciliation.md").write_text("\n".join(rows))
    return summ


def ensemble_table(S, out):
    rows = ["| Ensemble | Influenza | COVID-19 | RSV | All (pooled ratio to equal-weight) |", "|---|---:|---:|---:|---:|"]
    for m in ["ens-equal", "ens-perf", "ens-stack", "ens-equal+MinT", "ens-perf+MinT", "ens-stack+MinT",
              "ens-median", "ens-median+MinT"]:
        cells = []
        for p in PATHOGENS:
            j = matched(S[S.pathogen == p], m, "ens-equal")
            cells.append(f"{j.wis_a.mean():,.1f}")
        j = matched(S, m, "ens-equal")
        r, lo, hi = boot_ratio(j.wis_a, j.wis_b, j.pathogen + j.reference_date.astype(str))
        nm = m + (" (= RespCast)" if m == "ens-perf+MinT" else " (post-hoc)" if "median" in m else "")
        cells.append(f"{r:.3f} ({lo:.3f}–{hi:.3f})")
        rows.append(f"| {nm} | " + " | ".join(cells) + " |")
    (out / "ensembles.md").write_text("\n".join(rows))
    W = pd.read_csv(EV / "ensemble_weights.csv", parse_dates=["reference_date"])
    comps = [c for c in W.columns if c not in ("pathogen", "reference_date", "ensemble")]
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.4), sharey=True)
    pal = ["#BFC0C0", "#F2CC8F", "#81B29A", "#3D405B", "#E07A5F", "#6D597A", "#3D5A80"]
    for ax, p in zip(axes, PATHOGENS):
        w = W[(W.pathogen == p) & (W.ensemble == "perf")].set_index("reference_date")[comps]
        x = np.arange(len(w))
        ax.stackplot(x, w.T.values, labels=comps, colors=pal, alpha=.95)
        ticks = x[::max(1, len(x) // 6)]
        ax.set_xticks(ticks, [w.index[i].strftime("%b %y") for i in ticks], fontsize=8)
        ax.set_title(f"{NAMES[p]}: performance weights over time"); ax.set_ylim(0, 1)
    axes[-1].legend(fontsize=7, frameon=False, bbox_to_anchor=(1.01, 1), loc="upper left")
    fig.tight_layout(); fig.savefig(out / "weights.svg"); plt.close(fig)


def winloss(S, out, model="RespCast", tag=""):
    ph = pd.read_parquet(EV / "phases.parquet")
    pieces = []
    for p in PATHOGENS:
        j = matched(S[(S.pathogen == p) & S.in_hub_window], model, PATHOGENS[p]["hub_ensemble"])
        j["target_end_date"] = j["target_end_date_a"]
        j = j.merge(ph[ph.pathogen == p].drop(columns="pathogen"), on=["location", "target_end_date"], how="left")
        pieces.append(j)
    J = pd.concat(pieces)
    J["weeks ahead"] = (J.horizon + 1).astype(str)
    rows = ["| Stratum | Group | Influenza | COVID-19 | RSV | All |", "|---|---|---:|---:|---:|---:|"]
    heat = {}
    for strat in ["phase", "size", "weeks ahead"]:
        for g in sorted(J[strat].dropna().unique()):
            cells = []
            for p in list(PATHOGENS) + ["all"]:
                d = J[(J[strat] == g) & ((J.pathogen == p) if p != "all" else True)]
                if len(d) < 30:
                    cells.append("–"); continue
                r, lo, hi = boot_ratio(d.wis_a, d.wis_b, d.pathogen + d.reference_date.astype(str), n=1000)
                flag = " 🟢" if hi < 1 else " 🔴" if lo > 1 else ""
                cells.append(f"{r:.2f}{flag}")
                heat[(strat, g, p)] = r
            rows.append(f"| {strat} | {g} | " + " | ".join(cells) + " |")
    (out / f"winloss{tag}.md").write_text("\n".join(rows))
    # heatmap
    keys = sorted({(s, g) for s, g, _ in heat}, key=lambda x: (["phase", "size", "weeks ahead"].index(x[0]), x[1]))
    cols = list(PATHOGENS) + ["all"]
    M = np.array([[heat.get((s, g, p), np.nan) for p in cols] for s, g in keys])
    fig, ax = plt.subplots(figsize=(6.5, 0.42 * len(keys) + 1))
    ax.pcolormesh(np.arange(M.shape[1] + 1) - .5, np.arange(M.shape[0] + 1) - .5, np.log2(M),
                  cmap="RdYlGn_r", vmin=-0.8, vmax=0.8, rasterized=False)
    ax.set_xlim(-.5, M.shape[1] - .5); ax.set_ylim(M.shape[0] - .5, -.5)
    ax.set_xticks(range(len(cols)), [NAMES.get(c, "All") for c in cols])
    ax.set_yticks(range(len(keys)), [f"{s}: {g}" for s, g in keys], fontsize=8)
    for i in range(M.shape[0]):
        for k in range(M.shape[1]):
            if np.isfinite(M[i, k]):
                ax.text(k, i, f"{M[i, k]:.2f}", ha="center", va="center", fontsize=8)
    ax.set_title(f"{model} WIS ÷ hub ensemble WIS\n(<1 green: we win · >1 red: hub wins)", fontsize=10)
    fig.tight_layout(); fig.savefig(out / f"winloss{tag}.svg"); plt.close(fig)
    return J


def phase_components(S, out):
    ph = pd.read_parquet(EV / "phases.parquet")
    ms = ["RespCast", "ens-median", "lgbm-quantile", "seasonal-baseline", "nhits-global", "arima", "ets", "bayes-hier"]
    rows = ["| Model | " + " | ".join(f"{NAMES[p]} {k}" for p in PATHOGENS for k in ("decline", "peak")) + " |",
            "|---|" + "---:|" * 6]
    for m in ms:
        cells = []
        for p in PATHOGENS:
            s = S[(S.pathogen == p) & S.in_hub_window].merge(ph[ph.pathogen == p].drop(columns="pathogen"),
                                                             on=["location", "target_end_date"])
            j = matched(s, m, PATHOGENS[p]["hub_ensemble"], cols=("pathogen", "reference_date", "location", "horizon", "phase"))
            for k in ("decline", "peak (±2 wk)"):
                d = j[j.phase == k]
                cells.append(f"{d.wis_a.sum() / d.wis_b.sum():.2f}")
        rows.append(f"| {m} | " + " | ".join(cells) + " |")
    (out / "phase_components.md").write_text("\n".join(rows))


def components_table(S, out):
    rows = ["| Model | Influenza | COVID-19 | RSV | Overpred. share | Underpred. share |", "|---|---:|---:|---:|---:|---:|"]
    for m in OURS:
        cells = []
        for p in PATHOGENS:
            j = matched(S[S.pathogen == p], m, PATHOGENS[p]["hub_baseline"])
            cells.append(f"{j.wis_a.mean() / j.wis_b.mean():.2f}" if len(j) else "–")
        d = S[S.model == m]
        rows.append(f"| {m} | " + " | ".join(cells) +
                    f" | {d.overpred.sum() / d.wis.sum():.0%} | {d.underpred.sum() / d.wis.sum():.0%} |")
    (out / "components.md").write_text("\n".join(rows))


def us_tracks(out):
    F = pd.read_parquet(EV / "our_forecasts.parquet", filters=[("model", "==", "RespCast"), ("location", "==", "US")])
    fig, axes = plt.subplots(3, 1, figsize=(12, 9))
    for ax, p in zip(axes, PATHOGENS):
        tr = data.truth(p)["US"]
        f = F[(F.pathogen == p) & (F.horizon == 1)].pivot_table(index="target_end_date", columns="output_type_id", values="value")
        lo = tr.index >= f.index.min() - pd.Timedelta(days=60)
        ax.plot(tr.index[lo], tr[lo], color="#2B2D42", lw=1.5, label="final NHSN data")
        ax.fill_between(f.index, f[0.025], f[0.975], color=C_OURS, alpha=.2, lw=0, label="95% interval")
        ax.fill_between(f.index, f[0.25], f[0.75], color=C_OURS, alpha=.4, lw=0, label="50% interval")
        ax.plot(f.index, f[0.5], color=C_OURS, lw=1, ls="--", label="median")
        ax.set_title(f"{NAMES[p]} — national, 2-week-ahead RespCast forecasts (out of sample)")
        ax.legend(fontsize=7, frameon=False, loc="upper right")
    fig.tight_layout(); fig.savefig(out / "us_tracks.svg"); plt.close(fig)


def main(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    S = pd.read_parquet(EV / "scores.parquet")
    R = pd.read_csv(EV / "relative_wis.csv")
    head = leaderboard(R, S, out)
    coverage_fig(S, out)
    recon = recon_table(S, out)
    ensemble_table(S, out)
    winloss(S, out)
    winloss(S, out, "ens-median", "_median")
    phase_components(S, out)
    components_table(S, out)
    us_tracks(out)
    head["recon"] = {f"{m}|{l}|{t}": float(v) for (m, l, t), v in recon.items()}
    (out / "headline.json").write_text(json.dumps(head, indent=2))
    report_body(out)
    print(json.dumps({k: v for k, v in head.items() if k != "recon"}, indent=1))




def report_body(out: Path):
    """Assemble the benchmark report (markdown) from the generated tables and headline.json."""
    H = json.loads((out / "headline.json").read_text())
    R = pd.read_csv(EV / "relative_wis.csv")
    S = pd.read_parquet(EV / "scores.parquet", columns=["model", "pathogen", "reference_date", "location"])
    rd = lambda p, m: float(R[(R.pathogen == p) & (R.metric == "wis") & (R.model == m)].rel_wis.iloc[0])
    t = lambda n: (out / n).read_text()
    n_fc = len(S[S.model == "RespCast"])
    f, c, r = H["flu"], H["covid"], H["rsv"]
    rc = H["recon"]
    md = f"""
::: {{.headline}}
**Short answer: not yet.** The pre-registered solo ensemble (*RespCast*) beats the CDC hub
baselines by {1 - f['respcast_rel']:.0%} (influenza), {1 - c['respcast_rel']:.0%} (COVID-19) and
{1 - r['respcast_rel']:.0%} (RSV) in weighted interval score. That ranks it
{f['rank_among_teams']} of {f['n_models']}, {c['rank_among_teams']} of {c['n_models']} and
{r['rank_among_teams']} of {r['n_models']} among the professional hub models. But its error is
still {f['respcast_rel'] / f['hub_rel'] - 1:.0%}, {c['respcast_rel'] / c['hub_rel'] - 1:.0%} and
{r['respcast_rel'] / r['hub_rel'] - 1:.0%} higher than the hubs' own ensembles. One solo component
does match a hub: the global LightGBM quantile model ties the RSV hub ensemble (relative WIS
{rd('rsv', 'lgbm-quantile'):.3f} vs {r['hub_rel']:.3f}).
:::

## What was compared

- **{n_fc:,} RespCast forecasts** (location × week × horizon), each made using only the data
  snapshot available at that week's Wednesday deadline. Snapshots come from the hubs'
  `as_of` files, with four missing flu weeks recovered from git history.
- Benchmarked against **every team** in the FluSight ({f['n_models']} eligible models), COVID-19 ({c['n_models']} models) and RSV ({r['n_models']} models) hubs, on the same reference dates:
  influenza and COVID-19 {f['window']}, RSV {r['window']}.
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
| RespCast relative WIS | **{f['respcast_rel']:.3f}** | **{c['respcast_rel']:.3f}** | **{r['respcast_rel']:.3f}** |
| Hub ensemble relative WIS | {f['hub_rel']:.3f} | {c['hub_rel']:.3f} | {r['hub_rel']:.3f} |
| Best solo component (LightGBM) | {rd('flu', 'lgbm-quantile'):.3f} | {rd('covid', 'lgbm-quantile'):.3f} | {rd('rsv', 'lgbm-quantile'):.3f} |
| Median ensemble (post-hoc) | {rd('flu', 'ens-median'):.3f} | {rd('covid', 'ens-median'):.3f} | {rd('rsv', 'ens-median'):.3f} |
| RespCast rank among hub teams | {f['rank_among_teams']} / {f['n_models']} | {c['rank_among_teams']} / {c['n_models']} | {r['rank_among_teams']} / {r['n_models']} |
| Relative log-WIS, RespCast vs hub | {f['respcast_rel_log']:.3f} vs {f['hub_rel_log']:.3f} | {c['respcast_rel_log']:.3f} vs {c['hub_rel_log']:.3f} | {r['respcast_rel_log']:.3f} vs {r['hub_rel_log']:.3f} |
| 50% interval coverage, RespCast (hub) | {f['cov50']:.0%} ({f['hub_cov50']:.0%}) | {c['cov50']:.0%} ({c['hub_cov50']:.0%}) | {r['cov50']:.0%} ({r['hub_cov50']:.0%}) |
| 95% interval coverage, RespCast (hub) | {f['cov95']:.0%} ({f['hub_cov95']:.0%}) | {c['cov95']:.0%} ({c['hub_cov95']:.0%}) | {r['cov95']:.0%} ({r['hub_cov95']:.0%}) |

RespCast is well calibrated: its 95% intervals cover {f['cov95']:.0%} to {c['cov95']:.0%} of outcomes,
better than the FluSight ensemble's {f['hub_cov95']:.0%} for influenza. It loses on sharpness and on
where its medians sit, not on honesty about uncertainty.

![National 2-week-ahead forecasts, made week by week out of sample.](_generated/us_tracks.svg)

## Where we win and where we lose

Each cell is RespCast's total WIS divided by the hub ensemble's on the same forecasts. Values below
1 favour RespCast. 🟢/🔴 mark ratios whose 95% block-bootstrap interval (resampling reference
dates) excludes 1.

{t('winloss.md')}

![](_generated/winloss.svg)

**The losses are concentrated after peaks.** On influenza's declining phase RespCast's error is
about twice the hub's. Around the peak itself it is level for influenza, better but not
significantly so for RSV, and worse for COVID-19, whose summer and winter waves are less regular. The table below explains why: trend-extrapolating members (ARIMA, ETS and above all
the Bayesian model) keep projecting growth after the turn. A *mean* of quantiles inherits their
excess, while every robust component (LightGBM, the seasonal baseline) stays close to the hub.

{t('phase_components.md')}

The CDC hubs combine with the quantile *median*, which ignores one runaway member. Adding a median
ensemble (post-hoc) closes about two-fifths of the influenza decline gap (2.24 → 1.76) and is the one combination
rule that significantly beats equal weighting (next section). Losses are spread evenly across
small, mid-sized and large states, and grow with horizon.

## Ensembles: does weighting help?

Mean WIS by pathogen; the last column is pooled WIS relative to the equal-weight ensemble, with a
95% bootstrap interval.

{t('ensembles.md')}

Performance weighting and stacking barely move the needle; neither interval excludes 1. With
seven components of very uneven quality and only 10 weeks of track record, the weights are noisy
(see below). The robust median is the only rule with a clear gain.

![Performance weights through time.](_generated/weights.svg)

## Hierarchical reconciliation: does MinT improve accuracy?

Change in mean WIS from reconciling each model's forecasts so that the US equals the sum of the 52
jurisdictions. Negative is better; ✓ / ✗ mark a significant gain / loss.

{t('reconciliation.md')}

**Reconciliation fixes incoherent models, not good ones.** For models whose national forecast
disagrees with their own state forecasts it helps a lot at national level: the Bayesian model
improves by {abs(rc['bayes-hier|national|+MinT'] - 1):.0%}, N-HiTS by {abs(rc['nhits-global|national|+MinT'] - 1):.0%} and LightGBM by
{abs(rc['lgbm-quantile|national|+MinT'] - 1):.0%}. For the ensembles, which are already nearly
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

{t('components.md')}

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
"""
    (out / "report_body.md").write_text(md)


if __name__ == "__main__":
    main(ROOT / "site" / "_generated")
