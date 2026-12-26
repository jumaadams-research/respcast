"""Figures and tables for the Quarto site (site/_generated/). Run after evaluate.py
(backtest pages) and after each live run (this-week page + live scorecard)."""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                  # noqa: E402
import pandas as pd                                              # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from respcast import data                                        # noqa: E402
from respcast.config import HUBS, PATHOGENS, QUANTILES, RESULTS  # noqa: E402

warnings.filterwarnings("ignore")
GEN = ROOT / "site" / "_generated"
EV = RESULTS / "eval"
NAMES = {"flu": "Influenza", "covid": "COVID-19", "rsv": "RSV"}
COL = {"ours": "#E07A5F", "hub": "#3D5A80", "base": "#9A9A9A", "truth": "#2B2D42",
       "band": "#F2CC8F"}
LOCNAME = {"US": "United States", "06": "California", "48": "Texas", "12": "Florida",
           "36": "New York", "17": "Illinois", "42": "Pennsylvania"}

plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "bold",
                     "axes.titlesize": 12, "figure.dpi": 130, "svg.fonttype": "none", "svg.hashsalt": "respcast"})


def fan(ax, dates, q, color, label=None):
    qi = {t: i for i, t in enumerate(QUANTILES)}
    ax.fill_between(dates, q[:, qi[0.025]], q[:, qi[0.975]], color=color, alpha=.18, lw=0)
    ax.fill_between(dates, q[:, qi[0.25]], q[:, qi[0.75]], color=color, alpha=.35, lw=0)
    ax.plot(dates, q[:, qi[0.5]], color=color, lw=2, marker="o", ms=3, label=label)


def hub_forecast(p, ref, loc):
    """Hub ensemble forecast for one location, read straight from the hub repo."""
    m = PATHOGENS[p]["hub_ensemble"]
    root = HUBS / PATHOGENS[p]["hub"] / "model-output" / m
    for ext in ("csv", "parquet"):
        f = root / f"{ref.date()}-{m}.{ext}"
        if f.exists():
            d = pd.read_csv(f, dtype={"location": str}) if ext == "csv" else pd.read_parquet(f)
            d = d[(d.target == PATHOGENS[p]["target"]) & (d.output_type == "quantile") &
                  (d.location == loc) & d.horizon.isin([0, 1, 2, 3])]
            d["output_type_id"] = d.output_type_id.astype(float).round(3)
            return d.pivot_table(index="horizon", columns="output_type_id", values="value")[QUANTILES].values
    return None


def this_week():
    runs = sorted((RESULTS / "live").glob("run_*.json"))
    if not runs:
        return
    run = json.loads(runs[-1].read_text())
    ref = pd.Timestamp(run["reference_date"])
    lines = [f"**Reference date {ref:%d %b %Y}** · generated {run['generated'][:16]} UTC\n"]
    for p, info in run["pathogens"].items():
        f = ROOT / info["file"]
        d = pd.read_csv(f, dtype={"location": str})
        w = data.vintage(p, ref)
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.3))
        for ax, loc in zip(axes, ["US", "06", "48"]):
            hist = w[loc].dropna().iloc[-20:]
            ax.plot(hist.index, hist.values, color=COL["truth"], lw=1.6, marker="o", ms=2.5, label="NHSN data")
            g = d[d.location == loc].pivot_table(index="horizon", columns="output_type_id", values="value")
            dates = [ref + pd.Timedelta(days=7 * h) for h in g.index]
            fan(ax, dates, g[QUANTILES].values, COL["ours"], "RespCast")
            ax.set_title(f"{NAMES[p]} · {LOCNAME.get(loc, loc)}")
            ax.tick_params(axis="x", labelrotation=30, labelsize=8)
        axes[0].legend(frameon=False, fontsize=8)
        fig.tight_layout(); fig.savefig(GEN / f"live_{p}.svg"); plt.close(fig)
        us = d[(d.location == "US") & (d.output_type_id.isin([0.025, 0.5, 0.975]))].pivot_table(
            index="target_end_date", columns="output_type_id", values="value")
        tab = "| Week ending | Median | 95% interval |\n|---|---:|---|\n" + "\n".join(
            f"| {i} | {r[0.5]:,.0f} | {r[0.025]:,.0f} – {r[0.975]:,.0f} |" for i, r in us.iterrows())
        wts = ", ".join(f"{k} {v:.0%}" for k, v in sorted(info["weights"].items(), key=lambda x: -x[1]) if v >= 0.05)
        lines += [f"\n### {NAMES[p]}\n", f"Data as of {info['data_as_of']} (latest week {info['last_observed']}"
                  + (f", **{info['stale_weeks']} week(s) unreleased**" if info["stale_weeks"] else "") + ").\n",
                  f"![](_generated/live_{p}.svg)\n", "National forecast:\n", tab, f"\n\n*Ensemble weights:* {wts}\n"]
    (GEN / "this_week.md").write_text("\n".join(lines))


def live_scorecard():
    """Score every live RespCast submission whose target weeks have been observed,
    next to the hub ensemble and baseline for the same reference date."""
    from respcast.scoring import score_frame
    rows = []
    for p in PATHOGENS:
        tr = data.truth(p, live=True)
        for f in sorted((ROOT / "model-output" / p / "RespCast").glob("*.csv")):
            ref = pd.Timestamp(f.name[:10])
            frames = [pd.read_csv(f, dtype={"location": str}).assign(model="RespCast")]
            for m in (PATHOGENS[p]["hub_ensemble"], PATHOGENS[p]["hub_baseline"]):
                g = HUBS / PATHOGENS[p]["hub"] / "model-output" / m / f"{ref.date()}-{m}.csv"
                if g.exists():
                    h = pd.read_csv(g, dtype={"location": str})
                    h = h[(h.target == PATHOGENS[p]["target"]) & (h.output_type == "quantile") & h.horizon.isin([0, 1, 2, 3])]
                    frames.append(h.assign(model=m))
            d = pd.concat(frames)
            d["output_type_id"] = d.output_type_id.astype(float).round(3)
            d["reference_date"] = pd.to_datetime(d.reference_date); d["target_end_date"] = pd.to_datetime(d.target_end_date)
            sc = score_frame(d, tr)
            if sc.empty:
                rows.append(dict(pathogen=NAMES[p], ref=ref.date(), status="awaiting data"))
                continue
            for m, g in sc.groupby("model"):
                rows.append(dict(pathogen=NAMES[p], ref=ref.date(), model=m, targets=len(g),
                                 wis=g.wis.mean(), cov95=g.cov95.mean(), status="scored"))
    if not rows:
        text = "No live forecasts yet."
    else:
        L = pd.DataFrame(rows)
        n_live = L.ref.nunique()
        text = f"{n_live} live reference date(s) so far. Forecasts are scored only once CDC publishes the target weeks.\n\n"
        sc = L[L.status == "scored"]
        if len(sc):
            t = sc.pivot_table(index=["pathogen", "ref"], columns="model", values="wis").round(1)
            text += t.to_markdown() + "\n"
        aw = L[L.status == "awaiting data"]
        if len(aw):
            text += "\nAwaiting data: " + ", ".join(f"{r.pathogen} {r.ref}" for r in aw.itertuples()) + "\n"
    (GEN / "live_scorecard.md").write_text(text)


def backtest_assets():
    if not (EV / "scores.parquet").exists():
        return
    import report_tables                                          # noqa: E402
    report_tables.main(GEN)


def compact_svgs():
    """Shrink SVG figures to small text files: round path coordinates (only inside d="..."
    and points="...") and give chart text a readable sans-serif fallback."""
    import re
    attr = re.compile(r'(\s(?:d|points)=")([^"]*)(")')
    num = re.compile(r"-?\d+\.\d+")
    font = "'DejaVu Sans', Nunito, 'Segoe UI', Arial, sans-serif"
    for f in GEN.glob("*.svg"):
        t = f.read_text()
        for nd in (1, 0):                         # 0.1 px; whole px only if still large
            t = attr.sub(lambda m: m.group(1) + num.sub(
                lambda n: f"{float(n.group(0)):.{nd}f}", m.group(2)) + m.group(3), t)
            if len(t) <= 60_000:
                break
        t = re.sub(r"\n\s+", "\n", t)
        t = t.replace("'DejaVu Sans'", font) if "Nunito" not in t else t
        f.write_text(t)


if __name__ == "__main__":
    GEN.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(ROOT / "scripts"))
    backtest_assets()
    this_week()
    live_scorecard()
    compact_svgs()
