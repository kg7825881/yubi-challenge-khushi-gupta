"""Self-contained HTML report (inline PNG charts + tables) from a backtest + valuation run."""
from __future__ import annotations

import base64
import html
import io
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .backtest import BacktestResult  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"   # validated categorical slots 1-3
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=10)
    ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)


def _png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def charts(bt: BacktestResult) -> dict[str, str]:
    out = {}
    c = bt.calibration
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls="--", label="Perfect calibration")
    ax.plot(c.nominal, c.empirical_pre_shock, color=BLUE, lw=2, marker="o", ms=4, label="Before shock")
    ax.plot(c.nominal, c.empirical_all, color=ORANGE, lw=2, marker="o", ms=4, label="Whole test window")
    ax.set_xlim(0, 1), ax.set_ylim(0, 1)
    _style(ax, "Calibration: nominal vs empirical coverage", "Nominal coverage", "Empirical coverage")
    ax.legend(frameon=False, fontsize=8)
    out["calibration"] = _png(fig)

    t = bt.timeline
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.axhline(0.9, color=INK2, lw=1, ls="--")
    ax.plot(pd.to_datetime(t.trade_date), t["static"], color=ORANGE, lw=2, label="Static split CQR")
    ax.plot(pd.to_datetime(t.trade_date), t["aci"], color=BLUE, lw=2, label="Rolling CQR + ACI")
    shock = bt.metrics.get("shock_date")
    if shock and shock != "None":
        ax.axvline(pd.to_datetime(shock), color=INK2, lw=1)
        ax.text(pd.to_datetime(shock), 0.52, "  sector shock", color=INK2, fontsize=8)
    ax.set_ylim(0.5, 1.0)
    _style(ax, "90% interval coverage on live trades (10-day rolling)", "", "Coverage")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    out["timeline"] = _png(fig)

    pv = bt.metrics.get("point_vs_truth") or bt.metrics["point_vs_trades"]
    classes = ["HOT", "WARM", "COLD"]
    names = [("pred", "This engine", BLUE), ("last_trade", "Last trade", ORANGE), ("matrix", "Matrix pricing", AQUA)]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    x = np.arange(len(classes))
    w = 0.26
    for i, (k, label, col) in enumerate(names):
        vals = [pv[k]["mae_bp_by_class"].get(cl, np.nan) for cl in classes]
        bars = ax.bar(x + (i - 1) * (w + 0.02), vals, w, color=col, label=label)
        if k == "pred":
            ax.bar_label(bars, fmt="%.0f", fontsize=8, color=INK, padding=2)
    ax.set_xticks(x, ["HOT (traded ≤30d)", "WARM", "COLD (no recent info)"])
    _style(ax, "Error vs true fair spread by liquidity class", "", "MAE (bp)")
    ax.legend(frameon=False, fontsize=8)
    out["mae"] = _png(fig)

    if len(bt.truth_eval):
        te = bt.truth_eval.copy()
        te["w90"] = te.hi90 - te.lo90
        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        for cl, col in zip(classes, (BLUE, ORANGE, AQUA)):
            s = te[te.liq_class == cl]
            ax.scatter(s.pred - s.true_spread_bp, s.w90, s=9, alpha=0.35, color=col, label=cl, linewidths=0)
        _style(ax, "Wider intervals where errors are larger", "Error vs truth (bp)", "90% interval width (bp)")
        ax.legend(frameon=False, fontsize=8, markerscale=2)
        out["width"] = _png(fig)
    return out


def _table(df: pd.DataFrame) -> str:
    return df.to_html(index=False, border=0, classes="t", float_format=lambda v: f"{v:,.2f}")


def render(bt: BacktestResult, valuations: pd.DataFrame, bench: dict | None = None) -> str:
    m = bt.metrics
    imgs = charts(bt)
    iv = m["intervals_vs_trades"]
    ivrows = pd.DataFrame([{"method": k.split("_")[0], "nominal": int(k.split("_")[1]) / 100,
                            "coverage": v["coverage"],
                            "pre-shock": v["coverage_by_regime"].get("pre_shock", np.nan),
                            "post-shock": v["coverage_by_regime"].get("post_shock", np.nan),
                            "width bp": v["mean_width_bp"], "Winkler": v["winkler"]} for k, v in iv.items()])
    pt = m["point_vs_trades"]
    ptrows = pd.DataFrame([{"model": k, "MAE bp": v["mae_bp"], "RMSE bp": v["rmse_bp"],
                            "price MAE (per 100)": v["price_mae"]} for k, v in pt.items()])
    cols = ["bond_id", "rating", "sector", "tenor_y", "liq_class", "fair_spread_bp", "clean_price", "ytm_pct",
            "price_lo90", "price_hi90", "confidence", "comparables"]
    vt = valuations[valuations.status == "OK"].sort_values("liq_class")[cols].groupby("liq_class").head(6)
    img = "".join(f'<figure><img src="data:image/png;base64,{v}" alt="{k} chart"></figure>' for k, v in imgs.items())
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>Illiquid Bond Valuation - Report</title>
<style>
body{{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;color:{INK};max-width:1100px;margin:32px auto;padding:0 20px;line-height:1.5}}
h1{{font-size:22px}} h2{{font-size:16px;margin-top:32px;border-bottom:1px solid {GRID};padding-bottom:4px}}
.grid{{display:flex;flex-wrap:wrap;gap:16px}} figure{{margin:0}} img{{max-width:100%}}
table.t{{border-collapse:collapse;font-size:12px;font-variant-numeric:tabular-nums}}
table.t th,table.t td{{padding:4px 10px;border-bottom:1px solid {GRID};text-align:right}}
table.t th{{color:{INK2};font-weight:600}} .muted{{color:{INK2};font-size:12px}}
pre{{background:#f6f6f6;padding:12px;font-size:11px;overflow:auto}}
</style></head><body>
<h1>Illiquid Fixed-Income Valuation &amp; Uncertainty Calibration</h1>
<p class="muted">Out-of-time walk-forward: train ≤ {m['train_end']}, test ≥ {m['test_start']}; sector shock at {m['shock_date']}.
{m['n_bonds']} bonds, {m['n_trades']} trades, {m['n_test']} test trades.</p>
<h2>Charts</h2><div class="grid">{img}</div>
<h2>Point accuracy vs next observed trade</h2>{_table(ptrows)}
<h2>Interval calibration on live trades</h2>{_table(ivrows)}
<h2>Sample valuations (as of run date)</h2>{_table(vt)}
<h2>Benchmarks</h2><pre>{html.escape(json.dumps(bench or {}, indent=2))}</pre>
<h2>All metrics</h2><pre>{html.escape(json.dumps(m, indent=2, default=str))}</pre>
</body></html>"""
