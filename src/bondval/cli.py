"""Command-line entry point.

    python -m bondval run      --data data/sample --out out      # everything, end to end
    python -m bondval simulate --out data/sample [--seed 7]
    python -m bondval backtest --data data/sample --out out
    python -m bondval value    --data data/sample --as-of 2024-12-02 --out out
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from . import bench, market_sim
from .backtest import load_truth, run_backtest
from .data import load
from .engine import ValuationEngine
from .report import render


def _next_bday(d: date) -> date:
    d += timedelta(days=1)
    while d.weekday() >= 5:
        d += timedelta(days=1)
    return d


def cmd_simulate(a) -> None:
    cfg = market_sim.SimConfig(seed=a.seed, n_issuers=a.issuers, n_days=a.days)
    market_sim.write(market_sim.simulate(cfg), Path(a.out))
    print(f"[simulate] wrote synthetic market (seed={a.seed}) to {a.out}")


def cmd_value(a) -> pd.DataFrame:
    md = load(a.data)
    as_of = date.fromisoformat(a.as_of) if a.as_of else _next_bday(md.trades.trade_date.max())
    eng = ValuationEngine(seed=a.seed).fit(md, as_of)
    out = eng.value()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    out.to_csv(Path(a.out) / "valuations.csv", index=False)
    print(f"[value] {int((out.status == 'OK').sum())} bonds valued as of {as_of} -> {a.out}/valuations.csv")
    return out, eng, md


def cmd_backtest(a):
    md = load(a.data)
    truth, shock = load_truth(Path(a.data))
    bt = run_backtest(md, truth, shock, seed=a.seed)
    o = Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    (o / "metrics.json").write_text(json.dumps(bt.metrics, indent=2, default=str))
    bt.test.to_csv(o / "backtest_trades.csv", index=False)
    bt.calibration.to_csv(o / "calibration.csv", index=False)
    _summary(bt.metrics)
    return bt, md


def _summary(m: dict) -> None:
    p = m["point_vs_trades"]
    print(f"[backtest] MAE vs next trade: engine {p['pred']['mae_bp']:.1f}bp | last-trade "
          f"{p['last_trade']['mae_bp']:.1f}bp | matrix {p['matrix']['mae_bp']:.1f}bp")
    if "point_vs_truth" in m:
        t = m["point_vs_truth"]
        print(f"[backtest] MAE vs true fair value: engine {t['pred']['mae_bp']:.1f}bp | last-trade "
              f"{t['last_trade']['mae_bp']:.1f}bp | matrix {t['matrix']['mae_bp']:.1f}bp | "
              f"90% band covers truth {100 * t['coverage90_of_truth']:.1f}%")
    for k in ("static_90", "aci_90", "aci_95"):
        v = m["intervals_vs_trades"][k]
        reg = " ".join(f"{r}={100 * c:.1f}%" for r, c in v["coverage_by_regime"].items())
        print(f"[backtest] {k:<9} coverage {100 * v['coverage']:.1f}% ({reg}) width {v['mean_width_bp']:.0f}bp")


def cmd_run(a) -> None:
    t0 = time.perf_counter()
    if not (Path(a.data) / "trades.csv").exists():
        cmd_simulate(argparse.Namespace(seed=a.seed_data, issuers=160, days=500, out=a.data))
    bt, md = cmd_backtest(a)
    vals, eng, _ = cmd_value(a)
    b = {"solver": bench.solver_benchmark(md), "valuation": bench.valuation_benchmark(eng),
         "kf_params": vars(eng.kf)}
    (Path(a.out) / "bench.json").write_text(json.dumps(b, indent=2))
    (Path(a.out) / "report.html").write_text(render(bt, vals, b))
    print(f"[bench] Z-spread solver: {b['solver']['speedup_x']}x faster than scalar brentq "
          f"(max diff {b['solver']['max_abs_diff_bp']:.2e}bp); valuation {b['valuation']['bonds_per_sec']:.0f} bonds/s")
    print(f"[run] done in {time.perf_counter() - t0:.1f}s -> {a.out}/report.html")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="bondval", description="Illiquid bond valuation with calibrated uncertainty")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("simulate")
    s.add_argument("--out", default="data/sample")
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--issuers", type=int, default=160)
    s.add_argument("--days", type=int, default=500)
    for name in ("run", "backtest", "value"):
        p = sub.add_parser(name)
        p.add_argument("--data", default="data/sample")
        p.add_argument("--out", default="out")
        p.add_argument("--seed", type=int, default=0, help="model seed")
        p.add_argument("--seed-data", type=int, default=7, help="simulator seed if data is generated")
        p.add_argument("--as-of", default=None, help="valuation date YYYY-MM-DD (default: next business day)")
    a = ap.parse_args(argv)
    {"simulate": cmd_simulate, "run": cmd_run, "backtest": cmd_backtest, "value": cmd_value}[a.cmd](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
