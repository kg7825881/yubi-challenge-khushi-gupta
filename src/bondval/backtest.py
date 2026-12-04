"""Walk-forward, out-of-time evaluation.

Timeline (by trading day):  [ train 55% | calibrate 15% | test 30% ]
The test window contains the injected sector-stress regime break, so it is a
genuine stress test of calibration under non-exchangeability.

Compared methods for intervals:
  * static   - split Mondrian CQR calibrated once (pure textbook guarantee)
  * aci      - rolling-window Mondrian CQR + Adaptive Conformal Inference
Baselines for the point estimate:
  * last_trade - last observed spread of the same bond (fallback: matrix)
  * matrix     - trailing 30-day median spread of the (rating, tenor-bucket)
                 cell, falling back to rating, then market (industry "matrix pricing")
Two targets are scored: (1) the next observed trade spread/price, and (2) when
the latent truth is available (simulator), the *fair* spread of every live
bond on snapshot days, including bonds that never trade.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .conformal import OnlineACI, conformal_quantile
from .data import MarketData
from .features import LIQ_CLASSES, FeatureEngine
from .model import ALPHAS, SpreadModel, group_keys
from .solver import CashflowBatch, dirty_from_spread

TENOR_BUCKETS = np.array([0, 1, 3, 5, 7, 10, 15, 100])


@dataclass
class BacktestResult:
    metrics: dict
    test: pd.DataFrame            # per test-trade predictions
    truth_eval: pd.DataFrame      # per (snapshot day, bond) predictions vs truth
    calibration: pd.DataFrame     # nominal vs empirical coverage
    timeline: pd.DataFrame        # rolling coverage per method


def _matrix_baseline(md: MarketData, rows: pd.DataFrame, date_col: str) -> np.ndarray:
    """Trailing-30-day median of (rating, tenor bucket) cell; fallbacks rating -> market."""
    tr = md.trades
    tb = np.digitize([(md.bonds[b].maturity - d).days / 365 for b, d in zip(tr.bond_id, tr.trade_date)], TENOR_BUCKETS)
    hist = pd.DataFrame({"d": tr.trade_date.to_numpy(), "r": tr.rating.to_numpy(), "tb": tb, "s": tr.spread_bp.to_numpy()})
    out = np.full(len(rows), np.nan)
    rows = rows.reset_index(drop=True)
    r_tb = np.digitize([(md.bonds[b].maturity - d).days / 365 for b, d in zip(rows.bond_id, rows[date_col])], TENOR_BUCKETS)
    r_rt = np.array([md.rating_on(md.bonds[b], d) for b, d in zip(rows.bond_id, rows[date_col])])
    for d, idx in rows.groupby(date_col).indices.items():
        win = hist[(hist.d < d) & (hist.d >= d - timedelta(days=30))]
        cell = win.groupby(["r", "tb"]).s.median()
        rat = win.groupby("r").s.median()
        mkt = win.s.median() if len(win) else hist[hist.d < d].s.median()
        for i in idx:
            v = cell.get((r_rt[i], r_tb[i]))
            if v is None or np.isnan(v):
                v = rat.get(r_rt[i], mkt)
            out[i] = v
    return out


def _last_trade_baseline(md: MarketData, rows: pd.DataFrame, date_col: str, fallback: np.ndarray) -> np.ndarray:
    tr = md.trades[["trade_date", "bond_id", "spread_bp"]].sort_values("trade_date", kind="stable")
    rows = rows.reset_index(drop=True)[[date_col, "bond_id"]].copy()
    rows["_i"] = np.arange(len(rows))
    rows = rows.sort_values(date_col, kind="stable")
    tr = tr.assign(trade_date=pd.to_datetime(tr.trade_date) + pd.Timedelta(hours=12))  # strictly-before join
    merged = pd.merge_asof(rows.assign(**{date_col: pd.to_datetime(rows[date_col])}), tr,
                           left_on=date_col, right_on="trade_date", by="bond_id", direction="backward")
    v = merged.sort_values("_i").spread_bp.to_numpy()
    return np.where(np.isnan(v), fallback, v)


def _clean_prices(md: MarketData, df: pd.DataFrame, date_col: str, spread_cols: list[str]) -> dict[str, np.ndarray]:
    bonds = [md.bonds[b] for b in df.bond_id]
    dates = list(df[date_col])
    batch = CashflowBatch.build(bonds, dates)
    z = batch.zero_rates([md.curve_on(d) for d in dates])
    return {c: dirty_from_spread(batch, z, df[c].to_numpy() / 1e4) - batch.accrued for c in spread_cols}


def run_backtest(md: MarketData, truth: pd.DataFrame | None = None, shock_date: date | None = None,
                 train_frac: float = 0.55, calib_frac: float = 0.15, snapshot_every: int = 10,
                 seed: int = 0) -> BacktestResult:
    t0 = time.perf_counter()
    days = sorted(set(md.trades.trade_date))
    d_cal = days[int(train_frac * len(days))]
    d_test = days[int((train_frac + calib_frac) * len(days))]
    test_days = [d for d in days if d >= d_test]
    snaps = test_days[::snapshot_every]
    queries = {}
    for d in snaps:
        queries[d] = [b.bond_id for b in md.bonds.values()
                      if b.issue < d < b.maturity and not md.is_defaulted(b, d)]
    fe = FeatureEngine(md)
    rows, qrows = fe.build(queries=queries, kf_fit_until=d_cal)
    t_feat = time.perf_counter() - t0

    train = rows[rows.trade_date < d_cal]
    calib = rows[(rows.trade_date >= d_cal) & (rows.trade_date < d_test)]
    test = rows[rows.trade_date >= d_test].reset_index(drop=True)
    t1 = time.perf_counter()
    model = SpreadModel(seed=seed).fit(train, calib, p0=fe.p0)
    t_fit = time.perf_counter() - t1

    # ---------------- static CQR -------------------------------------------------------
    t2 = time.perf_counter()
    pred = model.predict(test)
    t_pred = time.perf_counter() - t2
    lo_raw, hi_raw, _, sig = model.raw(test)
    y = test.spread_bp.to_numpy()
    scores = model.scores(test)
    grp = group_keys(test)

    # ---------------- online ACI replay (day by day, no look-ahead) -----------------------
    aci = {a: OnlineACI(alpha=a).seed(model.cqr) for a in ALPHAS}
    aci_q = {a: np.zeros(len(test)) for a in ALPHAS}
    q_grp = group_keys(qrows) if len(qrows) else np.array([], dtype=str)
    q_aci = {a: np.zeros(len(qrows)) for a in ALPHAS}
    q_idx = qrows.groupby("date").indices if len(qrows) else {}
    t_idx = test.groupby("trade_date").indices
    for d in sorted(set(t_idx) | set(q_idx)):
        for a in ALPHAS:
            if d in q_idx:   # fair-value snapshot uses the ACI state at the start of day d
                qi = q_idx[d]
                q_aci[a][qi] = [aci[a].margin(g) for g in q_grp[qi]]
            if d not in t_idx:
                continue
            idx = t_idx[d]
            used = {g: aci[a].margin(g) for g in np.unique(grp[idx])}
            aci_q[a][idx] = [used[g] for g in grp[idx]]
            for g in used:          # observe today's prints only after predicting them
                aci[a].observe(g, scores[idx[grp[idx] == g]], used[g])
    pred_aci = model.predict(test, margins=aci_q)

    out = test[["trade_date", "bond_id", "liq_class", "spread_bp", "size_cr"]].copy()
    out["pred"] = pred.spread_bp.to_numpy()
    out["matrix"] = _matrix_baseline(md, test, "trade_date")
    out["last_trade"] = _last_trade_baseline(md, test, "trade_date", out.matrix.to_numpy())
    for a in ALPHAS:
        L = int(round((1 - a) * 100))
        out[f"lo{L}"], out[f"hi{L}"] = pred[f"lo{L}"].to_numpy(), pred[f"hi{L}"].to_numpy()
        out[f"aci_lo{L}"], out[f"aci_hi{L}"] = pred_aci[f"lo{L}"].to_numpy(), pred_aci[f"hi{L}"].to_numpy()

    shock = pd.Timestamp(shock_date).date() if shock_date is not None else None
    out["regime"] = "pre_shock" if shock is None else np.where(out.trade_date < shock, "pre_shock", "post_shock")

    # price space
    px = _clean_prices(md, out, "trade_date", ["spread_bp", "pred", "matrix", "last_trade"])
    metrics: dict = {"n_train": len(train), "n_calib": len(calib), "n_test": len(test),
                     "train_end": str(d_cal), "test_start": str(d_test), "shock_date": str(shock),
                     "kf_params": vars(fe.kf), "n_bonds": len(md.bonds), "n_trades": len(md.trades)}
    pts = {}
    for name in ("pred", "matrix", "last_trade"):
        e = out[name] - out.spread_bp
        pts[name] = {"mae_bp": float(e.abs().mean()), "rmse_bp": float(np.sqrt((e ** 2).mean())),
                     "median_ae_bp": float(e.abs().median()),
                     "price_mae": float(np.abs(px[name] - px["spread_bp"]).mean())}
        pts[name]["mae_bp_by_class"] = {c: float(e[out.liq_class == c].abs().mean()) for c in LIQ_CLASSES
                                       if (out.liq_class == c).any()}
    metrics["point_vs_trades"] = pts

    ivs = {}
    for method, pre in (("static", ""), ("aci", "aci_")):
        for a in ALPHAS:
            L = int(round((1 - a) * 100))
            lo, hi = out[f"{pre}lo{L}"], out[f"{pre}hi{L}"]
            hit = (lo <= out.spread_bp) & (out.spread_bp <= hi)
            width = hi - lo
            winkler = width + (2 / a) * ((lo - out.spread_bp).clip(lower=0) + (out.spread_bp - hi).clip(lower=0))
            ivs[f"{method}_{L}"] = {
                "coverage": float(hit.mean()), "mean_width_bp": float(width.mean()),
                "winkler": float(winkler.mean()),
                "coverage_by_regime": {r: float(hit[out.regime == r].mean()) for r in out.regime.unique()},
                "coverage_by_class": {c: float(hit[out.liq_class == c].mean()) for c in LIQ_CLASSES
                                      if (out.liq_class == c).any()},
            }
    metrics["intervals_vs_trades"] = ivs

    # ---------------- calibration curve (static CQR, many levels) ---------------------------
    cal_rows = []
    cal_scores = model.scores(calib)
    for nominal in np.arange(0.1, 0.96, 0.05):
        q = conformal_quantile(cal_scores, 1 - nominal)
        hit = scores <= q
        pre = (out.regime == "pre_shock").to_numpy()
        cal_rows.append({"nominal": round(float(nominal), 2), "empirical_all": float(hit.mean()),
                         "empirical_pre_shock": float(hit[pre].mean()) if pre.any() else np.nan})
    calibration = pd.DataFrame(cal_rows)

    # ---------------- rolling coverage timeline ------------------------------------------------
    daily = out.assign(static=(out.lo90 <= out.spread_bp) & (out.spread_bp <= out.hi90),
                       aci=(out.aci_lo90 <= out.spread_bp) & (out.spread_bp <= out.aci_hi90))
    timeline = daily.groupby("trade_date")[["static", "aci"]].mean().rolling(10, min_periods=1).mean().reset_index()

    # ---------------- truth evaluation (all live bonds, incl. never-traded) -----------------------
    truth_eval = pd.DataFrame()
    if truth is not None and len(qrows):
        qp = model.predict(qrows, margins=q_aci)
        te = qrows[["date", "bond_id", "liq_class"]].copy()
        te["pred"] = qp.spread_bp.to_numpy()
        te["lo90"], te["hi90"] = qp.lo90.to_numpy(), qp.hi90.to_numpy()
        tt = truth.copy()
        tt["date"] = pd.to_datetime(tt["date"]).dt.date
        te = te.merge(tt, on=["date", "bond_id"], how="left")
        te["matrix"] = _matrix_baseline(md, te, "date")
        te["last_trade"] = _last_trade_baseline(md, te, "date", te.matrix.to_numpy())
        res = {}
        for name in ("pred", "matrix", "last_trade"):
            e = (te[name] - te.true_spread_bp).abs()
            res[name] = {"mae_bp": float(e.mean()),
                         "mae_bp_by_class": {c: float(e[te.liq_class == c].mean()) for c in LIQ_CLASSES
                                            if (te.liq_class == c).any()}}
        hit = (te.lo90 <= te.true_spread_bp) & (te.true_spread_bp <= te.hi90)
        res["coverage90_of_truth"] = float(hit.mean())
        res["coverage90_of_truth_by_class"] = {c: float(hit[te.liq_class == c].mean()) for c in LIQ_CLASSES
                                               if (te.liq_class == c).any()}
        res["n_rows"] = len(te)
        res["class_mix"] = te.liq_class.value_counts().to_dict()
        metrics["point_vs_truth"] = res
        truth_eval = te

    metrics["timing_s"] = {"features": round(t_feat, 3), "fit": round(t_fit, 3),
                           "predict_test": round(t_pred, 4),
                           "predict_us_per_row": round(1e6 * t_pred / max(len(test), 1), 2)}
    return BacktestResult(metrics, out, truth_eval, calibration, timeline)


def load_truth(data_dir: Path) -> tuple[pd.DataFrame | None, date | None]:
    p = Path(data_dir)
    truth = pd.read_csv(p / "truth.csv.gz") if (p / "truth.csv.gz").exists() else None
    shock = None
    if (p / "meta.csv").exists():
        shock = pd.to_datetime(pd.read_csv(p / "meta.csv").shock_date.iloc[0]).date()
    return truth, shock
