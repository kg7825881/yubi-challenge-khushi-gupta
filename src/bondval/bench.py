"""Micro/macro benchmarks: solver speedup, valuation latency, replay throughput."""
from __future__ import annotations

import time

import numpy as np

from .data import MarketData
from .engine import ValuationEngine
from .solver import CashflowBatch, spread_from_dirty


def solver_benchmark(md: MarketData, n_scalar: int = 1500) -> dict:
    """Vectorized safeguarded Newton vs per-trade scipy brentq on the same Z-spread problem."""
    from scipy.optimize import brentq

    tr = md.trades
    bonds = [md.bonds[b] for b in tr.bond_id]
    dates = list(tr.trade_date)
    batch = CashflowBatch.build(bonds, dates)
    z = batch.zero_rates([md.curve_on(d) for d in dates])
    dirty = tr.clean_price.to_numpy() + batch.accrued
    t = time.perf_counter()
    s_vec = spread_from_dirty(batch, z, dirty)
    t_vec = time.perf_counter() - t

    n = min(n_scalar, len(tr))
    t = time.perf_counter()
    s_sc = np.empty(n)
    for i in range(n):
        cf, tt, zz, p = batch.cf[i], batch.t[i], z[i], dirty[i]
        s_sc[i] = brentq(lambda s: float((cf * np.exp(-(zz + s) * tt)).sum() - p), -0.05, 2.0, xtol=1e-14)
    t_sc = (time.perf_counter() - t) / n * len(tr)
    return {"rows": len(tr), "vectorized_s": round(t_vec, 4), "scalar_brentq_s_extrapolated": round(t_sc, 3),
            "speedup_x": round(t_sc / t_vec, 1),
            "max_abs_diff_bp": float(np.nanmax(np.abs(s_vec[:n] - s_sc)) * 1e4)}


def valuation_benchmark(engine: ValuationEngine, repeats: int = 5) -> dict:
    lat = []
    for _ in range(repeats):
        t = time.perf_counter()
        out = engine.value()
        lat.append(time.perf_counter() - t)
    n = int((out.status == "OK").sum())
    lat = np.array(lat)
    return {"bonds_valued": n, "batch_latency_ms_p50": round(1e3 * float(np.percentile(lat, 50)), 1),
            "batch_latency_ms_max": round(1e3 * float(lat.max()), 1),
            "per_bond_us_p50": round(1e6 * float(np.percentile(lat, 50)) / max(n, 1), 1),
            "bonds_per_sec": round(n / float(np.percentile(lat, 50)), 0)}
