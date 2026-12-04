"""Synthetic Indian corporate-bond market with a known ground truth.

Why synthetic: illiquid-bond valuation can only be *scored* against a fair value
nobody observes. The simulator gives us that latent truth so we can measure
error on bonds that never trade. The engine never reads truth; it only consumes
the same three CSVs (bonds / trades / G-sec curve) a real feed would provide.

Data-generating process (spreads in bp, per bond i on business day t):

    s_it = L_rating(t) + sector_prem + sector_shock(t) + term(tenor, rating)
           + issuer_effect(t) + bond_idio + size_premium
    L_rating(t) = base[rating] * exp(m_t)          m_t: AR(1) market credit factor
    issuer_effect: OU process, rating migrations, rare defaults
    observed trade spread = s_it + noise(size) + side * half_bid_ask

Trade arrivals are Poisson with heavy-tailed (lognormal) intensities: a few
benchmark bonds trade daily, most trade a handful of times a year, ~15% never.
A sector stress event (IL&FS-2018 style NBFC/Real-Estate blow-out) is injected
late in the sample to test calibration under regime change.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .bond import RATING_SCALE, Bond
from .conventions import DayCount
from .curve import NSSCurve, _loadings
from .solver import CashflowBatch, dirty_from_spread

SECTORS = ("NBFC", "BANK", "INFRA", "POWER", "MANUFACTURING", "REAL_ESTATE", "PSU", "TELECOM")
SECTOR_PREM = dict(zip(SECTORS, (35.0, -10.0, 20.0, 10.0, 0.0, 60.0, -25.0, 15.0)))
BASE_SPREAD = np.array([55, 80, 105, 135, 180, 230, 290, 370, 450, 550, 700, 880, 1150], float)
RATING_WEIGHTS = np.array([30, 14, 14, 10, 8, 7, 5, 4, 3, 2, 1.5, 1, 0.5])
GSEC_TENORS = np.array([0.25, 0.5, 1, 2, 3, 4, 5, 7, 10, 14, 20, 30, 40], float)


@dataclass
class SimConfig:
    seed: int = 7
    n_issuers: int = 160
    n_days: int = 500
    start: date = date(2023, 1, 2)
    shock_frac: float = 0.82        # where in the sample the sector stress hits
    shock_sectors: tuple[str, ...] = ("NBFC", "REAL_ESTATE")
    shock_bp: float = 140.0
    mean_trades_per_bond_day: float = 0.10


def business_days(start: date, n: int) -> list[date]:
    out, d = [], start
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


def _gsec_path(rng: np.random.Generator, n: int) -> np.ndarray:
    """Daily NSS parameters (n x 6) following mean-reverting random walks."""
    p = np.zeros((n, 6))
    p[0] = [0.0735, -0.0090, -0.0050, 0.0080, 1.6, 7.0]
    for t in range(1, n):
        p[t, 0] = p[t - 1, 0] + 0.02 * (0.0730 - p[t - 1, 0]) + rng.normal(0, 0.0004)
        p[t, 1] = p[t - 1, 1] + 0.02 * (-0.009 - p[t - 1, 1]) + rng.normal(0, 0.0004)
        p[t, 2] = p[t - 1, 2] + 0.02 * (-0.005 - p[t - 1, 2]) + rng.normal(0, 0.0005)
        p[t, 3] = p[t - 1, 3] + 0.02 * (0.008 - p[t - 1, 3]) + rng.normal(0, 0.0005)
        p[t, 4:] = p[0, 4:]
    return p


def simulate(cfg: SimConfig | None = None) -> dict[str, pd.DataFrame]:
    cfg = cfg or SimConfig()
    rng = np.random.default_rng(cfg.seed)
    days = business_days(cfg.start, cfg.n_days)
    T = len(days)
    shock_day = int(cfg.shock_frac * T)

    # ---- issuers ---------------------------------------------------------------
    n_iss = cfg.n_issuers
    iss_sector = rng.choice(SECTORS, size=n_iss)
    iss_rating = rng.choice(len(RATING_SCALE), size=n_iss, p=RATING_WEIGHTS / RATING_WEIGHTS.sum())
    iss_static = rng.normal(0, 1, n_iss) * (12 + 6 * iss_rating)

    # ---- bonds -------------------------------------------------------------------
    bonds: list[dict] = []
    for i in range(n_iss):
        for j in range(int(rng.integers(1, 7))):
            issue = cfg.start - timedelta(days=int(rng.integers(30, 2500)))
            if rng.random() < 0.25:  # some issued during the sample
                issue = days[int(rng.integers(0, T // 2))]
            tenor_y = float(rng.choice([1, 2, 3, 3, 5, 5, 5, 7, 7, 10, 10, 15, 20, 30]))
            maturity = issue + timedelta(days=int(round(tenor_y * 365.25)))
            if maturity <= days[-1] + timedelta(days=60):
                maturity = days[-1] + timedelta(days=int(rng.integers(90, 3650)))
            zero = rng.random() < 0.06
            freq = 0 if zero else int(rng.choice([1, 1, 1, 2, 2, 4]))
            bonds.append(dict(
                bond_id=f"INE{i:03d}B{j:02d}",
                issuer=f"ISS{i:03d}",
                sector=iss_sector[i],
                rating=RATING_SCALE[iss_rating[i]],
                coupon=0.0 if zero else round(float(rng.uniform(0.065, 0.12)) * 400) / 400,
                freq=freq,
                issue=issue,
                maturity=maturity,
                day_count=rng.choice([DayCount.ACT_ACT_ISDA.value] * 4 + [DayCount.ACT_365F.value, DayCount.THIRTY_360.value]),
                issue_size_cr=float(np.round(np.exp(rng.normal(np.log(400), 1.0)), 1)),
                _iss=i,
            ))
    B = len(bonds)
    b_iss = np.array([b["_iss"] for b in bonds])
    b_idio = rng.normal(0, 8, B)
    b_size_prem = np.clip(12 * np.log(1000 / np.array([b["issue_size_cr"] for b in bonds])), -10, 45)
    lam = np.exp(rng.normal(0, 1.4, B))
    lam = lam / lam.mean() * cfg.mean_trades_per_bond_day
    lam *= np.where(rng.random(B) < 0.15, 0.0, 1.0)      # ~15% never trade
    lam *= np.exp(-0.15 * iss_rating[b_iss])               # better credits trade more
    lam = np.minimum(lam, 2.5)                               # benchmark bonds: a few trades/day

    # ---- latent dynamics ---------------------------------------------------------
    gsec = _gsec_path(rng, T)
    m = np.zeros(T)
    for t in range(1, T):
        m[t] = 0.985 * m[t - 1] + rng.normal(0, 0.012)
    sector_shock = np.zeros((T, len(SECTORS)))
    for s_name in cfg.shock_sectors:
        k = SECTORS.index(s_name)
        for t in range(shock_day, T):
            age = t - shock_day
            sector_shock[t, k] = cfg.shock_bp * (1 - np.exp(-age / 3.0)) * np.exp(-age / 120.0)
    m[shock_day:] += 0.12 * np.exp(-np.arange(T - shock_day) / 80.0)   # contagion to whole market

    rating_path = np.zeros((T, n_iss), dtype=int)
    rating_path[0] = iss_rating
    iss_ou = np.zeros((T, n_iss))
    default_day = np.full(n_iss, T + 1)
    for t in range(1, T):
        r = rating_path[t - 1].copy()
        stress = 3.0 if t >= shock_day else 1.0
        mig = rng.random(n_iss) < 0.00035 * stress
        down = rng.random(n_iss) < (0.65 if t < shock_day else 0.85)
        r = np.where(mig & down, np.minimum(r + 1, len(RATING_SCALE) - 1), r)
        r = np.where(mig & ~down, np.maximum(r - 1, 0), r)
        rating_path[t] = r
        iss_ou[t] = 0.99 * iss_ou[t - 1] + rng.normal(0, 1.6 + 0.4 * r, n_iss)
        hz = np.where(r >= len(RATING_SCALE) - 3, 0.003 * stress, 0.0)
        newly = (rng.random(n_iss) < hz) & (default_day > T)
        default_day[newly] = t

    sec_idx = np.array([SECTORS.index(b["sector"]) for b in bonds])
    sec_prem = np.array([SECTOR_PREM[b["sector"]] for b in bonds])
    rating_bt = rating_path[:, b_iss]                       # T x B
    tenor_bt = np.array([[(b["maturity"] - d).days / 365.0 for b in bonds] for d in days])
    tenor_bt = np.maximum(tenor_bt, 0.01)
    term = (4.0 + 3.0 * rating_bt) * np.log1p(tenor_bt)
    level = BASE_SPREAD[rating_bt] * np.exp(m)[:, None]
    true_spread = (level + sec_prem[None, :] + sector_shock[:, sec_idx] + term
                   + iss_static[b_iss][None, :] + iss_ou[:, b_iss]
                   + b_idio[None, :] + b_size_prem[None, :])
    true_spread = np.maximum(true_spread, 5.0)

    # ---- trades --------------------------------------------------------------------
    bond_objs = []
    for b in bonds:
        bond_objs.append(Bond(**{k: v for k, v in b.items() if not k.startswith("_")}))
    issue_arr = np.array([b["issue"] for b in bonds])
    mat_arr = np.array([b["maturity"] for b in bonds])
    rows = []
    for t, d in enumerate(days):
        alive = (issue_arr < d) & (mat_arr > d)
        nt = rng.poisson(lam * alive)
        for bi in np.nonzero(nt)[0]:
            if default_day[b_iss[bi]] <= t:
                continue
            for _ in range(nt[bi]):
                size = float(np.round(np.exp(rng.normal(np.log(10), 1.3)), 2))  # crore
                side = rng.choice([-1, 1])
                noise = rng.normal(0, 3 + 22 / np.sqrt(size))
                hba = 2 + 1.5 * rating_bt[t, bi]
                rows.append((t, bi, size, true_spread[t, bi] + noise + side * hba))
    tr = np.array(rows)
    t_idx = tr[:, 0].astype(int)
    b_idx = tr[:, 1].astype(int)
    curves = [NSSCurve(*gsec[t]) for t in range(T)]
    batch = CashflowBatch.build([bond_objs[i] for i in b_idx], [days[t] for t in t_idx])
    z = batch.zero_rates([curves[t] for t in t_idx])
    dirty = dirty_from_spread(batch, z, tr[:, 3] / 1e4)
    clean = np.round(dirty - batch.accrued, 4)
    trades = pd.DataFrame({
        "trade_date": [days[t] for t in t_idx],
        "bond_id": [bonds[i]["bond_id"] for i in b_idx],
        "clean_price": clean,
        "size_cr": tr[:, 2],
    }).sort_values(["trade_date", "bond_id"], kind="stable").reset_index(drop=True)

    # ---- G-sec observations (1bp noise) ------------------------------------------------
    gz = np.stack([_loadings(GSEC_TENORS, gsec[t, 4], gsec[t, 5]) @ gsec[t, :4] for t in range(T)])
    gz = gz + rng.normal(0, 0.0001, gz.shape)
    gsec_df = pd.DataFrame(gz, columns=[f"{x:g}" for x in GSEC_TENORS])
    gsec_df.insert(0, "date", days)

    # ---- reference data (rating as of last day; defaults flagged) -------------------------
    bonds_df = pd.DataFrame([{k: v for k, v in b.items() if not k.startswith("_")} for b in bonds])
    rating_events = []
    for i in range(n_iss):
        for t in range(1, T):
            if rating_path[t, i] != rating_path[t - 1, i]:
                rating_events.append((days[t], f"ISS{i:03d}", RATING_SCALE[rating_path[t, i]]))
    ratings_df = pd.DataFrame(rating_events, columns=["date", "issuer", "rating"])
    defaults_df = pd.DataFrame([(days[default_day[i]], f"ISS{i:03d}") for i in range(n_iss) if default_day[i] < T],
                               columns=["date", "issuer"])

    truth = pd.DataFrame({
        "date": np.repeat(np.array(days, dtype=object), B),
        "bond_id": np.tile([b["bond_id"] for b in bonds], T),
        "true_spread_bp": np.round(true_spread.ravel(), 3),
    })
    return {"bonds": bonds_df, "trades": trades, "gsec": gsec_df,
            "rating_actions": ratings_df, "defaults": defaults_df, "truth": truth,
            "meta": pd.DataFrame([{"shock_date": days[shock_day], "seed": cfg.seed}])}


def write(data: dict[str, pd.DataFrame], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, df in data.items():
        if name == "truth":
            df.to_csv(out / "truth.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
        else:
            df.to_csv(out / f"{name}.csv", index=False)
