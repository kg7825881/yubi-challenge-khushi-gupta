# Illiquid Bond Valuation & Uncertainty Calibration (Yubi Problem 2)

Prices fixed-income instruments that rarely or never trade, and attaches **distribution-free,
empirically verified confidence intervals** to every price. Coverage holds out-of-sample and
through a market regime break.

## One command

```bash
make run
```

This builds the container (pinned base image, hash-locked dependencies) and runs the whole pipeline:

1. Simulates the sample market.
2. Runs the walk-forward backtest.
3. Values every live bond.
4. Benchmarks the engine and writes the report.

The pipeline finishes in about 20 s inside the container. A cold build plus run takes about 2.5 min with an empty Docker cache; the dependency download dominates. Everything is written to `out/`:

| File | Contents |
|---|---|
| `out/report.html` | Charts: calibration, rolling coverage through the shock, error by liquidity class |
| `out/valuations.csv` | One row per bond: price, yield, spread, 80/90/95% intervals, explanation, comparables, status |
| `out/metrics.json` | All backtest metrics |
| `out/bench.json` | Latency / throughput |
| `out/backtest_trades.csv` | Per-trade out-of-sample predictions |

Other targets:

```bash
make test                                         # 75 unit, property and statistical invariant tests in Docker
make value DATA_DIR=/abs/path/to/data AS_OF=2024-12-02   # value your own data
make local && make local-test                     # without Docker (Python 3.12)
```

## Data contract (bring your own data)

| File | Columns |
|---|---|
| `bonds.csv` | `bond_id, issuer, sector, rating, coupon (decimal), freq (0/1/2/4/12), issue, maturity, day_count (ACT/ACT, ACT/365F, ACT/360, 30/360), issue_size_cr` |
| `trades.csv` | `trade_date, bond_id, clean_price (per 100), size_cr` |
| `gsec.csv` | `date, <tenor>…` columns: continuously-compounded zero rates. A CCIL ZCYC export works after conversion |
| `rating_actions.csv` *(opt.)* | `date, issuer, rating`, effective from that date |
| `defaults.csv` *(opt.)* | `date, issuer` |

Rating scale: `AAA, AA+, AA, AA-, A+, A, A-, BBB+, BBB, BBB-, BB+, BB, B`.

Invalid trades are **rejected and counted, never silently repaired**. These are:
- unknown bond
- non-positive price or size
- outside the bond's life
- after the issuer's default
- no solvable spread

Malformed reference data fails loudly with `DataError`.

## Architectural execution flow

```
 CSVs ─► data.load ─► validate ─► NSS curve fit per day (separable OLS on τ-grid)
                         │
                         ▼
          trades ─► vectorized Z-spread solver (safeguarded Newton)  ─► spread_bp per trade
                         │
                         ▼
   FeatureEngine: day-by-day replay, features for day d use only trades < d
     ├─ MarketContext: per-notch EWMA → isotonic (PAV) rating curve; sector deviation EWMA
     ├─ Issuer Kalman filter (shared level)  ┐  Huber-clipped innovations,
     └─ Bond Kalman filter (bond basis)      ┘  variance grows with staleness; MLE-tuned
                         │
                         ▼
   SpreadModel (target = spread − market offset)
     ├─ monotone GBM point model (rating, issuer, bond signals ↑ ⇒ spread ↑)
     ├─ 5% / 95% quantile GBMs + cross-fitted difficulty model σ(x)
     ├─ training + calibration augmented with counterfactual "never traded" copies (capped per issuer)
     └─ Mondrian CQR: groups = liquidity class × rating band, hierarchical fallback
                         │
            ┌────────────┴─────────────┐
            ▼                          ▼
   ValuationEngine.value()      backtest.run_backtest()
   spread → price (exact,       walk-forward, static CQR vs rolling CQR + ACI,
   monotone map), YTM,          baselines: last trade, matrix pricing,
   comparables, statuses        scored vs trades and vs latent truth
```

### Source map

| Module | Responsibility |
|---|---|
| `conventions.py` | Day counts (ISDA 2006), end-of-month-aware schedules |
| `bond.py` | Term sheet, cash flows, accrued interest, yield ↔ price, duration |
| `curve.py` | Nelson-Siegel-Svensson zero curve, batched deterministic fit |
| `solver.py` | Vectorized Z-spread ↔ price |
| `data.py` | Schema, validation, rating history, defaults |
| `features.py` | Leakage-free replay, Kalman filters, cold-start masking |
| `conformal.py` | Finite-sample conformal quantile, Mondrian CQR, online ACI |
| `model.py` | Monotone boosted models, σ(x), calibrated intervals |
| `engine.py` | Public valuation API |
| `backtest.py` | Out-of-time evaluation and baselines |
| `market_sim.py` | Synthetic Indian corporate-bond market with ground truth and a sector shock |
| `report.py`, `bench.py`, `cli.py` | Report, benchmarks, CLI |

### Why a simulator?
Illiquid valuation can only be *scored* against a fair value that nobody observes. The simulator provides that
latent truth, so error is measurable even for bonds that never trade. The engine never reads it: it consumes
exactly the CSVs above, so out-of-sample data drops straight in. `tests/test_backtest.py` re-runs the
whole evaluation on a market generated with a different seed, to check generalization rather than fit.

## Headline results (seed 7, walk-forward, shock inside the test window)

| MAE (bp) | Engine | Last trade | Matrix pricing |
|---|---|---|---|
| vs next trade | **17.9** | 19.6 | 41.2 |
| vs true fair value, all live bonds | **21.8** | 38.0 | 62.1 |
| vs true fair value, never/rarely-traded | **43.5** | 91.2 | 105.9 |

**90% intervals (CQR + ACI):**
- 89.2% coverage on live trades: 89.7% before the shock, 88.9% after.
- 91.6% coverage of the true fair value.

**95% intervals:** 94.5% coverage.
