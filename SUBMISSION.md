**Submission Header:** Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration

**Candidate Name:** Khushi Gupta

**Institution & Roll Identifier:** Vellore Institute of Technology | 23BAI10579

**GitHub Repository Link:** https://github.com/kg7825881/yubi-challenge-khushi-gupta

**Target Commit Hash:** 22585317644a0cc25dd499bf3b571d96c5b24c7a

### 1. Problem Definition
Most Indian corporate bonds trade a few times a year; many never do. Goal: infer fair value without a current market and say **how wrong it might be**, with coverage that holds out-of-sample and through regime breaks.

### 2. Solution Approach (user view)
1. Drop three CSVs (bonds, trades, G-sec zero curve; optional rating actions, defaults) in a folder.
2. `make run` replays the market, trains, backtests and values every live bond.
3. Each bond gets fair spread, clean/dirty price, YTM, **nested 80/90/95% intervals in spread and price**, liquidity class, confidence, additive explanation and three traded comparables.
4. Defaulted, matured or unissued bonds get an explicit status, never a silent model price.

**Trade-off:** model in spread space, not price: comparable across coupons and tenors. Price is strictly decreasing in spread, so intervals map exactly with identical coverage.

### 3. User Interface
CLI (`python -m bondval run|value|backtest|simulate`), `valuations.csv`, and a self-contained `report.html`.

### 4. System Architecture & Technical Approach
`spread = L[rating](t) + SD[sector](t) + issuer_level(t) + bond_basis + ε`
- **Exact pricing core:** ACT/ACT-ISDA (SEBI), ACT/365F, 30/360; stub-aware schedules; NSS curve (CCIL's family) fitted separably (OLS over a τ-grid, deterministic); vectorized safeguarded-Newton Z-spread solver.
- **Point-in-time replay:** day-*d* features use only trades before *d*. Isotonic (PAV) rating curve + sector deviations; issuer/bond **Kalman filters** with Huber-clipped innovations, whose variance grows with staleness. Hyperparameters by innovation log-likelihood (coordinate ascent, test-verified against the full grid).
- **Model:** gradient boosting with monotonic constraints (worse rating or wider signal never tightens spread).
- **Uncertainty:** locally-adaptive **Conformalized Quantile Regression**, scores normalized by a cross-fitted difficulty model σ(x), **Mondrian** by liquidity × rating band, plus **Adaptive Conformal Inference** for drift.
- **Cold start:** *counterfactual masking* turns trades into never-traded examples, **capped per issuer** so liquid names don't understate issuer dispersion.

### 5. Invariants, Concurrency & Edge Conditions
75 tests (unit, Hypothesis property, Monte-Carlo statistical):
- **Exactness:** ISDA day counts; par bond = 100 (1e-10); price↔yield round trip (1e-9); solver = brentq (1e-11).
- **Conformal:** 1−α ≤ coverage ≤ 1−α+1/(n+1); per-group Mondrian coverage; ACI within 0.03 of α under a 3× variance shift; nested intervals, point inside.
- **Economics:** spread monotone in rating and issuer/bond signals.
- **No look-ahead:** deleting future trades leaves past features bit-identical.
- **Determinism:** identical refits; input order irrelevant.
- **Adversarial:** +2000 bp fat-finger moves value <60 bp; new issuers, 40y, zero-coupon, 7-days-left bonds; defaults; malformed trades rejected and counted.

### 6. Empirical Benchmarks
Synthetic market (seed 7): 573 bonds, 14,280 trades over 500 days (median 11 per bond), rating migrations, defaults, IL&FS-style NBFC shock. Walk-forward train 55% / calibrate 15% / test 30% (shock inside test). Python 3.12.

| MAE (bp) | Engine | Last trade | Matrix |
|---|---|---|---|
| vs next trade | **17.9** | 19.6 | 41.2 |
| vs true fair value | **21.8** | 38.0 | 62.1 |
| …COLD bonds | **43.5** | 91.2 | 105.9 |

Price MAE: ₹0.76 per ₹100 (matrix: ₹1.84).

| 90% band | Cover | Pre | Post | Width |
|---|---|---|---|---|
| Static CQR | 86.9% | 89.8% | 85.0% | 68 bp |
| **CQR + ACI** | **89.2%** | 89.7% | 88.9% | 75 bp |

ACI 95% covers 94.5%. The 90% band covers *true* fair value 91.6% (COLD: 83%). In Docker (8 vCPU, aarch64): pipeline 18 s, cold build+run ≈2.5 min; ~2,300 bonds/s valued; solver 7.5× faster than scalar brentq.

### 7. Trade-Off Analysis & Scalability Limits
- **Boosting over GP/hierarchical Bayes:** monotonic constraints, fast fit; validity comes from conformal, not model correctness.
- **Split over full conformal:** spends calibration data but is O(n) with no refits.

**At 10×** (50k bonds, 1M trades) the bottleneck is the Python per-trade Kalman replay and per-bond YTM solve. Remedy: issuer-sharded incremental state store (O(1) per print), Numba/Rust replay, nightly refit with intraday ACI only.
**Known limit:** cold-bond fair-value coverage (83%) rests on masking; weighted conformal under covariate shift is next.

### 8. AI Assistance Audit Log
**Tools:** Claude (Anthropic) via Claude Code.
1. **Silent monotonicity violation.** AI code used `loss="quantile"` with `monotonic_cst` for the point model. My invariant test failed; probing showed `quantile`/`absolute_error` violate constraints in 85–100% of rows because scikit-learn re-fits leaf values after growing each tree. **Fix:** squared-error point model on a winsorized target; no monotonic claim on bound models.
2. **Look-ahead leak.** With supplied Kalman parameters, prior variance `p0` was computed from all trades, future included. **Fix:** `p0` estimated on the fitting window, carried in `KFParams`.
3. **Optimistic cold-start calibration.** Uncapped masking clustered on liquid issuers (COLD coverage 70%). **Fix:** per-issuer/per-bond caps → 83%.
