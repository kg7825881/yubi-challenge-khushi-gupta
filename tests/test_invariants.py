"""System invariants of the valuation engine (the guarantees we defend)."""
from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bondval.bond import RATING_SCALE, Bond
from bondval.data import MarketData
from bondval.engine import LEVELS, ValuationEngine
from bondval.features import FEATURES, FeatureEngine, KFParams, MarketContext

OK = lambda v: v[v.status == "OK"]  # noqa: E731


# ---- 1. interval ordering & nesting, in spread and price space ------------------------------
def test_intervals_nested_and_contain_point(valuations):
    v = OK(valuations)
    s = [v[f"spread_lo{L}"] for L in reversed(LEVELS)] + [v.fair_spread_bp] + [v[f"spread_hi{L}"] for L in LEVELS]
    for a, b in zip(s, s[1:]):
        assert (a <= b + 1e-9).all()
    p = [v[f"price_lo{L}"] for L in reversed(LEVELS)] + [v.clean_price] + [v[f"price_hi{L}"] for L in LEVELS]
    for a, b in zip(p, p[1:]):
        assert (a <= b + 1e-6).all()


# ---- 2. exact financial identities on every output row -------------------------------------
def test_price_identities(valuations, md, as_of):
    v = OK(valuations)
    assert np.allclose(v.dirty_price, v.clean_price + v.accrued, atol=2e-4)
    for r in v.sample(60, random_state=0).itertuples():
        b = md.bonds[r.bond_id]
        assert b.clean_from_yield(r.ytm_pct / 100, as_of) == pytest.approx(r.clean_price, abs=2e-3)


def test_no_nan_or_inf_in_outputs(valuations):
    num = OK(valuations).select_dtypes("number")
    assert np.isfinite(num.to_numpy()).all()


def test_every_bond_gets_exactly_one_row_with_a_status(valuations, md):
    assert sorted(valuations.bond_id) == sorted(md.bonds)
    assert set(valuations.status) <= {"OK", "DEFAULTED", "MATURED", "NOT_ISSUED"}


# ---- 3. determinism ---------------------------------------------------------------------------
def test_deterministic_refit(md, as_of, valuations):
    again = ValuationEngine(seed=0).fit(md, as_of).value()
    pd.testing.assert_frame_equal(again, valuations)


# ---- 4. credit monotonicity ------------------------------------------------------------------
def test_point_spread_monotone_in_rating_and_issuer_signal(engine):
    q = engine.query.head(200).copy()
    m = engine.model.median
    for col, grid in (("rating_num", range(len(RATING_SCALE))), ("iss_mean", np.linspace(-100, 300, 9)),
                      ("bond_mean", np.linspace(-80, 200, 8)), ("last_resid", np.linspace(-150, 300, 10))):
        preds = []
        for g in grid:
            x = q.copy()
            x[col] = g
            preds.append(m.predict(x[FEATURES].to_numpy()))
        assert (np.diff(np.array(preds), axis=0) >= -1e-9).all(), col
    # the sigma (difficulty) model is monotone in rating too: worse credit is never "easier"
    preds = []
    for g in range(len(RATING_SCALE)):
        x = q.copy()
        x["rating_num"] = g
        preds.append(engine.model.sigma.predict(x[FEATURES].to_numpy()))
    assert (np.diff(np.array(preds), axis=0) >= -1e-9).all()


@settings(max_examples=200, deadline=None)
@given(st.lists(st.tuples(st.integers(0, len(RATING_SCALE) - 1), st.floats(5, 1500)), min_size=1, max_size=40))
def test_market_rating_curve_is_monotone(obs):
    ctx = MarketContext(["A", "B"])
    n = np.array([o[0] for o in obs])
    s = np.array([o[1] for o in obs])
    ctx.update(n, ["A"] * len(obs), s)
    assert (np.diff(ctx.curve()) >= -1e-9).all()


# ---- 5. no look-ahead: deleting the future changes nothing about the past -----------------------
def test_no_lookahead_in_features(md):
    days = sorted(set(md.trades.trade_date))
    cut = days[len(days) // 2]
    kf = KFParams()
    probe = {cut: list(md.bonds)[:50]}
    full_rows, full_q = FeatureEngine(md).build(queries=probe, kf=kf)
    past = replace(md, trades=md.trades[md.trades.trade_date < cut].reset_index(drop=True))
    past_rows, past_q = FeatureEngine(past).build(queries=probe, kf=kf)
    pd.testing.assert_frame_equal(full_q, past_q)
    pd.testing.assert_frame_equal(full_rows[full_rows.trade_date < cut].reset_index(drop=True), past_rows)


# ---- 6. edge cases & adversarial ---------------------------------------------------------------
def _with_extra(md, bonds: list[Bond]) -> MarketData:
    allb = dict(md.bonds)
    allb.update({b.bond_id: b for b in bonds})
    return replace(md, bonds=allb)


def test_cold_start_new_issuer_and_exotic_term_sheets(md, as_of):
    extra = [
        Bond("NEW_ISSUER_A", "BRANDNEW", "NBFC", "A", 0.105, 1, as_of - timedelta(days=10), as_of + timedelta(days=5 * 365)),
        Bond("ULTRA_LONG", "BRANDNEW2", "INFRA", "AA", 0.0745, 2, as_of - timedelta(days=400), as_of + timedelta(days=40 * 365)),
        Bond("ZERO_CPN", "BRANDNEW3", "PSU", "AAA", 0.0, 0, as_of - timedelta(days=100), as_of + timedelta(days=3 * 365)),
        Bond("ONE_WEEK_LEFT", "BRANDNEW4", "BANK", "AA+", 0.08, 4, as_of - timedelta(days=900), as_of + timedelta(days=7)),
        Bond("HIGH_CPN_MONTHLY", "BRANDNEW5", "REAL_ESTATE", "BB", 0.15, 12, as_of - timedelta(days=60), as_of + timedelta(days=700)),
    ]
    eng = ValuationEngine(seed=0).fit(_with_extra(md, extra), as_of)
    v = eng.value().set_index("bond_id")
    hot_w = (v.spread_hi90 - v.spread_lo90)[v.liq_class == "HOT"].median()
    for b in extra:
        r = v.loc[b.bond_id]
        assert r.status == "OK" and r.liq_class == "COLD"
        assert np.isfinite(r.clean_price) and r.price_lo95 <= r.clean_price <= r.price_hi95
        assert r.spread_hi90 - r.spread_lo90 > hot_w     # unknown names are priced with humility
    assert v.loc["HIGH_CPN_MONTHLY", "fair_spread_bp"] > v.loc["ZERO_CPN", "fair_spread_bp"]


def test_lifecycle_statuses(md, as_of):
    extra = [Bond("FUTURE", "I1", "BANK", "AAA", 0.07, 1, as_of + timedelta(days=30), as_of + timedelta(days=900)),
             Bond("DEAD", "I2", "BANK", "AAA", 0.07, 1, date(2010, 1, 1), as_of - timedelta(days=1))]
    v = ValuationEngine(seed=0).fit(_with_extra(md, extra), as_of).value().set_index("bond_id")
    assert v.loc["FUTURE", "status"] == "NOT_ISSUED"
    assert v.loc["DEAD", "status"] == "MATURED"


def test_defaulted_issuer_is_flagged_not_model_priced(md, as_of):
    iss = md.trades.bond_id.map(lambda b: md.bonds[b].issuer).iloc[0]
    m2 = replace(md, defaults={**md.defaults, iss: as_of - timedelta(days=1)})
    v = ValuationEngine(seed=0).fit(m2, as_of).value()
    d = v[v.bond_id.map(lambda b: md.bonds[b].issuer) == iss]
    assert (d.status == "DEFAULTED").all()
    assert d.fair_spread_bp.isna().all() and (d.clean_price == 40.0).all()


def test_fat_finger_print_has_bounded_influence(md, as_of):
    """A single absurd print (+2000bp) on a liquid bond must not drag its valuation far (Huberized KF)."""
    tr = md.trades
    busiest = tr.bond_id.value_counts().index[0]
    base = ValuationEngine(seed=0).fit(md, as_of).value().set_index("bond_id").loc[busiest, "fair_spread_bp"]
    last = tr[tr.bond_id == busiest].iloc[-1]
    bad = last.copy()
    bad["spread_bp"] = last.spread_bp + 2000
    bad["size_cr"] = 50.0
    m2 = replace(md, trades=pd.concat([tr, bad.to_frame().T.astype(tr.dtypes)], ignore_index=True)
                 .sort_values(["trade_date", "bond_id"], kind="stable").reset_index(drop=True))
    moved = ValuationEngine(seed=0).fit(m2, as_of).value().set_index("bond_id").loc[busiest, "fair_spread_bp"]
    assert abs(moved - base) < 60, (base, moved)


def test_engine_refuses_to_fit_without_history(md):
    with pytest.raises(ValueError):
        ValuationEngine().fit(md, md.trades.trade_date.min())


# ---- 7. hyperparameter search ---------------------------------------------------------------
def test_kf_coordinate_search_matches_exhaustive_grid(md):
    fe = FeatureEngine(md)
    rows, _ = fe.build(kf=KFParams())
    resid = (rows.spread_bp - rows.offset).to_numpy()
    days = sorted(set(md.trades.trade_date))
    until = days[len(days) // 2]
    fast = fe.fit_kf(resid, until=until)
    full = fe.fit_kf(resid, until=until, exhaustive=True)
    assert fast == full
