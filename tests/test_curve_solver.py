"""NSS curve fitting and the vectorized Z-spread solver."""
from datetime import date

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.optimize import brentq

from bondval.bond import Bond
from bondval.curve import NSSCurve, fit_nss, fit_nss_many
from bondval.solver import CashflowBatch, dirty_from_spread, spread_from_dirty

TEN = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30, 40])


def test_nss_fit_recovers_curve_within_half_bp():
    true = NSSCurve(0.073, -0.01, -0.006, 0.009, 1.6, 7.0)
    fit = fit_nss(TEN, true.zero(TEN))
    assert np.abs(fit.zero(TEN) - true.zero(TEN)).max() < 0.5e-4


def test_nss_batch_equals_single():
    rng = np.random.default_rng(0)
    Y = 0.07 + 0.002 * rng.standard_normal((5, len(TEN)))
    many = fit_nss_many(TEN, Y)
    for i in range(5):
        assert np.allclose(many[i].params, fit_nss(TEN, Y[i]).params)


def test_nss_rejects_bad_input():
    with pytest.raises(ValueError):
        fit_nss(TEN[:4], np.full(4, 0.07))
    with pytest.raises(ValueError):
        fit_nss(TEN, np.full(len(TEN), np.nan))


def test_discount_factor_positive_and_decreasing_for_realistic_curve():
    c = NSSCurve(0.073, -0.01, -0.006, 0.009, 1.6, 7.0)
    t = np.linspace(0.01, 40, 400)
    df = c.discount(t)
    assert (df > 0).all() and (np.diff(df) < 0).all()


def _bonds(n, rng):
    out = []
    for i in range(n):
        f = int(rng.choice([0, 1, 2, 4]))
        out.append(Bond(f"B{i}", "I", "BANK", "AAA", 0.0 if f == 0 else float(rng.uniform(0.05, 0.12)), f,
                        date(2018, 1, 1), date(2025 + int(rng.integers(0, 30)), 6, 30)))
    return out


def test_vectorized_matches_scalar_brentq_and_round_trips():
    rng = np.random.default_rng(1)
    bonds = _bonds(300, rng)
    settle = [date(2024, 2, 7)] * len(bonds)
    c = NSSCurve(0.071, -0.009, -0.005, 0.008, 1.6, 7.0)
    batch = CashflowBatch.build(bonds, settle)
    z = batch.zero_rates([c] * len(bonds))
    s_true = rng.uniform(-0.002, 0.08, len(bonds))
    dirty = dirty_from_spread(batch, z, s_true)
    s = spread_from_dirty(batch, z, dirty)
    assert np.abs(s - s_true).max() < 1e-11
    for i in range(0, 300, 30):
        ref = brentq(lambda x: float((batch.cf[i] * np.exp(-(z[i] + x) * batch.t[i])).sum() - dirty[i]), -0.05, 2.0,
                     xtol=1e-15)
        assert s[i] == pytest.approx(ref, abs=1e-11)


@settings(max_examples=50, deadline=None)
@given(st.floats(1e-4, 400.0))
def test_solver_never_returns_wrong_answer(price):
    """Either a spread that reprices exactly, or NaN when no spread in the bracket exists."""
    b = _bonds(1, np.random.default_rng(3))
    batch = CashflowBatch.build(b, [date(2024, 1, 2)])
    c = NSSCurve(0.07, 0, 0, 0, 1.0, 5.0)
    z = batch.zero_rates([c])
    s = spread_from_dirty(batch, z, np.array([price]))
    if np.isfinite(s[0]):
        assert dirty_from_spread(batch, z, s)[0] == pytest.approx(price, rel=1e-10)
    else:
        lo, hi = dirty_from_spread(batch, z, np.array([-0.05]))[0], dirty_from_spread(batch, z, np.array([2.0]))[0]
        assert price > lo or price < hi


def test_price_monotone_decreasing_in_spread():
    bonds = _bonds(20, np.random.default_rng(4))
    batch = CashflowBatch.build(bonds, [date(2024, 1, 2)] * 20)
    z = batch.zero_rates([NSSCurve(0.07, 0, 0, 0, 1.0, 5.0)] * 20)
    p = np.stack([dirty_from_spread(batch, z, np.full(20, s)) for s in np.linspace(-0.01, 0.2, 30)])
    assert (np.diff(p, axis=0) < 0).all()
