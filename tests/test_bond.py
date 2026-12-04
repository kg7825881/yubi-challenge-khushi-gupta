"""Exact bond math: par identities, closed forms, price<->yield round trips."""
from datetime import date, timedelta

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from bondval.bond import Bond
from bondval.conventions import year_fraction


def mk(**kw):
    base = dict(bond_id="X", issuer="I", sector="BANK", rating="AAA", coupon=0.08, freq=2,
                issue=date(2020, 3, 15), maturity=date(2030, 3, 15))
    base.update(kw)
    return Bond(**base)


@pytest.mark.parametrize("freq", [1, 2, 4, 12])
@pytest.mark.parametrize("dc", ["ACT/ACT", "ACT/365F", "30/360"])
def test_par_bond_prices_at_par_on_coupon_date(freq, dc):
    b = mk(freq=freq, day_count=dc, coupon=0.0718)
    assert b.clean_from_yield(0.0718, date(2024, 3, 15)) == pytest.approx(100.0, abs=1e-10)


def test_zero_coupon_closed_form():
    b = mk(coupon=0.0, freq=0)
    s = date(2025, 6, 1)
    t = year_fraction(s, b.maturity, "ACT/365F")
    assert b.clean_from_yield(0.075, s) == pytest.approx(100 / 1.075 ** t, abs=1e-12)
    assert b.accrued(s) == 0.0


def test_accrued_linear_within_period_and_zero_on_coupon_date():
    b = mk(day_count="ACT/365F")
    assert b.accrued(date(2024, 3, 15)) == 0.0
    # 3 months into a 6-month period (ACT/365F): 92/184 of the 4.0 coupon
    assert b.accrued(date(2024, 6, 15)) == pytest.approx(4.0 * 92 / 184, abs=1e-12)


def test_dirty_is_clean_plus_accrued():
    b = mk()
    s = date(2024, 7, 9)
    assert b.dirty_from_yield(0.08, s) == pytest.approx(b.clean_from_yield(0.08, s) + b.accrued(s), abs=1e-12)


def test_stub_first_coupon_pays_partial_period():
    b = mk(issue=date(2020, 1, 1), freq=2, day_count="ACT/365F")  # first coupon 2020-03-15 (short stub)
    dates, cf = b.cashflows(date(2020, 1, 2))
    assert dates[0] == date(2020, 3, 15)
    assert cf[0] == pytest.approx(100 * 0.08 * 74 / 365)
    assert cf[1] == pytest.approx(4.0)


def test_cashflows_sum_and_redemption():
    b = mk()
    d, cf = b.cashflows(date(2020, 3, 16))
    assert len(d) == 20 and cf[-1] == pytest.approx(104.0)
    assert b.cashflows(b.maturity) == ([], pytest.approx(np.zeros(0)))


bond_strategy = st.builds(
    lambda c, f, yrs, off: (c if f else 0.0, f, yrs, off),
    st.floats(0.0, 0.15), st.sampled_from([0, 1, 2, 4, 12]), st.integers(1, 40), st.floats(0.0, 0.98))


@settings(max_examples=300, deadline=None)
@given(bond_strategy, st.floats(-0.02, 0.40))
def test_price_yield_round_trip(spec, y):
    c, f, yrs, off = spec
    issue = date(2010, 1, 1)
    mat = issue + timedelta(days=int(365.25 * yrs))
    settle = issue + timedelta(days=max(1, int(off * (mat - issue).days)))
    assume(settle < mat - timedelta(days=5))
    b = mk(coupon=c, freq=f, issue=issue, maturity=mat)
    p = b.clean_from_yield(y, settle)
    assume(p > 1e-6)
    y2 = b.yield_from_clean(p, settle)
    assert b.clean_from_yield(y2, settle) == pytest.approx(p, abs=1e-9)
    if b.modified_duration(y, settle) > 0.1:
        assert y2 == pytest.approx(y, abs=1e-9)


@given(st.floats(0.0, 0.3), st.floats(0.0001, 0.05))
def test_price_strictly_decreasing_in_yield(y, dy):
    b = mk()
    s = date(2023, 1, 10)
    assert b.clean_from_yield(y + dy, s) < b.clean_from_yield(y, s)


def test_modified_duration_matches_finite_difference():
    b = mk()
    s, y, h = date(2023, 5, 5), 0.075, 1e-6
    fd = -(b.dirty_from_yield(y + h, s) - b.dirty_from_yield(y - h, s)) / (2 * h) / b.dirty_from_yield(y, s)
    assert b.modified_duration(y, s) == pytest.approx(fd, rel=1e-6)


@pytest.mark.parametrize("kw", [dict(rating="ZZZ"), dict(freq=3), dict(maturity=date(2019, 1, 1)),
                                dict(coupon=-0.01), dict(freq=0, coupon=0.05)])
def test_invalid_term_sheets_rejected(kw):
    with pytest.raises(ValueError):
        mk(**kw)


def test_yield_from_nonpositive_price_rejected():
    with pytest.raises(ValueError):
        mk().yield_from_clean(0.0, date(2024, 1, 1))
