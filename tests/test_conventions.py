"""Day-count and schedule conventions against ISDA reference values."""
from datetime import date

import pytest
from hypothesis import given
from hypothesis import strategies as st

from bondval.conventions import DayCount, add_months, coupon_schedule, year_fraction


def test_act_365f():
    assert year_fraction(date(2024, 1, 1), date(2024, 7, 1), DayCount.ACT_365F) == 182 / 365


def test_act_act_isda_reference_example():
    # ISDA 2006 example: 1 Nov 2003 -> 1 May 2004 = 61/365 + 121/366
    yf = year_fraction(date(2003, 11, 1), date(2004, 5, 1), DayCount.ACT_ACT_ISDA)
    assert yf == pytest.approx(61 / 365 + 121 / 366, abs=1e-15)


def test_act_act_full_leap_year_is_one():
    assert year_fraction(date(2024, 1, 1), date(2025, 1, 1), "ACT/ACT") == pytest.approx(1.0, abs=1e-15)


@pytest.mark.parametrize("d1,d2,expected_days", [
    (date(2007, 1, 31), date(2007, 2, 28), 28),     # D1=31 -> 30
    (date(2007, 1, 30), date(2007, 3, 31), 60),     # D2=31 and D1=30 -> 30
    (date(2007, 2, 15), date(2007, 3, 31), 46),     # D2 stays 31 when D1 < 30
])
def test_thirty_360_us(d1, d2, expected_days):
    assert year_fraction(d1, d2, "30/360") == pytest.approx(expected_days / 360)


dates = st.dates(min_value=date(1990, 1, 1), max_value=date(2070, 12, 31))


@given(dates, dates, st.sampled_from(list(DayCount)))
def test_antisymmetric_and_zero(d1, d2, conv):
    assert year_fraction(d1, d2, conv) == pytest.approx(-year_fraction(d2, d1, conv), abs=1e-14)
    assert year_fraction(d1, d1, conv) == 0


@given(dates, dates, dates)
def test_act_act_additive(a, b, c):
    a, b, c = sorted([a, b, c])
    total = year_fraction(a, c, "ACT/ACT")
    assert total == pytest.approx(year_fraction(a, b, "ACT/ACT") + year_fraction(b, c, "ACT/ACT"), abs=1e-12)


def test_add_months_end_of_month():
    assert add_months(date(2024, 1, 31), 1) == date(2024, 2, 29)
    assert add_months(date(2024, 2, 29), 1, eom=True) == date(2024, 3, 31)


@given(st.dates(min_value=date(2000, 1, 1), max_value=date(2040, 1, 1)),
       st.integers(min_value=40, max_value=40 * 365), st.sampled_from([0, 1, 2, 4, 12]))
def test_schedule_properties(issue, days, freq):
    from datetime import timedelta
    mat = issue + timedelta(days=days)
    s = coupon_schedule(issue, mat, freq)
    assert s[-1] == mat
    assert all(d > issue for d in s)
    assert s == sorted(set(s))
    if freq:
        # every period except the (possibly short) first one is regular
        for a, b in zip(s[1:], s[2:]):
            assert 25 * 12 // freq <= (b - a).days <= 32 * 12 // freq


def test_bad_schedule_inputs():
    with pytest.raises(ValueError):
        coupon_schedule(date(2024, 1, 1), date(2023, 1, 1), 2)
    with pytest.raises(ValueError):
        coupon_schedule(date(2024, 1, 1), date(2030, 1, 1), 5)
