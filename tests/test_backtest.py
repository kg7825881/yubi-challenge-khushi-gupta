"""End-to-end out-of-time evaluation on a fresh (different-seed) market: generalization, not overfitting."""
import pytest

from bondval import market_sim
from bondval.backtest import load_truth, run_backtest
from bondval.data import load


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    d = tmp_path_factory.mktemp("oos")
    market_sim.write(market_sim.simulate(market_sim.SimConfig(seed=2024, n_issuers=90, n_days=360)), d)
    truth, shock = load_truth(d)
    return run_backtest(load(d), truth, shock)


def test_beats_industry_baselines(result):
    pt = result.metrics["point_vs_trades"]
    assert pt["pred"]["mae_bp"] < 0.7 * pt["matrix"]["mae_bp"]
    assert pt["pred"]["mae_bp"] <= pt["last_trade"]["mae_bp"]
    tv = result.metrics["point_vs_truth"]
    assert tv["pred"]["mae_bp"] < 0.7 * tv["last_trade"]["mae_bp"]


def test_aci_coverage_near_nominal_through_regime_shift(result):
    for L in (80, 90, 95):
        cov = result.metrics["intervals_vs_trades"][f"aci_{L}"]["coverage"]
        assert abs(cov - L / 100) < 0.04, (L, cov)


def test_intervals_have_positive_finite_width(result):
    t = result.test
    for L in (80, 90, 95):
        w = t[f"aci_hi{L}"] - t[f"aci_lo{L}"]
        assert (w > 0).all() and w.lt(5000).all()
