"""Statistical tests of the conformal guarantees (Monte Carlo, fixed seeds)."""
import numpy as np
import pytest

from bondval.conformal import MIN_CLASS_N, MondrianCQR, OnlineACI, conformal_quantile, cqr_scores


@pytest.mark.parametrize("alpha", [0.2, 0.1, 0.05])
def test_split_conformal_marginal_coverage_bounds(alpha):
    """1-alpha <= E[coverage] <= 1-alpha + 1/(n+1) for exchangeable data (heavy-tailed noise)."""
    rng = np.random.default_rng(0)
    n, trials, hits = 199, 4000, 0
    for _ in range(trials):
        y = rng.standard_t(3, n + 1)
        lo, hi = np.full(n + 1, -0.5), np.full(n + 1, 0.5)   # deliberately mis-specified base interval
        s = cqr_scores(y, lo, hi)
        q = conformal_quantile(s[:n], alpha)
        hits += s[n] <= q
    cov = hits / trials
    se = np.sqrt(alpha * (1 - alpha) / trials)
    assert cov >= 1 - alpha - 3 * se
    assert cov <= 1 - alpha + 1 / (n + 1) + 3 * se


def test_conformal_quantile_small_n_is_infinite_not_overconfident():
    assert conformal_quantile(np.arange(5.0), 0.05) == np.inf


def test_mondrian_group_conditional_coverage():
    """Two groups with 1x and 5x noise: per-group calibration covers both; pooled would not."""
    rng = np.random.default_rng(1)
    g = np.where(rng.random(20000) < 0.5, "A", "B")
    y = rng.normal(0, np.where(g == "A", 1.0, 5.0))
    cal, te = slice(0, 10000), slice(10000, None)
    z = np.zeros(len(y))
    m = MondrianCQR().fit(y[cal], z[cal], z[cal], g[cal])
    for grp in ("A", "B"):
        sel = g[te] == grp
        q = m.margin(grp, 0.1)
        assert abs(np.mean(np.abs(y[te][sel]) <= q) - 0.9) < 0.02
    pooled = conformal_quantile(m.pooled, 0.1)
    assert np.mean(np.abs(y[te][g[te] == "B"]) <= pooled) < 0.8   # pooled under-covers the hard group


def test_hierarchical_fallback():
    s = np.arange(200.0)
    g = np.array(["HOT|A"] * 190 + ["HOT|B"] * 10)
    m = MondrianCQR().fit_scores(s, g)
    assert m.resolve("HOT|A") == "HOT|A"
    assert m.resolve("HOT|B") == "HOT"          # too few -> parent
    assert m.resolve("COLD|Z") == "_pooled"     # unseen -> pooled
    assert len(m.scores["HOT|B"]) < MIN_CLASS_N


def test_margins_nested_in_alpha():
    s = np.random.default_rng(2).exponential(size=500)
    m = MondrianCQR().fit_scores(s, np.array(["X"] * 500))
    qs = [m.margin("X", a) for a in (0.3, 0.2, 0.1, 0.05, 0.01)]
    assert qs == sorted(qs)


def test_aci_long_run_coverage_under_drift():
    """Noise scale triples halfway: static calibration fails, ACI keeps long-run miscoverage ~ alpha."""
    rng = np.random.default_rng(3)
    cal = np.abs(rng.normal(0, 1, 1000))
    m = MondrianCQR().fit_scores(cal, np.array(["G"] * 1000))
    aci = OnlineACI(alpha=0.1, gamma=0.02, window=500).seed(m)
    static_q = m.margin("G", 0.1)
    miss_aci, miss_static, n = 0, 0, 0
    for t in range(400):
        scale = 1.0 if t < 200 else 3.0
        batch = np.abs(rng.normal(0, scale, 10))
        q = aci.margin("G")
        miss_aci += (batch > q).sum()
        miss_static += (batch > static_q).sum()
        n += len(batch)
        aci.observe("G", batch, q)
    assert miss_static / n > 0.3
    assert abs(miss_aci / n - 0.1) < 0.03
