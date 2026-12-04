"""Shared fixtures: a small simulated market (fast) and an engine fitted on it."""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bondval import market_sim  # noqa: E402
from bondval.data import load  # noqa: E402
from bondval.engine import ValuationEngine  # noqa: E402

SMALL = market_sim.SimConfig(seed=11, n_issuers=70, n_days=300)


@pytest.fixture(scope="session")
def small_dir(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("mkt")
    market_sim.write(market_sim.simulate(SMALL), d)
    return d


@pytest.fixture(scope="session")
def md(small_dir):
    return load(small_dir)


@pytest.fixture(scope="session")
def as_of(md) -> date:
    days = sorted(set(md.trades.trade_date))
    return days[-1]


@pytest.fixture(scope="session")
def engine(md, as_of):
    return ValuationEngine(seed=0).fit(md, as_of)


@pytest.fixture(scope="session")
def valuations(engine):
    return engine.value()
