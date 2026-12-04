"""Adversarial / malformed inputs are rejected loudly or filtered explicitly - never silently priced."""
import shutil

import pandas as pd
import pytest

from bondval.data import DataError, load


@pytest.fixture
def copy_dir(small_dir, tmp_path):
    d = tmp_path / "d"
    shutil.copytree(small_dir, d)
    return d


def test_missing_file(copy_dir):
    (copy_dir / "gsec.csv").unlink()
    with pytest.raises(DataError):
        load(copy_dir)


def test_missing_column(copy_dir):
    b = pd.read_csv(copy_dir / "bonds.csv").drop(columns=["coupon"])
    b.to_csv(copy_dir / "bonds.csv", index=False)
    with pytest.raises(DataError, match="coupon"):
        load(copy_dir)


def test_duplicate_bond_ids(copy_dir):
    b = pd.read_csv(copy_dir / "bonds.csv")
    pd.concat([b, b.head(1)]).to_csv(copy_dir / "bonds.csv", index=False)
    with pytest.raises(DataError, match="duplicate"):
        load(copy_dir)


def test_unknown_rating_action(copy_dir):
    pd.DataFrame([{"date": "2023-05-01", "issuer": "ISS000", "rating": "AAAA"}]).to_csv(
        copy_dir / "rating_actions.csv", index=False)
    with pytest.raises(DataError):
        load(copy_dir)


def test_bad_trades_are_rejected_and_counted(copy_dir, md):
    t = pd.read_csv(copy_dir / "trades.csv")
    bid = t.bond_id.iloc[0]
    bad = pd.DataFrame([
        {"trade_date": t.trade_date.iloc[5], "bond_id": "NOPE", "clean_price": 100, "size_cr": 5},
        {"trade_date": t.trade_date.iloc[5], "bond_id": bid, "clean_price": -3, "size_cr": 5},
        {"trade_date": t.trade_date.iloc[5], "bond_id": bid, "clean_price": 100, "size_cr": 0},
        {"trade_date": t.trade_date.iloc[5], "bond_id": bid, "clean_price": 1e7, "size_cr": 5},   # unsolvable
        {"trade_date": "2099-01-01", "bond_id": bid, "clean_price": 100, "size_cr": 5},            # past maturity
    ])
    pd.concat([t, bad]).to_csv(copy_dir / "trades.csv", index=False)
    m = load(copy_dir)
    assert len(m.trades) == len(md.trades)
    assert m.rejected_trades == 5


def test_trade_file_order_does_not_matter(copy_dir, md):
    t = pd.read_csv(copy_dir / "trades.csv").sample(frac=1.0, random_state=0)
    t.to_csv(copy_dir / "trades.csv", index=False)
    m = load(copy_dir)
    pd.testing.assert_frame_equal(m.trades.reset_index(drop=True), md.trades.reset_index(drop=True))
