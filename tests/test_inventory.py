import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pytest

from src.generate_data import build_database
from src.optimize import compute_policies, financial_summary, simulate_stockouts


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    path = tmp_path_factory.mktemp("data") / "test.db"
    build_database(path, days=365)
    return path


def test_database_built(db):
    con = sqlite3.connect(db)
    products = con.execute("SELECT COUNT(*) FROM products").fetchone()[0]
    sales = con.execute("SELECT COUNT(*) FROM daily_sales").fetchone()[0]
    con.close()
    assert products == 5
    assert sales == 5 * 365


def test_demand_is_nonnegative_with_promo_flags(db):
    con = sqlite3.connect(db)
    bad = con.execute("SELECT COUNT(*) FROM daily_sales WHERE units_sold < 0 "
                      "OR on_promo NOT IN (0,1)").fetchone()[0]
    con.close()
    assert bad == 0


def test_policies_and_simulation(db):
    policies = compute_policies(db)
    assert len(policies) == 5
    assert (policies["reorder_point"] > policies["safety_stock"]).all()
    sim = simulate_stockouts(db, days=180)
    assert sim["optimized_stockout_days"] <= sim["naive_stockout_days"]


def test_financial_summary(db):
    compute_policies(db)
    fin = financial_summary(db)
    assert len(fin) == 5
    # Margin can never exceed revenue; safety stock ties up real capital.
    assert (fin["projected_margin"] <= fin["projected_revenue"]).all()
    assert (fin["safety_stock_capital"] > 0).all()


def test_mape_metric():
    from src.forecast import mape
    actual = np.array([100.0, 200.0, 150.0])
    assert mape(actual, actual) == 0.0
    assert mape(actual, actual * 1.1) == pytest.approx(10.0, abs=0.01)


def test_seasonal_naive_repeats_training_week_across_horizon():
    import pandas as pd
    from src.forecast import seasonal_naive

    dates = pd.date_range("2024-01-01", periods=14)
    train = pd.DataFrame({"ds": dates, "y": range(14)})
    future = pd.Series(pd.date_range("2024-01-15", periods=28))
    forecast = seasonal_naive(train, future)
    assert forecast.tolist() == list(range(7, 14)) * 4
    assert forecast.index.tolist() == future.tolist()


def test_rolling_windows_are_disjoint_and_only_train_on_the_past():
    import pandas as pd
    from src.backtest import rolling_splits

    sales = pd.DataFrame({"ds": pd.date_range("2024-01-01", periods=91)})
    splits = list(rolling_splits(sales, 3))
    assert [len(train) for train, _ in splits] == [7, 35, 63]
    assert [len(test) for _, test in splits] == [28, 28, 28]
    assert all(train.ds.max() < test.ds.min() for train, test in splits)
    assert pd.concat([test for _, test in splits]).equals(sales.iloc[7:])
    with pytest.raises(ValueError):
        list(rolling_splits(sales, 4))
    with pytest.raises(ValueError):
        list(rolling_splits(sales.drop(index=20), 2))
