"""Evaluate successive 28-day holdouts without changing production forecasts."""
import argparse
import csv
import sqlite3
import sys
from contextlib import closing
from datetime import timedelta

from src.forecast import DB_PATH, HOLDOUT_DAYS, load_sales, score_holdout


def rolling_splits(sales, folds):
    first = len(sales) - folds * HOLDOUT_DAYS
    if folds < 1 or first < 7:
        raise ValueError("Choose at least one fold and leave seven training days")
    gaps = sales["ds"].diff().dropna()
    if not gaps.eq(timedelta(days=1)).all():
        raise ValueError("Backtesting requires consecutive daily sales")
    for start in range(first, len(sales), HOLDOUT_DAYS):
        yield sales.iloc[:start], sales.iloc[start:start + HOLDOUT_DAYS]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", type=int, default=4)
    args = parser.parse_args()
    if not DB_PATH.is_file():
        parser.error("Generate sales first with python -m src.generate_data")
    with closing(sqlite3.connect(DB_PATH)) as con:
        products = con.execute("SELECT product_id FROM products ORDER BY product_id").fetchall()
    writer = csv.writer(sys.stdout)
    writer.writerow(["product_id", "first_test_day", "last_test_day", "prophet_weekly_mape",
                     "seasonal_naive_weekly_mape"])
    for (product_id,) in products:
        sales = load_sales(product_id)
        for train, test in rolling_splits(sales, args.folds):
            model, baseline = score_holdout(train, test)
            writer.writerow([product_id, test.ds.iloc[0].date(), test.ds.iloc[-1].date(),
                             round(model, 2), round(baseline, 2)])


if __name__ == "__main__":
    main()
