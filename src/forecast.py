"""Prophet demand forecasting with MAPE evaluation, persisted to SQL."""
import argparse
import json
import logging
import sqlite3
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from src.quality import (DB_PATH, HOLDOUT_DAYS, SalesQualityError,
                         add_as_of_argument, check_sales)

if TYPE_CHECKING:
    from prophet import Prophet

ROOT = Path(__file__).resolve().parent.parent
HORIZON_DAYS = 28

logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
logging.getLogger("prophet").setLevel(logging.WARNING)


def load_sales(product_id: str, db_path: Path = DB_PATH) -> pd.DataFrame:
    con = sqlite3.connect(db_path)
    df = pd.read_sql(
        "SELECT sale_date AS ds, units_sold AS y, on_promo FROM daily_sales "
        "WHERE product_id = ? ORDER BY sale_date", con, params=(product_id,))
    con.close()
    df["ds"] = pd.to_datetime(df["ds"])
    return df


def _fit(train: pd.DataFrame) -> "Prophet":
    # Import the model only after the batch preflight; dependency logging must
    # not pollute the machine-readable blocked report.
    from prophet import Prophet

    m = Prophet(weekly_seasonality=True, yearly_seasonality=True,
                daily_seasonality=False, changepoint_prior_scale=0.05)
    m.add_regressor("on_promo")
    m.fit(train)
    return m


def mape(actual: np.ndarray, predicted: np.ndarray) -> float:
    mask = actual > 0
    return float(np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100)


def seasonal_naive(train: pd.DataFrame, dates: pd.Series) -> pd.Series:
    """Repeat the most recent observed demand for each weekday."""
    by_weekday = train.groupby(train["ds"].dt.dayofweek)["y"].last()
    baseline = dates.dt.dayofweek.map(by_weekday)
    if baseline.isna().any():
        raise ValueError("Seasonal baseline requires history for each forecast weekday")
    return pd.Series(baseline.to_numpy(), index=pd.DatetimeIndex(dates))


def score_holdout(train: pd.DataFrame, test: pd.DataFrame) -> tuple[float, float]:
    model = _fit(train)
    pred = model.predict(test[["ds", "on_promo"]])
    # Compare weekly aggregates: inventory decisions are made on weekly
    # buckets, and daily Poisson noise is irreducible.
    weekly_actual = test.set_index("ds")["y"].resample("W").sum().values
    weekly_pred = pred.set_index("ds")["yhat"].resample("W").sum().values
    score = mape(weekly_actual, weekly_pred)
    baseline = seasonal_naive(train, test["ds"])
    baseline_score = mape(weekly_actual, baseline.resample("W").sum().values)
    return score, baseline_score


def evaluate_product(product_id: str, db_path: Path = DB_PATH) -> dict:
    """Backtest on the final HOLDOUT_DAYS, then refit on full history and
    write a HORIZON_DAYS forward forecast to the forecasts table."""
    df = load_sales(product_id, db_path)
    train, test = df.iloc[:-HOLDOUT_DAYS], df.iloc[-HOLDOUT_DAYS:]

    score, baseline_score = score_holdout(train, test)

    # Forecast two scenarios: business-as-usual and a sustained promotion,
    # using the promo regressor learned from historical promo uplift.
    full_model = _fit(df)
    future = full_model.make_future_dataframe(periods=HORIZON_DAYS)
    con = sqlite3.connect(db_path)
    con.execute("DELETE FROM forecasts WHERE product_id = ?", (product_id,))
    for scenario, promo_flag in [("baseline", 0), ("promo", 1)]:
        future["on_promo"] = promo_flag
        fc = full_model.predict(future).tail(HORIZON_DAYS)
        rows = [(product_id, r.ds.date().isoformat(), scenario, max(r.yhat, 0),
                 max(r.yhat_lower, 0), max(r.yhat_upper, 0))
                for r in fc.itertuples()]
        con.executemany("INSERT INTO forecasts VALUES (?,?,?,?,?,?)", rows)
    con.commit()
    con.close()
    return {"product_id": product_id, "weekly_mape": round(score, 2),
            "seasonal_naive_weekly_mape": round(baseline_score, 2)}


def run_all(db_path: Path = DB_PATH, *, as_of: str | None = None) -> list[dict]:
    report = check_sales(db_path, as_of=as_of)
    if report["status"] != "pass":
        raise SalesQualityError(report)
    # Validate the entire batch before the first model fit or forecast write.
    results = [evaluate_product(row["product_id"], db_path)
               for row in report["products"]]
    (ROOT / "data" / "mape_results.json").write_text(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_as_of_argument(parser)
    args = parser.parse_args()
    try:
        results = run_all(as_of=args.as_of)
    except SalesQualityError as exc:
        print(json.dumps(exc.report, indent=2), file=sys.stderr)
        raise SystemExit(2) from None
    for r in results:
        print(f"{r['product_id']}: weekly MAPE {r['weekly_mape']}% "
              f"(seasonal naive {r['seasonal_naive_weekly_mape']}%)")
