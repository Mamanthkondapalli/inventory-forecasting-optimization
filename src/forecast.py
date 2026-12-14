"""Prophet demand forecasting with MAPE evaluation, persisted to SQL."""
import json
import logging
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from prophet import Prophet

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "inventory.db"
HOLDOUT_DAYS = 28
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


def _fit(train: pd.DataFrame) -> Prophet:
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


def run_all(db_path: Path = DB_PATH) -> list[dict]:
    con = sqlite3.connect(db_path)
    ids = [r[0] for r in con.execute("SELECT product_id FROM products")]
    con.close()
    results = [evaluate_product(pid, db_path) for pid in ids]
    (ROOT / "data" / "mape_results.json").write_text(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    for r in run_all():
        print(f"{r['product_id']}: weekly MAPE {r['weekly_mape']}% "
              f"(seasonal naive {r['seasonal_naive_weekly_mape']}%)")
