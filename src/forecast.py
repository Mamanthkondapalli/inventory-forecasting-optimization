"""Prophet demand forecasting with MAPE evaluation, persisted to SQL."""
import argparse
import json
import logging
import math
import os
import sqlite3
import sys
import tempfile
import warnings
from collections import Counter
from contextlib import closing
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


class ForecastPublicationError(RuntimeError):
    """A sanitized batch failure; callers can distinguish committed SQL."""
    def __init__(self, reason: str, *, database_committed: bool = False,
                 product_id: str | None = None):
        self.report = {
            "schema_version": 1,
            "status": "committed_export_failed" if database_committed else "blocked",
            "reason": reason,
            "database_committed": database_committed,
        }
        if product_id is not None:
            self.report["product_id"] = product_id
        super().__init__(reason)


_METRICS_SCHEMA = """
CREATE TABLE IF NOT EXISTS forecast_metrics (
    product_id TEXT PRIMARY KEY REFERENCES products(product_id),
    weekly_mape REAL NOT NULL,
    seasonal_naive_weekly_mape REAL NOT NULL
)
"""


def _connect_existing(db_path: Path):
    # A missing database must never become a new empty file.
    return sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=rw", uri=True)


def evaluate_product(product_id: str, db_path: Path = DB_PATH) -> tuple[list, dict]:
    """Prepare one SKU's forecast rows and metrics; do not write them.

    The batch owns publication. Its write reservation prevents concurrent
    SQLite writers from changing sales while this helper reads and fits.
    """
    df = load_sales(product_id, db_path)
    train, test = df.iloc[:-HOLDOUT_DAYS], df.iloc[-HOLDOUT_DAYS:]
    score, baseline_score = score_holdout(train, test)
    if not all(math.isfinite(x) and x >= 0 for x in (score, baseline_score)):
        raise ValueError("invalid holdout metrics")

    full_model = _fit(df)
    future = full_model.make_future_dataframe(periods=HORIZON_DAYS)
    expected = pd.date_range(df["ds"].iloc[-1] + pd.Timedelta(days=1),
                             periods=HORIZON_DAYS, freq="D")
    rows = []
    for scenario, promo_flag in [("baseline", 0), ("promo", 1)]:
        future["on_promo"] = promo_flag
        forecast = full_model.predict(future).tail(HORIZON_DAYS)
        if not pd.DatetimeIndex(forecast["ds"]).equals(expected):
            raise ValueError("incorrect future date coverage")
        for r in forecast.itertuples():
            raw = (float(r.yhat), float(r.yhat_lower), float(r.yhat_upper))
            if not all(math.isfinite(x) for x in raw):
                raise ValueError("non-finite forecast")
            point, lower, upper = (max(x, 0.0) for x in raw)
            if not lower <= point <= upper:
                raise ValueError("invalid forecast interval")
            rows.append((product_id, r.ds.date().isoformat(), scenario, point, lower, upper))
    return rows, {"product_id": product_id, "weekly_mape": round(float(score), 2),
                  "seasonal_naive_weekly_mape": round(float(baseline_score), 2)}


def _validate_batch(rows: list, results: list[dict], products: list[dict]) -> None:
    expected = {
        (p["product_id"], (pd.Timestamp(p["last_day"]) + pd.Timedelta(days=day)).date().isoformat(), scenario)
        for p in products for day in range(1, HORIZON_DAYS + 1)
        for scenario in ("baseline", "promo")
    }
    keys = [tuple(row[:3]) for row in rows]
    if len(keys) != len(expected) or set(keys) != expected:
        raise ForecastPublicationError("forecast_coverage_invalid")
    for row in rows:
        if (len(row) != 6 or not all(type(x) in (int, float) and math.isfinite(x)
                                     for x in row[3:])
                or not 0 <= row[4] <= row[3] <= row[5]):
            raise ForecastPublicationError("forecast_values_invalid")
    expected_products = sorted(p["product_id"] for p in products)
    if (any(set(r) != {"product_id", "weekly_mape", "seasonal_naive_weekly_mape"}
            for r in results)
            or sorted(r["product_id"] for r in results) != expected_products
            or any(not all(type(r[k]) in (int, float) and math.isfinite(r[k]) and r[k] >= 0
                           for k in ("weekly_mape", "seasonal_naive_weekly_mape"))
                   for r in results)):
        raise ForecastPublicationError("forecast_metrics_invalid")


def _read_committed_metrics(con) -> list[dict]:
    """Read the authoritative last complete batch; reject incomplete legacy state."""
    values = con.execute(
        "SELECT product_id, weekly_mape, seasonal_naive_weekly_mape "
        "FROM forecast_metrics ORDER BY product_id").fetchall()
    coverage = con.execute(
        "SELECT product_id, scenario, COUNT(*) FROM forecasts GROUP BY product_id, scenario"
    ).fetchall()
    expected = Counter((pid, scenario, HORIZON_DAYS)
                       for pid, _, _ in values for scenario in ("baseline", "promo"))
    if (not values or Counter(coverage) != expected
            or any(not all(type(x) in (int, float) and math.isfinite(x) and x >= 0
                           for x in row[1:]) for row in values)):
        raise ForecastPublicationError("committed_metrics_unavailable")
    return [{"product_id": pid, "weekly_mape": score, "seasonal_naive_weekly_mape": baseline}
            for pid, score, baseline in values]


def _prepare_export(path: Path, results: list[dict]) -> Path:
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                         prefix=".forecast-metrics-", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(json.dumps(results, indent=2, allow_nan=False))
            stream.flush()
            os.fsync(stream.fileno())
        return temporary
    except BaseException:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        raise


def _export_current(con, path: Path, *, prepared: Path | None = None,
                    prepared_results: list[dict] | None = None) -> list[dict]:
    """Serialize the legacy export against other publishers using a fresh lock."""
    temporary = prepared
    try:
        con.execute("BEGIN IMMEDIATE")
        results = _read_committed_metrics(con)
        # A newer publisher might have committed since our main transaction.
        # Never overwrite its mirror using an earlier in-memory result.
        if temporary is None or results != prepared_results:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
            temporary = _prepare_export(path, results)
        os.replace(temporary, path)
        temporary = None
        return results
    finally:
        con.rollback()  # read-only export transaction releases the reservation
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _paths(db_path: Path, metrics_path: Path | None) -> tuple[Path, Path]:
    db_path = Path(db_path)
    # Preserve the original default mirror, but do not clobber it when
    # another database name is selected in the same directory.
    default_name = ("mape_results.json" if db_path.name == DB_PATH.name
                    else f"{db_path.name}.mape_results.json")
    path = Path(metrics_path) if metrics_path is not None else db_path.parent / default_name
    if path.resolve() == db_path.resolve():
        raise ForecastPublicationError("invalid_metrics_path")
    return db_path, path


def export_metrics(db_path: Path = DB_PATH, *, metrics_path: Path | None = None) -> list[dict]:
    """Repair the non-authoritative JSON mirror without fitting or changing SQL."""
    db_path, path = _paths(db_path, metrics_path)
    try:
        with closing(_connect_existing(db_path)) as con:
            return _export_current(con, path)
    except ForecastPublicationError:
        raise
    except sqlite3.Error as exc:
        raise ForecastPublicationError("committed_metrics_unavailable") from exc
    except OSError as exc:
        raise ForecastPublicationError("metrics_export_failed", database_committed=True) from exc


def run_all(db_path: Path = DB_PATH, *, as_of: str | None = None,
            metrics_path: Path | None = None) -> list[dict]:
    db_path, path = _paths(db_path, metrics_path)
    # Preserve the original read-only quality failure contract, including a
    # missing database. Recheck under the write reservation before fitting.
    report = check_sales(db_path, as_of=as_of)
    if report["status"] != "pass":
        raise SalesQualityError(report)
    prepared = None
    committed = False
    stage = "database_unavailable"
    try:
        with closing(_connect_existing(db_path)) as con:
            con.execute("BEGIN IMMEDIATE")
            report = check_sales(db_path, as_of=as_of)
            if report["status"] != "pass":
                raise SalesQualityError(report)
            rows, results = [], []
            for product in report["products"]:
                pid = product["product_id"]
                try:
                    product_rows, metrics = evaluate_product(pid, db_path)
                except Exception as exc:
                    raise ForecastPublicationError("forecast_preparation_failed", product_id=pid) from exc
                rows.extend(product_rows)
                results.append(metrics)
            stage = "forecast_validation_failed"
            _validate_batch(rows, results, report["products"])
            # Prepare the legacy export before any SQL changes; an ordinary
            # file preparation error also preserves the previous batch.
            stage = "metrics_export_preparation_failed"
            prepared = _prepare_export(path, results)
            stage = "database_publication_failed"
            # Legacy DBs get the table here, inside the same transaction.
            con.execute(_METRICS_SCHEMA)
            con.execute("DELETE FROM forecasts")
            con.execute("DELETE FROM forecast_metrics")
            con.executemany("INSERT INTO forecasts VALUES (?,?,?,?,?,?)", rows)
            con.executemany("INSERT INTO forecast_metrics VALUES (?,?,?)", [
                (r["product_id"], r["weekly_mape"], r["seasonal_naive_weekly_mape"]) for r in results
            ])
            actual = con.execute(
                "SELECT product_id, forecast_date, scenario, yhat, yhat_lower, yhat_upper FROM forecasts"
            ).fetchall()
            if sorted(actual) != sorted(rows) or _read_committed_metrics(con) != results:
                raise ForecastPublicationError("database_publication_incomplete")
            con.commit()
            committed = True
            stage = "metrics_export_failed"
            _export_current(con, path, prepared=prepared, prepared_results=results)
            prepared = None
            return results
    except SalesQualityError:
        raise
    except Exception as exc:
        if committed:
            raise ForecastPublicationError("metrics_export_failed", database_committed=True) from exc
        if isinstance(exc, ForecastPublicationError):
            raise
        raise ForecastPublicationError(stage) from exc
    finally:
        if prepared is not None:
            prepared.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DB_PATH)
    parser.add_argument("--export-metrics-only", action="store_true",
                        help="repair the JSON mirror from the last complete SQL batch without fitting")
    add_as_of_argument(parser)
    args = parser.parse_args()
    if args.export_metrics_only and args.as_of is not None:
        parser.error("--as-of applies only to forecast fitting")
    # CLI errors are machine-readable. Third-party model libraries can emit
    # logging or Python warnings with provider internals before a failure.
    # Scope suppression to this CLI operation and restore both settings.
    previous_disable = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            results = (export_metrics(args.db) if args.export_metrics_only
                       else run_all(args.db, as_of=args.as_of))
    except SalesQualityError as exc:
        print(json.dumps(exc.report, indent=2), file=sys.stderr)
        return 2
    except ForecastPublicationError as exc:
        print(json.dumps(exc.report, indent=2), file=sys.stderr)
        return 3 if exc.report["database_committed"] else 2
    finally:
        logging.disable(previous_disable)
    for r in results:
        print(f"{r['product_id']}: weekly MAPE {r['weekly_mape']}% "
              f"(seasonal naive {r['seasonal_naive_weekly_mape']}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
