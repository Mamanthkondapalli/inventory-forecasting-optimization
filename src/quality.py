"""Read-only sales input contract for the inventory forecasting pipeline."""
import argparse
import json
import sqlite3
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "inventory.db"
HOLDOUT_DAYS = 28
MIN_HISTORY_DAYS = HOLDOUT_DAYS + 7


class SalesQualityError(ValueError):
    """The batch failed its input contract before any forecast was replaced."""

    def __init__(self, report: dict):
        self.report = report
        super().__init__("Sales quality gate blocked forecast")


def _date(value):
    """Accept only canonical ISO calendar dates (not timestamps or aliases)."""
    try:
        parsed = date.fromisoformat(value)
        return parsed if parsed.isoformat() == value else None
    except (TypeError, ValueError):
        return None


def check_sales(db_path: Path = DB_PATH) -> dict:
    """Inspect one read-only SQLite snapshot without logging individual sales."""
    report = {"schema_version": 1, "status": "pass",
              "dataset_last_day": None, "minimum_history_days": MIN_HISTORY_DAYS,
              "products": [], "issues": []}

    def issue(code, product_id=None, **details):
        report["status"] = "blocked"
        item = {"code": code}
        if product_id is not None:
            item["product_id"] = product_id
        report["issues"].append({**item, **details})

    try:
        # SQLite defaults to creating a new empty database on a missing path.
        # mode=ro prevents this and guarantees that the check itself cannot write.
        con = sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True)
        try:
            con.execute("BEGIN")
            products = [row[0] for row in con.execute(
                "SELECT product_id FROM products ORDER BY product_id")]
            rows = con.execute(
                "SELECT product_id, sale_date, units_sold, on_promo "
                "FROM daily_sales ORDER BY product_id, sale_date").fetchall()
        finally:
            con.close()
    except (sqlite3.Error, OSError):
        issue("database_unreadable")
        return report

    if not products:
        issue("no_products")
    known = set(products)
    by_product = {pid: [] for pid in products}
    orphan_rows = 0
    for pid, day, units, promo in rows:
        if pid not in known:
            orphan_rows += 1
        else:
            by_product[pid].append((day, units, promo))
    if orphan_rows:
        issue("unknown_product", count=orphan_rows)

    # Use the latest observed day of known products rather than wall-clock
    # time: the seeded fixture is intentionally historical.
    all_dates = [_date(day) for sales in by_product.values()
                 for day, _, _ in sales]
    latest = max((d for d in all_dates if d is not None), default=None)
    report["dataset_last_day"] = latest.isoformat() if latest else None

    for pid, sales in by_product.items():
        days = Counter(d for day, _, _ in sales if (d := _date(day)) is not None)
        first = min(days, default=None)
        last = max(days, default=None)
        missing = (last - first).days + 1 - len(days) if first is not None else 0
        report["products"].append({
            "product_id": pid, "row_count": len(sales),
            "first_day": first.isoformat() if first else None,
            "last_day": last.isoformat() if last else None,
            "missing_days": missing,
        })
        if not sales:
            issue("no_sales", pid)
            continue
        invalid_dates = len(sales) - sum(days.values())
        if invalid_dates:
            issue("invalid_date", pid, count=invalid_dates)
        duplicates = sum(n - 1 for n in days.values())
        if duplicates:
            issue("duplicate_date", pid, count=duplicates)
        if missing:
            issue("missing_days", pid, count=missing)
        if len(days) < MIN_HISTORY_DAYS:
            issue("insufficient_history", pid, actual_days=len(days))
        if last is not None and latest is not None and last < latest:
            issue("stale_product", pid, days_behind=(latest - last).days)
        invalid_units = sum(type(units) is not int or units < 0
                            for _, units, _ in sales)
        if invalid_units:
            issue("invalid_units", pid, count=invalid_units)
        invalid_promos = sum(type(promo) is not int or promo not in (0, 1)
                             for _, _, promo in sales)
        if invalid_promos:
            issue("invalid_promo", pid, count=invalid_promos)
        # MAPE ignores zero denominators. A completely zero holdout cannot
        # support this project's metric; block instead of publishing NaN.
        if last is not None and len(days) >= HOLDOUT_DAYS and not invalid_units:
            cutoff = last - timedelta(days=HOLDOUT_DAYS - 1)
            held = [units for day, units, _ in sales
                    if (d := _date(day)) is not None and d >= cutoff]
            if held and not any(held):
                issue("zero_holdout_demand", pid)

    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DB_PATH)
    args = parser.parse_args()
    report = check_sales(args.db)
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
