"""Generate 2 years of synthetic retail daily sales and load into SQLite.

Each product has its own base demand, weekly seasonality, annual seasonality,
gentle trend, promo uplift days, and noise — realistic enough for Prophet to
learn and for MAPE evaluation to be meaningful.
"""
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "inventory.db"

PRODUCTS = [
    # id, name, category, unit_cost, unit_price, lead_time_days, base_demand, trend/yr
    ("SKU-001", "Cold Brew Coffee 12pk", "Beverages", 8.40, 14.99, 7, 120, 0.15),
    ("SKU-002", "Organic Granola 500g", "Grocery", 3.10, 6.49, 5, 85, 0.08),
    ("SKU-003", "Yoga Mat Pro", "Sports", 11.00, 29.99, 14, 75, 0.05),
    ("SKU-004", "Wireless Earbuds X2", "Electronics", 22.00, 59.99, 21, 110, 0.20),
    ("SKU-005", "Scented Candle Set", "Home", 4.75, 12.99, 10, 95, -0.05),
]


def simulate_product(base: float, trend: float, days: int, rng) -> pd.DataFrame:
    t = np.arange(days)
    dates = pd.date_range("2024-01-01", periods=days, freq="D")
    dow = dates.dayofweek.values
    weekly = 1 + 0.25 * np.isin(dow, [4, 5]) - 0.15 * (dow == 1)   # weekend lift
    annual = 1 + 0.20 * np.sin(2 * np.pi * (t - 330) / 365.25)      # holiday peak
    growth = 1 + trend * t / 365.25
    promo = rng.random(days) < 0.04
    uplift = np.where(promo, 1.6, 1.0)
    demand = base * weekly * annual * growth * uplift
    units = rng.poisson(np.maximum(demand, 1))
    return pd.DataFrame({"sale_date": dates.date, "units_sold": units,
                         "on_promo": promo.astype(int)})


def build_database(db_path: Path = DB_PATH, days: int = 730, seed: int = 7):
    db_path.parent.mkdir(exist_ok=True)
    rng = np.random.default_rng(seed)
    con = sqlite3.connect(db_path)
    con.executescript((ROOT / "sql" / "schema.sql").read_text())
    con.execute("DELETE FROM daily_sales")
    con.execute("DELETE FROM products")
    for pid, name, cat, cost, price, lead, base, trend in PRODUCTS:
        con.execute("INSERT INTO products VALUES (?,?,?,?,?,?)",
                    (pid, name, cat, cost, price, lead))
        sales = simulate_product(base, trend, days, rng)
        sales.insert(0, "product_id", pid)
        sales.to_sql("daily_sales", con, if_exists="append", index=False)
    con.commit()
    n = con.execute("SELECT COUNT(*) FROM daily_sales").fetchone()[0]
    con.close()
    return n


if __name__ == "__main__":
    rows = build_database()
    print(f"Loaded {rows} daily sales rows into {DB_PATH}")
