"""Inventory optimization: safety stock, reorder points, and a stockout
simulation comparing forecast-driven policy against a naive baseline."""
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "inventory.db"
SERVICE_Z = 1.65  # ~95% cycle service level


def compute_policies(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Reorder point = forecast demand over lead time + safety stock.
    Safety stock = z * sigma_daily * sqrt(lead_time)."""
    con = sqlite3.connect(db_path)
    products = pd.read_sql("SELECT * FROM products", con)
    policies = []
    for p in products.itertuples():
        hist = pd.read_sql(
            "SELECT units_sold FROM daily_sales WHERE product_id = ? "
            "ORDER BY sale_date DESC LIMIT 90", con, params=(p.product_id,))
        fc = pd.read_sql(
            "SELECT yhat FROM forecasts WHERE product_id = ? AND scenario = 'baseline' "
            "ORDER BY forecast_date LIMIT ?", con,
            params=(p.product_id, p.lead_time_days))
        daily_mean = fc["yhat"].mean() if len(fc) else hist["units_sold"].mean()
        sigma = hist["units_sold"].std()
        safety = int(np.ceil(SERVICE_Z * sigma * np.sqrt(p.lead_time_days)))
        rop = int(np.ceil(daily_mean * p.lead_time_days + safety))
        eoq = int(np.ceil(daily_mean * 14))  # two-week order cycle
        policies.append((p.product_id, safety, rop, eoq))
    con.execute("DELETE FROM inventory_policy")
    con.executemany(
        "INSERT INTO inventory_policy (product_id, safety_stock, reorder_point, "
        "order_quantity) VALUES (?,?,?,?)", policies)
    con.commit()
    result = pd.read_sql(
        "SELECT ip.*, pr.product_name, pr.lead_time_days FROM inventory_policy ip "
        "JOIN products pr USING (product_id)", con)
    con.close()
    return result


def simulate_stockouts(db_path: Path = DB_PATH, days: int = 180, seed: int = 11) -> dict:
    """Replay the last `days` of actual demand under two policies:
    - naive: reorder when stock < mean demand * lead time (no safety stock)
    - optimized: forecast-based reorder point with safety stock
    Returns stockout-day counts and the reduction percentage."""
    con = sqlite3.connect(db_path)
    products = pd.read_sql("SELECT * FROM products", con)
    policy = pd.read_sql("SELECT * FROM inventory_policy", con).set_index("product_id")
    totals = {"naive": 0, "optimized": 0}
    for p in products.itertuples():
        demand = pd.read_sql(
            "SELECT units_sold FROM daily_sales WHERE product_id = ? "
            "ORDER BY sale_date DESC LIMIT ?", con,
            params=(p.product_id, days))["units_sold"].values[::-1]
        mean_d = demand.mean()
        pol = policy.loc[p.product_id]
        for name, rop, oq in [
            ("naive", int(mean_d * p.lead_time_days), int(mean_d * 14)),
            ("optimized", int(pol.reorder_point), int(pol.order_quantity)),
        ]:
            stock, pipeline = rop + oq, []  # start at a full cycle
            for day, d in enumerate(demand):
                arrivals = [q for (t, q) in pipeline if t == day]
                stock += sum(arrivals)
                pipeline = [(t, q) for (t, q) in pipeline if t != day]
                if d > stock:
                    totals[name] += 1
                stock = max(stock - d, 0)
                on_order = sum(q for _, q in pipeline)
                if stock + on_order <= rop:
                    pipeline.append((day + p.lead_time_days, oq))
    con.close()
    reduction = (1 - totals["optimized"] / max(totals["naive"], 1)) * 100
    return {"naive_stockout_days": totals["naive"],
            "optimized_stockout_days": totals["optimized"],
            "reduction_pct": round(reduction, 1)}


def financial_summary(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Per-SKU financial view: projected 28-day revenue and gross margin from
    baseline forecasts, plus capital tied up in safety stock."""
    con = sqlite3.connect(db_path)
    df = pd.read_sql("""
        SELECT pr.product_id, pr.product_name,
               COALESCE(f.units, 0)                        AS forecast_units_28d,
               ROUND(COALESCE(f.units, 0) * pr.unit_price, 2) AS projected_revenue,
               ROUND(COALESCE(f.units, 0) * (pr.unit_price - pr.unit_cost), 2)
                                                           AS projected_margin,
               ROUND(COALESCE(ip.safety_stock, 0) * pr.unit_cost, 2)
                                                           AS safety_stock_capital
        FROM products pr
        LEFT JOIN (SELECT product_id, SUM(yhat) AS units FROM forecasts
                   WHERE scenario = 'baseline' GROUP BY product_id) f
               USING (product_id)
        LEFT JOIN inventory_policy ip USING (product_id)
        ORDER BY projected_revenue DESC""", con)
    con.close()
    return df


if __name__ == "__main__":
    print(compute_policies().to_string(index=False))
    print(simulate_stockouts())
    print(financial_summary().to_string(index=False))
