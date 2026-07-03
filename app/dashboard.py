"""Streamlit dashboard: sales trends, Prophet forecasts, reorder policies."""
import sqlite3
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
DB_PATH = ROOT / "data" / "inventory.db"

st.set_page_config(page_title="Inventory Forecasting", layout="wide")
st.title("Dynamic Inventory Forecasting & Optimization")

if not DB_PATH.exists():
    st.error("Database not found. Run: python -m src.generate_data && python -m src.forecast && python -m src.optimize")
    st.stop()


@st.cache_data(ttl=300)
def q(sql, params=()):
    con = sqlite3.connect(DB_PATH)
    df = pd.read_sql(sql, con, params=params)
    con.close()
    return df


products = q("SELECT * FROM products")
pid = st.sidebar.selectbox(
    "Product", products["product_id"],
    format_func=lambda i: products.set_index("product_id").loc[i, "product_name"])
window = st.sidebar.slider("History window (days)", 60, 730, 180, step=30)

sales = q("SELECT sale_date, units_sold, on_promo FROM daily_sales "
          "WHERE product_id = ? ORDER BY sale_date", (pid,)).tail(window)
fc = q("SELECT forecast_date, yhat, yhat_lower, yhat_upper FROM forecasts "
       "WHERE product_id = ? ORDER BY forecast_date", (pid,))
policy = q("SELECT * FROM inventory_policy WHERE product_id = ?", (pid,))

c1, c2, c3, c4 = st.columns(4)
c1.metric("Avg daily demand", f"{sales['units_sold'].mean():.0f} units")
c2.metric("Next 28d forecast", f"{fc['yhat'].sum():.0f} units" if len(fc) else "—")
if len(policy):
    c3.metric("Reorder point", int(policy.iloc[0]["reorder_point"]))
    c4.metric("Safety stock", int(policy.iloc[0]["safety_stock"]))

fig = go.Figure()
fig.add_scatter(x=sales["sale_date"], y=sales["units_sold"], name="Actual sales",
                mode="lines", line=dict(color="#334155", width=1))
if len(fc):
    fig.add_scatter(x=fc["forecast_date"], y=fc["yhat_upper"], line=dict(width=0),
                    showlegend=False)
    fig.add_scatter(x=fc["forecast_date"], y=fc["yhat_lower"], fill="tonexty",
                    fillcolor="rgba(15,118,110,.2)", line=dict(width=0),
                    name="Forecast interval")
    fig.add_scatter(x=fc["forecast_date"], y=fc["yhat"], name="Prophet forecast",
                    line=dict(color="#0f766e", width=2))
fig.update_layout(height=420, margin=dict(t=30), legend=dict(orientation="h"))
st.plotly_chart(fig, use_container_width=True)

st.subheader("Reorder Policies (all products)")
st.dataframe(q(
    "SELECT ip.product_id, pr.product_name, pr.lead_time_days, ip.safety_stock, "
    "ip.reorder_point, ip.order_quantity FROM inventory_policy ip "
    "JOIN products pr USING (product_id)"), use_container_width=True)

with st.expander("Stockout simulation (optimized vs naive policy)"):
    from src.optimize import simulate_stockouts
    sim = simulate_stockouts()
    a, b, c = st.columns(3)
    a.metric("Naive policy stockout-days", sim["naive_stockout_days"])
    b.metric("Optimized stockout-days", sim["optimized_stockout_days"])
    c.metric("Reduction", f"{sim['reduction_pct']}%")
