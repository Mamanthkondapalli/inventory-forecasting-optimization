# Dynamic Inventory Forecasting & Optimization

Time-series demand forecasting with Facebook Prophet, integrated with a SQL
database to dynamically set inventory policies (safety stock, reorder points),
plus an interactive Streamlit dashboard for analysts.

**Stack:** Python · Prophet · SQL (SQLite) · Streamlit · Plotly

## Results

- **Weekly MAPE 1.8–5.0% (avg 3.5%)** across 5 SKUs on a 28-day holdout
  backtest, using Prophet with weekly/yearly seasonality and a promo regressor.
- **Stockout-days reduced from 22 to 0** in a 180-day demand-replay simulation
  versus a naive mean-demand reorder policy — safety stock sized for a 95%
  cycle service level (z = 1.65) eliminated every stockout event.
- **Promotion scenario planner** — the Prophet promo regressor powers a
  what-if toggle: forecast the next 28 days under a planned promotion, see the
  demand uplift, and get the extra order quantity needed to avoid
  promo-driven stockouts.
- **Financial impact layer** — per-SKU projected 28-day revenue and gross
  margin from the forecasts, plus the working capital tied up in safety
  stock — translating units into dollars for business stakeholders.
- Forecasts, reorder policies, and sales history all live in SQL
  (`sql/schema.sql`) so the dashboard and optimizer stay decoupled from the
  modeling code.

| SKU | Product | Weekly MAPE |
|---|---|---|
| SKU-001 | Cold Brew Coffee 12pk | 1.96% |
| SKU-002 | Organic Granola 500g | 4.95% |
| SKU-003 | Yoga Mat Pro | 4.50% |
| SKU-004 | Wireless Earbuds X2 | 1.76% |
| SKU-005 | Scented Candle Set | 4.15% |

## How It Works

1. **`src/generate_data.py`** — simulates 2 years of daily sales for 5 SKUs
   (weekly + annual seasonality, growth trends, promo uplift, Poisson noise)
   and loads them into SQLite via `sql/schema.sql`.
2. **`src/forecast.py`** — fits Prophet per SKU with an `on_promo` regressor,
   backtests weekly MAPE on the final 28 days, then refits on full history and
   writes 28-day forecasts (with uncertainty intervals) for two scenarios —
   `baseline` and `promo` — to the `forecasts` table.
3. **`src/optimize.py`** — converts forecasts into inventory policy:
   `reorder_point = lead-time forecast demand + z·σ·√(lead time)` safety
   stock, with a two-week order quantity. A discrete-event replay of actual
   demand compares stockout-days under the optimized vs naive policy.
4. **`app/dashboard.py`** — Streamlit dashboard: KPI cards, actuals vs
   forecast chart with confidence bands, reorder policy table, and an
   on-demand stockout simulation.

## Quickstart

```bash
pip install -r requirements.txt
python -m src.generate_data     # build the SQLite sales database
python -m src.forecast          # Prophet backtest + 28-day forecasts
python -m src.optimize          # compute reorder policies + simulation
streamlit run app/dashboard.py  # dashboard at http://localhost:8501
pytest                          # run test suite
```
