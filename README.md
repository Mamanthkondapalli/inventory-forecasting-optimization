# Dynamic Inventory Forecasting & Optimization

Time-series demand forecasting with Facebook Prophet, integrated with a SQL
database to dynamically set inventory policies (safety stock, reorder points),
plus an interactive Streamlit dashboard for analysts.

**Stack:** Python · Prophet · SQL (SQLite) · Streamlit · Plotly

## Results

- **Weekly MAPE 1.7–5.0% (avg 3.5%)** across 5 SKUs on a 28-day holdout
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

### Forecast benchmark

On the seeded synthetic dataset (730 daily observations per product, seed 7),
reserve the last 28 days. Fit Prophet on earlier sales and supply the holdout
promotion calendar as a known input. For the seasonal-naive benchmark, repeat
the last training observation for each weekday throughout the holdout. Score
both forecasts on the same calendar-week totals, including partial weeks.
Lower mean absolute percentage error (MAPE) is better.

| SKU | Product | Prophet weekly MAPE | Seasonal-naive weekly MAPE |
|---|---|---:|---:|
| SKU-001 | Cold Brew Coffee 12pk | 1.96% | 10.11% |
| SKU-002 | Organic Granola 500g | 4.95% | 2.81% |
| SKU-003 | Yoga Mat Pro | 4.51% | 6.89% |
| SKU-004 | Wireless Earbuds X2 | 1.73% | 4.01% |
| SKU-005 | Scented Candle Set | 4.15% | 12.66% |

Prophet had lower error for four products. For granola, repeating the last
week was more accurate. This comparison covers one simulated holdout.
Run the first two Python commands in Quickstart to regenerate both scores per
SKU in the terminal and in `data/mape_results.json`.

#### Repeat across forecast dates

After generating sales, run `python -m src.backtest --folds 4 > backtest.csv`.
Each row scores one product on one 28-day window. The training history expands
before each forecast, and test windows do not overlap. The benchmark reads
sales without refitting or replacing the dashboard's saved forecasts.

Across five synthetic products and four windows (September 10–December 30,
2025), Prophet had lower weekly MAPE in 19 of 20 comparisons. The mean of
the 20 per-window errors was 4.4% for Prophet and 10.2% for the weekday
baseline. Granola in the last window was the exception. The simulated demand
has seasonal structure and Prophet receives the promotion calendar in advance.

These results were reproduced with Python 3.12, Prophet 1.1.7, CmdStanPy
1.2.5, pandas 2.3.3, and NumPy 2.2.6. To match that setup in a clean environment:

```sh
pip install prophet==1.1.7 cmdstanpy==1.2.5 pandas==2.3.3 numpy==2.2.6
python -m src.generate_data
python -m src.backtest --folds 4 > backtest.csv
```

Small optimizer differences can affect the last decimal place.

## Sales quality gate

A forecast can look plausible when input sales have missing days or a stale SKU.
Before fitting any model or replacing any saved forecast, the batch now checks
all products for consecutive, canonical daily dates; at least 35 days of
history (28-day holdout + seven baseline training days); a common latest
observed date; nonnegative integer units; binary promotion flags; no unknown
product rows; and a nonzero 28-day holdout for the MAPE metric. It fails closed
when the database cannot be read or has no products.

The standalone preflight reads SQLite without modifying it and emits stable
JSON (schema version 1, per-product dates/counts, issue codes and counts).
A failure exits with code 2. The forecast entry point also exits 2, printing
the blocked JSON to stderr before any model fits or writes. Without flags,
the reference is the dataset's latest observed day (schema version 1), so
historical snapshots work as before but a uniformly stale snapshot can pass.

**Explicit freshness contract:** supply `--as-of YYYY-MM-DD` to either
entry point when the expected last completed sales day is known. The
opt-in schema version 2 adds `as_of` to the JSON report. Every SKU must
reach that day; no sales dates may exceed it. `stale_product` reports days
behind the reference using only observations on or before that day;
`future_sales` counts observations after it. A future row cannot hide a
missing completed day. Neither mode uses the wall clock. The flag is a
validation cutoff, not a filter or a request to train on a historical subset.

The seeded 730-day dataset ends on December 30, 2025:

```bash
python -m src.generate_data
python -m src.quality --as-of 2025-12-30     # passes
python -m src.quality --as-of 2025-12-31     # exits 2: all five SKUs stale
python -m src.quality --as-of 2025-12-29     # exits 2: future sales in all five SKUs
python -m src.forecast --as-of 2025-12-30    # validated forecast run
```

Set the date from the batch's upstream sales-completion schedule. This is
an explicit snapshot contract, not a wall-clock alert or proof that a feed
has arrived. Neither mode guarantees atomic writes if a later fit fails;
run against a completed snapshot without simultaneous imports.

Reproduce a clean and a corrupted fixture without touching the forecast results:

```bash
python -m src.generate_data
python -m src.quality
python - <<'PY'
import sqlite3
from pathlib import Path
import shutil
copy = Path("data/quality-demo.db")
shutil.copyfile("data/inventory.db", copy)
with sqlite3.connect(copy) as con:
    con.execute("DELETE FROM daily_sales WHERE product_id='SKU-005' AND sale_date='2025-12-28'")
PY
python -m src.quality --db data/quality-demo.db  # exits 2: missing_days, SKU-005
```

This is a reproducible synthetic-data contract, not evidence of real-world
forecast accuracy or a monitoring service. CI tests intentional faults and
checks that the batch leaves existing forecasts untouched when preflight fails.
The CI `synthetic-sales-quality` artifact contains the actual clean,
uniformly stale and future-date preflight JSON reports, using the examples
above with verified expected exit codes. The rolling benchmark remains unchanged.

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
