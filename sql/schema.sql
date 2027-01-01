-- Retail inventory analytics schema (SQLite)
CREATE TABLE IF NOT EXISTS products (
    product_id   TEXT PRIMARY KEY,
    product_name TEXT NOT NULL,
    category     TEXT NOT NULL,
    unit_cost    REAL NOT NULL,
    unit_price   REAL NOT NULL,
    lead_time_days INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS daily_sales (
    product_id TEXT NOT NULL REFERENCES products(product_id),
    sale_date  DATE NOT NULL,
    units_sold INTEGER NOT NULL,
    on_promo   INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (product_id, sale_date)
);

CREATE TABLE IF NOT EXISTS inventory_policy (
    product_id     TEXT PRIMARY KEY REFERENCES products(product_id),
    safety_stock   INTEGER NOT NULL,
    reorder_point  INTEGER NOT NULL,
    order_quantity INTEGER NOT NULL,
    updated_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS forecasts (
    product_id    TEXT NOT NULL REFERENCES products(product_id),
    forecast_date DATE NOT NULL,
    scenario      TEXT NOT NULL DEFAULT 'baseline',  -- baseline | promo
    yhat          REAL NOT NULL,
    yhat_lower    REAL NOT NULL,
    yhat_upper    REAL NOT NULL,
    PRIMARY KEY (product_id, forecast_date, scenario)
);

CREATE INDEX IF NOT EXISTS idx_sales_date ON daily_sales(sale_date);

-- Canonical batch metrics are replaced transactionally with forecasts.
CREATE TABLE IF NOT EXISTS forecast_metrics (
    product_id TEXT PRIMARY KEY REFERENCES products(product_id),
    weekly_mape REAL NOT NULL,
    seasonal_naive_weekly_mape REAL NOT NULL
);
