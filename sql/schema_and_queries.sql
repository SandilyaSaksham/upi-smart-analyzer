-- ============================================================
-- UPI / Bank Statement Smart Analyzer - Reference SQL Schema
-- Demonstrates: Normalization, FKs, CHECK constraints, Indexes,
-- Views, CTEs, Window Functions (LAG, SUM OVER, DENSE_RANK)
-- ============================================================

PRAGMA foreign_keys = ON;

-- 1. Upload history (audit log of imported bank statements)
CREATE TABLE IF NOT EXISTS statements (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT NOT NULL,
    bank_name TEXT DEFAULT 'Generic / UPI',
    row_count INTEGER NOT NULL DEFAULT 0,
    inserted_count INTEGER NOT NULL DEFAULT 0,
    skipped_duplicates INTEGER NOT NULL DEFAULT 0,
    date_from TEXT,
    date_to TEXT,
    uploaded_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);

-- 2. Normalized categories with configurable monthly budgets
CREATE TABLE IF NOT EXISTS categories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    kind TEXT NOT NULL CHECK (kind IN ('Expense', 'Income', 'Transfer')),
    monthly_budget REAL NOT NULL DEFAULT 0 CHECK (monthly_budget >= 0),
    icon TEXT DEFAULT '💳'
);

-- 3. Core transactions ledger
CREATE TABLE IF NOT EXISTS transactions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    statement_id INTEGER NOT NULL,
    txn_date TEXT NOT NULL,                       -- ISO format YYYY-MM-DD
    raw_description TEXT NOT NULL,
    merchant TEXT NOT NULL,
    txn_type TEXT NOT NULL CHECK (txn_type IN ('DEBIT', 'CREDIT')),
    payment_mode TEXT NOT NULL DEFAULT 'UPI',
    amount REAL NOT NULL CHECK (amount > 0),
    balance REAL,
    category_id INTEGER NOT NULL,
    categorization_source TEXT NOT NULL DEFAULT 'ML',  -- 'RULE', 'ML', 'MANUAL'
    confidence REAL NOT NULL DEFAULT 0.0,
    is_anomaly INTEGER NOT NULL DEFAULT 0 CHECK (is_anomaly IN (0, 1)),
    anomaly_score REAL NOT NULL DEFAULT 0.0,
    anomaly_reason TEXT,
    is_duplicate INTEGER NOT NULL DEFAULT 0 CHECK (is_duplicate IN (0, 1)),
    is_recurring INTEGER NOT NULL DEFAULT 0 CHECK (is_recurring IN (0, 1)),
    txn_hash TEXT NOT NULL UNIQUE,                -- Prevents duplicate re-imports
    created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
    FOREIGN KEY (statement_id) REFERENCES statements(id) ON DELETE CASCADE,
    FOREIGN KEY (category_id) REFERENCES categories(id)
);

-- 4. AI / NL-to-SQL assistant query history
CREATE TABLE IF NOT EXISTS query_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    question TEXT NOT NULL,
    generated_sql TEXT NOT NULL,
    executed_ok INTEGER NOT NULL DEFAULT 0,
    row_count INTEGER NOT NULL DEFAULT 0,
    engine_used TEXT NOT NULL DEFAULT 'LOCAL',
    error_message TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);

-- Indexes for fast filtering & aggregation
CREATE INDEX IF NOT EXISTS idx_txn_date ON transactions (txn_date);
CREATE INDEX IF NOT EXISTS idx_txn_category ON transactions (category_id);
CREATE INDEX IF NOT EXISTS idx_txn_merchant ON transactions (merchant);
CREATE INDEX IF NOT EXISTS idx_txn_type_date ON transactions (txn_type, txn_date);
CREATE INDEX IF NOT EXISTS idx_txn_flags ON transactions (is_anomaly, is_duplicate, is_recurring);

-- ============================================================
-- VIEWS
-- ============================================================

CREATE VIEW IF NOT EXISTS v_monthly_summary AS
SELECT
    strftime('%Y-%m', t.txn_date) AS month,
    ROUND(SUM(CASE WHEN t.txn_type = 'CREDIT' THEN t.amount ELSE 0 END), 2) AS total_income,
    ROUND(SUM(CASE WHEN t.txn_type = 'DEBIT'  THEN t.amount ELSE 0 END), 2) AS total_expense,
    ROUND(
        SUM(CASE WHEN t.txn_type = 'CREDIT' THEN t.amount ELSE -t.amount END), 2
    ) AS net_savings,
    COUNT(*) AS txn_count,
    SUM(t.is_anomaly) AS anomaly_count
FROM transactions t
GROUP BY strftime('%Y-%m', t.txn_date)
ORDER BY month;

CREATE VIEW IF NOT EXISTS v_category_monthly_spend AS
SELECT
    strftime('%Y-%m', t.txn_date) AS month,
    c.name AS category,
    c.monthly_budget,
    ROUND(SUM(t.amount), 2) AS total_spend,
    COUNT(*) AS txn_count
FROM transactions t
JOIN categories c ON c.id = t.category_id
WHERE t.txn_type = 'DEBIT'
GROUP BY strftime('%Y-%m', t.txn_date), c.name, c.monthly_budget
ORDER BY month DESC, total_spend DESC;

-- ============================================================
-- EXAMPLE ANALYTICS QUERIES (CTE + WINDOW FUNCTIONS)
-- ============================================================

-- A. Month-over-Month (MoM) expense change using LAG()
WITH monthly AS (
    SELECT month, total_income, total_expense, net_savings
    FROM v_monthly_summary
)
SELECT
    month,
    total_income,
    total_expense,
    net_savings,
    LAG(total_expense) OVER (ORDER BY month) AS prev_month_expense,
    ROUND(
        (total_expense - LAG(total_expense) OVER (ORDER BY month)) * 100.0
        / NULLIF(LAG(total_expense) OVER (ORDER BY month), 0),
        1
    ) AS mom_expense_change_pct
FROM monthly
ORDER BY month;

-- B. Top 2 merchants within each category using DENSE_RANK()
WITH merchant_totals AS (
    SELECT
        c.name AS category,
        t.merchant,
        COUNT(*) AS txn_count,
        ROUND(SUM(t.amount), 2) AS total_spend,
        DENSE_RANK() OVER (
            PARTITION BY c.name
            ORDER BY SUM(t.amount) DESC
        ) AS rnk
    FROM transactions t
    JOIN categories c ON c.id = t.category_id
    WHERE t.txn_type = 'DEBIT'
    GROUP BY c.name, t.merchant
)
SELECT category, merchant, txn_count, total_spend, rnk
FROM merchant_totals
WHERE rnk <= 2
ORDER BY category, rnk;

-- C. Running cumulative spend within each month
SELECT
    txn_date,
    strftime('%Y-%m', txn_date) AS month,
    merchant,
    amount,
    ROUND(
        SUM(amount) OVER (
            PARTITION BY strftime('%Y-%m', txn_date)
            ORDER BY txn_date, id
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ),
        2
    ) AS cumulative_monthly_spend
FROM transactions
WHERE txn_type = 'DEBIT'
ORDER BY txn_date, id;
