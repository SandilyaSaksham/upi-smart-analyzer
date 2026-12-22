"""SQLite database layer with normalized schema, views, indexes, and SQL window analytics."""

from __future__ import annotations

import os
import re
import sqlite3
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "transactions.db"

DEFAULT_CATEGORIES: list[tuple[str, str, float, str]] = [
    ("Food & Dining", "Expense", 6500.0, "🍔"),
    ("Groceries", "Expense", 5000.0, "🛒"),
    ("Travel & Commute", "Expense", 3500.0, "🚕"),
    ("Shopping", "Expense", 6000.0, "🛍️"),
    ("Bills & Utilities", "Expense", 4500.0, "💡"),
    ("Subscriptions", "Expense", 1500.0, "🔁"),
    ("Rent & Housing", "Expense", 12000.0, "🏠"),
    ("Health & Medical", "Expense", 2500.0, "💊"),
    ("Education", "Expense", 3000.0, "📚"),
    ("Entertainment", "Expense", 2000.0, "🎬"),
    ("EMI & Finance", "Expense", 8000.0, "🏦"),
    ("Salary & Income", "Income", 0.0, "💰"),
    ("Refunds & Cashback", "Income", 0.0, "🎁"),
    ("Transfers & Others", "Transfer", 4000.0, "🔄"),
]

# Keywords that must never run via AI / NL-to-SQL interface
FORBIDDEN_SQL_KEYWORDS = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|DETACH|"
    r"PRAGMA|VACUUM|REINDEX|EXEC|EXECUTE|GRANT|REVOKE)\b",
    re.IGNORECASE,
)


def get_connection(db_path: Path | str = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Open a read-write SQLite connection with foreign keys enabled."""
    db_file = Path(db_path)
    db_file.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_file))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def get_readonly_connection(db_path: Path | str = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Open a strict read-only SQLite connection (URI mode=ro) for safe NL-to-SQL execution."""
    db_file = Path(db_path).resolve()
    encoded = quote(db_file.as_posix())
    uri = f"file:{encoded}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON;")
    return conn


def init_db(db_path: Path | str = DEFAULT_DB_PATH) -> None:
    """Create schema, indexes, views, and seed default categories."""
    sql_file = PROJECT_ROOT / "sql" / "schema_and_queries.sql"
    conn = get_connection(db_path)
    try:
        if sql_file.exists():
            # Execute DDL portion only (stop before example analytics SELECT queries)
            raw_sql = sql_file.read_text(encoding="utf-8")
            ddl_part = raw_sql.split("-- EXAMPLE ANALYTICS QUERIES")[0]
            conn.executescript(ddl_part)
        else:
            raise FileNotFoundError(f"Schema SQL file missing at {sql_file}")

        conn.executemany(
            """
            INSERT OR IGNORE INTO categories (name, kind, monthly_budget, icon)
            VALUES (?, ?, ?, ?)
            """,
            DEFAULT_CATEGORIES,
        )
        conn.commit()
    finally:
        conn.close()


def get_category_map(db_path: Path | str = DEFAULT_DB_PATH) -> dict[str, int]:
    """Return mapping of category name -> category_id."""
    conn = get_connection(db_path)
    try:
        rows = conn.execute("SELECT id, name FROM categories").fetchall()
        return {row["name"]: int(row["id"]) for row in rows}
    finally:
        conn.close()


def get_categories_df(db_path: Path | str = DEFAULT_DB_PATH) -> pd.DataFrame:
    conn = get_connection(db_path)
    try:
        return pd.read_sql_query(
            "SELECT id, name, kind, monthly_budget, icon FROM categories ORDER BY kind, name",
            conn,
        )
    finally:
        conn.close()


def update_category_budgets(
    budgets: dict[str, float],
    db_path: Path | str = DEFAULT_DB_PATH,
) -> None:
    conn = get_connection(db_path)
    try:
        for name, budget in budgets.items():
            conn.execute(
                "UPDATE categories SET monthly_budget = ? WHERE name = ?",
                (max(0.0, float(budget)), name),
            )
        conn.commit()
    finally:
        conn.close()


def insert_statement_and_transactions(
    df: pd.DataFrame,
    filename: str,
    bank_name: str = "Generic / UPI",
    db_path: Path | str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Insert a statement record and idempotently insert transactions using txn_hash."""
    init_db(db_path)
    cat_map = get_category_map(db_path)
    fallback_cat_id = cat_map.get("Transfers & Others") or next(iter(cat_map.values()))

    date_from = str(df["txn_date"].min()) if not df.empty else None
    date_to = str(df["txn_date"].max()) if not df.empty else None

    conn = get_connection(db_path)
    try:
        cur = conn.execute(
            """
            INSERT INTO statements (filename, bank_name, row_count, date_from, date_to)
            VALUES (?, ?, ?, ?, ?)
            """,
            (filename, bank_name, int(len(df)), date_from, date_to),
        )
        statement_id = int(cur.lastrowid)

        inserted = 0
        skipped = 0
        for row in df.to_dict(orient="records"):
            cat_id = cat_map.get(row.get("category", "Transfers & Others"), fallback_cat_id)
            balance_val = row.get("balance")
            balance = None if pd.isna(balance_val) else float(balance_val)

            res = conn.execute(
                """
                INSERT OR IGNORE INTO transactions (
                    statement_id, txn_date, raw_description, merchant, txn_type,
                    payment_mode, amount, balance, category_id, categorization_source,
                    confidence, is_anomaly, anomaly_score, anomaly_reason,
                    is_duplicate, is_recurring, txn_hash
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    statement_id,
                    str(row["txn_date"]),
                    str(row["raw_description"]),
                    str(row["merchant"]),
                    str(row["txn_type"]),
                    str(row.get("payment_mode", "UPI")),
                    float(row["amount"]),
                    balance,
                    cat_id,
                    str(row.get("categorization_source", "ML")),
                    float(row.get("confidence", 0.0)),
                    int(row.get("is_anomaly", 0)),
                    float(row.get("anomaly_score", 0.0)),
                    row.get("anomaly_reason") or None,
                    int(row.get("is_duplicate", 0)),
                    int(row.get("is_recurring", 0)),
                    str(row["txn_hash"]),
                ),
            )
            if res.rowcount > 0:
                inserted += 1
            else:
                skipped += 1

        conn.execute(
            """
            UPDATE statements
            SET inserted_count = ?, skipped_duplicates = ?
            WHERE id = ?
            """,
            (inserted, skipped, statement_id),
        )
        conn.commit()
        return {
            "statement_id": statement_id,
            "total_rows": int(len(df)),
            "inserted": inserted,
            "skipped_duplicates": skipped,
        }
    finally:
        conn.close()


def refresh_anomaly_and_recurring_flags(db_path: Path | str = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Return all transactions ordered by date so anomaly/recurring detectors can re-score."""
    return get_transactions_df(db_path)


def save_transaction_flags(
    flags_df: pd.DataFrame,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> None:
    """Batch-update anomaly, duplicate, and recurring flags after global re-scoring."""
    conn = get_connection(db_path)
    try:
        rows = [
            (
                int(r["is_anomaly"]),
                float(r["anomaly_score"]),
                r.get("anomaly_reason") or None,
                int(r["is_duplicate"]),
                int(r["is_recurring"]),
                int(r["id"]),
            )
            for r in flags_df.to_dict(orient="records")
        ]
        conn.executemany(
            """
            UPDATE transactions
            SET is_anomaly = ?,
                anomaly_score = ?,
                anomaly_reason = ?,
                is_duplicate = ?,
                is_recurring = ?
            WHERE id = ?
            """,
            rows,
        )
        conn.commit()
    finally:
        conn.close()


def update_transaction_category(
    txn_id: int,
    new_category: str,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> None:
    """Allow manual correction of a transaction's category (audit source = MANUAL)."""
    cat_map = get_category_map(db_path)
    if new_category not in cat_map:
        raise ValueError(f"Unknown category: {new_category}")
    conn = get_connection(db_path)
    try:
        conn.execute(
            """
            UPDATE transactions
            SET category_id = ?, categorization_source = 'MANUAL', confidence = 1.0
            WHERE id = ?
            """,
            (cat_map[new_category], int(txn_id)),
        )
        conn.commit()
    finally:
        conn.close()


def clear_all_data(db_path: Path | str = DEFAULT_DB_PATH) -> None:
    """Remove uploaded statements, transactions, and query logs while keeping categories."""
    conn = get_connection(db_path)
    try:
        conn.execute("DELETE FROM transactions;")
        conn.execute("DELETE FROM statements;")
        conn.execute("DELETE FROM query_logs;")
        conn.commit()
    finally:
        conn.close()


def get_transactions_df(
    db_path: Path | str = DEFAULT_DB_PATH,
    month_filter: str | None = None,
    category_filter: str | None = None,
) -> pd.DataFrame:
    """Fetch joined transactions dataframe."""
    conn = get_connection(db_path)
    try:
        conditions = []
        params: list[Any] = []
        if month_filter and month_filter != "All":
            conditions.append("strftime('%Y-%m', t.txn_date) = ?")
            params.append(month_filter)
        if category_filter and category_filter != "All":
            conditions.append("c.name = ?")
            params.append(category_filter)

        where_sql = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        query = f"""
            SELECT
                t.id,
                t.txn_date,
                strftime('%Y-%m', t.txn_date) AS month,
                t.merchant,
                t.raw_description,
                t.txn_type,
                t.payment_mode,
                t.amount,
                t.balance,
                c.name AS category,
                c.icon AS category_icon,
                c.kind AS category_kind,
                t.categorization_source,
                t.confidence,
                t.is_anomaly,
                t.anomaly_score,
                t.anomaly_reason,
                t.is_duplicate,
                t.is_recurring,
                t.statement_id
            FROM transactions t
            JOIN categories c ON c.id = t.category_id
            {where_sql}
            ORDER BY t.txn_date DESC, t.id DESC
        """
        return pd.read_sql_query(query, conn, params=params)
    finally:
        conn.close()


def get_statements_df(db_path: Path | str = DEFAULT_DB_PATH) -> pd.DataFrame:
    conn = get_connection(db_path)
    try:
        return pd.read_sql_query(
            """
            SELECT id, filename, bank_name, row_count, inserted_count,
                   skipped_duplicates, date_from, date_to, uploaded_at
            FROM statements
            ORDER BY uploaded_at DESC, id DESC
            """,
            conn,
        )
    finally:
        conn.close()


def get_available_months(db_path: Path | str = DEFAULT_DB_PATH) -> list[str]:
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            "SELECT DISTINCT strftime('%Y-%m', txn_date) AS m FROM transactions ORDER BY m DESC"
        ).fetchall()
        return [row["m"] for row in rows if row["m"]]
    finally:
        conn.close()


def get_monthly_mom_analytics(db_path: Path | str = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Window-function query: MoM expense growth and savings rate using LAG()."""
    conn = get_connection(db_path)
    try:
        query = """
            WITH monthly AS (
                SELECT month, total_income, total_expense, net_savings, txn_count, anomaly_count
                FROM v_monthly_summary
            )
            SELECT
                month,
                total_income,
                total_expense,
                net_savings,
                txn_count,
                anomaly_count,
                LAG(total_expense) OVER (ORDER BY month) AS prev_month_expense,
                ROUND(
                    (total_expense - LAG(total_expense) OVER (ORDER BY month)) * 100.0
                    / NULLIF(LAG(total_expense) OVER (ORDER BY month), 0),
                    1
                ) AS mom_expense_change_pct,
                ROUND(
                    CASE WHEN total_income > 0 THEN net_savings * 100.0 / total_income ELSE 0 END,
                    1
                ) AS savings_rate_pct
            FROM monthly
            ORDER BY month
        """
        return pd.read_sql_query(query, conn)
    finally:
        conn.close()


def get_category_budget_status(
    month: str | None = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> pd.DataFrame:
    """Compare actual spend vs configured monthly budget using SQL aggregation."""
    conn = get_connection(db_path)
    try:
        if month and month != "All":
            query = """
                SELECT
                    c.name AS category,
                    c.icon,
                    c.monthly_budget AS budget,
                    ROUND(COALESCE(SUM(t.amount), 0), 2) AS actual_spend,
                    COUNT(t.id) AS txn_count,
                    ROUND(
                        CASE WHEN c.monthly_budget > 0
                             THEN COALESCE(SUM(t.amount), 0) * 100.0 / c.monthly_budget
                             ELSE 0 END,
                        1
                    ) AS utilization_pct
                FROM categories c
                LEFT JOIN transactions t
                    ON c.id = t.category_id
                    AND t.txn_type = 'DEBIT'
                    AND strftime('%Y-%m', t.txn_date) = ?
                WHERE c.kind = 'Expense'
                GROUP BY c.id, c.name, c.icon, c.monthly_budget
                ORDER BY actual_spend DESC
            """
            return pd.read_sql_query(query, conn, params=[month])

        query = """
            WITH months AS (
                SELECT COUNT(DISTINCT strftime('%Y-%m', txn_date)) AS n_months
                FROM transactions
            )
            SELECT
                c.name AS category,
                c.icon,
                ROUND(c.monthly_budget * MAX(m.n_months, 1), 2) AS budget,
                ROUND(COALESCE(SUM(t.amount), 0), 2) AS actual_spend,
                COUNT(t.id) AS txn_count,
                ROUND(
                    CASE WHEN c.monthly_budget * MAX(m.n_months, 1) > 0
                         THEN COALESCE(SUM(t.amount), 0) * 100.0 / (c.monthly_budget * MAX(m.n_months, 1))
                         ELSE 0 END,
                    1
                ) AS utilization_pct
            FROM categories c
            CROSS JOIN months m
            LEFT JOIN transactions t
                ON c.id = t.category_id
                AND t.txn_type = 'DEBIT'
            WHERE c.kind = 'Expense'
            GROUP BY c.id, c.name, c.icon, c.monthly_budget
            ORDER BY actual_spend DESC
        """
        return pd.read_sql_query(query, conn)
    finally:
        conn.close()


def get_top_merchants_per_category(
    top_n: int = 2,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> pd.DataFrame:
    """Rank top merchants inside each expense category using DENSE_RANK()."""
    conn = get_connection(db_path)
    try:
        query = """
            WITH merchant_totals AS (
                SELECT
                    c.name AS category,
                    t.merchant,
                    COUNT(*) AS txn_count,
                    ROUND(SUM(t.amount), 2) AS total_spend,
                    ROUND(AVG(t.amount), 2) AS avg_ticket,
                    DENSE_RANK() OVER (
                        PARTITION BY c.name
                        ORDER BY SUM(t.amount) DESC
                    ) AS rnk
                FROM transactions t
                JOIN categories c ON c.id = t.category_id
                WHERE t.txn_type = 'DEBIT'
                GROUP BY c.name, t.merchant
            )
            SELECT category, merchant, txn_count, total_spend, avg_ticket, rnk
            FROM merchant_totals
            WHERE rnk <= ?
            ORDER BY category, rnk
        """
        return pd.read_sql_query(query, conn, params=[int(top_n)])
    finally:
        conn.close()


def get_payment_mode_breakdown(db_path: Path | str = DEFAULT_DB_PATH) -> pd.DataFrame:
    conn = get_connection(db_path)
    try:
        return pd.read_sql_query(
            """
            SELECT
                payment_mode,
                COUNT(*) AS txn_count,
                ROUND(SUM(amount), 2) AS total_spend,
                ROUND(AVG(amount), 2) AS avg_amount
            FROM transactions
            WHERE txn_type = 'DEBIT'
            GROUP BY payment_mode
            ORDER BY total_spend DESC
            """,
            conn,
        )
    finally:
        conn.close()


def get_cumulative_spend_by_month(db_path: Path | str = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Running cumulative spend per month using SQL window frame."""
    conn = get_connection(db_path)
    try:
        return pd.read_sql_query(
            """
            SELECT
                txn_date,
                strftime('%Y-%m', txn_date) AS month,
                CAST(strftime('%d', txn_date) AS INTEGER) AS day_of_month,
                merchant,
                amount,
                ROUND(
                    SUM(amount) OVER (
                        PARTITION BY strftime('%Y-%m', txn_date)
                        ORDER BY txn_date, id
                        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                    ),
                    2
                ) AS cumulative_spend
            FROM transactions
            WHERE txn_type = 'DEBIT'
            ORDER BY txn_date, id
            """,
            conn,
        )
    finally:
        conn.close()


def get_weekday_vs_weekend_spend(db_path: Path | str = DEFAULT_DB_PATH) -> pd.DataFrame:
    conn = get_connection(db_path)
    try:
        return pd.read_sql_query(
            """
            SELECT
                CASE strftime('%w', txn_date)
                    WHEN '0' THEN 'Weekend'
                    WHEN '6' THEN 'Weekend'
                    ELSE 'Weekday'
                END AS day_type,
                COUNT(*) AS txn_count,
                ROUND(SUM(amount), 2) AS total_spend,
                ROUND(AVG(amount), 2) AS avg_txn
            FROM transactions
            WHERE txn_type = 'DEBIT'
            GROUP BY day_type
            ORDER BY total_spend DESC
            """,
            conn,
        )
    finally:
        conn.close()


def get_schema_description() -> str:
    """Compact schema description injected into AI NL-to-SQL prompts."""
    return (
        "SQLite Tables & Views:\n"
        "- categories(id, name, kind ['Expense'|'Income'|'Transfer'], monthly_budget, icon)\n"
        "- transactions(id, statement_id, txn_date 'YYYY-MM-DD', raw_description, merchant, "
        "txn_type ['DEBIT'|'CREDIT'], payment_mode, amount, balance, category_id FK->categories.id, "
        "categorization_source ['RULE'|'ML'|'MANUAL'], confidence, is_anomaly [0|1], "
        "anomaly_score, anomaly_reason, is_duplicate [0|1], is_recurring [0|1])\n"
        "- statements(id, filename, bank_name, row_count, inserted_count, skipped_duplicates, date_from, date_to, uploaded_at)\n"
        "- v_monthly_summary(month 'YYYY-MM', total_income, total_expense, net_savings, txn_count, anomaly_count)\n"
        "- v_category_monthly_spend(month 'YYYY-MM', category, monthly_budget, total_spend, txn_count)\n"
    )


def validate_safe_select_sql(sql: str) -> tuple[bool, str]:
    """Validate that a SQL query is a single read-only SELECT/WITH statement."""
    cleaned = sql.strip()
    if not cleaned:
        return False, "Empty SQL query."

    # Strip trailing semicolon only; reject embedded semicolons (stacked queries)
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()
    if ";" in cleaned:
        return False, "Multiple SQL statements are blocked for safety."

    # Strip SQL comments before keyword inspection
    no_comments = re.sub(r"--.*?$|/\*.*?\*/", " ", cleaned, flags=re.MULTILINE | re.DOTALL).strip()
    if not re.match(r"^(SELECT|WITH)\b", no_comments, re.IGNORECASE):
        return False, "Only read-only SELECT or WITH queries are allowed."

    match = FORBIDDEN_SQL_KEYWORDS.search(no_comments)
    if match:
        return False, f"Blocked unsafe SQL keyword: {match.group(0).upper()}"

    return True, cleaned


def execute_safe_query(
    sql: str,
    question: str = "",
    engine_used: str = "LOCAL",
    db_path: Path | str = DEFAULT_DB_PATH,
    log_query: bool = True,
) -> tuple[pd.DataFrame | None, str | None]:
    """Execute a validated SELECT query on a strict read-only SQLite connection."""
    ok, result_or_err = validate_safe_select_sql(sql)
    if not ok:
        if log_query and question:
            _log_query(question, sql, False, 0, engine_used, result_or_err, db_path)
        return None, result_or_err

    safe_sql = result_or_err
    conn = None
    try:
        conn = get_readonly_connection(db_path)
        df = pd.read_sql_query(safe_sql, conn)
        if log_query and question:
            _log_query(question, safe_sql, True, len(df), engine_used, None, db_path)
        return df, None
    except Exception as exc:
        err_msg = str(exc)
        if log_query and question:
            _log_query(question, safe_sql, False, 0, engine_used, err_msg, db_path)
        return None, err_msg
    finally:
        if conn is not None:
            conn.close()


def _log_query(
    question: str,
    sql: str,
    ok: bool,
    row_count: int,
    engine_used: str,
    error_message: str | None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> None:
    conn = get_connection(db_path)
    try:
        conn.execute(
            """
            INSERT INTO query_logs (question, generated_sql, executed_ok, row_count, engine_used, error_message)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (question, sql, 1 if ok else 0, int(row_count), engine_used, error_message),
        )
        conn.commit()
    finally:
        conn.close()


def get_query_logs_df(limit: int = 20, db_path: Path | str = DEFAULT_DB_PATH) -> pd.DataFrame:
    conn = get_connection(db_path)
    try:
        return pd.read_sql_query(
            """
            SELECT id, question, generated_sql, executed_ok, row_count, engine_used, error_message, created_at
            FROM query_logs
            ORDER BY id DESC
            LIMIT ?
            """,
            conn,
            params=[int(limit)],
        )
    finally:
        conn.close()
