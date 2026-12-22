"""Automated tests for RupeeLens (UPI & Bank Statement Smart Analyzer)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.ai_assistant import answer_natural_language_question, generate_sql_local
from src.anomaly import detect_anomalies_and_patterns
from src.categorizer import HybridCategorizer
from src.database import (
    execute_safe_query,
    get_category_budget_status,
    get_cumulative_spend_by_month,
    get_monthly_mom_analytics,
    get_top_merchants_per_category,
    get_transactions_df,
    init_db,
    insert_statement_and_transactions,
    save_transaction_flags,
    validate_safe_select_sql,
)
from src.parser import detect_payment_mode, extract_merchant, parse_statement_file
from src.sample_data import generate_sample_statement


@pytest.fixture()
def temp_env(tmp_path: Path):
    csv_path = tmp_path / "sample.csv"
    db_path = tmp_path / "test.db"
    generate_sample_statement(output_path=csv_path, seed=42, months_back=6)
    init_db(db_path)
    return csv_path, db_path


def test_merchant_and_mode_extraction():
    narration = "UPI/DR/428910231001/SWIGGY/UTIB/swiggy@okaxis/Order Payment"
    assert detect_payment_mode(narration) == "UPI"
    assert extract_merchant(narration) == "Swiggy"
    assert detect_payment_mode("POS/CARD/CROMA ELECTRONICS NEW DELHI IN") == "CARD"
    assert detect_payment_mode("NACH/AUTO-DEBIT/HDFC HOME LOAN EMI-122026") == "AUTO-DEBIT"
    assert detect_payment_mode("ATM WDL/HDFC ATM SECTOR 18/NOIDA") == "ATM"


def test_date_parsing_iso_and_indian():
    from src.parser import _parse_date

    assert _parse_date("2026-07-01").strftime("%Y-%m-%d") == "2026-07-01"
    assert _parse_date("01/07/2026").strftime("%Y-%m-%d") == "2026-07-01"
    assert _parse_date("15-08-2026").strftime("%Y-%m-%d") == "2026-08-15"


def test_parser_and_idempotent_reupload(temp_env):
    csv_path, db_path = temp_env
    parsed = parse_statement_file(csv_path, "sample.csv")
    assert len(parsed) > 150
    assert {"txn_date", "merchant", "txn_type", "amount", "txn_hash"}.issubset(parsed.columns)

    # First insert should save all rows (including the 2 identical Zomato debits!)
    cat = HybridCategorizer()
    cat_df = cat.categorize_dataframe(parsed)
    res1 = insert_statement_and_transactions(cat_df, "sample.csv", db_path=db_path)
    assert res1["inserted"] == len(cat_df)
    assert res1["skipped_duplicates"] == 0

    # Re-uploading exact same file must skip 100% of rows
    res2 = insert_statement_and_transactions(cat_df, "sample.csv", db_path=db_path)
    assert res2["inserted"] == 0
    assert res2["skipped_duplicates"] == len(cat_df)


def test_categorizer_quality_and_direction():
    cat = HybridCategorizer()
    assert cat.metrics["accuracy"] >= 75.0
    assert cat.metrics["macro_f1"] >= 70.0

    c1, src1, _ = cat.predict_one("Swiggy", "UPI/DR/123/SWIGGY/food", "DEBIT")
    assert c1 == "Food & Dining"
    assert src1 == "RULE"

    c2, _, _ = cat.predict_one("Employer Salary", "NEFT CR SALARY NOV", "CREDIT")
    assert c2 == "Salary & Income"

    # Debit containing word "refund" must NOT become Refunds & Cashback
    c3, _, _ = cat.predict_one("Unknown Store", "manual refund reversal debit", "DEBIT")
    assert c3 != "Refunds & Cashback"


def test_end_to_end_sql_anomalies_and_ai(temp_env):
    csv_path, db_path = temp_env
    parsed = parse_statement_file(csv_path, "sample.csv")
    cat_df = HybridCategorizer().categorize_dataframe(parsed)
    insert_statement_and_transactions(cat_df, "sample.csv", db_path=db_path)

    all_txns = get_transactions_df(db_path)
    scored = detect_anomalies_and_patterns(all_txns)
    save_transaction_flags(scored, db_path)

    refreshed = get_transactions_df(db_path)
    # Injected demo anomalies: duplicate Zomato debit, ₹24,999 Croma, ₹4,850 Swiggy, ₹16,500 unknown vendor
    assert int(refreshed["is_duplicate"].sum()) >= 1
    assert int(refreshed["is_anomaly"].sum()) >= 3
    assert int(refreshed["is_recurring"].sum()) >= 10

    # Window function SQL analytics
    mom_df = get_monthly_mom_analytics(db_path)
    assert len(mom_df) == 6
    assert "mom_expense_change_pct" in mom_df.columns

    top_m = get_top_merchants_per_category(top_n=2, db_path=db_path)
    assert not top_m.empty
    assert top_m["rnk"].max() <= 2

    budget_df = get_category_budget_status("All", db_path=db_path)
    assert not budget_df.empty

    cum_df = get_cumulative_spend_by_month(db_path)
    assert not cum_df.empty

    # Offline English & Hinglish NL-to-SQL assistant
    for q in [
        "Last 3 months mein food pe kitna kharch hua?",
        "Show suspicious anomalies",
        "Duplicate debits dikhao",
        "Top 5 merchants",
        "Show recurring subscriptions",
    ]:
        res = answer_natural_language_question(q, api_key="", db_path=db_path)
        assert res["error"] is None, f"Failed for '{q}': {res['error']}"
        assert res["df"] is not None and len(res["df"]) >= 1


def test_sql_read_only_guardrails(temp_env):
    _, db_path = temp_env
    unsafe_queries = [
        "DROP TABLE transactions",
        "DELETE FROM transactions WHERE id = 1",
        "UPDATE transactions SET amount = 1",
        "INSERT INTO categories (name, kind) VALUES ('Hack', 'Expense')",
        "SELECT * FROM transactions; DROP TABLE transactions;",
        "PRAGMA table_info(transactions)",
    ]
    for q in unsafe_queries:
        ok, _ = validate_safe_select_sql(q)
        assert not ok, f"Unsafe SQL was NOT blocked: {q}"
        df, err = execute_safe_query(q, db_path=db_path, log_query=False)
        assert df is None and err is not None

    # Valid SELECT should succeed
    df_ok, err_ok = execute_safe_query(
        "SELECT COUNT(*) AS cnt FROM categories", db_path=db_path, log_query=False
    )
    assert err_ok is None and int(df_ok["cnt"].iloc[0]) >= 10
    sql, _ = generate_sql_local("monthly savings summary")
    assert sql.upper().startswith("SELECT")
