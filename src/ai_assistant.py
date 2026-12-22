"""AI Assistant: Safe NL-to-SQL (English & Hinglish) + Optional Gemini Upgrade + Smart Insights."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd

from src.database import (
    DEFAULT_DB_PATH,
    execute_safe_query,
    get_schema_description,
    validate_safe_select_sql,
)

# Maps English/Hinglish keywords to normalized category names
CATEGORY_HINTS: dict[str, str] = {
    "food": "Food & Dining",
    "khana": "Food & Dining",
    "dining": "Food & Dining",
    "swiggy": "Food & Dining",
    "zomato": "Food & Dining",
    "grocery": "Groceries",
    "groceries": "Groceries",
    "ration": "Groceries",
    "travel": "Travel & Commute",
    "commute": "Travel & Commute",
    "cab": "Travel & Commute",
    "petrol": "Travel & Commute",
    "fuel": "Travel & Commute",
    "shopping": "Shopping",
    "kapde": "Shopping",
    "bill": "Bills & Utilities",
    "bills": "Bills & Utilities",
    "electricity": "Bills & Utilities",
    "bijli": "Bills & Utilities",
    "subscription": "Subscriptions",
    "subscriptions": "Subscriptions",
    "netflix": "Subscriptions",
    "rent": "Rent & Housing",
    "kiraya": "Rent & Housing",
    "health": "Health & Medical",
    "medical": "Health & Medical",
    "medicine": "Health & Medical",
    "dawai": "Health & Medical",
    "education": "Education",
    "course": "Education",
    "padhai": "Education",
    "entertainment": "Entertainment",
    "movie": "Entertainment",
    "film": "Entertainment",
    "emi": "EMI & Finance",
    "sip": "EMI & Finance",
    "loan": "EMI & Finance",
    "salary": "Salary & Income",
    "income": "Salary & Income",
    "kamai": "Salary & Income",
    "cashback": "Refunds & Cashback",
    "refund": "Refunds & Cashback",
    "transfer": "Transfers & Others",
}


def _extract_limit(q: str, default: int = 5) -> int:
    m = re.search(r"\btop\s+(\d{1,2})\b|\b(\d{1,2})\s+highest\b|\blast\s+(\d{1,2})\b", q)
    if m:
        num = next(g for g in m.groups() if g is not None)
        return max(1, min(int(num), 50))
    return default


def _extract_month_window(q: str) -> int | None:
    m = re.search(r"(?:last|pichle|past)\s+(\d{1,2})\s*(?:month|months|mahine|mahino)", q)
    if m:
        return max(1, min(int(m.group(1)), 24))
    return None


def _detect_category(q: str) -> str | None:
    for kw, cat in CATEGORY_HINTS.items():
        if re.search(rf"\b{re.escape(kw)}\b", q):
            return cat
    return None


def generate_sql_local(question: str) -> tuple[str, str]:
    """Smart offline NL-to-SQL translator supporting English & Hinglish questions."""
    q = question.strip().lower()
    cat = _detect_category(q)
    limit = _extract_limit(q, default=5)
    n_months = _extract_month_window(q)

    # Check if user explicitly asks about a specific merchant
    merchant_match = None
    for brand in ("swiggy", "zomato", "blinkit", "zepto", "amazon", "flipkart", "myntra", "uber", "ola", "rapido", "netflix", "spotify", "airtel", "jio"):
        if re.search(rf"\b{brand}\b", q):
            merchant_match = brand.title()
            break

    month_clause = ""
    if n_months:
        month_clause = (
            f"AND strftime('%Y-%m', t.txn_date) IN ("
            f"SELECT DISTINCT strftime('%Y-%m', txn_date) FROM transactions "
            f"ORDER BY strftime('%Y-%m', txn_date) DESC LIMIT {n_months})"
        )

    # 1. Anomaly / suspicious / fraud queries
    if any(k in q for k in ("anomal", "suspicious", "fraud", "unusual", "alert", "flag", "shak")):
        sql = (
            "SELECT t.txn_date, t.merchant, c.name AS category, t.amount, "
            "t.anomaly_score, t.anomaly_reason "
            "FROM transactions t JOIN categories c ON c.id = t.category_id "
            f"WHERE t.is_anomaly = 1 {month_clause} "
            "ORDER BY t.anomaly_score DESC, t.amount DESC"
        )
        return sql, "Showing flagged anomalies ordered by risk score and amount."

    # 2. Duplicate transactions
    if any(k in q for k in ("duplicate", "double", "twice", "do baar")):
        sql = (
            "SELECT t.txn_date, t.merchant, t.amount, t.raw_description, t.anomaly_reason "
            "FROM transactions t "
            f"WHERE t.is_duplicate = 1 {month_clause} "
            "ORDER BY t.txn_date DESC, t.amount DESC"
        )
        return sql, "Showing potential duplicate charges detected within a 2-day window."

    # 3. Recurring / subscriptions
    if any(k in q for k in ("recurring", "subscription", "auto-debit", "autopay", "monthly bill", "repeat")):
        sql = (
            "SELECT t.merchant, c.name AS category, COUNT(*) AS payments, "
            "ROUND(AVG(t.amount), 2) AS avg_monthly_amt, ROUND(SUM(t.amount), 2) AS total_paid "
            "FROM transactions t JOIN categories c ON c.id = t.category_id "
            f"WHERE t.is_recurring = 1 AND t.txn_type = 'DEBIT' {month_clause} "
            "GROUP BY t.merchant, c.name ORDER BY total_paid DESC"
        )
        return sql, "Listing detected recurring payments and subscriptions."

    # 4. Specific merchant spend
    if merchant_match:
        sql = (
            "SELECT strftime('%Y-%m', t.txn_date) AS month, COUNT(*) AS orders, "
            "ROUND(SUM(t.amount), 2) AS total_spent, ROUND(AVG(t.amount), 2) AS avg_order "
            "FROM transactions t "
            f"WHERE t.txn_type = 'DEBIT' AND LOWER(t.merchant) LIKE '%{merchant_match.lower()}%' "
            f"{month_clause} "
            "GROUP BY month ORDER BY month DESC"
        )
        return sql, f"Monthly spending summary for {merchant_match}."

    # 5. Category-specific spend / breakdown
    if cat:
        if "month" in q or "mahin" in q or n_months:
            sql = (
                "SELECT strftime('%Y-%m', t.txn_date) AS month, COUNT(*) AS txn_count, "
                "ROUND(SUM(t.amount), 2) AS total_spent, ROUND(AVG(t.amount), 2) AS avg_txn "
                "FROM transactions t JOIN categories c ON c.id = t.category_id "
                f"WHERE c.name = '{cat}' "
                f"{'AND t.txn_type = \"CREDIT\"' if cat in ('Salary & Income', 'Refunds & Cashback') else 'AND t.txn_type = \"DEBIT\"'} "
                f"{month_clause} "
                "GROUP BY month ORDER BY month DESC"
            )
            return sql, f"Month-wise breakdown for {cat}."
        sql = (
            "SELECT c.name AS category, COUNT(*) AS txn_count, "
            "ROUND(SUM(t.amount), 2) AS total_amount, ROUND(AVG(t.amount), 2) AS avg_amount, "
            "ROUND(MAX(t.amount), 2) AS max_txn "
            "FROM transactions t JOIN categories c ON c.id = t.category_id "
            f"WHERE c.name = '{cat}' "
            f"{'AND t.txn_type = \"CREDIT\"' if cat in ('Salary & Income', 'Refunds & Cashback') else 'AND t.txn_type = \"DEBIT\"'} "
            "GROUP BY c.name"
        )
        return sql, f"Total summary for {cat}."

    # 6. Top merchants
    if "merchant" in q or ("top" in q and "transaction" not in q and "categor" not in q):
        sql = (
            "SELECT t.merchant, c.name AS category, COUNT(*) AS txn_count, "
            "ROUND(SUM(t.amount), 2) AS total_spent "
            "FROM transactions t JOIN categories c ON c.id = t.category_id "
            f"WHERE t.txn_type = 'DEBIT' {month_clause} "
            f"GROUP BY t.merchant, c.name ORDER BY total_spent DESC LIMIT {limit}"
        )
        return sql, f"Top {limit} merchants by total spend."

    # 7. Biggest / highest transactions
    if any(k in q for k in ("biggest", "highest", "largest", "expensive", "bada", "sabse zyada")):
        sql = (
            "SELECT t.txn_date, t.merchant, c.name AS category, t.payment_mode, t.amount "
            "FROM transactions t JOIN categories c ON c.id = t.category_id "
            f"WHERE t.txn_type = 'DEBIT' {month_clause} "
            f"ORDER BY t.amount DESC LIMIT {limit}"
        )
        return sql, f"Top {limit} largest single debit transactions."

    # 8. Monthly summary / savings / income vs expense
    if any(k in q for k in ("monthly", "savings", "bachat", "income", "summary", "trend", "compare")):
        sql = (
            "SELECT month, total_income, total_expense, net_savings, "
            "ROUND(CASE WHEN total_income > 0 THEN net_savings * 100.0 / total_income ELSE 0 END, 1) AS savings_rate_pct, "
            "txn_count "
            "FROM v_monthly_summary ORDER BY month DESC"
        )
        return sql, "Monthly income, expenses, net savings, and savings rate."

    # 9. Payment mode breakdown
    if any(k in q for k in ("upi", "card", "atm", "neft", "imps", "mode", "method")):
        sql = (
            "SELECT payment_mode, COUNT(*) AS txn_count, "
            "ROUND(SUM(amount), 2) AS total_spent, ROUND(AVG(amount), 2) AS avg_amount "
            "FROM transactions WHERE txn_type = 'DEBIT' "
            "GROUP BY payment_mode ORDER BY total_spent DESC"
        )
        return sql, "Spending breakdown by payment mode (UPI, Card, Auto-Debit, etc.)."

    # 10. Weekend vs Weekday
    if any(k in q for k in ("weekend", "weekday", "saturday", "sunday")):
        sql = (
            "SELECT CASE strftime('%w', txn_date) WHEN '0' THEN 'Weekend' WHEN '6' THEN 'Weekend' ELSE 'Weekday' END AS day_type, "
            "COUNT(*) AS txn_count, ROUND(SUM(amount), 2) AS total_spent, ROUND(AVG(amount), 2) AS avg_txn "
            "FROM transactions WHERE txn_type = 'DEBIT' GROUP BY day_type ORDER BY total_spent DESC"
        )
        return sql, "Comparing weekday vs weekend spending habits."

    # 11. Budget vs actual
    if any(k in q for k in ("budget", "over", "limit", "exceed")):
        sql = (
            "SELECT c.name AS category, c.monthly_budget, "
            "ROUND(COALESCE(SUM(t.amount), 0) / MAX((SELECT COUNT(DISTINCT strftime('%Y-%m', txn_date)) FROM transactions), 1), 2) AS avg_monthly_spend "
            "FROM categories c LEFT JOIN transactions t ON t.category_id = c.id AND t.txn_type = 'DEBIT' "
            "WHERE c.kind = 'Expense' GROUP BY c.id, c.name, c.monthly_budget "
            "ORDER BY avg_monthly_spend DESC"
        )
        return sql, "Comparing configured monthly budget vs actual average monthly spend."

    # Default: category-wise spend breakdown
    sql = (
        "SELECT c.name AS category, COUNT(*) AS txn_count, "
        "ROUND(SUM(t.amount), 2) AS total_spent, ROUND(AVG(t.amount), 2) AS avg_txn "
        "FROM transactions t JOIN categories c ON c.id = t.category_id "
        f"WHERE t.txn_type = 'DEBIT' {month_clause} "
        "GROUP BY c.name ORDER BY total_spent DESC"
    )
    return sql, "Category-wise spending breakdown (add a keyword like 'Swiggy', 'anomalies', 'monthly', or 'top merchants' for targeted SQL)."


def _call_gemini(prompt: str, api_key: str, model: str = "gemini-2.0-flash") -> str:
    """Lightweight REST call to Gemini API using stdlib urllib (zero extra deps)."""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.1, "maxOutputTokens": 600},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    candidates = body.get("candidates", [])
    if not candidates:
        raise RuntimeError("Gemini returned no candidates.")
    parts = candidates[0].get("content", {}).get("parts", [])
    return "".join(p.get("text", "") for p in parts).strip()


def _extract_sql_from_text(text: str) -> str:
    code_match = re.search(r"```(?:sql)?\s*(.*?)\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if code_match:
        return code_match.group(1).strip()
    return text.strip()


def answer_natural_language_question(
    question: str,
    api_key: str | None = None,
    db_path: Path | str = DEFAULT_DB_PATH,
    model: str | None = None,
) -> dict[str, Any]:
    """Translate a natural language question to safe SQL, execute read-only, and return results."""
    key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()
    model_name = model or os.getenv("GEMINI_MODEL") or "gemini-2.0-flash"

    engine_used = "LOCAL"
    explanation = ""
    sql = ""

    if key:
        prompt = (
            "You are an expert SQLite analyst. Convert the user's question (English or Hinglish) "
            "into ONE safe, read-only SQLite SELECT or WITH query.\n"
            f"{get_schema_description()}\n"
            "Rules:\n"
            "- Output ONLY the SQL query inside a ```sql ... ``` block.\n"
            "- Never use INSERT, UPDATE, DELETE, DROP, ALTER, PRAGMA.\n"
            "- Use ROUND(..., 2) for currency values.\n"
            "- Always join transactions.category_id = categories.id when category name is needed.\n"
            f"Question: {question}"
        )
        try:
            raw = _call_gemini(prompt, key, model_name)
            candidate_sql = _extract_sql_from_text(raw)
            ok, _ = validate_safe_select_sql(candidate_sql)
            if ok:
                sql = candidate_sql
                engine_used = f"GEMINI ({model_name})"
                explanation = "Generated by Gemini AI and validated through read-only SQL guardrails."
            else:
                raise ValueError("Unsafe SQL blocked from Gemini output.")
        except (urllib.error.URLError, TimeoutError, RuntimeError, ValueError) as exc:
            # Graceful fallback to offline SQL engine
            sql, local_expl = generate_sql_local(question)
            engine_used = "LOCAL (fallback)"
            explanation = f"{local_expl} (Gemini unavailable: {exc})"
    else:
        sql, explanation = generate_sql_local(question)

    df, err = execute_safe_query(sql, question=question, engine_used=engine_used, db_path=db_path)

    # One self-correction retry if Gemini SQL failed at runtime
    if err and engine_used.startswith("GEMINI") and key:
        fix_prompt = (
            f"The previous SQLite query failed with error: {err}\n"
            f"Schema:\n{get_schema_description()}\n"
            f"Original question: {question}\n"
            f"Broken SQL: {sql}\n"
            "Fix it and output ONLY one valid SELECT query inside ```sql ... ```."
        )
        try:
            repaired_sql = _extract_sql_from_text(_call_gemini(fix_prompt, key, model_name))
            df2, err2 = execute_safe_query(
                repaired_sql,
                question=f"[RETRY] {question}",
                engine_used=f"{engine_used} RETRY",
                db_path=db_path,
            )
            if not err2:
                sql, df, err = repaired_sql, df2, None
                explanation = "Auto-corrected SQL after initial runtime error (self-healing retry)."
        except Exception:
            pass

    return {
        "question": question,
        "sql": sql,
        "explanation": explanation,
        "engine_used": engine_used,
        "df": df,
        "error": err,
    }


def generate_financial_insights(
    mom_df: pd.DataFrame,
    budget_df: pd.DataFrame,
    txns_df: pd.DataFrame,
) -> list[dict[str, str]]:
    """Generate crisp, data-backed financial insights (works 100% offline)."""
    insights: list[dict[str, str]] = []
    if txns_df.empty:
        return insights

    # 1. Savings rate check
    if not mom_df.empty:
        avg_savings_rate = float(mom_df["savings_rate_pct"].mean())
        if avg_savings_rate >= 30:
            insights.append(
                {
                    "type": "success",
                    "title": f"Strong Savings Rate ({avg_savings_rate:.1f}%)",
                    "detail": "You consistently save above the 20% benchmark. Consider moving surplus into SIP/FD.",
                }
            )
        elif avg_savings_rate >= 15:
            insights.append(
                {
                    "type": "info",
                    "title": f"Moderate Savings Rate ({avg_savings_rate:.1f}%)",
                    "detail": "Good baseline. Trimming top discretionary spends could push you past 30%.",
                }
            )
        else:
            insights.append(
                {
                    "type": "warning",
                    "title": f"Low Savings Rate ({avg_savings_rate:.1f}%)",
                    "detail": "Expenses consume most of your income. Review over-budget categories below.",
                }
            )

        # Latest MoM spike
        last_row = mom_df.iloc[-1]
        mom_chg = last_row.get("mom_expense_change_pct")
        if pd.notna(mom_chg) and float(mom_chg) > 15:
            insights.append(
                {
                    "type": "warning",
                    "title": f"Expense Spike in {last_row['month']} (+{float(mom_chg):.1f}% MoM)",
                    "detail": f"Monthly spending jumped to ₹{float(last_row['total_expense']):,.0f}. Check anomalies tab for one-off spikes.",
                }
            )

    # 2. Over-budget categories
    if not budget_df.empty:
        over = budget_df[budget_df["utilization_pct"] > 100]
        for _, r in over.head(2).iterrows():
            excess = float(r["actual_spend"]) - float(r["budget"])
            insights.append(
                {
                    "type": "warning",
                    "title": f"{r['category']} Over Budget by ₹{excess:,.0f}",
                    "detail": f"Spent ₹{float(r['actual_spend']):,.0f} vs ₹{float(r['budget']):,.0f} budget ({float(r['utilization_pct']):.0f}% used).",
                }
            )

    # 3. Recurring subscription load
    rec_debits = txns_df[(txns_df["is_recurring"] == 1) & (txns_df["txn_type"] == "DEBIT")]
    if not rec_debits.empty:
        n_months = max(1, int(txns_df["month"].nunique()))
        monthly_rec = float(rec_debits["amount"].sum()) / n_months
        n_merch = int(rec_debits["merchant"].nunique())
        insights.append(
            {
                "type": "info",
                "title": f"₹{monthly_rec:,.0f}/month in Recurring Payments",
                "detail": f"Detected {n_merch} recurring merchants (rent, EMI, bills, subscriptions) = ₹{monthly_rec * 12:,.0f}/year.",
            }
        )

    # 4. Duplicate & anomaly alerts
    n_dup = int(txns_df["is_duplicate"].sum())
    n_anom = int(txns_df["is_anomaly"].sum())
    if n_dup > 0:
        dup_amt = float(txns_df.loc[txns_df["is_duplicate"] == 1, "amount"].sum())
        insights.append(
            {
                "type": "error",
                "title": f"{n_dup} Possible Duplicate Debit(s) (₹{dup_amt:,.0f})",
                "detail": "Same merchant and exact amount charged within 2 days. Verify in Alerts tab for a bank refund.",
            }
        )
    elif n_anom > 0:
        insights.append(
            {
                "type": "warning",
                "title": f"{n_anom} Unusual Transaction(s) Flagged",
                "detail": "Isolation Forest & z-score checks spotted outlier amounts. Review them in the Alerts tab.",
            }
        )

    # 5. Top food delivery spend insight
    food = txns_df[
        (txns_df["category"] == "Food & Dining") & (txns_df["txn_type"] == "DEBIT")
    ]
    if not food.empty:
        n_months = max(1, int(txns_df["month"].nunique()))
        monthly_food = float(food["amount"].sum()) / n_months
        insights.append(
            {
                "type": "info",
                "title": f"Dining Avg: ₹{monthly_food:,.0f}/month ({len(food)} orders)",
                "detail": f"Average ticket size is ₹{float(food['amount'].mean()):,.0f}. Cutting 2 orders/week could save ~₹{monthly_food * 0.25:,.0f}/month.",
            }
        )

    return insights
