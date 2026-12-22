"""RupeeLens - UPI & Bank Statement Smart Analyzer (Streamlit Dashboard)."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

from src.ai_assistant import answer_natural_language_question, generate_financial_insights
from src.anomaly import detect_anomalies_and_patterns
from src.categorizer import get_categorizer
from src.database import (
    DEFAULT_DB_PATH,
    clear_all_data,
    get_available_months,
    get_categories_df,
    get_category_budget_status,
    get_cumulative_spend_by_month,
    get_monthly_mom_analytics,
    get_payment_mode_breakdown,
    get_query_logs_df,
    get_statements_df,
    get_top_merchants_per_category,
    get_transactions_df,
    get_weekday_vs_weekend_spend,
    init_db,
    insert_statement_and_transactions,
    save_transaction_flags,
    update_category_budgets,
    update_transaction_category,
)
from src.parser import parse_statement_file
from src.sample_data import SAMPLE_CSV_PATH, generate_sample_statement

load_dotenv()

st.set_page_config(
    page_title="RupeeLens | UPI & Bank Statement Smart Analyzer",
    page_icon="💸",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle polished CSS
st.markdown(
    """
    <style>
        .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
        div[data-testid="stMetric"] {
            background: rgba(128, 128, 128, 0.08);
            border: 1px solid rgba(128, 128, 128, 0.18);
            border-radius: 12px;
            padding: 12px 16px;
        }
        .insight-card {
            border-radius: 10px;
            padding: 10px 14px;
            margin-bottom: 8px;
            border-left: 4px solid #3b82f6;
            background: rgba(59, 130, 246, 0.08);
        }
        .insight-success { border-left-color: #10b981; background: rgba(16, 185, 129, 0.09); }
        .insight-warning { border-left-color: #f59e0b; background: rgba(245, 158, 11, 0.10); }
        .insight-error   { border-left-color: #ef4444; background: rgba(239, 68, 68, 0.10); }
    </style>
    """,
    unsafe_allow_html=True,
)


def ingest_statement(file_obj, filename: str, bank_name: str = "UPI / Bank CSV") -> dict:
    """Parse -> Categorize (Rules+ML) -> Insert into SQLite -> Re-score anomalies globally."""
    parsed_df = parse_statement_file(file_obj, filename=filename)
    categorizer = get_categorizer()
    cat_df = categorizer.categorize_dataframe(parsed_df)

    # Pre-populate flags so insert succeeds cleanly
    for col, default in [
        ("is_anomaly", 0),
        ("anomaly_score", 0.0),
        ("anomaly_reason", None),
        ("is_duplicate", 0),
        ("is_recurring", 0),
    ]:
        if col not in cat_df.columns:
            cat_df[col] = default

    summary = insert_statement_and_transactions(
        cat_df, filename=filename, bank_name=bank_name, db_path=DEFAULT_DB_PATH
    )

    # Run anomaly, duplicate & recurring detection across the full ledger in SQLite
    all_txns = get_transactions_df(DEFAULT_DB_PATH)
    if not all_txns.empty:
        scored = detect_anomalies_and_patterns(all_txns)
        save_transaction_flags(scored, db_path=DEFAULT_DB_PATH)

    return summary


def format_inr(value: float) -> str:
    return f"₹{value:,.0f}"


def ensure_sample_loaded_once() -> None:
    """Initialize DB and generate sample CSV on disk (auto-load if DB is empty)."""
    init_db(DEFAULT_DB_PATH)
    if not SAMPLE_CSV_PATH.exists():
        generate_sample_statement(SAMPLE_CSV_PATH)


def render_sidebar(categorizer) -> tuple[str, str]:
    with st.sidebar:
        st.markdown("## 💸 RupeeLens")
        st.caption("UPI & Bank Statement Smart Analyzer · Python + SQL + AI")
        st.divider()

        st.markdown("### 1. Import Statement")
        uploaded = st.file_uploader(
            "Upload Bank / UPI CSV or Excel",
            type=["csv", "xlsx", "xls"],
            help="Supports Date, Narration/Description, Withdrawal/Debit, Deposit/Credit, or Amount columns.",
        )
        if uploaded is not None:
            if st.button("Process & Save to SQL DB", type="primary", use_container_width=True):
                try:
                    with st.spinner("Parsing, categorizing with ML & detecting anomalies..."):
                        res = ingest_statement(uploaded, uploaded.name, bank_name="Uploaded Statement")
                    st.success(
                        f"Imported **{res['inserted']}** new txns "
                        f"({res['skipped_duplicates']} duplicates skipped)."
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Import failed: {exc}")

        if st.button("Load 6-Month Demo Data", use_container_width=True):
            try:
                if not SAMPLE_CSV_PATH.exists():
                    generate_sample_statement(SAMPLE_CSV_PATH)
                with st.spinner("Loading realistic Indian UPI sample statement..."):
                    res = ingest_statement(SAMPLE_CSV_PATH, "sample_statement.csv", bank_name="Demo HDFC/UPI")
                if res["inserted"] > 0:
                    st.success(f"Loaded **{res['inserted']}** sample transactions!")
                else:
                    st.info("Demo data is already loaded (duplicates skipped safely).")
                st.rerun()
            except Exception as exc:
                st.error(f"Demo load failed: {exc}")

        st.divider()
        st.markdown("### 2. Filters")
        months = get_available_months(DEFAULT_DB_PATH)
        selected_month = st.selectbox("Month", ["All"] + months, index=0)

        st.divider()
        st.markdown("### 3. AI Settings (Optional)")
        env_key = os.getenv("GEMINI_API_KEY", "")
        api_key = st.text_input(
            "Gemini API Key",
            value=env_key,
            type="password",
            help="Optional! Leave blank to use the built-in offline NL-to-SQL engine.",
        )
        if api_key.strip():
            st.caption("🟢 Mode: Gemini AI + SQL Guardrails")
        else:
            st.caption("🔵 Mode: Offline Local NL-to-SQL Engine")

        st.divider()
        st.markdown("### 📊 ML Categorizer Health")
        m = categorizer.metrics
        c1, c2 = st.columns(2)
        c1.metric("Accuracy", f"{m['accuracy']}%")
        c2.metric("Macro F1", f"{m['macro_f1']}%")
        st.caption(
            f"TF-IDF + Logistic Regression · {m['num_classes']} classes · "
            f"{m['train_samples']} labeled samples (25% hold-out test)"
        )

        st.divider()
        if st.button("Reset Database", use_container_width=True):
            clear_all_data(DEFAULT_DB_PATH)
            st.toast("Database cleared.")
            st.rerun()

    return selected_month, api_key.strip()


def render_overview_tab(txns_df: pd.DataFrame, all_txns_df: pd.DataFrame, selected_month: str) -> None:
    mom_df = get_monthly_mom_analytics(DEFAULT_DB_PATH)
    budget_df = get_category_budget_status(selected_month, DEFAULT_DB_PATH)

    income = float(txns_df.loc[txns_df["txn_type"] == "CREDIT", "amount"].sum())
    expense = float(txns_df.loc[txns_df["txn_type"] == "DEBIT", "amount"].sum())
    savings = income - expense
    savings_rate = (savings / income * 100.0) if income > 0 else 0.0
    anomalies = int(txns_df["is_anomaly"].sum())
    duplicates = int(txns_df["is_duplicate"].sum())

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Income", format_inr(income))
    k2.metric("Total Expenses", format_inr(expense))
    k3.metric("Net Savings", format_inr(savings))
    k4.metric("Savings Rate", f"{savings_rate:.1f}%")
    k5.metric("Alerts / Duplicates", f"{anomalies} / {duplicates}")

    st.markdown("")
    col_left, col_right = st.columns([1.35, 1])

    with col_left:
        st.subheader("Monthly Cashflow (Income vs Expense)")
        if not mom_df.empty:
            fig = go.Figure()
            fig.add_bar(name="Income", x=mom_df["month"], y=mom_df["total_income"], marker_color="#10b981")
            fig.add_bar(name="Expense", x=mom_df["month"], y=mom_df["total_expense"], marker_color="#ef4444")
            fig.add_scatter(
                name="Net Savings",
                x=mom_df["month"],
                y=mom_df["net_savings"],
                mode="lines+markers",
                line=dict(color="#3b82f6", width=3),
            )
            fig.update_layout(
                barmode="group",
                height=340,
                margin=dict(l=10, r=10, t=20, b=10),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                yaxis_title="Amount (₹)",
            )
            st.plotly_chart(fig, use_container_width=True)

    with col_right:
        st.subheader("Spend by Category")
        debits = txns_df[txns_df["txn_type"] == "DEBIT"]
        if not debits.empty:
            cat_sum = debits.groupby("category", as_index=False)["amount"].sum().sort_values("amount", ascending=False)
            fig_pie = px.pie(
                cat_sum,
                values="amount",
                names="category",
                hole=0.48,
                color_discrete_sequence=px.colors.qualitative.Set2,
            )
            fig_pie.update_traces(textposition="inside", textinfo="percent+label")
            fig_pie.update_layout(height=340, margin=dict(l=10, r=10, t=20, b=10), showlegend=False)
            st.plotly_chart(fig_pie, use_container_width=True)

    st.subheader("💡 Smart Insights")
    insights = generate_financial_insights(mom_df, budget_df, all_txns_df)
    if insights:
        ic_cols = st.columns(2)
        for idx, ins in enumerate(insights):
            cls = f"insight-card insight-{ins['type']}"
            with ic_cols[idx % 2]:
                st.markdown(
                    f"<div class='{cls}'><strong>{ins['title']}</strong><br>"
                    f"<span style='font-size:0.9rem; opacity:0.9;'>{ins['detail']}</span></div>",
                    unsafe_allow_html=True,
                )

    c_cum, c_wk = st.columns([1.35, 1])
    with c_cum:
        st.subheader("Cumulative Monthly Spend Pace (SQL Window Function)")
        cum_df = get_cumulative_spend_by_month(DEFAULT_DB_PATH)
        if not cum_df.empty:
            # Show up to latest 4 months for readability
            recent_months = sorted(cum_df["month"].unique())[-4:]
            cum_recent = cum_df[cum_df["month"].isin(recent_months)]
            fig_cum = px.line(
                cum_recent,
                x="day_of_month",
                y="cumulative_spend",
                color="month",
                markers=False,
                labels={"day_of_month": "Day of Month", "cumulative_spend": "Cumulative Spend (₹)"},
            )
            fig_cum.update_layout(height=300, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig_cum, use_container_width=True)

    with c_wk:
        st.subheader("Weekday vs Weekend Spend")
        wk_df = get_weekday_vs_weekend_spend(DEFAULT_DB_PATH)
        if not wk_df.empty:
            fig_wk = px.bar(
                wk_df,
                x="day_type",
                y="avg_txn",
                text="txn_count",
                color="day_type",
                labels={"day_type": "", "avg_txn": "Avg Transaction (₹)"},
                color_discrete_map={"Weekday": "#6366f1", "Weekend": "#f97316"},
            )
            fig_wk.update_traces(texttemplate="%{text} txns", textposition="outside")
            fig_wk.update_layout(height=300, margin=dict(l=10, r=10, t=20, b=10), showlegend=False)
            st.plotly_chart(fig_wk, use_container_width=True)


def render_budget_sql_tab(selected_month: str) -> None:
    st.subheader(f"Budget vs Actual ({'All Months Combined' if selected_month == 'All' else selected_month})")
    budget_df = get_category_budget_status(selected_month, DEFAULT_DB_PATH)

    if not budget_df.empty:
        fig_b = go.Figure()
        fig_b.add_bar(name="Budget", x=budget_df["category"], y=budget_df["budget"], marker_color="#94a3b8")
        fig_b.add_bar(name="Actual Spend", x=budget_df["category"], y=budget_df["actual_spend"], marker_color="#ef4444")
        fig_b.update_layout(
            barmode="group",
            height=340,
            margin=dict(l=10, r=10, t=20, b=10),
            xaxis_tickangle=-25,
            yaxis_title="Amount (₹)",
        )
        st.plotly_chart(fig_b, use_container_width=True)

        st.dataframe(
            budget_df[["icon", "category", "budget", "actual_spend", "txn_count", "utilization_pct"]],
            use_container_width=True,
            hide_index=True,
            column_config={
                "budget": st.column_config.NumberColumn("Budget (₹)", format="₹%.0f"),
                "actual_spend": st.column_config.NumberColumn("Actual (₹)", format="₹%.0f"),
                "utilization_pct": st.column_config.ProgressColumn(
                    "Used %", min_value=0, max_value=150, format="%.1f%%"
                ),
            },
        )

    with st.expander("✏️ Edit Monthly Category Budgets (Saved to SQLite)"):
        cats = get_categories_df(DEFAULT_DB_PATH)
        exp_cats = cats[cats["kind"] == "Expense"]
        new_budgets: dict[str, float] = {}
        cols = st.columns(3)
        for idx, row in enumerate(exp_cats.to_dict(orient="records")):
            with cols[idx % 3]:
                new_budgets[row["name"]] = st.number_input(
                    f"{row['icon']} {row['name']}",
                    min_value=0.0,
                    value=float(row["monthly_budget"]),
                    step=500.0,
                    key=f"budget_{row['name']}",
                )
        if st.button("Save Budgets", type="primary"):
            update_category_budgets(new_budgets, DEFAULT_DB_PATH)
            st.success("Monthly budgets updated in database!")
            st.rerun()

    st.divider()
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Month-over-Month Growth (`LAG()` Window Query)")
        mom_df = get_monthly_mom_analytics(DEFAULT_DB_PATH)
        st.dataframe(mom_df, use_container_width=True, hide_index=True)

    with c2:
        st.subheader("Payment Mode Split")
        pm_df = get_payment_mode_breakdown(DEFAULT_DB_PATH)
        if not pm_df.empty:
            fig_pm = px.bar(
                pm_df,
                x="payment_mode",
                y="total_spend",
                color="payment_mode",
                text="txn_count",
                labels={"payment_mode": "Mode", "total_spend": "Total Spend (₹)"},
            )
            fig_pm.update_traces(texttemplate="%{text} txns", textposition="outside")
            fig_pm.update_layout(height=280, margin=dict(l=10, r=10, t=20, b=10), showlegend=False)
            st.plotly_chart(fig_pm, use_container_width=True)

    st.subheader("Top 2 Merchants per Category (`DENSE_RANK()` Window Query)")
    top_m = get_top_merchants_per_category(top_n=2, db_path=DEFAULT_DB_PATH)
    st.dataframe(top_m, use_container_width=True, hide_index=True)


def render_alerts_tab(txns_df: pd.DataFrame) -> None:
    anom_df = txns_df[txns_df["is_anomaly"] == 1].sort_values(["anomaly_score", "amount"], ascending=False)
    dup_df = txns_df[txns_df["is_duplicate"] == 1]
    rec_df = txns_df[(txns_df["is_recurring"] == 1) & (txns_df["txn_type"] == "DEBIT")]

    c1, c2, c3 = st.columns(3)
    c1.metric("Flagged Anomalies", len(anom_df))
    c2.metric("Duplicate Debits", len(dup_df))
    n_months = max(1, int(txns_df["month"].nunique()))
    est_annual_rec = (float(rec_df["amount"].sum()) / n_months * 12) if not rec_df.empty else 0.0
    c3.metric("Est. Annual Recurring Load", format_inr(est_annual_rec))

    st.subheader("🚨 Suspicious & Unusual Transactions (Isolation Forest + Z-Score)")
    if anom_df.empty:
        st.success("No unusual transactions detected for this filter.")
    else:
        st.dataframe(
            anom_df[["txn_date", "merchant", "category", "payment_mode", "amount", "anomaly_score", "anomaly_reason"]],
            use_container_width=True,
            hide_index=True,
            column_config={
                "amount": st.column_config.NumberColumn("Amount (₹)", format="₹%.2f"),
                "anomaly_score": st.column_config.ProgressColumn("Risk Score", min_value=0.0, max_value=1.0, format="%.2f"),
            },
        )

    st.subheader("⚠️ Potential Duplicate Charges (Same Merchant + Amount within 2 Days)")
    if dup_df.empty:
        st.info("No duplicate charges found.")
    else:
        st.dataframe(
            dup_df[["txn_date", "merchant", "amount", "raw_description", "anomaly_reason"]],
            use_container_width=True,
            hide_index=True,
        )

    st.subheader("🔁 Detected Recurring Subscriptions & Fixed Bills")
    if rec_df.empty:
        st.info("Upload at least 3 months of statements to detect recurring monthly charges.")
    else:
        rec_summary = (
            rec_df.groupby(["merchant", "category"], as_index=False)
            .agg(
                payments=("id", "count"),
                avg_monthly_amt=("amount", "mean"),
                total_paid=("amount", "sum"),
            )
            .sort_values("total_paid", ascending=False)
        )
        rec_summary["est_annual_cost"] = (rec_summary["avg_monthly_amt"] * 12).round(2)
        st.dataframe(
            rec_summary,
            use_container_width=True,
            hide_index=True,
            column_config={
                "avg_monthly_amt": st.column_config.NumberColumn("Avg Monthly (₹)", format="₹%.2f"),
                "total_paid": st.column_config.NumberColumn("Total Paid (₹)", format="₹%.2f"),
                "est_annual_cost": st.column_config.NumberColumn("Est. Yearly (₹)", format="₹%.0f"),
            },
        )


def render_ai_sql_tab(api_key: str) -> None:
    st.subheader("🤖 Ask Your Bank Statement (Safe NL-to-SQL)")
    st.caption(
        "Type in **English or Hinglish**. Queries are validated and executed on a **strict read-only SQLite URI (`mode=ro`)** — "
        "DROP/DELETE/UPDATE statements are blocked."
    )

    sample_questions = [
        "Last 3 months mein food pe kitna kharch hua?",
        "Show suspicious anomalies",
        "Top 5 merchants",
        "Duplicate debits dikhao",
        "Show recurring subscriptions",
        "Monthly savings summary",
        "Biggest 5 transactions",
        "Weekend vs weekday spend",
    ]
    st.markdown("**Quick Prompts:**")
    q_cols = st.columns(4)
    if "ai_question" not in st.session_state:
        st.session_state["ai_question"] = sample_questions[0]

    for i, sq in enumerate(sample_questions):
        with q_cols[i % 4]:
            if st.button(sq, key=f"qp_{i}", use_container_width=True):
                st.session_state["ai_question"] = sq

    question = st.text_input("Your Question", value=st.session_state["ai_question"])
    run_btn = st.button("Ask AI & Run SQL", type="primary")

    if run_btn and question.strip():
        with st.spinner("Generating safe SQL and querying SQLite..."):
            result = answer_natural_language_question(
                question.strip(),
                api_key=api_key,
                db_path=DEFAULT_DB_PATH,
            )
        st.session_state["last_ai_result"] = result

    res = st.session_state.get("last_ai_result")
    if res:
        st.markdown(f"**Engine:** `{res['engine_used']}` — {res['explanation']}")
        st.code(res["sql"], language="sql")

        if res["error"]:
            st.error(f"Query Error / Guardrail: {res['error']}")
        elif res["df"] is not None:
            df_res = res["df"]
            st.success(f"Returned **{len(df_res)}** rows safely.")
            st.dataframe(df_res, use_container_width=True, hide_index=True)

            # Auto-chart if result has 1 label column + 1+ numeric columns and <= 20 rows
            if 1 < len(df_res) <= 20 and len(df_res.columns) >= 2:
                num_cols = df_res.select_dtypes(include="number").columns.tolist()
                non_num_cols = [c for c in df_res.columns if c not in num_cols]
                if num_cols and non_num_cols:
                    fig_ai = px.bar(
                        df_res,
                        x=non_num_cols[0],
                        y=num_cols[0],
                        title=f"Auto Visualization: {num_cols[0]} by {non_num_cols[0]}",
                    )
                    fig_ai.update_layout(height=300, margin=dict(l=10, r=10, t=40, b=10))
                    st.plotly_chart(fig_ai, use_container_width=True)

    with st.expander("🛡️ Test SQL Safety Guardrails (Optional)"):
        st.caption("Run a direct read-only SQL query to verify that destructive commands are blocked.")
        custom_sql = st.text_area(
            "Custom SQL",
            value="SELECT merchant, SUM(amount) AS total FROM transactions WHERE txn_type='DEBIT' GROUP BY merchant ORDER BY total DESC LIMIT 5;",
            height=90,
        )
        if st.button("Execute Custom SQL"):
            from src.database import execute_safe_query

            cdf, cerr = execute_safe_query(custom_sql, question="[Custom SQL]", engine_used="DIRECT", db_path=DEFAULT_DB_PATH)
            if cerr:
                st.error(f"Blocked / Error: {cerr}")
            else:
                st.dataframe(cdf, use_container_width=True, hide_index=True)

    with st.expander("🕘 Query History (`query_logs` SQL table)"):
        logs_df = get_query_logs_df(limit=15, db_path=DEFAULT_DB_PATH)
        st.dataframe(logs_df, use_container_width=True, hide_index=True)


def render_ledger_tab(txns_df: pd.DataFrame) -> None:
    st.subheader("Full Transactions Ledger")
    f1, f2, f3, f4 = st.columns([1.4, 1, 1, 1])
    search = f1.text_input("Search merchant or narration")
    type_f = f2.selectbox("Type", ["All", "DEBIT", "CREDIT"])
    cat_list = ["All"] + sorted(txns_df["category"].unique().tolist())
    cat_f = f3.selectbox("Category", cat_list)
    flag_f = f4.selectbox("Flag", ["All", "Anomalies", "Duplicates", "Recurring"])

    view = txns_df.copy()
    if search:
        s = search.lower()
        view = view[
            view["merchant"].str.lower().str.contains(s, na=False)
            | view["raw_description"].str.lower().str.contains(s, na=False)
        ]
    if type_f != "All":
        view = view[view["txn_type"] == type_f]
    if cat_f != "All":
        view = view[view["category"] == cat_f]
    if flag_f == "Anomalies":
        view = view[view["is_anomaly"] == 1]
    elif flag_f == "Duplicates":
        view = view[view["is_duplicate"] == 1]
    elif flag_f == "Recurring":
        view = view[view["is_recurring"] == 1]

    st.caption(f"Showing **{len(view)}** of **{len(txns_df)}** transactions.")
    display_cols = [
        "id", "txn_date", "merchant", "category", "txn_type", "payment_mode",
        "amount", "categorization_source", "confidence", "is_anomaly", "is_duplicate", "is_recurring",
    ]
    st.dataframe(
        view[display_cols],
        use_container_width=True,
        hide_index=True,
        column_config={
            "amount": st.column_config.NumberColumn("Amount (₹)", format="₹%.2f"),
            "confidence": st.column_config.NumberColumn("Conf", format="%.2f"),
        },
    )

    csv_bytes = view.to_csv(index=False).encode("utf-8")
    st.download_button("Download Filtered CSV", csv_bytes, file_name="analyzed_transactions.csv", mime="text/csv")

    with st.expander("✏️ Manually Fix a Transaction Category (Audit Source = `MANUAL`)"):
        all_cats = get_categories_df(DEFAULT_DB_PATH)["name"].tolist()
        if not view.empty:
            mc1, mc2, mc3 = st.columns([1.2, 1.5, 0.8])
            txn_id = mc1.selectbox("Transaction ID", view["id"].tolist())
            new_cat = mc2.selectbox("New Category", all_cats)
            if mc3.button("Update", type="primary"):
                update_transaction_category(int(txn_id), new_cat, DEFAULT_DB_PATH)
                st.success(f"Updated txn #{txn_id} → {new_cat}")
                st.rerun()

    with st.expander("📁 Statement Import History (`statements` SQL table)"):
        st.dataframe(get_statements_df(DEFAULT_DB_PATH), use_container_width=True, hide_index=True)


def main() -> None:
    ensure_sample_loaded_once()
    categorizer = get_categorizer()
    selected_month, api_key = render_sidebar(categorizer)

    st.title("💸 UPI & Bank Statement Smart Analyzer")
    st.caption(
        "Hybrid ML categorization · Normalized SQLite analytics (CTEs, Views & Window Functions) · "
        "Anomaly & duplicate detection · Read-only NL-to-SQL AI assistant"
    )

    all_txns_df = get_transactions_df(DEFAULT_DB_PATH)
    if all_txns_df.empty:
        st.info(
            "No transactions loaded yet! Click **Load 6-Month Demo Data** in the sidebar "
            "or upload your own CSV/Excel bank statement."
        )
        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("🚀 Load Demo Data Now", type="primary"):
                ingest_statement(SAMPLE_CSV_PATH, "sample_statement.csv", bank_name="Demo HDFC/UPI")
                st.rerun()
        with col_b:
            sample_bytes = SAMPLE_CSV_PATH.read_bytes()
            st.download_button(
                "📥 Download Sample CSV Template",
                data=sample_bytes,
                file_name="sample_statement.csv",
                mime="text/csv",
            )
        return

    txns_df = (
        all_txns_df if selected_month == "All"
        else all_txns_df[all_txns_df["month"] == selected_month].copy()
    )

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "📊 Overview & Insights",
            "💰 Budgets & SQL Analytics",
            "🚨 Alerts & Subscriptions",
            "🤖 AI SQL Assistant",
            "📒 Transactions Ledger",
        ]
    )

    with tab1:
        render_overview_tab(txns_df, all_txns_df, selected_month)
    with tab2:
        render_budget_sql_tab(selected_month)
    with tab3:
        render_alerts_tab(txns_df)
    with tab4:
        render_ai_sql_tab(api_key)
    with tab5:
        render_ledger_tab(txns_df)


if __name__ == "__main__":
    main()
