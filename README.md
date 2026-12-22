# 💸 RupeeLens — UPI & Bank Statement Smart Analyzer

An end-to-end **Python + SQL + AI/ML** personal finance analytics web app built for Indian UPI & bank statements. Upload any CSV/Excel bank statement (or load the built-in 6-month Indian demo dataset) to automatically categorize transactions, uncover hidden recurring subscriptions, catch duplicate debits & unusual spend spikes, track budgets with SQL window analytics, and chat with your statement in **English or Hinglish**.

> **Works 100% offline out of the box** — no paid API key required! Optionally add a free **Gemini API key** to upgrade NL-to-SQL generation with self-healing SQL retries.

---

## ✨ Key Features

- **Smart Indian Bank / UPI Parser (`src/parser.py`)**
  - Handles messy CSV & Excel formats (HDFC/ICICI/SBI style `Withdrawal`/`Deposit` or single `Amount` + `Type` columns).
  - Extracts clean merchant names from UPI strings like `UPI/DR/428910231001/SWIGGY/UTIB/swiggy@okaxis/Order`.
  - Detects payment mode (`UPI`, `CARD`, `AUTO-DEBIT`, `NEFT/IMPS`, `ATM`).
  - **Idempotent imports:** deterministic `SHA-256` transaction hashes prevent duplicate rows on file re-upload while still preserving *genuine* same-day double charges for fraud review!
- **Hybrid ML Transaction Categorizer (`src/categorizer.py`)**
  - Combines high-precision keyword rules with a **TF-IDF + Logistic Regression** classifier (`scikit-learn`).
  - Respects transaction direction (`DEBIT` vs `CREDIT`) and displays live hold-out **Accuracy & Macro-F1** metrics in the sidebar.
  - Supports manual recategorization (stored with `categorization_source = 'MANUAL'`).
- **Normalized SQLite Layer & Window Analytics (`src/database.py` & `sql/schema_and_queries.sql`)**
  - Normalized tables (`statements`, `categories`, `transactions`, `query_logs`) with foreign keys, `CHECK` constraints, indexes, and SQL views (`v_monthly_summary`, `v_category_monthly_spend`).
  - Analytics powered by **CTEs & SQL Window Functions**:
    - Month-over-Month expense change using `LAG()`
    - Top merchants per category using `DENSE_RANK() OVER (PARTITION BY ...)`
    - Cumulative monthly spend pace using `SUM() OVER (ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)`
- **Anomaly, Duplicate & Recurring Detection (`src/anomaly.py`)**
  - **Duplicate Debits:** flags identical merchant + amount within a 2-day window.
  - **Recurring Bills/Subscriptions:** detects consistent monthly payments across 3+ months and estimates annual cost.
  - **Outlier Detection:** category-level Z-score spikes + unsupervised **`IsolationForest`** with human-readable reasons.
- **Safe NL-to-SQL AI Assistant (`src/ai_assistant.py`)**
  - Understands **English & Hinglish** queries (e.g., *"Last 3 months mein food pe kitna kharch hua?"*, *"Duplicate debits dikhao"*).
  - Shows exact generated SQL, auto-visualizes numeric results, and logs history to `query_logs`.
  - **Defense-in-depth read-only guardrails:** regex keyword blocking + single-statement enforcement + SQLite URI **`mode=ro`** read-only connection.

---

## 🏗️ Architecture

```mermaid
flowchart LR
    A["CSV / Excel Statement"] --> B["Smart Parser & Merchant Cleaner"]
    B --> C["Hybrid Categorizer (Rules + TF-IDF ML)"]
    C --> D["SQLite DB (Normalized Schema, Views, Indexes)"]
    D --> E["Anomaly & Recurring Detector (Isolation Forest + Z-Score)"]
    E --> D
    D --> F["Streamlit + Plotly Dashboard"]
    G["User Question (EN / Hinglish)"] --> H["NL-to-SQL Engine (Local / Optional Gemini)"]
    H --> I["Read-Only Guardrails (mode=ro)"]
    I --> D
```

---

## 📁 Project Structure

```text
upi-smart-analyzer/
├── app.py                      # Streamlit multi-tab dashboard
├── requirements.txt            # Lean Python dependencies
├── .env.example                # Optional GEMINI_API_KEY template
├── .gitignore
├── sql/
│   └── schema_and_queries.sql  # Standalone DDL, Views & Window Function SQL
├── src/
│   ├── database.py             # SQLite layer + read-only safe query executor
│   ├── parser.py               # Bank/UPI CSV & Excel parser
│   ├── categorizer.py          # Hybrid Rules + TF-IDF/LogisticRegression model
│   ├── anomaly.py              # Isolation Forest + Z-score + Duplicate + Recurring
│   ├── ai_assistant.py         # Offline & Gemini NL-to-SQL + Smart Insights
│   └── sample_data.py          # 6-month synthetic Indian statement generator
├── data/
│   └── sample_statement.csv    # Generated realistic demo dataset
└── tests/
    └── test_analyzer.py        # pytest unit & integration suite
```

---

## 🚀 Quick Start (Run Locally)

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/upi-smart-analyzer.git
cd upi-smart-analyzer

# 2. Create & activate virtual environment
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the Streamlit app
streamlit run app.py
```

Open **http://localhost:8501** in your browser and click **"Load 6-Month Demo Data"**!

*(Optional)* Enable Gemini AI mode by copying `.env.example` to `.env` and adding your `GEMINI_API_KEY`.

---

## 🧪 Run Automated Tests

```bash
pytest -v
```

---

## 🔮 Future Scope

- PDF bank statement extraction (`pdfplumber`)
- PostgreSQL migration option with Docker Compose
- User login & multi-account support
- Monthly email/Telegram budget alert summaries

---

## 👤 Author

Built as a B.Tech IT portfolio project using **Python, SQL (SQLite), scikit-learn, Plotly, and Streamlit**.
