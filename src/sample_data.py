"""Generates realistic synthetic Indian UPI / Bank Statement CSV data for demo & testing."""

from __future__ import annotations

import random
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_CSV_PATH = PROJECT_ROOT / "data" / "sample_statement.csv"


def _upi_ref(rng: random.Random) -> str:
    return str(rng.randint(400000000000, 499999999999))


def generate_sample_statement(
    output_path: Path | str = SAMPLE_CSV_PATH,
    seed: int = 42,
    months_back: int = 6,
) -> pd.DataFrame:
    """Create a realistic 6-month Indian bank statement with UPI, Card, EMI, Salary & anomalies."""
    rng = random.Random(seed)
    today = date(2026, 12, 20)
    # Build first-of-month list for the last `months_back` months
    month_starts: list[date] = []
    y, m = today.year, today.month
    for _ in range(months_back):
        month_starts.append(date(y, m, 1))
        m -= 1
        if m == 0:
            m = 12
            y -= 1
    month_starts.reverse()

    rows: list[dict] = []

    def add_txn(d: date, desc: str, debit: float = 0.0, credit: float = 0.0) -> None:
        rows.append(
            {
                "Date": d.strftime("%Y-%m-%d"),
                "Narration": desc,
                "Withdrawal Amt": round(debit, 2) if debit > 0 else "",
                "Deposit Amt": round(credit, 2) if credit > 0 else "",
            }
        )

    for idx, m_start in enumerate(month_starts):
        def in_month(day: int) -> date:
            safe_day = min(day, 28)
            return date(m_start.year, m_start.month, safe_day)

        # Monthly fixed income & commitments
        add_txn(
            in_month(1),
            f"NEFT CR-INFOTECH SOLUTIONS PVT LTD-SALARY-{m_start.strftime('%b%Y').upper()}",
            credit=68000.0 if idx < 4 else 72000.0,
        )
        add_txn(
            in_month(2),
            f"UPI/DR/{_upi_ref(rng)}/RAJESH KUMAR LANDLORD/SBIN/rajesh.rent@okaxis/Monthly Rent",
            debit=11500.0,
        )
        add_txn(
            in_month(5),
            f"NACH/AUTO-DEBIT/HDFC HOME LOAN EMI-{m_start.strftime('%m%Y')}",
            debit=7200.0,
        )
        add_txn(
            in_month(6),
            f"ACH/DEBIT/ZERODHA BROKING SIP NIFTY50",
            debit=5000.0,
        )
        add_txn(
            in_month(7),
            f"UPI/DR/{_upi_ref(rng)}/NETFLIX/HDFC/netflix.india@okhdfcbank/Subscription",
            debit=649.0,
        )
        add_txn(
            in_month(9),
            f"UPI/DR/{_upi_ref(rng)}/SPOTIFY INDIA/ICIC/spotify@okicici/Premium",
            debit=119.0,
        )
        add_txn(
            in_month(10),
            f"UPI/DR/{_upi_ref(rng)}/JIO FIBER/UTIB/jiofiber@axisbank/Broadband Bill",
            debit=706.82,
        )
        add_txn(
            in_month(12),
            f"UPI/DR/{_upi_ref(rng)}/AIRTEL POSTPAID/HDFC/airtel@okhdfcbank/Mobile Bill",
            debit=588.82,
        )
        add_txn(
            in_month(15),
            f"UPI/DR/{_upi_ref(rng)}/BESCOM ELECTRICITY/SBIN/bescom@oksbi/Power Bill",
            debit=rng.uniform(1150, 2100),
        )
        add_txn(
            in_month(18),
            f"UPI/DR/{_upi_ref(rng)}/ICLOUD STORAGE/HDFC/apple@okhdfcbank/Monthly Plan",
            debit=219.0,
        )

        # Occasional cashback / freelance side income
        if rng.random() < 0.7:
            add_txn(
                in_month(rng.randint(8, 25)),
                f"UPI/CR/{_upi_ref(rng)}/AMAZON PAY CASHBACK/ICIC/cashback@apl/Reward",
                credit=rng.choice([75.0, 120.0, 250.0, 340.0]),
            )
        if idx in (2, 5):
            add_txn(
                in_month(20),
                "IMPS/CR/UPWORK FREELANCE PAYOUT/PYTHON PROJECT",
                credit=rng.choice([8500.0, 12000.0]),
            )

        # Food & Dining (Swiggy, Zomato, cafes)
        food_merchants = [
            ("SWIGGY", "swiggy@okaxis", (210, 680)),
            ("ZOMATO", "zomato@okhdfcbank", (180, 620)),
            ("CHAI POINT", "chaipoint@ybl", (90, 260)),
            ("DOMINOS PIZZA", "dominos@okicici", (350, 820)),
            ("STARBUCKS INDIA", "starbucks@okhdfcbank", (290, 560)),
            ("HALDIRAMS", "haldirams@paytm", (190, 480)),
        ]
        for _ in range(rng.randint(12, 17)):
            name, vpa, (lo, hi) = rng.choice(food_merchants)
            add_txn(
                in_month(rng.randint(1, 28)),
                f"UPI/DR/{_upi_ref(rng)}/{name}/UTIB/{vpa}/Order Payment",
                debit=rng.uniform(lo, hi),
            )

        # Groceries
        grocery_merchants = [
            ("BLINKIT", "blinkit@okicici", (240, 890)),
            ("ZEPTO", "zepto@okaxis", (200, 760)),
            ("BIGBASKET", "bigbasket@okhdfcbank", (650, 1650)),
            ("DMART", "dmart@oksbi", (800, 2100)),
        ]
        for _ in range(rng.randint(5, 8)):
            name, vpa, (lo, hi) = rng.choice(grocery_merchants)
            add_txn(
                in_month(rng.randint(1, 28)),
                f"UPI/DR/{_upi_ref(rng)}/{name}/ICIC/{vpa}/Groceries",
                debit=rng.uniform(lo, hi),
            )

        # Travel & Commute
        travel_merchants = [
            ("UBER INDIA", "uber@okaxis", (120, 480)),
            ("RAPIDO BIKE", "rapido@ybl", (45, 160)),
            ("OLA CABS", "ola@okicici", (140, 450)),
            ("METRO RECHARGE", "dmrc@paytm", (200, 500)),
            ("INDIAN OIL PETROL", "indianoil@oksbi", (600, 1500)),
        ]
        for _ in range(rng.randint(7, 11)):
            name, vpa, (lo, hi) = rng.choice(travel_merchants)
            add_txn(
                in_month(rng.randint(1, 28)),
                f"UPI/DR/{_upi_ref(rng)}/{name}/SBIN/{vpa}/Ride",
                debit=rng.uniform(lo, hi),
            )

        # Shopping
        shopping_merchants = [
            ("AMAZON INDIA", "amazonpay@apl", (450, 2800)),
            ("FLIPKART", "flipkart@okaxis", (500, 2600)),
            ("MYNTRA", "myntra@okhdfcbank", (699, 2400)),
            ("DECATHLON", "decathlon@okicici", (799, 1999)),
        ]
        for _ in range(rng.randint(2, 4)):
            name, vpa, (lo, hi) = rng.choice(shopping_merchants)
            add_txn(
                in_month(rng.randint(1, 28)),
                f"POS/CARD/{name} MUMBAI IN" if rng.random() < 0.35
                else f"UPI/DR/{_upi_ref(rng)}/{name}/HDFC/{vpa}/Shopping",
                debit=rng.uniform(lo, hi),
            )

        # Entertainment
        if rng.random() < 0.85:
            ent = rng.choice([("BOOKMYSHOW", "bms@okaxis"), ("PVR INOX", "pvr@okicici")])
            add_txn(
                in_month(rng.randint(3, 27)),
                f"UPI/DR/{_upi_ref(rng)}/{ent[0]}/ICIC/{ent[1]}/Movie Tickets",
                debit=rng.uniform(350, 920),
            )

        # Health & Medical
        if rng.random() < 0.7:
            med = rng.choice([("APOLLO PHARMACY", "apollo@okhdfcbank"), ("1MG HEALTH", "1mg@okaxis")])
            add_txn(
                in_month(rng.randint(2, 26)),
                f"UPI/DR/{_upi_ref(rng)}/{med[0]}/UTIB/{med[1]}/Medicines",
                debit=rng.uniform(220, 1100),
            )

        # Education
        if idx in (0, 2, 4):
            edu = rng.choice([("UDEMY COURSE", "udemy@okaxis"), ("COURSERA", "coursera@okhdfcbank")])
            add_txn(
                in_month(rng.randint(5, 22)),
                f"UPI/DR/{_upi_ref(rng)}/{edu[0]}/HDFC/{edu[1]}/Learning",
                debit=rng.choice([499.0, 649.0, 1499.0, 2199.0]),
            )

        # Transfers / Friends / ATM
        for _ in range(rng.randint(1, 3)):
            friend = rng.choice(["AMAN VERMA", "PRIYA SHARMA", "ROHIT GUPTA", "SNEHA PATEL"])
            add_txn(
                in_month(rng.randint(1, 28)),
                f"UPI/DR/{_upi_ref(rng)}/{friend}/OKICICI/friend@okicici/Split Bill",
                debit=rng.uniform(250, 1400),
            )
        if rng.random() < 0.6:
            add_txn(
                in_month(rng.randint(4, 24)),
                f"ATM WDL/HDFC ATM SECTOR 18/NOIDA",
                debit=rng.choice([1000.0, 2000.0, 3000.0]),
            )

    # ---- Inject realistic anomalies & a duplicate charge for demo ----
    latest = month_starts[-1]
    prev = month_starts[-2]

    # 1. Sudden unusually large Swiggy order (food spike anomaly)
    add_txn(
        date(latest.year, latest.month, 14),
        f"UPI/DR/{_upi_ref(rng)}/SWIGGY/UTIB/swiggy@okaxis/Group Party Order",
        debit=4850.0,
    )
    # 2. High-value shopping spike (laptop/electronics)
    add_txn(
        date(latest.year, latest.month, 8),
        "POS/CARD/CROMA ELECTRONICS NEW DELHI IN",
        debit=24999.0,
    )
    # 3. Duplicate debit on the same day (classic UPI double-charge bug!)
    dup_date = date(latest.year, latest.month, 11)
    add_txn(
        dup_date,
        f"UPI/DR/{_upi_ref(rng)}/ZOMATO/HDFC/zomato@okhdfcbank/Order 8821",
        debit=549.0,
    )
    add_txn(
        dup_date,
        f"UPI/DR/{_upi_ref(rng)}/ZOMATO/HDFC/zomato@okhdfcbank/Order 8821",
        debit=549.0,
    )
    # 4. Unusual high-amount late transfer anomaly
    add_txn(
        date(prev.year, prev.month, 23),
        f"UPI/DR/{_upi_ref(rng)}/UNKNOWN VENDOR PAY/YESB/quickpay99@ybl/Urgent Transfer",
        debit=16500.0,
    )

    df = pd.DataFrame(rows)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    # Compute running closing balance realistically starting from ₹32,500
    balance = 32500.0
    balances: list[float] = []
    for _, r in df.iterrows():
        debit_val = float(r["Withdrawal Amt"]) if r["Withdrawal Amt"] != "" else 0.0
        credit_val = float(r["Deposit Amt"]) if r["Deposit Amt"] != "" else 0.0
        balance = round(balance + credit_val - debit_val, 2)
        balances.append(balance)

    df["Date"] = df["Date"].dt.strftime("%Y-%m-%d")
    df["Closing Balance"] = balances

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return df


if __name__ == "__main__":
    generated = generate_sample_statement()
    print(f"Generated {len(generated)} transactions at {SAMPLE_CSV_PATH}")
