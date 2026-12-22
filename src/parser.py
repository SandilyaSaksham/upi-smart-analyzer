"""Smart CSV/Excel bank statement parser & Indian UPI narration cleaner."""

from __future__ import annotations

import hashlib
import io
import re
from pathlib import Path
from typing import BinaryIO

import pandas as pd

DATE_CANDIDATES = [
    "date", "txn date", "transaction date", "value dt", "value date", "posting date", "tran date"
]
DESC_CANDIDATES = [
    "narration", "description", "particulars", "remarks", "details", "transaction details", "merchant"
]
DEBIT_CANDIDATES = [
    "withdrawal amt", "withdrawal amt.", "withdrawal", "debit", "debit amount", "dr", "paid out", "spent"
]
CREDIT_CANDIDATES = [
    "deposit amt", "deposit amt.", "deposit", "credit", "credit amount", "cr", "paid in", "received"
]
AMOUNT_CANDIDATES = ["amount", "txn amount", "transaction amount", "amt", "value"]
TYPE_CANDIDATES = ["type", "txn type", "dr/cr", "cr/dr", "debit/credit", "transaction type"]
BALANCE_CANDIDATES = ["closing balance", "balance", "running balance", "bal", "available balance"]


def _normalize_col(name: str) -> str:
    return re.sub(r"[^a-z0-9/\s.]", "", str(name).strip().lower())


def _find_column(columns: list[str], candidates: list[str]) -> str | None:
    norm_map = {_normalize_col(c): c for c in columns}
    for cand in candidates:
        if cand in norm_map:
            return norm_map[cand]
    # Substring fallback
    for cand in candidates:
        for norm_col, orig_col in norm_map.items():
            if cand in norm_col:
                return orig_col
    return None


def _clean_number(val) -> float:
    """Parse messy Indian currency strings like '₹ 1,234.50 Cr' or '1,000.00'."""
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return 0.0
    s = str(val).strip()
    if not s or s.lower() in {"nan", "none", "-", "--", "nil"}:
        return 0.0
    s = re.sub(r"[₹$,\s]", "", s)
    s = re.sub(r"(?i)(cr|dr|inr|rs\.?)$", "", s).strip()
    if not s:
        return 0.0
    try:
        return float(s)
    except ValueError:
        m = re.search(r"-?\d+(?:\.\d+)?", s)
        return float(m.group(0)) if m else 0.0


def detect_payment_mode(narration: str) -> str:
    """Identify payment rail from Indian bank narration."""
    text = narration.upper()
    if "UPI" in text or "@" in text:
        return "UPI"
    if "ATM" in text or "CASH WDL" in text:
        return "ATM"
    if "NACH" in text or "ACH/" in text or "AUTO-DEBIT" in text or "AUTOPAY" in text or "ECS" in text:
        return "AUTO-DEBIT"
    if "POS/" in text or "CARD" in text or "DEBIT CARD" in text or "CREDIT CARD" in text:
        return "CARD"
    if any(k in text for k in ("NEFT", "IMPS", "RTGS")):
        return "NEFT/IMPS"
    return "BANK"


def extract_merchant(narration: str) -> str:
    """Extract a clean human-readable merchant name from messy UPI/NEFT/POS narrations."""
    raw = str(narration).strip()
    upper = raw.upper()

    # Pattern 1: UPI/DR/<ref>/<MERCHANT>/... or UPI/CR/<ref>/<MERCHANT>/...
    upi_parts = [p.strip() for p in re.split(r"[/\-|]", raw) if p.strip()]
    if upper.startswith("UPI") and len(upi_parts) >= 4:
        # Usually index 3 is merchant name after UPI / DR / refno
        for part in upi_parts[2:]:
            if part.upper() in {"DR", "CR", "PAY", "P2M", "P2P", "UPI"}:
                continue
            if re.fullmatch(r"\d{6,}", part):
                continue
            if "@" in part:
                continue
            return _prettify_merchant(part)

    # Pattern 2: Known brand shortcut anywhere in string
    known_brands = [
        "SWIGGY", "ZOMATO", "BLINKIT", "ZEPTO", "BIGBASKET", "DMART", "INSTAMART",
        "UBER", "OLA", "RAPIDO", "METRO", "IRCTC", "MAKEMYTRIP", "INDIGO",
        "AMAZON", "FLIPKART", "MYNTRA", "AJIO", "NYKAA", "MEESHO", "CROMA", "DECATHLON",
        "NETFLIX", "SPOTIFY", "HOTSTAR", "PRIME VIDEO", "ICLOUD", "YOUTUBE",
        "JIO FIBER", "JIO", "AIRTEL", "VI", "BSNL", "BESCOM", "TATA POWER", "ELECTRICITY",
        "APOLLO PHARMACY", "APOLLO", "1MG", "PHARMEASY", "NETMEDS",
        "BOOKMYSHOW", "PVR INOX", "PVR", "INOX",
        "UDEMY", "COURSERA", "UNACADEMY", "SCALER",
        "ZERODHA", "GROWW", "UPSTOX", "HDFC HOME LOAN", "LIC",
        "DOMINOS", "STARBUCKS", "MCDONALDS", "KFC", "CHAI POINT", "HALDIRAMS",
        "SALARY", "UPWORK", "INDIAN OIL", "HP PETROL", "BPCL",
    ]
    for brand in known_brands:
        if brand in upper:
            if brand == "SALARY":
                return "Employer Salary"
            if brand == "UPWORK":
                return "Upwork Freelance"
            return brand.title()

    # Pattern 3: POS/CARD/<MERCHANT> ...
    if "POS/" in upper or "CARD/" in upper:
        cleaned = re.sub(r"(?i)^(pos|card|debit\s*card|credit\s*card)[/\s-]+", "", raw)
        cleaned = re.sub(r"(?i)\s+(mumbai|delhi|new delhi|bengaluru|bangalore|noida|gurgaon|hyderabad|pune|chennai|in)\b.*$", "", cleaned)
        return _prettify_merchant(cleaned[:40])

    # Fallback: strip long numbers and keep first meaningful words
    cleaned = re.sub(r"\b\d{6,}\b", "", raw)
    cleaned = re.sub(r"^(NEFT|IMPS|RTGS|ACH|NACH)[\s/\-:]+(CR|DR)?[\s/\-:]*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"[/@].*$", "", cleaned)
    return _prettify_merchant(cleaned[:40]) or "Unknown Merchant"


def _prettify_merchant(name: str) -> str:
    name = re.sub(r"\s+", " ", re.sub(r"[^A-Za-z0-9 &.]", " ", name)).strip()
    if not name:
        return "Unknown Merchant"
    # Normalize common aliases
    upper = name.upper()
    alias_map = {
        "AMAZON INDIA": "Amazon",
        "AMAZON PAY CASHBACK": "Amazon Cashback",
        "SPOTIFY INDIA": "Spotify",
        "UBER INDIA": "Uber",
        "RAPIDO BIKE": "Rapido",
        "OLA CABS": "Ola",
        "METRO RECHARGE": "Metro Recharge",
        "BESCOM ELECTRICITY": "BESCOM Electricity",
        "AIRTEL POSTPAID": "Airtel",
        "HDFC HOME LOAN EMI": "HDFC Home Loan EMI",
        "ZERODHA BROKING SIP": "Zerodha SIP",
        "DOMINOS PIZZA": "Dominos Pizza",
        "STARBUCKS INDIA": "Starbucks",
        "UNKNOWN VENDOR PAY": "Unknown Vendor Pay",
        "UDEMY COURSE": "Udemy",
        "1MG HEALTH": "1mg",
        "PVR INOX": "PVR Inox",
        "INDIAN OIL PETROL": "Indian Oil",
        "RAJESH KUMAR LANDLORD": "Rajesh Kumar Landlord",
        "INFOTECH SOLUTIONS PVT LTD": "Employer Salary",
    }
    for key, val in alias_map.items():
        if key in upper:
            return val
    return name.title()


def _load_raw_dataframe(file_obj: Path | str | BinaryIO, filename: str = "") -> pd.DataFrame:
    name = (filename or str(file_obj)).lower()
    if isinstance(file_obj, (str, Path)):
        if name.endswith((".xlsx", ".xls")):
            return pd.read_excel(file_obj)
        return pd.read_csv(file_obj)

    content = file_obj.read()
    if hasattr(file_obj, "seek"):
        file_obj.seek(0)
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(content))
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(content), encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError("Unable to decode CSV file. Please upload a UTF-8 CSV or Excel file.")


def _parse_date(raw_date) -> pd.Timestamp:
    """Safely parse ISO (YYYY-MM-DD) and Indian (DD/MM/YYYY or DD-MM-YYYY) dates without swapping day/month."""
    if isinstance(raw_date, (pd.Timestamp,)):
        return raw_date
    s = str(raw_date).strip()
    if re.match(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}", s):
        return pd.to_datetime(s, dayfirst=False, errors="coerce")
    return pd.to_datetime(s, dayfirst=True, errors="coerce")


def parse_statement_file(
    file_obj: Path | str | BinaryIO,
    filename: str = "",
) -> pd.DataFrame:
    """Parse an Indian bank/UPI statement CSV or Excel file into a clean standardized DataFrame."""
    raw_df = _load_raw_dataframe(file_obj, filename)
    raw_df = raw_df.dropna(how="all").copy()
    if raw_df.empty:
        raise ValueError("The uploaded file has no transaction rows.")

    cols = list(raw_df.columns)
    date_col = _find_column(cols, DATE_CANDIDATES)
    desc_col = _find_column(cols, DESC_CANDIDATES)
    debit_col = _find_column(cols, DEBIT_CANDIDATES)
    credit_col = _find_column(cols, CREDIT_CANDIDATES)
    amount_col = _find_column(cols, AMOUNT_CANDIDATES)
    type_col = _find_column(cols, TYPE_CANDIDATES)
    balance_col = _find_column(cols, BALANCE_CANDIDATES)

    if not date_col or not desc_col:
        raise ValueError(
            f"Could not find required Date/Narration columns. Found columns: {cols}. "
            "Expected headers like Date, Narration/Description, Withdrawal/Debit, Deposit/Credit (or Amount)."
        )
    if not debit_col and not credit_col and not amount_col:
        raise ValueError(
            f"Could not find Debit/Credit or Amount columns. Found columns: {cols}."
        )

    parsed_rows: list[dict] = []
    occurrence_counter: dict[str, int] = {}

    for _, r in raw_df.iterrows():
        raw_date = r.get(date_col)
        dt = _parse_date(raw_date)
        if pd.isna(dt):
            continue

        narration = str(r.get(desc_col, "")).strip()
        if not narration or narration.lower() == "nan":
            continue

        txn_type = ""
        amount = 0.0

        if debit_col or credit_col:
            debit_val = _clean_number(r.get(debit_col)) if debit_col else 0.0
            credit_val = _clean_number(r.get(credit_col)) if credit_col else 0.0
            if debit_val > 0:
                txn_type = "DEBIT"
                amount = debit_val
            elif credit_val > 0:
                txn_type = "CREDIT"
                amount = credit_val
        elif amount_col:
            amt_raw = _clean_number(r.get(amount_col))
            if type_col:
                t_str = str(r.get(type_col, "")).upper()
                if any(k in t_str for k in ("CR", "CREDIT", "DEP", "IN")):
                    txn_type = "CREDIT"
                else:
                    txn_type = "DEBIT"
                amount = abs(amt_raw)
            else:
                txn_type = "CREDIT" if amt_raw > 0 else "DEBIT"
                amount = abs(amt_raw)

        if amount <= 0:
            continue

        date_iso = dt.strftime("%Y-%m-%d")
        balance = _clean_number(r.get(balance_col)) if balance_col else None
        if balance_col and (pd.isna(r.get(balance_col)) or str(r.get(balance_col)).strip() == ""):
            balance = None

        merchant = extract_merchant(narration)
        payment_mode = detect_payment_mode(narration)

        # Deterministic hash with per-file occurrence index:
        # - Genuine duplicate debit inside the same statement gets occ=0 and occ=1 (both kept & flagged!)
        # - Re-uploading the exact same statement produces the exact same hashes (silently skipped!)
        base_sig = f"{date_iso}|{narration.upper()}|{txn_type}|{amount:.2f}"
        occ = occurrence_counter.get(base_sig, 0)
        occurrence_counter[base_sig] = occ + 1
        txn_hash = hashlib.sha256(f"{base_sig}|{occ}".encode("utf-8")).hexdigest()[:24]

        parsed_rows.append(
            {
                "txn_date": date_iso,
                "raw_description": narration,
                "merchant": merchant,
                "txn_type": txn_type,
                "payment_mode": payment_mode,
                "amount": round(amount, 2),
                "balance": round(balance, 2) if balance is not None else None,
                "txn_hash": txn_hash,
            }
        )

    if not parsed_rows:
        raise ValueError("No valid transactions could be parsed from this file.")

    return pd.DataFrame(parsed_rows)
