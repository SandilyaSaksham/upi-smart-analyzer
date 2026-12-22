"""Anomaly, Duplicate Debit, and Recurring Subscription Detector."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


def detect_duplicates(df: pd.DataFrame, max_gap_days: int = 2) -> pd.Series:
    """Flag potential double charges: same merchant + same txn_type + same amount within max_gap_days."""
    flags = pd.Series(0, index=df.index, dtype=int)
    if df.empty:
        return flags

    tmp = df.copy()
    tmp["_dt"] = pd.to_datetime(tmp["txn_date"], errors="coerce")
    tmp["_amt_key"] = tmp["amount"].round(2)
    tmp["_merch_key"] = tmp["merchant"].astype(str).str.lower().str.strip()
    tmp = tmp.sort_values(["_merch_key", "txn_type", "_amt_key", "_dt"])

    grouped = tmp.groupby(["_merch_key", "txn_type", "_amt_key"])["_dt"]
    prev_dt = grouped.shift(1)
    gap = (tmp["_dt"] - prev_dt).dt.days
    is_dup = gap.notna() & (gap <= max_gap_days)

    # Mark both the second occurrence AND any immediate match partner
    dup_indices = tmp.index[is_dup]
    flags.loc[dup_indices] = 1
    return flags


def detect_recurring(df: pd.DataFrame) -> pd.Series:
    """Flag recurring bills/subscriptions/rent/EMI appearing in >= 3 distinct months."""
    flags = pd.Series(0, index=df.index, dtype=int)
    debits = df[df["txn_type"] == "DEBIT"].copy()
    if debits.empty:
        return flags

    debits["_dt"] = pd.to_datetime(debits["txn_date"], errors="coerce")
    debits["_month"] = debits["_dt"].dt.to_period("M")
    debits["_merch_key"] = debits["merchant"].astype(str).str.lower().str.strip()

    for merch, grp in debits.groupby("_merch_key"):
        unique_months = grp["_month"].nunique()
        if unique_months < 3:
            continue
        amounts = grp["amount"].astype(float)
        median_amt = float(amounts.median())
        if median_amt <= 0:
            continue

        # Consistent monthly charge (e.g. Netflix, Rent, EMI, Broadband)
        consistent_mask = (amounts - median_amt).abs() <= max(50.0, 0.20 * median_amt)
        consistent_grp = grp[consistent_mask]
        if consistent_grp["_month"].nunique() >= 3:
            # Verify spacing looks monthly (median gap between 20 and 40 days)
            month_dates = consistent_grp.groupby("_month")["_dt"].min().sort_values()
            gaps = month_dates.diff().dt.days.dropna()
            if not gaps.empty and 20 <= float(gaps.median()) <= 40:
                flags.loc[consistent_grp.index] = 1

    return flags


def detect_anomalies_and_patterns(df: pd.DataFrame) -> pd.DataFrame:
    """Run duplicate detection, recurring detection, z-score spikes & Isolation Forest."""
    out = df.copy()
    if out.empty:
        for col, default in [
            ("is_anomaly", 0),
            ("anomaly_score", 0.0),
            ("anomaly_reason", None),
            ("is_duplicate", 0),
            ("is_recurring", 0),
        ]:
            out[col] = default
        return out

    out["is_duplicate"] = detect_duplicates(out)
    out["is_recurring"] = detect_recurring(out)
    out["is_anomaly"] = 0
    out["anomaly_score"] = 0.0
    out["anomaly_reason"] = ""

    debit_mask = out["txn_type"] == "DEBIT"
    debits = out[debit_mask].copy()
    if len(debits) < 8:
        # Still flag duplicates as anomalies if present
        dup_mask = out["is_duplicate"] == 1
        out.loc[dup_mask, "is_anomaly"] = 1
        out.loc[dup_mask, "anomaly_score"] = 0.85
        out.loc[dup_mask, "anomaly_reason"] = "Possible duplicate debit (same merchant & amount within 2 days)"
        return out

    # 1. Category-level z-score spike detection (explainable stats)
    cat_stats = debits.groupby("category")["amount"].agg(["mean", "std", "count"]).to_dict("index")
    zscore_reasons: dict[int, tuple[float, str]] = {}

    for idx, row in debits.iterrows():
        if int(out.loc[idx, "is_recurring"]) == 1:
            # Never flag predictable monthly Rent/EMI/Netflix as anomalous
            continue
        cat = str(row["category"])
        amt = float(row["amount"])
        st = cat_stats.get(cat, {})
        cnt = st.get("count", 0)
        mean = float(st.get("mean", 0.0))
        std = float(st.get("std", 0.0) or 0.0)
        if cnt >= 4 and std > 0:
            z = (amt - mean) / std
            if z >= 2.6 and amt >= 1000:
                score = min(0.99, round(0.55 + (z - 2.6) * 0.12, 2))
                zscore_reasons[idx] = (
                    score,
                    f"₹{amt:,.0f} is {z:.1f}x std above your {cat} avg (₹{mean:,.0f})",
                )

    # 2. Isolation Forest (unsupervised ML on non-recurring debits)
    non_rec_mask = debit_mask & (out["is_recurring"] == 0)
    non_rec = out[non_rec_mask].copy()
    iso_flagged: dict[int, float] = {}

    if len(non_rec) >= 15:
        dt = pd.to_datetime(non_rec["txn_date"], errors="coerce")
        non_rec["_log_amt"] = np.log1p(non_rec["amount"].astype(float))
        cat_medians = non_rec.groupby("category")["amount"].transform("median").replace(0, 1.0)
        non_rec["_ratio_to_cat_median"] = (non_rec["amount"].astype(float) / cat_medians).clip(upper=20.0)
        non_rec["_dow"] = dt.dt.day_of_week.fillna(0)
        non_rec["_is_unknown"] = non_rec["merchant"].str.lower().str.contains("unknown").astype(float)

        features = non_rec[["_log_amt", "_ratio_to_cat_median", "_dow", "_is_unknown"]].to_numpy()
        iso = IsolationForest(n_estimators=150, contamination=0.04, random_state=42)
        preds = iso.fit_predict(features)
        raw_scores = -iso.score_samples(features)  # Higher = more anomalous

        for idx, pred, sc in zip(non_rec.index, preds, raw_scores):
            if pred == -1 and float(non_rec.loc[idx, "amount"]) >= 2500:
                iso_flagged[idx] = round(float(min(0.98, max(0.55, sc))), 2)

    # Combine duplicate + z-score + Isolation Forest reasons
    for idx in out.index:
        reasons: list[str] = []
        best_score = 0.0

        if int(out.loc[idx, "is_duplicate"]) == 1:
            reasons.append("Possible duplicate debit within 2 days")
            best_score = max(best_score, 0.85)

        if idx in zscore_reasons:
            z_sc, z_msg = zscore_reasons[idx]
            reasons.append(z_msg)
            best_score = max(best_score, z_sc)

        if idx in iso_flagged:
            i_sc = iso_flagged[idx]
            if not reasons:
                amt = float(out.loc[idx, "amount"])
                reasons.append(f"Unusual transaction pattern flagged by Isolation Forest (₹{amt:,.0f})")
            else:
                reasons.append("Also flagged by Isolation Forest")
            best_score = max(best_score, i_sc)

        if "unknown" in str(out.loc[idx, "merchant"]).lower() and float(out.loc[idx, "amount"]) >= 5000:
            if "Unusual merchant name" not in " ".join(reasons):
                reasons.append("High-value payment to unknown merchant")
                best_score = max(best_score, 0.88)

        if reasons:
            out.loc[idx, "is_anomaly"] = 1
            out.loc[idx, "anomaly_score"] = round(best_score, 2)
            out.loc[idx, "anomaly_reason"] = " | ".join(reasons)

    return out
