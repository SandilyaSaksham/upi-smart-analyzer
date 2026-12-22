"""Hybrid Transaction Categorizer: Rule Engine + TF-IDF & Logistic Regression ML model."""

from __future__ import annotations

import inspect
import re
from typing import Any

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

# Curated labeled dataset of Indian UPI / bank narrations for ML training & evaluation
TRAINING_EXAMPLES: list[tuple[str, str]] = [
    # Food & Dining
    ("swiggy food order payment", "Food & Dining"),
    ("zomato food delivery dinner", "Food & Dining"),
    ("dominos pizza food delivery", "Food & Dining"),
    ("starbucks india coffee cafe", "Food & Dining"),
    ("chai point snacks tea cafe", "Food & Dining"),
    ("haldirams restaurant dinner bill", "Food & Dining"),
    ("mcdonalds burger meal dinner", "Food & Dining"),
    ("kfc fried chicken food order", "Food & Dining"),
    ("burger king cafe lunch meal", "Food & Dining"),
    ("behrouz biryani food dinner", "Food & Dining"),
    ("barbeque nation restaurant dinner", "Food & Dining"),
    ("cafe coffee day latte coffee", "Food & Dining"),
    ("bikanervala sweets restaurant", "Food & Dining"),
    ("pizza hut online food order", "Food & Dining"),
    # Groceries
    ("blinkit instant grocery delivery", "Groceries"),
    ("zepto vegetables milk grocery", "Groceries"),
    ("bigbasket supermarket monthly grocery", "Groceries"),
    ("dmart grocery supermarket bill", "Groceries"),
    ("swiggy instamart groceries vegetables", "Groceries"),
    ("reliance fresh vegetables supermarket", "Groceries"),
    ("nature basket fruits organic grocery", "Groceries"),
    ("jiomart daily essentials grocery", "Groceries"),
    ("milk basket dairy grocery delivery", "Groceries"),
    ("more supermarket kirana grocery", "Groceries"),
    # Travel & Commute
    ("uber india cab ride commute", "Travel & Commute"),
    ("ola cabs auto ride commute", "Travel & Commute"),
    ("rapido bike taxi cab ride", "Travel & Commute"),
    ("metro recharge dmrc commute card", "Travel & Commute"),
    ("indian oil petrol pump fuel", "Travel & Commute"),
    ("hp petrol diesel fuel station", "Travel & Commute"),
    ("bpcl fuel petrol refill", "Travel & Commute"),
    ("irctc train ticket travel booking", "Travel & Commute"),
    ("indigo flight ticket travel", "Travel & Commute"),
    ("makemytrip hotel flight travel booking", "Travel & Commute"),
    ("fastag toll recharge highway travel", "Travel & Commute"),
    ("redbus sleeper bus ticket travel", "Travel & Commute"),
    # Shopping
    ("amazon india online shopping order", "Shopping"),
    ("flipkart electronics apparel shopping", "Shopping"),
    ("myntra fashion clothes shoes shopping", "Shopping"),
    ("ajio clothing apparel shopping order", "Shopping"),
    ("nykaa cosmetics skincare shopping", "Shopping"),
    ("croma electronics appliance shopping", "Shopping"),
    ("decathlon sports gear shopping", "Shopping"),
    ("reliance digital laptop phone electronics", "Shopping"),
    ("meesho online shopping order", "Shopping"),
    ("westside zudio apparel clothes store", "Shopping"),
    ("tata cliq online shopping order", "Shopping"),
    # Bills & Utilities
    ("bescom electricity power utility bill", "Bills & Utilities"),
    ("tata power electricity utility bill", "Bills & Utilities"),
    ("airtel postpaid mobile utility bill", "Bills & Utilities"),
    ("jio fiber broadband wifi bill", "Bills & Utilities"),
    ("jio prepaid mobile recharge bill", "Bills & Utilities"),
    ("vi vodafone idea mobile recharge", "Bills & Utilities"),
    ("indane lpg gas cylinder utility bill", "Bills & Utilities"),
    ("mahanagar gas piped utility bill", "Bills & Utilities"),
    ("act fibernet broadband wifi bill", "Bills & Utilities"),
    ("water board municipal utility bill", "Bills & Utilities"),
    # Subscriptions
    ("netflix india monthly subscription plan", "Subscriptions"),
    ("spotify premium monthly subscription plan", "Subscriptions"),
    ("icloud storage monthly subscription plan", "Subscriptions"),
    ("youtube premium monthly subscription", "Subscriptions"),
    ("disney hotstar annual subscription plan", "Subscriptions"),
    ("amazon prime membership subscription", "Subscriptions"),
    ("chatgpt plus monthly subscription", "Subscriptions"),
    ("linkedin premium membership subscription", "Subscriptions"),
    ("sonyliv monthly subscription plan", "Subscriptions"),
    # Rent & Housing
    ("rajesh kumar landlord monthly rent", "Rent & Housing"),
    ("house rent flat owner payment", "Rent & Housing"),
    ("pg hostel accommodation monthly rent", "Rent & Housing"),
    ("nobroker rent society maintenance", "Rent & Housing"),
    ("apartment housing maintenance charge", "Rent & Housing"),
    ("urban company home housing cleaning", "Rent & Housing"),
    # Health & Medical
    ("apollo pharmacy health medicines", "Health & Medical"),
    ("1mg health tablets pharmacy test", "Health & Medical"),
    ("pharmeasy medicine pharmacy delivery", "Health & Medical"),
    ("netmeds prescription medicine pharmacy", "Health & Medical"),
    ("max hospital medical clinic consultation", "Health & Medical"),
    ("lal pathlabs medical blood test", "Health & Medical"),
    ("cult fit gym health membership", "Health & Medical"),
    # Education
    ("udemy online python education course", "Education"),
    ("coursera certification course education", "Education"),
    ("college semester tuition education fee", "Education"),
    ("exam registration gate education fee", "Education"),
    ("unacademy course education subscription", "Education"),
    ("book store textbooks education notes", "Education"),
    ("scaler coding course education fee", "Education"),
    # Entertainment
    ("bookmyshow movie cinema tickets", "Entertainment"),
    ("pvr inox cinema movie popcorn", "Entertainment"),
    ("steam video game entertainment purchase", "Entertainment"),
    ("bowling gaming zone movie weekend", "Entertainment"),
    ("concert event movie pass booking", "Entertainment"),
    ("zomato live concert event ticket", "Entertainment"),
    # EMI & Finance
    ("hdfc home loan emi nach", "EMI & Finance"),
    ("zerodha broking sip finance nifty", "EMI & Finance"),
    ("groww mutual fund sip finance", "EMI & Finance"),
    ("car loan auto debit emi", "EMI & Finance"),
    ("credit card emi bill payment", "EMI & Finance"),
    ("lic insurance premium policy finance", "EMI & Finance"),
    ("bajaj finserv loan emi payment", "EMI & Finance"),
    ("upstox stock mutual fund sip", "EMI & Finance"),
    # Salary & Income
    ("neft salary credit monthly income", "Salary & Income"),
    ("infotech solutions salary income", "Salary & Income"),
    ("imps freelance payout upwork income", "Salary & Income"),
    ("internship stipend salary credit", "Salary & Income"),
    ("dividend credit bank interest income", "Salary & Income"),
    # Refunds & Cashback
    ("amazon pay cashback reward credit", "Refunds & Cashback"),
    ("refund credited cancelled order reversal", "Refunds & Cashback"),
    ("upi cashback bonus reward credit", "Refunds & Cashback"),
    ("merchant reversal refund cashback", "Refunds & Cashback"),
    # Transfers & Others
    ("split bill friend transfer upi", "Transfers & Others"),
    ("atm cash withdrawal transfer sector", "Transfers & Others"),
    ("family money transfer upi friend", "Transfers & Others"),
    ("unknown vendor urgent transfer payment", "Transfers & Others"),
    ("person to person friend transfer", "Transfers & Others"),
]

# High-precision deterministic keyword rules (checked before ML fallback)
KEYWORD_RULES: list[tuple[list[str], str]] = [
    (["salary", "stipend", "payroll"], "Salary & Income"),
    (["cashback", "refund", "reversal", "reward"], "Refunds & Cashback"),
    (["freelance", "upwork", "dividend", "interest cr"], "Salary & Income"),
    (["rent", "landlord", "hostel", "pg rent", "maintenance"], "Rent & Housing"),
    (["emi", "home loan", "sip", "zerodha", "groww", "mutual fund", "lic ", "insurance"], "EMI & Finance"),
    (["netflix", "spotify", "icloud", "youtube premium", "hotstar", "prime membership", "subscription"], "Subscriptions"),
    (["bescom", "electricity", "power bill", "airtel", "jio fiber", "broadband", "postpaid", "prepaid", "gas bill"], "Bills & Utilities"),
    (["swiggy", "zomato", "dominos", "starbucks", "chai point", "haldiram", "mcdonald", "kfc", "pizza"], "Food & Dining"),
    (["blinkit", "zepto", "bigbasket", "dmart", "instamart", "supermarket", "grocer"], "Groceries"),
    (["uber", "ola ", "rapido", "metro", "petrol", "fuel", "indian oil", "irctc", "flight", "indigo", "fastag"], "Travel & Commute"),
    (["apollo", "1mg", "pharmeasy", "netmeds", "hospital", "clinic", "medicine", "pharmacy", "gym"], "Health & Medical"),
    (["udemy", "coursera", "tuition", "college", "exam fee", "unacademy", "scaler"], "Education"),
    (["bookmyshow", "pvr", "inox", "movie", "cinema", "concert"], "Entertainment"),
    (["amazon", "flipkart", "myntra", "ajio", "nykaa", "croma", "decathlon", "meesho"], "Shopping"),
    (["atm wdl", "cash wdl", "split bill"], "Transfers & Others"),
]


def _make_logreg() -> LogisticRegression:
    """Create LogisticRegression compatible with both sklearn <1.10 (C) and >=1.10 (alpha)."""
    params = inspect.signature(LogisticRegression.__init__).parameters
    if "alpha" in params:
        return LogisticRegression(max_iter=1000, alpha=0.25)
    return LogisticRegression(max_iter=1000, C=4.0)


class HybridCategorizer:
    """Combines high-precision rules with a TF-IDF + Logistic Regression classifier."""

    def __init__(self) -> None:
        self.pipeline: Pipeline = Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
                ("clf", _make_logreg()),
            ]
        )
        self.metrics: dict[str, Any] = {}
        self._fit()

    def _clean_text(self, text: str) -> str:
        t = str(text).lower()
        t = re.sub(r"\b\d+\b", " ", t)
        t = re.sub(r"[^a-z\s]", " ", t)
        return re.sub(r"\s+", " ", t).strip()

    def _fit(self) -> None:
        texts = [self._clean_text(t) for t, _ in TRAINING_EXAMPLES]
        labels = [lbl for _, lbl in TRAINING_EXAMPLES]

        # Hold-out evaluation for transparent ML metrics
        X_tr, X_te, y_tr, y_te = train_test_split(
            texts, labels, test_size=0.25, random_state=42, stratify=labels
        )
        eval_pipe = Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
                ("clf", _make_logreg()),
            ]
        )
        eval_pipe.fit(X_tr, y_tr)
        preds = eval_pipe.predict(X_te)
        self.metrics = {
            "accuracy": round(float(accuracy_score(y_te, preds)) * 100, 1),
            "macro_f1": round(float(f1_score(y_te, preds, average="macro")) * 100, 1),
            "train_samples": len(TRAINING_EXAMPLES),
            "test_samples": len(X_te),
            "num_classes": len(set(labels)),
        }

        # Refit final model on 100% of training examples
        self.pipeline.fit(texts, labels)

    def predict_one(
        self,
        merchant: str,
        raw_description: str,
        txn_type: str = "DEBIT",
    ) -> tuple[str, str, float]:
        """Return (category_name, source ['RULE'|'ML'], confidence)."""
        combined = f"{merchant} {raw_description}".lower()

        # Respect credit/debit direction for income keywords
        if txn_type == "CREDIT":
            if any(k in combined for k in ("cashback", "refund", "reversal", "reward")):
                return "Refunds & Cashback", "RULE", 0.98
            if any(k in combined for k in ("salary", "stipend", "freelance", "upwork", "payroll", "dividend")):
                return "Salary & Income", "RULE", 0.98

        # Check deterministic keyword rules first (avoid matching income rules on debits)
        for keywords, cat in KEYWORD_RULES:
            if txn_type == "DEBIT" and cat in ("Salary & Income", "Refunds & Cashback"):
                continue
            if any(k in combined for k in keywords):
                return cat, "RULE", 0.96

        # Fallback: ML prediction using TF-IDF + Logistic Regression
        cleaned = self._clean_text(combined)
        probs = self.pipeline.predict_proba([cleaned])[0]
        classes = list(self.pipeline.classes_)
        best_idx = int(probs.argmax())
        best_cat = str(classes[best_idx])
        best_conf = float(probs[best_idx])

        # Prevent assigning income category to a debit transaction
        if txn_type == "DEBIT" and best_cat in ("Salary & Income", "Refunds & Cashback"):
            best_cat = "Transfers & Others"
            best_conf = min(best_conf, 0.65)

        return best_cat, "ML", round(best_conf, 2)

    def categorize_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        cats, sources, confs = [], [], []
        for row in out.to_dict(orient="records"):
            c, s, conf = self.predict_one(
                row.get("merchant", ""),
                row.get("raw_description", ""),
                row.get("txn_type", "DEBIT"),
            )
            cats.append(c)
            sources.append(s)
            confs.append(conf)
        out["category"] = cats
        out["categorization_source"] = sources
        out["confidence"] = confs
        return out


_CACHED_MODEL: HybridCategorizer | None = None


def get_categorizer() -> HybridCategorizer:
    global _CACHED_MODEL
    if _CACHED_MODEL is None:
        _CACHED_MODEL = HybridCategorizer()
    return _CACHED_MODEL
