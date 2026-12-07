"""Rule-based and natural-language parser for converting text into customer features."""

import re
from typing import Any

from app.preprocessing import FEATURE_COLUMNS
from app.schemas import CustomerFeatures, TextParseResponse

DEFAULT_FEATURES: dict[str, Any] = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 70.0,
    "TotalCharges": 840.0,
}

FIELD_ALIASES: dict[str, list[str]] = {
    "gender": ["gender", "sex"],
    "SeniorCitizen": ["seniorcitizen", "senior citizen", "senior"],
    "Partner": ["partner", "married"],
    "Dependents": ["dependents", "dependent"],
    "tenure": ["tenure", "months"],
    "PhoneService": ["phoneservice", "phone service", "phone"],
    "MultipleLines": ["multiplelines", "multiple lines"],
    "InternetService": ["internetservice", "internet service", "internet"],
    "OnlineSecurity": ["onlinesecurity", "online security"],
    "OnlineBackup": ["onlinebackup", "online backup"],
    "DeviceProtection": ["deviceprotection", "device protection"],
    "TechSupport": ["techsupport", "tech support"],
    "StreamingTV": ["streamingtv", "streaming tv"],
    "StreamingMovies": ["streamingmovies", "streaming movies"],
    "Contract": ["contract", "contract type"],
    "PaperlessBilling": ["paperlessbilling", "paperless billing", "paperless"],
    "PaymentMethod": ["paymentmethod", "payment method", "payment"],
    "MonthlyCharges": ["monthlycharges", "monthly charges", "monthly charge", "monthly"],
    "TotalCharges": ["totalcharges", "total charges", "total charge", "total"],
}


def _normalize_yes_no(val: str) -> str | None:
    v = val.strip().lower()
    if v in {"yes", "y", "true", "1"}:
        return "Yes"
    if v in {"no", "n", "false", "0"}:
        return "No"
    if "no internet" in v:
        return "No internet service"
    if "no phone" in v:
        return "No phone service"
    return None


def _parse_key_value_lines(text: str) -> dict[str, Any]:
    """Extract explicit key: value or key = value pairs from text."""
    found: dict[str, Any] = {}
    alias_lookup: dict[str, str] = {}
    for canonical, aliases in FIELD_ALIASES.items():
        for alias in aliases:
            alias_lookup[alias.lower()] = canonical

    for raw_line in re.split(r"[\r\n;]+", text):
        line = raw_line.strip()
        if not line:
            continue
        match = re.match(r"^([A-Za-z0-9 _-]+?)\s*[:=]\s*(.+)$", line)
        if not match:
            continue
        raw_key = re.sub(r"\s+", " ", match.group(1).strip().lower())
        raw_val = match.group(2).strip().rstrip(",.")
        canonical = alias_lookup.get(raw_key) or alias_lookup.get(raw_key.replace(" ", ""))
        if not canonical:
            continue

        val_lower = raw_val.lower()
        if canonical == "gender":
            if "female" in val_lower or val_lower == "f":
                found[canonical] = "Female"
            elif "male" in val_lower or val_lower == "m":
                found[canonical] = "Male"
        elif canonical == "SeniorCitizen":
            if val_lower in {"1", "yes", "y", "true"}:
                found[canonical] = 1
            elif val_lower in {"0", "no", "n", "false"}:
                found[canonical] = 0
        elif canonical == "tenure":
            num = re.search(r"(\d+)", raw_val)
            if num:
                found[canonical] = max(0, min(120, int(num.group(1))))
        elif canonical in {"MonthlyCharges", "TotalCharges"}:
            num = re.search(r"(\d+(?:\.\d+)?)", raw_val.replace(",", ""))
            if num:
                found[canonical] = float(num.group(1))
        elif canonical == "InternetService":
            if "fiber" in val_lower:
                found[canonical] = "Fiber optic"
            elif "dsl" in val_lower:
                found[canonical] = "DSL"
            elif "no" in val_lower:
                found[canonical] = "No"
        elif canonical == "Contract":
            if "two" in val_lower or "2" in val_lower:
                found[canonical] = "Two year"
            elif "one" in val_lower or "1" in val_lower:
                found[canonical] = "One year"
            elif "month" in val_lower:
                found[canonical] = "Month-to-month"
        elif canonical == "PaymentMethod":
            if "electronic" in val_lower:
                found[canonical] = "Electronic check"
            elif "mailed" in val_lower:
                found[canonical] = "Mailed check"
            elif "bank" in val_lower:
                found[canonical] = "Bank transfer (automatic)"
            elif "credit" in val_lower:
                found[canonical] = "Credit card (automatic)"
        else:
            yn = _normalize_yes_no(raw_val)
            if yn is not None:
                found[canonical] = yn

    return found


def _parse_natural_language(text: str, found: dict[str, Any]) -> None:
    """Fill remaining fields from free-form descriptive text."""
    lower = text.lower()

    if "gender" not in found:
        if re.search(r"\bfemale\b|\bwoman\b|\bshe\b", lower):
            found["gender"] = "Female"
        elif re.search(r"\bmale\b|\bman\b|\bhe\b", lower):
            found["gender"] = "Male"

    if "SeniorCitizen" not in found:
        if re.search(r"\bnot a senior\b|\bnon[- ]senior\b", lower):
            found["SeniorCitizen"] = 0
        elif re.search(r"\bsenior citizen\b|\bsenior\b|\belderly\b", lower):
            found["SeniorCitizen"] = 1

    if "Partner" not in found:
        if re.search(r"\bno partner\b|\bsingle\b|\bwithout a partner\b", lower):
            found["Partner"] = "No"
        elif re.search(r"\bhas partner\b|\bwith partner\b|\bmarried\b", lower):
            found["Partner"] = "Yes"

    if "Dependents" not in found:
        if re.search(r"\bno dependents\b|\bwithout dependents\b", lower):
            found["Dependents"] = "No"
        elif re.search(r"\bhas dependents\b|\bwith dependents\b|\bdependents\b", lower):
            found["Dependents"] = "Yes"

    if "tenure" not in found:
        m = re.search(r"(\d+)\s*(?:months?|mos?)\s*(?:of\s*)?(?:tenure)?", lower)
        if not m:
            m = re.search(r"tenure\s*(?:of|is|:)?\s*(\d+)", lower)
        if m:
            found["tenure"] = max(0, min(120, int(m.group(1))))
        else:
            yr = re.search(r"(\d+)\s*years?\s*(?:with us|tenure|customer)", lower)
            if yr:
                found["tenure"] = max(0, min(120, int(yr.group(1)) * 12))

    if "Contract" not in found:
        if re.search(r"two[- ]year|2[- ]year", lower):
            found["Contract"] = "Two year"
        elif re.search(r"one[- ]year|1[- ]year", lower):
            found["Contract"] = "One year"
        elif re.search(r"month[- ]to[- ]month|monthly contract", lower):
            found["Contract"] = "Month-to-month"

    if "InternetService" not in found:
        if "fiber" in lower:
            found["InternetService"] = "Fiber optic"
        elif "dsl" in lower:
            found["InternetService"] = "DSL"
        elif re.search(r"\bno internet\b", lower):
            found["InternetService"] = "No"

    if "PaymentMethod" not in found:
        if "electronic check" in lower or "e-check" in lower:
            found["PaymentMethod"] = "Electronic check"
        elif "mailed check" in lower:
            found["PaymentMethod"] = "Mailed check"
        elif "bank transfer" in lower:
            found["PaymentMethod"] = "Bank transfer (automatic)"
        elif "credit card" in lower:
            found["PaymentMethod"] = "Credit card (automatic)"

    if "PaperlessBilling" not in found:
        if re.search(r"\bno paperless\b|\bpaper billing\b", lower):
            found["PaperlessBilling"] = "No"
        elif "paperless" in lower:
            found["PaperlessBilling"] = "Yes"

    if "MonthlyCharges" not in found:
        m = re.search(r"monthly\s*(?:charges?|bill|fee)?\s*(?:of|is|:)?\s*\$?\s*(\d+(?:\.\d+)?)", lower)
        if not m:
            m = re.search(r"\$\s*(\d+(?:\.\d+)?)\s*(?:/\s*mo|per\s*month|monthly)", lower)
        if m:
            found["MonthlyCharges"] = float(m.group(1))

    if "TotalCharges" not in found:
        m = re.search(r"total\s*(?:charges?|billed|spent)?\s*(?:of|is|:)?\s*\$?\s*(\d+(?:\.\d+)?)", lower)
        if m:
            found["TotalCharges"] = float(m.group(1))

    service_phrases = {
        "PhoneService": ["phone service"],
        "MultipleLines": ["multiple lines"],
        "OnlineSecurity": ["online security"],
        "OnlineBackup": ["online backup"],
        "DeviceProtection": ["device protection"],
        "TechSupport": ["tech support"],
        "StreamingTV": ["streaming tv"],
        "StreamingMovies": ["streaming movies"],
    }
    for field, phrases in service_phrases.items():
        if field in found:
            continue
        for phrase in phrases:
            if re.search(rf"\b(?:no|without)\s+{phrase}\b", lower):
                found[field] = "No"
                break
            if re.search(rf"\b(?:has|with|uses|includes|enabled)\s+{phrase}\b|\b{phrase}\b", lower):
                found[field] = "Yes"
                break


def parse_customer_text(text: str) -> TextParseResponse:
    """Parse raw text into validated CustomerFeatures with missing/inferred tracking."""
    found = _parse_key_value_lines(text)
    _parse_natural_language(text, found)

    extracted_fields = [col for col in FEATURE_COLUMNS if col in found]
    inferred_fields: list[str] = []

    merged = dict(DEFAULT_FEATURES)
    merged.update(found)

    # Infer TotalCharges from tenure * MonthlyCharges if not explicitly provided
    if "TotalCharges" not in found and ("tenure" in found or "MonthlyCharges" in found):
        merged["TotalCharges"] = round(float(merged["tenure"]) * float(merged["MonthlyCharges"]), 2)
        inferred_fields.append("TotalCharges")

    missing_fields = [
        col for col in FEATURE_COLUMNS if col not in found and col not in inferred_fields
    ]

    validated = CustomerFeatures(**merged)
    return TextParseResponse(
        features=validated,
        extracted_fields=extracted_fields,
        missing_fields=missing_fields,
        inferred_fields=inferred_fields,
    )
