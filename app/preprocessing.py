"""Shared preprocessing utilities for training and inference."""

import pandas as pd

SERVICE_COLUMNS_TO_CLEAN = [
    "MultipleLines",
    "OnlineBackup",
    "OnlineSecurity",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

CATEGORICAL_COLUMNS = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

NUMERIC_COLUMNS = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]

FEATURE_COLUMNS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]


def clean_customer_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize service labels and enforce expected column types."""
    cleaned = df.copy()
    for col in SERVICE_COLUMNS_TO_CLEAN:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].replace(
                {"No internet service": "No", "No phone service": "No"}
            )
    for col in NUMERIC_COLUMNS:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
    return cleaned[FEATURE_COLUMNS]
