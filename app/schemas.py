"""Pydantic schemas for customer churn API requests and responses."""

from typing import Literal

from pydantic import BaseModel, Field


class CustomerFeatures(BaseModel):
    """Validated 19 input features required by the churn prediction pipeline."""

    gender: Literal["Male", "Female"]
    SeniorCitizen: Literal[0, 1]
    Partner: Literal["Yes", "No"]
    Dependents: Literal["Yes", "No"]
    tenure: int = Field(ge=0, le=120, description="Months the customer has stayed")
    PhoneService: Literal["Yes", "No"]
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Literal["Yes", "No", "No internet service"]
    OnlineBackup: Literal["Yes", "No", "No internet service"]
    DeviceProtection: Literal["Yes", "No", "No internet service"]
    TechSupport: Literal["Yes", "No", "No internet service"]
    StreamingTV: Literal["Yes", "No", "No internet service"]
    StreamingMovies: Literal["Yes", "No", "No internet service"]
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: Literal["Yes", "No"]
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    MonthlyCharges: float = Field(ge=0.0, le=10000.0)
    TotalCharges: float = Field(ge=0.0, le=100000.0)


class TextParseRequest(BaseModel):
    """Raw text input to parse into structured customer features."""

    text: str = Field(min_length=1, max_length=10000)


class TextParseResponse(BaseModel):
    """Parsed customer features along with missing/inferred field metadata."""

    features: CustomerFeatures
    extracted_fields: list[str]
    missing_fields: list[str]
    inferred_fields: list[str]


class RiskDriver(BaseModel):
    """A top feature contributing to the prediction."""

    feature: str
    value: str
    importance: float
    note: str


class PredictionResponse(BaseModel):
    """Churn prediction output from the ML pipeline."""

    churn_prediction: Literal["Yes", "No"]
    churn_probability: float
    risk_level: Literal["Low", "Medium", "High"]
    model_name: str
    model_accuracy: float
    top_drivers: list[RiskDriver]
