"""Train and export the Customer Churn Prediction ML pipeline."""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from app.preprocessing import (
    CATEGORICAL_COLUMNS,
    FEATURE_COLUMNS,
    NUMERIC_COLUMNS,
    clean_customer_dataframe,
)

ROOT_DIR = Path(__file__).resolve().parent
DATA_PATH = ROOT_DIR / "Customer_data.xlsx"
MODELS_DIR = ROOT_DIR / "models"


def build_preprocessor() -> ColumnTransformer:
    """Build the ColumnTransformer for numeric and categorical features."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_COLUMNS),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_COLUMNS,
            ),
        ]
    )


def train_and_export() -> None:
    """Load dataset, train models, evaluate, and save the best pipeline."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_excel(DATA_PATH)
    df = df.dropna().copy()
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    X = df[FEATURE_COLUMNS]
    y = df["Churn"].map({"Yes": 1, "No": 0})

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    cleaner = FunctionTransformer(clean_customer_dataframe, validate=False)

    # 1. Logistic Regression pipeline
    logreg_pipeline = Pipeline(
        steps=[
            ("clean", cleaner),
            ("preprocess", build_preprocessor()),
            ("model", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    logreg_pipeline.fit(X_train, y_train)
    logreg_preds = logreg_pipeline.predict(X_test)
    logreg_probs = logreg_pipeline.predict_proba(X_test)[:, 1]
    logreg_acc = accuracy_score(y_test, logreg_preds)
    logreg_auc = roc_auc_score(y_test, logreg_probs)

    # 2. Random Forest pipeline with GridSearchCV
    rf_pipeline = Pipeline(
        steps=[
            ("clean", cleaner),
            ("preprocess", build_preprocessor()),
            ("model", RandomForestClassifier(random_state=42)),
        ]
    )
    rf_param_grid = {
        "model__n_estimators": [100, 150],
        "model__max_depth": [5, 10],
        "model__min_samples_split": [2, 5],
    }
    rf_gs = GridSearchCV(
        rf_pipeline,
        rf_param_grid,
        cv=3,
        scoring="accuracy",
        n_jobs=1,
    )
    rf_gs.fit(X_train, y_train)
    best_rf = rf_gs.best_estimator_
    rf_preds = best_rf.predict(X_test)
    rf_probs = best_rf.predict_proba(X_test)[:, 1]
    rf_acc = accuracy_score(y_test, rf_preds)
    rf_auc = roc_auc_score(y_test, rf_probs)

    print(f"Logistic Regression -> Accuracy: {logreg_acc:.4f}, ROC-AUC: {logreg_auc:.4f}")
    print(f"Random Forest       -> Accuracy: {rf_acc:.4f}, ROC-AUC: {rf_auc:.4f}")
    print(f"Random Forest Best Params: {rf_gs.best_params_}")

    if rf_acc >= logreg_acc:
        best_name = "RandomForestClassifier"
        best_pipeline = best_rf
        best_acc = rf_acc
        best_auc = rf_auc
        best_preds = rf_preds
    else:
        best_name = "LogisticRegression"
        best_pipeline = logreg_pipeline
        best_acc = logreg_acc
        best_auc = logreg_auc
        best_preds = logreg_preds

    print(f"\nSelected Model: {best_name}")
    print(classification_report(y_test, best_preds, target_names=["No", "Yes"]))

    # Extract feature importances / coefficients for explainability
    preprocessor = best_pipeline.named_steps["preprocess"]
    feature_names = list(preprocessor.get_feature_names_out())
    model_step = best_pipeline.named_steps["model"]
    if hasattr(model_step, "feature_importances_"):
        raw_scores = model_step.feature_importances_
    else:
        raw_scores = abs(model_step.coef_[0])

    # Aggregate one-hot feature importances back to original column names
    aggregated_importance: dict[str, float] = {col: 0.0 for col in FEATURE_COLUMNS}
    for fname, score in zip(feature_names, raw_scores):
        clean_name = fname.split("__", 1)[-1]
        matched = next(
            (col for col in FEATURE_COLUMNS if clean_name == col or clean_name.startswith(f"{col}_")),
            clean_name,
        )
        aggregated_importance[matched] = aggregated_importance.get(matched, 0.0) + float(score)

    total_imp = sum(aggregated_importance.values()) or 1.0
    normalized_importance = {
        k: round(v / total_imp, 4)
        for k, v in sorted(aggregated_importance.items(), key=lambda x: x[1], reverse=True)
    }

    pipeline_path = MODELS_DIR / "churn_pipeline.joblib"
    joblib.dump(best_pipeline, pipeline_path)

    metadata = {
        "selected_model": best_name,
        "test_accuracy": round(float(best_acc), 4),
        "test_roc_auc": round(float(best_auc), 4),
        "logreg_accuracy": round(float(logreg_acc), 4),
        "rf_accuracy": round(float(rf_acc), 4),
        "rf_best_params": rf_gs.best_params_,
        "feature_columns": FEATURE_COLUMNS,
        "feature_importance": normalized_importance,
    }
    metadata_path = MODELS_DIR / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved pipeline to {pipeline_path}")
    print(f"Saved metadata to {metadata_path}")


if __name__ == "__main__":
    train_and_export()
