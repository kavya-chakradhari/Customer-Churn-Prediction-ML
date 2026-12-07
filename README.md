# Customer-Churn-Prediction-ML

Predicts which customers are likely to churn using demographics, account details, and usage patterns, enabling businesses to take proactive retention actions.

Includes a scikit-learn training pipeline and a FastAPI web application with a lightweight HTML/CSS/JS interface supporting both **structured form** and **text** inputs.

## Project Structure

```text
Customer-Churn-Prediction-ML/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI app serving the UI and prediction API
│   ├── parser.py            # Key-value & natural-language text parser
│   ├── preprocessing.py     # Shared data cleaning & feature definitions
│   └── schemas.py           # Pydantic request/response schemas
├── models/
│   ├── churn_pipeline.joblib
│   └── metadata.json
├── static/
│   ├── index.html           # Lightweight web UI
│   ├── styles.css
│   └── app.js
├── train.py                 # Trains, evaluates, and exports the ML pipeline
├── requirements.txt
├── Customer_data.xlsx
├── Churn prediction ML_2 (1).ipynb
└── Data Information.docx (1).pdf
```

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. (Optional) Retrain and export the ML pipeline:
   ```bash
   python train.py
   ```
   This trains and evaluates `LogisticRegression` (80.38% test accuracy, 0.8379 ROC-AUC) and `RandomForestClassifier` with `GridSearchCV` (79.15% test accuracy, 0.8317 ROC-AUC) on `Customer_data.xlsx`, then saves the selected pipeline to `models/churn_pipeline.joblib` and metrics to `models/metadata.json`.

## Run the Web Application

Start the FastAPI server:
```bash
uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000` in your browser.

### Input Modes
- **Structured Form**: Enter all 19 customer features across Demographics, Account & Billing, and Subscribed Services (with quick High-Risk and Loyal Customer presets).
- **Text Input**: Paste key-value pairs (e.g., `Contract: Month-to-month`) or a natural-language customer summary. You can **Parse & Review in Form** or **Parse & Predict** directly.

## API Endpoints

- `GET /api/health` — Returns model readiness, selected model name, and test accuracy.
- `POST /api/parse-text` — Parses raw text into validated customer features and reports extracted, inferred, and missing fields.
- `POST /api/predict` — Runs the trained pipeline on the 19 customer features and returns churn prediction (`Yes`/`No`), probability (`%`), risk level (`Low`/`Medium`/`High`), and top risk drivers.
