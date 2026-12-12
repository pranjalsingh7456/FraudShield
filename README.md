# FraudShield — Real-Time Fraud Detection & Risk Scoring Platform

FraudShield is a student-friendly end-to-end ML prototype that predicts fraud risk for PaySim-style financial transactions, exposes the model through FastAPI, stores predictions in PostgreSQL, and provides a Streamlit monitoring dashboard.

> **Important:** the repository includes a tiny smoke-test model only so the application wiring can be exercised immediately. Train on the public PaySim dataset before presenting model performance on a resume or deploying it as your portfolio result.

## What it does

```text
Transaction -> Feature Engineering -> ML Model -> Fraud Probability
                                              -> Risk Level / Decision
                                              -> SHAP Explanation
                                              -> PostgreSQL
```

## Dataset

PaySim is a synthetic mobile-money transaction dataset based on aggregated real financial logs. It has 6,362,620 rows and 11 columns in the commonly distributed Kaggle file. Each `step` represents one hour, and the dataset contains `isFraud` and `isFlaggedFraud` labels. The Kaggle documentation also warns not to use the cancelled-transaction balance columns (`oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest`) for fraud detection. See: https://www.kaggle.com/datasets/ealaxi/paysim1

## Model inputs used in this project

We intentionally keep the inference form aligned with the fields we can support safely from PaySim:
- amount
- transaction type
- step (hour index)
- isFlaggedFraud

Engineered features include log amount, transaction hour, day index and a simple weekend indicator. We do not use future transactions or the cancelled balance fields.

## Why accuracy is not the main metric

Fraud is highly imbalanced. A model can get high accuracy while missing most fraud. FraudShield reports precision, recall, F1, ROC-AUC, PR-AUC, false-positive rate, false-negative rate and confusion-matrix counts.

## Models

- Logistic Regression — baseline
- Random Forest — nonlinear baseline
- XGBoost — boosted-tree candidate

The training script chooses the production model using validation F1 after threshold analysis, then records actual test metrics in `reports/generated/model_comparison.csv`.

## Local setup — Windows / VS Code

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and adjust as needed. The project loads `.env` automatically.

### Download data

Download PaySim from Kaggle and put the CSV at:

`data/raw/PS_20174392719_1491204439457_log.csv`

The raw dataset is intentionally excluded from Git.

### Train the real model

```powershell
python scripts/train_model.py --data data/raw/PS_20174392719_1491204439457_log.csv --normal-fraction 0.05 --max-rows 350000
```

This reads the large file in chunks, keeps all fraud rows and samples a fraction of legitimate rows to make laptop training more practical. The resulting validation/test metrics are based on that sampled corpus, so document the training setup when reporting results.

### PostgreSQL + backend + dashboard

Easiest local route:

```powershell
docker compose up -d db
```

Set `DATABASE_URL` to:

`postgresql+psycopg://fraudshield:fraudshield@localhost:5432/fraudshield`

Then:

```powershell
python scripts/initialize_database.py
uvicorn api.main:app --reload
```

In a second terminal:

```powershell
streamlit run dashboard/app.py
```

Open:
- FastAPI docs: http://localhost:8000/docs
- Streamlit: http://localhost:8501

### Smoke-test app without real data

The repo includes a tiny synthetic demo dataset and smoke-test model. To point the API at it:

```powershell
$env:MODEL_PATH="models/demo_fraud_pipeline.joblib"
$env:REQUIRE_DATABASE="false"
uvicorn api.main:app --reload
```

Then open Streamlit and use **Live Fraud Check**. The UI warns that the model is only a smoke-test artifact.

### MLflow

After training:

```powershell
mlflow ui
```

Then open the local MLflow URL shown in the terminal.

### Tests

```powershell
pytest -q
```

### Docker

The included compose file runs PostgreSQL, FastAPI and Streamlit:

```powershell
docker compose up --build
```

### Deployment

See `docs/deployment.md`. The provided `render.yaml` keeps secrets out of Git and requires you to set `DATABASE_URL` and the dashboard `BACKEND_URL` in Render.

## Project structure

- `src/data` — loading, validation, temporal splitting
- `src/features` — reusable feature engineering
- `src/preprocessing` — sklearn preprocessing pipelines
- `src/models` — training, evaluation, thresholding, artifact loading
- `src/explainability` — SHAP
- `api` — FastAPI service
- `database` — SQLAlchemy models and CRUD
- `dashboard` — Streamlit UI
- `notebooks` — EDA and analysis workspaces
- `tests` — unit/API/database tests
- `docs` — architecture/API/database/deployment/model card

## Portfolio disclaimer

This is a portfolio prototype, not a bank production system. The dataset is synthetic, and the model does not prove that a real financial institution would achieve the same results.
