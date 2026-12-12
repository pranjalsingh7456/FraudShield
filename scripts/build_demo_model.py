from __future__ import annotations

import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import json

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.data.validate_data import validate_paysim
from src.features.feature_engineering import engineer_features
from src.models.evaluate import evaluate_binary
from src.models.model_registry import save_artifact, save_metadata
from src.preprocessing.preprocess import build_preprocessor


data_path = ROOT / "data/sample/paysim_demo.csv"
df = pd.read_csv(data_path)
validate_paysim(df)
X = engineer_features(df)
y = df["isFraud"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
positives = max(int(y_train.sum()), 1)
negatives = max(int((y_train == 0).sum()), 1)
pipeline = Pipeline([
    ("preprocessor", build_preprocessor(scale_numeric=False)),
    ("model", XGBClassifier(
        n_estimators=100, max_depth=3, learning_rate=0.08, subsample=0.9,
        colsample_bytree=0.9, eval_metric="logloss", scale_pos_weight=negatives/positives,
        random_state=42, n_jobs=2,
    )),
])
pipeline.fit(X_train, y_train)
prob = pipeline.predict_proba(X_test)[:, 1]
# This artifact is intentionally a SMOKE-TEST model, not a real PaySim model.
metrics = evaluate_binary(y_test, prob, threshold=0.5)
metadata = {
    "demo": True,
    "model_version": "demo-0.1.0",
    "model_name": "XGBoost (demo smoke-test)",
    "thresholds": {"low_max": 0.30, "high_threshold": 0.50, "strategy": "fixed demo threshold"},
    "metrics": metrics,
    "data_source": "data/sample/paysim_demo.csv",
    "warning": "This model is trained on a tiny synthetic smoke-test dataset. Train on PaySim before portfolio use.",
}
save_artifact(pipeline, "models/demo_fraud_pipeline.joblib")
save_metadata(metadata, "models/demo_model_metadata.json")
print(json.dumps(metadata, indent=2))
