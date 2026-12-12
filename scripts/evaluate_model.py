from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse
import pandas as pd

from src.data.load_data import load_paysim
from src.features.feature_engineering import engineer_features
from src.models.model_registry import load_artifact, load_metadata
from src.models.evaluate import evaluate_binary
from src.utils.config import resolve_path


parser = argparse.ArgumentParser()
parser.add_argument("--data", default="data/sample/paysim_demo.csv")
parser.add_argument("--model", default="models/fraud_pipeline.joblib")
args = parser.parse_args()
df = load_paysim(resolve_path(args.data))
pipeline = load_artifact(args.model)
metadata = load_metadata("models/model_metadata.json")
X = engineer_features(df)
prob = pipeline.predict_proba(X)[:, 1]
threshold = metadata.get("thresholds", {}).get("high_threshold", 0.5)
print(evaluate_binary(df["isFraud"], prob, threshold=threshold))
