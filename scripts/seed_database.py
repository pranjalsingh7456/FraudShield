from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse
import pandas as pd

from database.connection import get_session_factory
from database.crud import save_prediction
from src.models.predict import predict_one


parser = argparse.ArgumentParser(description="Seed the database from a small CSV.")
parser.add_argument("--data", default="data/sample/paysim_demo.csv")
parser.add_argument("--model", default=None, help="Optional model artifact path")
args = parser.parse_args()
if args.model:
    os.environ["MODEL_PATH"] = args.model
elif not os.getenv("MODEL_PATH") and args.data.endswith("paysim_demo.csv"):
    os.environ["MODEL_PATH"] = "models/demo_fraud_pipeline.joblib"

df = pd.read_csv(args.data)
Session = get_session_factory()
db = Session()
try:
    for _, row in df.iterrows():
        payload = {
            "amount": float(row["amount"]),
            "transaction_type": str(row["type"]),
            "step": int(row["step"]),
            "is_flagged_fraud": int(row["isFlaggedFraud"]),
            "origin_id": str(row["nameOrig"]),
            "destination_id": str(row["nameDest"]),
        }
        prob, risk, decision, metadata = predict_one(payload)
        save_prediction(
            db,
            transaction_id=f"SEED_{int(row['step']):04d}_{str(row['nameOrig'])}",
            transaction_type=payload["transaction_type"], amount=payload["amount"], step=payload["step"],
            is_flagged_fraud=payload["is_flagged_fraud"], fraud_probability=prob, risk_level=risk,
            decision=decision, model_version=str(metadata.get("model_version", "unknown")),
            explanation=None, origin_id=payload["origin_id"], destination_id=payload["destination_id"],
        )
    print(f"Seeded {len(df)} predictions.")
finally:
    db.close()
