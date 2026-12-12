from __future__ import annotations

import uuid
import os

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from api.schemas import PredictionResponse, TransactionRequest
from database.crud import list_predictions, save_prediction
from database.connection import get_db
from src.explainability.shap_explainer import explain_pipeline_prediction
from src.features.feature_engineering import build_inference_frame
from src.models.model_registry import load_artifact
from src.models.predict import model_paths, predict_one

router = APIRouter(tags=["predictions"])


@router.post("/predict", response_model=PredictionResponse)
def predict_transaction(payload: TransactionRequest, db: Session | None = Depends(get_db)):
    data = payload.model_dump()
    transaction_id = f"TXN_{uuid.uuid4().hex[:10].upper()}"
    try:
        probability, risk, decision, metadata = predict_one(data)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc

    explanation = []
    try:
        artifact_path, _ = model_paths()
        pipeline = load_artifact(artifact_path)
        features = build_inference_frame(data)
        explanation = explain_pipeline_prediction(pipeline, features)
    except Exception:
        explanation = []

    persisted = False
    try:
        if db is None:
            if os.getenv("REQUIRE_DATABASE", "false").lower() == "true":
                raise RuntimeError("DATABASE_URL is not configured.")
        else:
            save_prediction(
                db,
                transaction_id=transaction_id,
                transaction_type=data["transaction_type"],
                amount=data["amount"],
                step=data["step"],
                is_flagged_fraud=data.get("is_flagged_fraud", 0),
                fraud_probability=probability,
                risk_level=risk,
                decision=decision,
                model_version=str(metadata.get("model_version", os.getenv("MODEL_VERSION", "unknown"))),
                explanation=explanation,
                origin_id=data.get("origin_id"),
                destination_id=data.get("destination_id"),
            )
            persisted = True
    except Exception as exc:
        if db is not None:
            db.rollback()
        if os.getenv("REQUIRE_DATABASE", "false").lower() == "true":
            raise HTTPException(status_code=503, detail="Prediction generated but database persistence failed.") from exc

    return PredictionResponse(
        transaction_id=transaction_id,
        fraud_probability=probability,
        risk_level=risk,
        decision=decision,
        model_version=str(metadata.get("model_version", "unknown")),
        explanation=explanation,
        persisted=persisted,
        demo_warning=metadata.get("warning"),
        triggered_rules=metadata.get("triggered_rules", []),
    )


@router.get("/predictions")
def get_predictions(limit: int = Query(default=50, ge=1, le=500), risk: str | None = None, db: Session | None = Depends(get_db)):
    if db is None:
        return {"items": []}
    return {"items": list_predictions(db, limit=limit, risk=risk)}
