from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from database.crud import analytics_summary
from database.connection import get_db
from src.models.model_registry import load_metadata
from src.models.predict import model_paths

router = APIRouter(tags=["analytics"])


@router.get("/analytics")
def get_analytics(db: Session | None = Depends(get_db)):
    summary = analytics_summary(db) if db is not None else {
        "total_predictions": 0,
        "high_risk": 0,
        "medium_risk": 0,
        "low_risk": 0,
        "fraud_rate": 0.0,
        "average_fraud_probability": 0.0,
        "predictions_by_type": {},
    }
    _, metadata_path = model_paths()
    summary["model"] = load_metadata(metadata_path)
    return summary
