from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from database.models import AuditLog, ModelVersion, Prediction, Transaction


def save_prediction(
    db: Session,
    *,
    transaction_id: str,
    transaction_type: str,
    amount: float,
    step: int,
    is_flagged_fraud: int,
    fraud_probability: float,
    risk_level: str,
    decision: str,
    model_version: str,
    explanation: list[dict] | None,
    origin_id: str | None = None,
    destination_id: str | None = None,
) -> None:
    tx = Transaction(
        transaction_id=transaction_id,
        origin_id=origin_id,
        destination_id=destination_id,
        transaction_type=transaction_type,
        amount=amount,
        step=step,
        is_flagged_fraud=is_flagged_fraud,
    )
    pred = Prediction(
        transaction_id=transaction_id,
        fraud_probability=fraud_probability,
        risk_level=risk_level,
        decision=decision,
        model_version=model_version,
        explanation=explanation,
    )
    db.add(tx)
    db.add(pred)
    db.add(AuditLog(transaction_id=transaction_id, action="PREDICTION_CREATED", details=f"risk={risk_level}"))
    db.commit()


def list_predictions(db: Session, limit: int = 50, risk: str | None = None) -> list[dict[str, Any]]:
    stmt = select(Prediction, Transaction).join(Transaction, Prediction.transaction_id == Transaction.transaction_id)
    if risk:
        stmt = stmt.where(Prediction.risk_level == risk)
    stmt = stmt.order_by(Prediction.prediction_timestamp.desc()).limit(limit)
    rows = []
    for pred, tx in db.execute(stmt).all():
        rows.append({
            "prediction_id": pred.prediction_id,
            "transaction_id": pred.transaction_id,
            "amount": tx.amount,
            "transaction_type": tx.transaction_type,
            "step": tx.step,
            "fraud_probability": pred.fraud_probability,
            "risk_level": pred.risk_level,
            "decision": pred.decision,
            "model_version": pred.model_version,
            "prediction_timestamp": pred.prediction_timestamp.isoformat() if pred.prediction_timestamp else None,
            "explanation": pred.explanation,
        })
    return rows


def analytics_summary(db: Session) -> dict[str, Any]:
    total = db.scalar(select(func.count(Prediction.prediction_id))) or 0
    high = db.scalar(select(func.count(Prediction.prediction_id)).where(Prediction.risk_level == "HIGH")) or 0
    medium = db.scalar(select(func.count(Prediction.prediction_id)).where(Prediction.risk_level == "MEDIUM")) or 0
    low = db.scalar(select(func.count(Prediction.prediction_id)).where(Prediction.risk_level == "LOW")) or 0
    avg_prob = db.scalar(select(func.avg(Prediction.fraud_probability))) or 0.0
    by_type = {}
    for row in db.execute(
        select(Transaction.transaction_type, func.count(Prediction.prediction_id)).join(Prediction)
        .group_by(Transaction.transaction_type).order_by(func.count(Prediction.prediction_id).desc())
    ).all():
        by_type[row[0]] = int(row[1])
    return {
        "total_predictions": int(total),
        "high_risk": int(high),
        "medium_risk": int(medium),
        "low_risk": int(low),
        "fraud_rate": float(high / total) if total else 0.0,
        "average_fraud_probability": float(avg_prob),
        "predictions_by_type": by_type,
    }
