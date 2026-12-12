from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

TransactionType = Literal["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]


class TransactionRequest(BaseModel):
    amount: float = Field(gt=0, description="Transaction amount")
    transaction_type: TransactionType
    step: int = Field(ge=1, le=100000, description="PaySim hour index")
    is_flagged_fraud: int = Field(default=0, ge=0, le=1)
    origin_id: str | None = Field(default=None, max_length=64)
    destination_id: str | None = Field(default=None, max_length=64)

    @field_validator("amount")
    @classmethod
    def finite_amount(cls, value: float) -> float:
        if not value == value or value in (float("inf"), float("-inf")):
            raise ValueError("amount must be finite")
        return value


class PredictionResponse(BaseModel):
    transaction_id: str
    fraud_probability: float
    risk_level: str
    decision: str
    model_version: str
    explanation: list[dict]
    persisted: bool
    demo_warning: str | None = None
