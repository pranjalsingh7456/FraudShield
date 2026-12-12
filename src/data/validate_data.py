from __future__ import annotations

import pandas as pd

from src.data.load_data import REQUIRED_COLUMNS

ALLOWED_TYPES = {"CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"}


def validate_paysim(df: pd.DataFrame) -> dict[str, object]:
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if df["isFraud"].dropna().isin([0, 1]).all() is False:
        raise ValueError("isFraud must contain only 0/1 labels.")
    invalid_types = sorted(set(df["type"].dropna().astype(str)) - ALLOWED_TYPES)
    if invalid_types:
        raise ValueError(f"Unexpected transaction types: {invalid_types}")
    if (df["amount"] < 0).any():
        raise ValueError("amount cannot contain negative values.")
    report = {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "missing_cells": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "fraud_count": int((df["isFraud"] == 1).sum()),
        "legitimate_count": int((df["isFraud"] == 0).sum()),
        "fraud_rate": float(df["isFraud"].mean()),
        "transaction_types": sorted(df["type"].dropna().unique().tolist()),
    }
    return report


def print_validation_report(report: dict[str, object]) -> None:
    for key, value in report.items():
        print(f"{key}: {value}")
