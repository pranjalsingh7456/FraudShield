from __future__ import annotations

import numpy as np
import pandas as pd


MODEL_INPUT_COLUMNS = [
    "amount",
    "log_amount",
    "step",
    "transaction_hour",
    "type",
    "sender_previous_count",
    "sender_previous_avg_amount",
    "amount_vs_sender_avg",
    "time_since_previous_transaction",
    "receiver_previous_count",
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create fraud-detection features using information
    available at or before each transaction.
    """

    required = {
        "step",
        "type",
        "amount",
        "nameOrig",
        "nameDest",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns required for feature engineering: {sorted(missing)}"
        )

    work = df.copy()

    # Preserve original order
    work["_original_order"] = range(len(work))

    # Sort transactions chronologically for each sender
    work = (
        work.sort_values(
            ["nameOrig", "step", "_original_order"]
        )
        .reset_index(drop=True)
    )

    # -----------------------------
    # Basic transaction features
    # -----------------------------

    work["amount"] = pd.to_numeric(
        work["amount"],
        errors="coerce"
    ).fillna(0.0)

    work["step"] = pd.to_numeric(
        work["step"],
        errors="coerce"
    ).fillna(0).astype(int)

    work["log_amount"] = np.log1p(work["amount"])

    work["transaction_hour"] = work["step"] % 24

    # -----------------------------
    # Sender historical features
    # -----------------------------

    sender_group = work.groupby(
        "nameOrig",
        sort=False
    )

    # Number of previous transactions
    work["sender_previous_count"] = (
        sender_group.cumcount()
    )

    # Previous cumulative transaction amount
    previous_amount_sum = (
        sender_group["amount"]
        .cumsum()
        .sub(work["amount"])
    )

    # Previous average transaction amount
    work["sender_previous_avg_amount"] = (
        previous_amount_sum
        / work["sender_previous_count"].replace(
            0,
            np.nan
        )
    )

    # Current amount compared with sender's history
    work["amount_vs_sender_avg"] = (
        work["amount"]
        / work["sender_previous_avg_amount"].replace(
            0,
            np.nan
        )
    )

    work["amount_vs_sender_avg"] = (
        work["amount_vs_sender_avg"]
        .replace(
            [np.inf, -np.inf],
            np.nan
        )
        .fillna(0.0)
    )

    # Time since sender's previous transaction
    previous_sender_step = (
        sender_group["step"].shift(1)
    )

    work["time_since_previous_transaction"] = (
        work["step"] - previous_sender_step
    )

    work["time_since_previous_transaction"] = (
        work["time_since_previous_transaction"]
        .fillna(-1)
    )

    # -----------------------------
    # Receiver historical feature
    # -----------------------------

    work["receiver_previous_count"] = (
        work.groupby(
            "nameDest",
            sort=False
        ).cumcount()
    )

    # -----------------------------
    # Return model features
    # -----------------------------

    features = work[
        MODEL_INPUT_COLUMNS
    ].copy()

    return features
def build_inference_frame(payload: dict) -> pd.DataFrame:
    row = {
        "step": payload.get("step", 1),
        "type": payload.get(
        "transaction_type",
        payload.get("type", "PAYMENT")),
        "amount": payload.get("amount", 0.0),
        "nameOrig": payload.get("nameOrig", "C_API_USER"),
        "oldbalanceOrg": payload.get("oldbalanceOrg", 0.0),
        "newbalanceOrig": payload.get("newbalanceOrig", 0.0),
        "nameDest": payload.get("nameDest", "C_API_DEST"),
        "oldbalanceDest": payload.get("oldbalanceDest", 0.0),
        "newbalanceDest": payload.get("newbalanceDest", 0.0),
        "isFlaggedFraud": payload.get("isFlaggedFraud", 0),
    }

    df = pd.DataFrame([row])

    features = engineer_features(df)

    for column in MODEL_INPUT_COLUMNS:
        if column not in features.columns:
            features[column] = 0

    features = features[MODEL_INPUT_COLUMNS]

    return features