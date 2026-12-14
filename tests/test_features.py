import pandas as pd

from src.features.feature_engineering import engineer_features


def test_engineer_features_creates_expected_columns():
    df = pd.DataFrame({
        "step": [25],
        "type": ["TRANSFER"],
        "amount": [1000.0],
        "nameOrig": ["C1001"],
        "nameDest": ["C2001"],
        "isFlaggedFraud": [0],
    })

    out = engineer_features(df)

    expected_columns = [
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

    assert list(out.columns) == expected_columns
    assert out.loc[0, "transaction_hour"] == 1
    assert out.loc[0, "log_amount"] > 0
    assert out.loc[0, "sender_previous_count"] == 0
    assert out.loc[0, "time_since_previous_transaction"] == -1