import pandas as pd

from src.features.feature_engineering import engineer_features


def test_engineer_features_creates_expected_columns():
    df = pd.DataFrame({
        "step": [25], "type": ["TRANSFER"], "amount": [1000.0], "isFlaggedFraud": [0]
    })
    out = engineer_features(df)
    assert list(out.columns) == [
        "amount", "log_amount", "step", "transaction_hour", "day_index",
        "is_weekend", "type", "is_flagged_fraud",
    ]
    assert out.loc[0, "transaction_hour"] == 1
    assert out.loc[0, "log_amount"] > 0
