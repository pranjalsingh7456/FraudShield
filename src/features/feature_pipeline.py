from __future__ import annotations

import pandas as pd

from src.features.feature_engineering import engineer_features


def transform_raw_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series | None]:
    features = engineer_features(df)
    target = df["isFraud"] if "isFraud" in df.columns else None
    return features, target
