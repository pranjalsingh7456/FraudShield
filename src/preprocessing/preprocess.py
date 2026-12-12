from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC_COLUMNS = [
    "amount",
    "log_amount",
    "step",
    "transaction_hour",
    "sender_previous_count",
    "sender_previous_avg_amount",
    "amount_vs_sender_avg",
    "time_since_previous_transaction",
    "receiver_previous_count",
]

CATEGORICAL_COLUMNS = [
    "type",
]


def build_preprocessor(scale_numeric: bool = False) -> ColumnTransformer:
    numeric_transformer = "passthrough"

    if scale_numeric:
        numeric_transformer = StandardScaler()

    return ColumnTransformer(
        transformers=[
            (
                "num",
                numeric_transformer,
                NUMERIC_COLUMNS,
            ),
            (
                "cat",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                CATEGORICAL_COLUMNS,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )