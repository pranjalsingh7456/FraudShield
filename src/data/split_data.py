from __future__ import annotations

import pandas as pd


def temporal_split(df: pd.DataFrame, validation_fraction: float = 0.20, test_fraction: float = 0.20):
    if not 0 < validation_fraction < 1 or not 0 < test_fraction < 1:
        raise ValueError("Split fractions must be between 0 and 1.")
    if validation_fraction + test_fraction >= 1:
        raise ValueError("Validation + test fractions must be less than 1.")

    ordered = df.sort_values("step").reset_index(drop=True)
    unique_steps = sorted(ordered["step"].unique())
    if len(unique_steps) < 5:
        # Demo/smoke data is tiny; use row-order split while preserving temporal order.
        n = len(ordered)
        train_end = int(n * (1 - validation_fraction - test_fraction))
        val_end = int(n * (1 - test_fraction))
        return ordered.iloc[:train_end], ordered.iloc[train_end:val_end], ordered.iloc[val_end:]

    train_cut = unique_steps[int(len(unique_steps) * (1 - validation_fraction - test_fraction)) - 1]
    val_cut = unique_steps[int(len(unique_steps) * (1 - test_fraction)) - 1]
    train = ordered[ordered["step"] <= train_cut]
    val = ordered[(ordered["step"] > train_cut) & (ordered["step"] <= val_cut)]
    test = ordered[ordered["step"] > val_cut]
    return train, val, test
