from __future__ import annotations

import pandas as pd


def numeric_distribution_shift(reference: pd.Series, current: pd.Series) -> dict[str, float]:
    ref_mean = float(reference.mean())
    cur_mean = float(current.mean())
    ref_std = float(reference.std()) or 1.0
    standardized_mean_shift = abs(cur_mean - ref_mean) / ref_std
    return {"reference_mean": ref_mean, "current_mean": cur_mean, "standardized_mean_shift": standardized_mean_shift}
