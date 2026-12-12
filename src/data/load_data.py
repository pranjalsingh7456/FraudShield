from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.utils.config import load_yaml, resolve_path

REQUIRED_COLUMNS = [
    "step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig",
    "nameDest", "oldbalanceDest", "newbalanceDest", "isFraud", "isFlaggedFraud",
]


def default_raw_path() -> Path:
    cfg = load_yaml("config/config.yaml")
    return resolve_path(cfg["data"]["raw_path"])


def load_paysim(path: str | Path | None = None) -> pd.DataFrame:
    csv_path = Path(path) if path else default_raw_path()
    if not csv_path.exists():
        raise FileNotFoundError(
            f"PaySim dataset not found at {csv_path}. "
            "Download it from Kaggle and place the CSV in data/raw/."
        )
    return pd.read_csv(csv_path)


def load_training_sample(
    path: str | Path,
    normal_fraction: float = 0.05,
    random_state: int = 42,
    chunksize: int = 200_000,
) -> pd.DataFrame:
    """Read a manageable training subset, keeping all known fraud rows.

    This is intentionally a simple memory-conscious strategy for a student laptop.
    Validation/test performance should be interpreted against the sampled corpus.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    chunks: list[pd.DataFrame] = []
    for chunk in pd.read_csv(path, chunksize=chunksize):
        fraud = chunk[chunk["isFraud"] == 1]
        normal = chunk[chunk["isFraud"] == 0]
        if not normal.empty:
            normal = normal.sample(frac=normal_fraction, random_state=random_state)
        kept = pd.concat([fraud, normal], ignore_index=True)
        chunks.append(kept)
    if not chunks:
        raise ValueError("No rows were loaded from the dataset.")
    df = pd.concat(chunks, ignore_index=True)
    return df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
