from __future__ import annotations

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from src.preprocessing.preprocess import build_preprocessor


def make_preprocessing_pipeline(scale_numeric: bool = False) -> Pipeline:
    preprocessor = build_preprocessor(scale_numeric=scale_numeric)
    return Pipeline([
        ("preprocessor", preprocessor),
    ])
