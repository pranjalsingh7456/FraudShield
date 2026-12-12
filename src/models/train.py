from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.data.load_data import load_training_sample
from src.data.split_data import temporal_split
from src.data.validate_data import validate_paysim, print_validation_report
from src.features.feature_engineering import engineer_features
from src.models.evaluate import evaluate_binary, optimize_threshold
from src.models.model_registry import save_artifact, save_metadata
from src.preprocessing.preprocess import build_preprocessor
from src.utils.config import load_yaml, resolve_path
from src.utils.logger import get_logger

logger = get_logger(__name__)


def build_models(y_train):
    positives = max(int((y_train == 1).sum()), 1)
    negatives = max(int((y_train == 0).sum()), 1)
    scale_pos_weight = negatives / positives
    return {
        "logistic_regression": Pipeline([
            ("preprocessor", build_preprocessor(scale_numeric=True)),
            ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ]),
        "random_forest": Pipeline([
            ("preprocessor", build_preprocessor(scale_numeric=False)),
            ("model", RandomForestClassifier(
                n_estimators=180, class_weight="balanced_subsample", random_state=42,
                n_jobs=-1, min_samples_leaf=2,
            )),
        ]),
        "xgboost": Pipeline([
            ("preprocessor", build_preprocessor(scale_numeric=False)),
            ("model", XGBClassifier(
                n_estimators=220, max_depth=5, learning_rate=0.08, subsample=0.9,
                colsample_bytree=0.9, objective="binary:logistic", eval_metric="logloss",
                scale_pos_weight=scale_pos_weight, random_state=42, n_jobs=4,
            )),
        ]),
    }


def train(data_path: str, normal_fraction: float = 0.05, max_rows: int = 350000):
    cfg = load_yaml("config/config.yaml")
    model_cfg = load_yaml("config/model_config.yaml")
    df = load_training_sample(data_path, normal_fraction=normal_fraction, random_state=42)
    if len(df) > max_rows:
        fraud = df[df["isFraud"] == 1]
        normal = df[df["isFraud"] == 0].sample(n=max(0, max_rows - len(fraud)), random_state=42)
        df = pd.concat([fraud, normal], ignore_index=True).sort_values("step").reset_index(drop=True)
    report = validate_paysim(df)
    print_validation_report(report)

    train_df, val_df, test_df = temporal_split(
        df,
        validation_fraction=float(model_cfg["training"]["validation_fraction"]),
        test_fraction=float(model_cfg["training"]["test_fraction"]),
    )
    X_train, y_train = engineer_features(train_df), train_df["isFraud"]
    X_val, y_val = engineer_features(val_df), val_df["isFraud"]
    X_test, y_test = engineer_features(test_df), test_df["isFraud"]
    logger.info("Rows: train=%s val=%s test=%s", len(X_train), len(X_val), len(X_test))

    mlflow.set_experiment("FraudShield")
    results = []
    best_name = None
    best_f1 = -1.0
    best_pipeline = None
    best_threshold = 0.5
    threshold_table = None

    models = build_models(y_train)
    for name, pipeline in models.items():
        with mlflow.start_run(run_name=name):
            pipeline.fit(X_train, y_train)
            val_prob = pipeline.predict_proba(X_val)[:, 1]
            high_threshold, threshold_table = optimize_threshold(
                y_val, val_prob,
                low_max=float(model_cfg["thresholds"]["low_max"]),
                min_high_threshold=float(model_cfg["thresholds"]["min_high_threshold"]),
                step=float(model_cfg["thresholds"]["step"]),
            )
            val_metrics = evaluate_binary(y_val, val_prob, threshold=high_threshold)
            test_prob = pipeline.predict_proba(X_test)[:, 1]
            test_metrics = evaluate_binary(y_test, test_prob, threshold=high_threshold)
            mlflow.log_params({"model": name, "threshold": high_threshold})
            mlflow.log_metrics({f"val_{k}": v for k, v in val_metrics.items() if isinstance(v, (int, float))})
            mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items() if isinstance(v, (int, float))})
            try:
                mlflow.sklearn.log_model(pipeline, "model")
            except Exception as exc:
                logger.warning("MLflow model artifact logging failed: %s", exc)
            results.append({"model": name, **test_metrics})
            logger.info("%s test metrics: %s", name, test_metrics)
            if val_metrics["f1"] > best_f1:
                best_name = name
                best_f1 = val_metrics["f1"]
                best_pipeline = pipeline
                best_threshold = high_threshold

    if best_pipeline is None or best_name is None:
        raise RuntimeError("No model completed training.")

    artifact_path = cfg["model"]["artifact_path"]
    metadata_path = cfg["model"]["metadata_path"]
    save_artifact(best_pipeline, artifact_path)
    metadata = {
        "model_version": cfg["application"]["model_version"],
        "model_name": best_name,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "data_source": str(data_path),
        "training_rows": len(train_df),
        "validation_rows": len(val_df),
        "test_rows": len(test_df),
        "class_balance": report,
        "thresholds": {
            "low_max": float(model_cfg["thresholds"]["low_max"]),
            "high_threshold": float(best_threshold),
            "strategy": model_cfg["thresholds"]["optimization_metric"],
        },
        "model_comparison": results,
        "limitations": [
            "PaySim is synthetic rather than real banking data.",
            "Training uses a capped sample of the raw corpus for laptop-friendly execution.",
            "Only features available directly from the transaction row are used; no future information is used.",
        ],
    }
    save_metadata(metadata, metadata_path)
    out_dir = resolve_path(cfg["data"]["reports_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(out_dir / "model_comparison.csv", index=False)
    if threshold_table is not None:
        threshold_table.to_csv(out_dir / "threshold_analysis.csv", index=False)
    (out_dir / "validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train FraudShield models on PaySim.")
    parser.add_argument("--data", default="data/raw/PS_20174392719_1491204439457_log.csv")
    parser.add_argument("--normal-fraction", type=float, default=0.05)
    parser.add_argument("--max-rows", type=int, default=350000)
    args = parser.parse_args()
    metadata = train(args.data, args.normal_fraction, args.max_rows)
    print(json.dumps(metadata, indent=2))
