from __future__ import annotations

import json

from src.features.feature_engineering import build_inference_frame
from src.models.model_registry import load_artifact
from src.utils.config import load_yaml, env
from src.risk.risk_engine import apply_risk_rules


def model_paths() -> tuple[str, str]:
    cfg = load_yaml("config/config.yaml")
    model_cfg = cfg["model"]

    artifact = env("MODEL_PATH", model_cfg["artifact_path"])

    metadata = (
        "models/demo_model_metadata.json"
        if str(artifact).endswith("demo_fraud_pipeline.joblib")
        else model_cfg["metadata_path"]
    )

    return str(artifact), str(metadata)


def get_model_and_metadata():
    artifact_path, metadata_path = model_paths()
    artifact = load_artifact(artifact_path)

    try:
        with open(metadata_path, encoding="utf-8") as file:
            metadata = json.load(file)
    except (FileNotFoundError, json.JSONDecodeError):
        metadata = {}

    return artifact, metadata


def predict_one(payload: dict):
    artifact, artifact_metadata = get_model_and_metadata()
    features = build_inference_frame(payload)

    if isinstance(artifact, dict):
        model = artifact["model"]
        preprocessor = artifact["preprocessor"]

        processed = preprocessor.transform(features)
        probability = float(model.predict_proba(processed)[0, 1])

        threshold = float(artifact.get("threshold", 0.5))
        model_name = artifact.get("model_name", "Unknown")
        model_version = artifact.get("model_version", "Unknown")
        feature_names = artifact.get("feature_names", [])

    else:
        probability = float(artifact.predict_proba(features)[0, 1])

        threshold = float(
            artifact_metadata.get("thresholds", {}).get(
                "high_threshold", 0.5
            )
        )
        model_name = artifact_metadata.get("model_name", "Unknown")
        model_version = artifact_metadata.get("model_version", "Unknown")
        feature_names = []

    rule_result = apply_risk_rules(
        amount=float(payload["amount"]),
        transaction_type=payload["transaction_type"],
        ml_probability=probability,
        existing_rule_flag=int(payload.get("is_flagged_fraud", 0)),
    )

    metadata = {
        "model_name": model_name,
        "model_version": model_version,
        "threshold": threshold,
        "feature_names": feature_names,
        "triggered_rules": rule_result["triggered_rules"],
        "demo": bool(artifact_metadata.get("demo", False)),
        "warning": artifact_metadata.get("warning"),
    }

    return (
        probability,
        rule_result["risk_level"],
        rule_result["decision"],
        metadata,
    )