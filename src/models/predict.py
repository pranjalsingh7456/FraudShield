from __future__ import annotations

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
        if artifact and str(artifact).endswith("demo_fraud_pipeline.joblib")
        else model_cfg["metadata_path"]
    )

    return str(artifact), str(metadata)


def get_model_and_metadata():
    artifact_path, metadata_path = model_paths()

    bundle = load_artifact(artifact_path)

    return bundle


def predict_one(payload: dict):
    bundle = get_model_and_metadata()

    model = bundle["model"]
    preprocessor = bundle["preprocessor"]
    threshold = float(bundle.get("threshold", 0.5))

    features = build_inference_frame(payload)

    processed_features = preprocessor.transform(features)

    probability = float(
        model.predict_proba(processed_features)[0, 1]
    )

    rule_result = apply_risk_rules(
    amount=float(payload["amount"]),
    transaction_type=payload["transaction_type"],
    ml_probability=probability,
    existing_rule_flag=int(payload.get("is_flagged_fraud", 0)),
)

    risk = rule_result["risk_level"]
    decision = rule_result["decision"]

    metadata = {
        "model_name": bundle.get("model_name", "Unknown"),
        "model_version": bundle.get("model_version", "Unknown"),
        "threshold": threshold,
        "feature_names": bundle.get("feature_names", []),
        "triggered_rules": rule_result["triggered_rules"],

    }

    return probability, risk, decision, metadata
