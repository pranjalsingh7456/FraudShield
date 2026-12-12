from src.models.model_registry import load_artifact
from src.models.predict import predict_one


def test_demo_model_can_predict():
    result = predict_one({
        "amount": 1000.0,
        "transaction_type": "PAYMENT",
        "step": 10,
        "is_flagged_fraud": 0,
    })
    probability, risk, decision, metadata = result
    assert 0.0 <= probability <= 1.0
    assert risk in {"LOW", "MEDIUM", "HIGH"}
    assert decision in {"APPROVE", "REVIEW", "BLOCK"}
    assert metadata.get("demo") is True
