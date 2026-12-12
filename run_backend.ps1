$env:MODEL_PATH = "models/demo_fraud_pipeline.joblib"
$env:REQUIRE_DATABASE = "false"
uvicorn api.main:app --reload
