# Model artifacts

`demo_fraud_pipeline.joblib` is only a smoke-test artifact bundled so the application can be exercised without the 493 MB PaySim file.

After running `python scripts/train_model.py ...`, the real artifact will be written to `models/fraud_pipeline.joblib` and metadata to `models/model_metadata.json`.
