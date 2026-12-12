import os
os.environ["MODEL_PATH"] = "models/demo_fraud_pipeline.joblib"
os.environ["DATABASE_URL"] = "sqlite+pysqlite:///:memory:"

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from api.main import app
from database.connection import Base
from database.connection import get_db as real_get_db
import database.models  # noqa: F401


test_engine = create_engine(
    "sqlite+pysqlite:///:memory:",
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
TestingSessionLocal = sessionmaker(bind=test_engine, autoflush=False, autocommit=False)
Base.metadata.create_all(bind=test_engine)


def override_get_db():
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()


app.dependency_overrides[real_get_db] = override_get_db
client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["model_loaded"] is True


def test_prediction_endpoint_persists_to_test_database():
    response = client.post(
        "/predict",
        json={
            "amount": 45000,
            "transaction_type": "TRANSFER",
            "step": 26,
            "is_flagged_fraud": 0,
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["transaction_id"].startswith("TXN_")
    assert 0 <= payload["fraud_probability"] <= 1
    assert payload["persisted"] is True

    history = client.get("/predictions?limit=10")
    assert history.status_code == 200
    assert len(history.json()["items"]) == 1
