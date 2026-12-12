from database.connection import Base


def test_database_models_registered():
    tables = set(Base.metadata.tables)
    assert "transactions" in tables
    assert "predictions" in tables
    assert "model_versions" in tables
    assert "audit_logs" in tables
