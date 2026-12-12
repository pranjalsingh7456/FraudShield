from fastapi import APIRouter

from database.connection import check_connection
from src.models.predict import get_model_and_metadata

router = APIRouter(tags=["system"])


@router.get("/health")
def health():
    model_ok = True

    try:
        model_data = get_model_and_metadata()

        # get_model_and_metadata may return either:
        # 1. a model Pipeline directly
        # 2. a tuple containing model + metadata
        # 3. a dictionary bundle

        if isinstance(model_data, dict):
            model_version = model_data.get("model_version")
            model_name = model_data.get("model_name")
        elif isinstance(model_data, tuple):
            model = model_data[0]
            metadata = model_data[1] if len(model_data) > 1 else {}
            model_version = metadata.get("model_version") if isinstance(metadata, dict) else None
            model_name = metadata.get("model_name") if isinstance(metadata, dict) else type(model).__name__
        else:
            model_version = None
            model_name = type(model_data).__name__

    except Exception:
        model_ok = False
        model_version = None
        model_name = None

    return {
        "status": "ok" if model_ok else "degraded",
        "model_loaded": model_ok,
        "database_connected": check_connection(),
        "model_name": model_name,
        "model_version": model_version,
    }