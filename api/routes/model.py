from __future__ import annotations

from fastapi import APIRouter

from src.models.model_registry import load_metadata
from src.models.predict import model_paths

router = APIRouter(tags=["model"])


@router.get("/model-info")
def model_info():
    _, metadata_path = model_paths()
    return load_metadata(metadata_path)
