from __future__ import annotations

import json
from pathlib import Path

import joblib

from src.utils.config import resolve_path


def save_artifact(pipeline, artifact_path: str) -> Path:
    path = resolve_path(artifact_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)
    return path


def load_artifact(artifact_path: str):
    path = resolve_path(artifact_path)
    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found: {path}. Train the model first.")
    return joblib.load(path)


def save_metadata(metadata: dict, metadata_path: str) -> Path:
    path = resolve_path(metadata_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    return path


def load_metadata(metadata_path: str):
    path = resolve_path(metadata_path)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))
