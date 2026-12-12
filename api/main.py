from __future__ import annotations

import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from api.routes.analytics import router as analytics_router
from api.routes.health import router as health_router
from api.routes.model import router as model_router
from api.routes.prediction import router as prediction_router
from database.connection import Base, get_engine
import database.models  # noqa: F401

@asynccontextmanager
async def lifespan(app: FastAPI):
    if os.getenv("REQUIRE_DATABASE", "false").lower() == "true":
        try:
            Base.metadata.create_all(bind=get_engine())
        except Exception as exc:
            print(f"Database initialization failed: {exc}")
    yield


app = FastAPI(title="FraudShield API", version=os.getenv("MODEL_VERSION", "1.0.0"), lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(health_router)
app.include_router(model_router)
app.include_router(prediction_router)
app.include_router(analytics_router)


@app.get("/")
def root():
    return {"name": "FraudShield", "status": "running", "docs": "/docs"}
