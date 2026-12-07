"""CloudCast API: send the last 24 hours of CPU, get the next hour with a 90% range."""

from __future__ import annotations

from functools import lru_cache

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from cloudcast.model import Forecaster

app = FastAPI(
    title="CloudCast API",
    description="Next-hour cloud CPU forecast with a conformal 90% range.",
    version="1.0.0",
)


class History(BaseModel):
    cpu: list[float] = Field(..., description="Last 288 CPU values (5-minute steps, oldest first)")


class Forecast(BaseModel):
    forecast: list[float]
    lower: list[float]
    upper: list[float]
    coverage: float
    step_minutes: int


@lru_cache
def get_forecaster() -> Forecaster:
    return Forecaster()


@app.get("/")
def root():
    return {"name": "CloudCast API", "docs": "/docs", "health": "/health", "predict": "POST /predict"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=Forecast)
def predict(h: History, f: Forecaster = Depends(get_forecaster)):
    try:
        return f.predict(h.cpu)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
