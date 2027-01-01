"""FastAPI application for MachinaGuard predictive maintenance inference."""

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from machinaguard.predictor import MachinaGuardPredictor
from machinaguard.schemas import (
    HealthResponse,
    PredictionResponse,
    SensorReadingRequest,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the trained model once when the server starts to keep requests fast."""
    app.state.predictor = MachinaGuardPredictor()
    yield
    app.state.predictor = None


app = FastAPI(
    title="MachinaGuard API",
    description="Low-latency predictive maintenance API for industrial sensor data.",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health_check(request: Request) -> HealthResponse:
    """Verify that the API is running and the trained model is loaded."""
    predictor: MachinaGuardPredictor | None = getattr(
        request.app.state, "predictor", None
    )
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    return HealthResponse(
        status="ok",
        model_loaded=True,
        model_name=predictor.model_name,
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict_failure(
    payload: SensorReadingRequest, request: Request
) -> PredictionResponse:
    """Predict whether a machine is likely to fail based on live sensor readings."""
    predictor: MachinaGuardPredictor | None = getattr(
        request.app.state, "predictor", None
    )
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    return predictor.predict(payload)
