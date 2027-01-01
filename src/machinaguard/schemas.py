"""Pydantic request and response schemas for the MachinaGuard API."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class SensorReadingRequest(BaseModel):
    """Validated industrial sensor reading payload for a single machine check."""

    machine_type: Literal["L", "M", "H"] = Field(
        ...,
        description="Product quality variant: L (Low), M (Medium), or H (High).",
    )
    air_temperature_k: float = Field(
        ...,
        gt=0,
        description="Ambient air temperature in Kelvin.",
    )
    process_temperature_k: float = Field(
        ...,
        gt=0,
        description="Process temperature in Kelvin.",
    )
    rotational_speed_rpm: float = Field(
        ...,
        ge=0,
        description="Rotational speed in revolutions per minute (rpm).",
    )
    torque_nm: float = Field(
        ...,
        ge=0,
        description="Torque in Newton-meters (Nm).",
    )
    tool_wear_min: float = Field(
        ...,
        ge=0,
        description="Cumulative tool wear in minutes.",
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "machine_type": "M",
                "air_temperature_k": 298.1,
                "process_temperature_k": 308.6,
                "rotational_speed_rpm": 1551,
                "torque_nm": 42.8,
                "tool_wear_min": 0,
            }
        }
    )


class PredictionResponse(BaseModel):
    """Prediction output returned by the /predict endpoint."""

    machine_failure: int = Field(
        ...,
        description="Predicted binary label: 0 = No Failure, 1 = Machine Failure.",
    )
    prediction_label: str = Field(
        ...,
        description="Human-readable failure status.",
    )
    failure_probability: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Estimated probability of machine failure (0.0 to 1.0).",
    )
    model_name: str = Field(
        ...,
        description="Name of the loaded model used for inference.",
    )


class HealthResponse(BaseModel):
    """Health check response returned by GET /health."""

    status: str
    model_loaded: bool
    model_name: str | None = None
