"""Automated API tests for MachinaGuard FastAPI endpoints."""

from fastapi.testclient import TestClient

from machinaguard.api import app


def test_health_endpoint() -> None:
    """Verify GET /health reports the loaded model."""
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_name"] == "Random Forest"


def test_predict_normal_reading() -> None:
    """Verify POST /predict returns a valid prediction for a normal sensor reading."""
    payload = {
        "machine_type": "M",
        "air_temperature_k": 298.1,
        "process_temperature_k": 308.6,
        "rotational_speed_rpm": 1551,
        "torque_nm": 42.8,
        "tool_wear_min": 0,
    }

    with TestClient(app) as client:
        response = client.post("/predict", json=payload)

    assert response.status_code == 200
    body = response.json()
    assert body["machine_failure"] in (0, 1)
    assert body["prediction_label"] in ("No Failure", "Machine Failure")
    assert 0.0 <= body["failure_probability"] <= 1.0
    assert body["model_name"] == "Random Forest"


def test_predict_high_stress_reading() -> None:
    """Verify POST /predict handles an extreme high-torque/high-wear reading."""
    payload = {
        "machine_type": "L",
        "air_temperature_k": 303.0,
        "process_temperature_k": 312.0,
        "rotational_speed_rpm": 1250,
        "torque_nm": 72.0,
        "tool_wear_min": 240,
    }

    with TestClient(app) as client:
        response = client.post("/predict", json=payload)

    assert response.status_code == 200
    body = response.json()
    assert body["machine_failure"] == 1
    assert body["prediction_label"] == "Machine Failure"
    assert body["failure_probability"] >= 0.5


def test_predict_rejects_invalid_input() -> None:
    """Verify Pydantic rejects invalid machine_type and negative sensor values."""
    bad_payload = {
        "machine_type": "INVALID",
        "air_temperature_k": 298.1,
        "process_temperature_k": 308.6,
        "rotational_speed_rpm": 1551,
        "torque_nm": -5.0,
        "tool_wear_min": 0,
    }

    with TestClient(app) as client:
        response = client.post("/predict", json=bad_payload)

    assert response.status_code == 422
