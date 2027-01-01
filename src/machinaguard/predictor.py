"""Model loader and inference helper for MachinaGuard."""

import json
from pathlib import Path

import joblib
import pandas as pd

from machinaguard.schemas import PredictionResponse, SensorReadingRequest


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "machinaguard_model.joblib"
DEFAULT_METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"

DEFAULT_FEATURE_COLUMNS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Type_H",
    "Type_L",
    "Type_M",
]


class MachinaGuardPredictor:
    """Loads the serialized model once and serves fast single-row predictions."""

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        metadata_path: Path = DEFAULT_METADATA_PATH,
    ) -> None:
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model file not found at {model_path}. Run src/train_model.py first."
            )

        self.model = joblib.load(model_path)

        if metadata_path.exists():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            self.model_name = metadata.get("model_name", type(self.model).__name__)
            self.feature_columns = metadata.get(
                "feature_columns", DEFAULT_FEATURE_COLUMNS
            )
        else:
            self.model_name = type(self.model).__name__
            self.feature_columns = DEFAULT_FEATURE_COLUMNS

    def _to_feature_frame(self, payload: SensorReadingRequest) -> pd.DataFrame:
        """Convert a validated API request into a single-row DataFrame matching training columns."""
        row = {
            "Air temperature [K]": payload.air_temperature_k,
            "Process temperature [K]": payload.process_temperature_k,
            "Rotational speed [rpm]": payload.rotational_speed_rpm,
            "Torque [Nm]": payload.torque_nm,
            "Tool wear [min]": payload.tool_wear_min,
            "Type_H": 1.0 if payload.machine_type == "H" else 0.0,
            "Type_L": 1.0 if payload.machine_type == "L" else 0.0,
            "Type_M": 1.0 if payload.machine_type == "M" else 0.0,
        }
        return pd.DataFrame([row], columns=self.feature_columns)

    def predict(self, payload: SensorReadingRequest) -> PredictionResponse:
        """Run single-pass inference for one sensor reading and return prediction output."""
        features = self._to_feature_frame(payload)
        probs = self.model.predict_proba(features)[0]
        predicted_class = int(self.model.classes_[probs.argmax()])
        failure_prob = float(probs[1])

        return PredictionResponse(
            machine_failure=predicted_class,
            prediction_label=(
                "Machine Failure" if predicted_class == 1 else "No Failure"
            ),
            failure_probability=round(failure_prob, 4),
            model_name=self.model_name,
        )
