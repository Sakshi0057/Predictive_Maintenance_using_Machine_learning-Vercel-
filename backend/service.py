"""Cached model inference, CSV parsing/validation, and artifact loading service."""

from __future__ import annotations

import io
import json
import math
from functools import lru_cache
from typing import Any

import joblib
import numpy as np
import pandas as pd

from backend.schemas import (
    BulkPredictionResponse,
    BulkRowError,
    BulkRowPrediction,
    MachinePredictionRequest,
    SinglePredictionResponse,
)
from ml.config import (
    BEST_MODEL_PATH,
    DATA_PATH,
    EDA_STATS_PATH,
    EVALUATION_RESULTS_PATH,
    EXPLAINABILITY_SUMMARY_PATH,
    FEATURE_BOUNDS,
    FEATURE_COLUMNS,
    METADATA_PATH,
    NUMERIC_FEATURES,
    VALID_MACHINE_TYPES,
    classify_risk,
)
from ml.data_loader import load_raw_dataset, prepare_features_and_target
from ml.explainability import build_shap_explainer, explain_single_record


class ArtifactLoadError(RuntimeError):
    """Raised when required trained model or metadata artifacts are missing."""


class PredictionService:
    """Thread-safe singleton container for the trained pipeline, SHAP explainer, and reports."""

    def __init__(self) -> None:
        if not BEST_MODEL_PATH.exists():
            raise ArtifactLoadError("Trained model artifact is not available.")

        self.pipeline = joblib.load(BEST_MODEL_PATH)
        self.metadata = self._load_json(METADATA_PATH)
        self.eda_stats = self._load_json(EDA_STATS_PATH)
        self.evaluation_results = self._sanitize_evaluation(self._load_json(EVALUATION_RESULTS_PATH))
        self.explainability_summary = self._load_json(EXPLAINABILITY_SUMMARY_PATH)

        self.selected_model: str = str(self.metadata["selected_model"])
        self.threshold: float = float(self.metadata["selected_threshold"])

        # Initialize SHAP explainer using background sample (fast TreeExplainer in probability space)
        if DATA_PATH.exists():
            raw_df = load_raw_dataset(DATA_PATH)
            X_bg, _ = prepare_features_and_target(raw_df)
        else:
            # Lightweight fallback synthetic background centered around typical operating range
            X_bg = pd.DataFrame(
                [
                    {
                        "Type": t,
                        "Air temperature [K]": 300.0,
                        "Process temperature [K]": 310.0,
                        "Rotational speed [rpm]": 1538.0,
                        "Torque [Nm]": 40.0,
                        "Tool wear [min]": 108.0,
                    }
                    for t in ["L", "L", "M", "H"]
                ]
            )
        self.explainer, self.transformed_names, _ = build_shap_explainer(self.pipeline, X_bg)

    @staticmethod
    def _load_json(path: Any) -> dict[str, Any]:
        if not path.exists():
            raise ArtifactLoadError(f"Required JSON artifact missing: {path.name}")
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def _sanitize_evaluation(payload: dict[str, Any]) -> dict[str, Any]:
        """Strip local filesystem plot paths before returning data through public API."""
        cleaned = dict(payload)
        cleaned.pop("plots", None)
        return cleaned

    @staticmethod
    def _request_to_dataframe(payload: MachinePredictionRequest) -> pd.DataFrame:
        row = {
            "Type": payload.type,
            "Air temperature [K]": payload.air_temperature,
            "Process temperature [K]": payload.process_temperature,
            "Rotational speed [rpm]": payload.rotational_speed,
            "Torque [Nm]": payload.torque,
            "Tool wear [min]": payload.tool_wear,
        }
        return pd.DataFrame([row], columns=FEATURE_COLUMNS)

    def predict_single(self, payload: MachinePredictionRequest) -> SinglePredictionResponse:
        """Predict failure probability, risk classification, and SHAP feature attributions."""
        df = self._request_to_dataframe(payload)
        prob = float(self.pipeline.predict_proba(df)[0, 1])
        prob_rounded = round(prob, 5)
        is_failure = prob >= self.threshold
        prediction_label = "Failure" if is_failure else "Normal"
        risk_level, suggested_action = classify_risk(prob)

        shap_exp = explain_single_record(
            best_pipeline=self.pipeline,
            explainer=self.explainer,
            transformed_names=self.transformed_names,
            record_df=df,
        )

        return SinglePredictionResponse(
            failure_probability=prob_rounded,
            prediction=prediction_label,
            prediction_code=1 if is_failure else 0,
            threshold_used=self.threshold,
            selected_model=self.selected_model,
            risk_level=risk_level,  # type: ignore[arg-type]
            suggested_action=suggested_action,
            inputs={
                "Type": payload.type,
                "Air temperature [K]": payload.air_temperature,
                "Process temperature [K]": payload.process_temperature,
                "Rotational speed [rpm]": payload.rotational_speed,
                "Torque [Nm]": payload.torque,
                "Tool wear [min]": payload.tool_wear,
            },
            shap_base_value=shap_exp["base_value"],
            shap_contributions=shap_exp["contributions"],
        )

    def predict_bulk_csv(self, file_bytes: bytes) -> BulkPredictionResponse:
        """Validate uploaded CSV bytes and run batch predictions on all valid rows."""
        if not file_bytes or not file_bytes.strip():
            raise ValueError("Uploaded CSV file is empty.")

        try:
            text = file_bytes.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError("CSV file must be UTF-8 encoded.") from exc

        try:
            df = pd.read_csv(io.StringIO(text))
        except Exception as exc:
            raise ValueError(f"Unable to parse CSV file: {exc}") from exc

        if df.empty:
            raise ValueError("CSV contains headers only and zero data rows.")

        # Normalize whitespace around column headers just in case
        df.columns = [str(c).strip() for c in df.columns]
        missing_cols = [col for col in FEATURE_COLUMNS if col not in df.columns]
        if missing_cols:
            raise ValueError(f"CSV is missing required columns: {missing_cols}")

        valid_rows: list[dict[str, Any]] = []
        valid_row_numbers: list[int] = []
        invalid_rows: list[BulkRowError] = []

        for idx, row in df.iterrows():
            row_number = int(idx) + 1
            row_errors: list[str] = []

            raw_type = row["Type"]
            machine_type = "" if pd.isna(raw_type) else str(raw_type).strip()
            if machine_type not in VALID_MACHINE_TYPES:
                row_errors.append(f"Type '{machine_type}' must be one of {VALID_MACHINE_TYPES}")

            parsed_nums: dict[str, float] = {}
            for col in NUMERIC_FEATURES:
                raw_val = row[col]
                try:
                    num_val = float(raw_val)
                    if not math.isfinite(num_val):
                        raise ValueError("Non-finite number")
                    low, high = FEATURE_BOUNDS[col]
                    if num_val < low or num_val > high:
                        row_errors.append(f"{col}={num_val} outside valid range [{low}, {high}]")
                    else:
                        parsed_nums[col] = num_val
                except (TypeError, ValueError):
                    row_errors.append(f"{col}='{raw_val}' is not a valid finite number")

            if row_errors:
                invalid_rows.append(BulkRowError(row_number=row_number, error="; ".join(row_errors)))
            else:
                valid_rows.append({"Type": machine_type, **parsed_nums})
                valid_row_numbers.append(row_number)

        if not valid_rows:
            preview = "; ".join(f"Row {e.row_number}: {e.error}" for e in invalid_rows[:5])
            raise ValueError(f"All rows failed validation. {preview}")

        valid_df = pd.DataFrame(valid_rows, columns=FEATURE_COLUMNS)
        probs = self.pipeline.predict_proba(valid_df)[:, 1]

        results: list[BulkRowPrediction] = []
        failure_count = 0
        for row_num, row_dict, prob_raw in zip(valid_row_numbers, valid_rows, probs):
            prob = float(prob_raw)
            is_failure = prob >= self.threshold
            if is_failure:
                failure_count += 1
            risk_level, suggested_action = classify_risk(prob)
            results.append(
                BulkRowPrediction(
                    row_number=row_num,
                    type=row_dict["Type"],
                    air_temperature=row_dict["Air temperature [K]"],
                    process_temperature=row_dict["Process temperature [K]"],
                    rotational_speed=row_dict["Rotational speed [rpm]"],
                    torque=row_dict["Torque [Nm]"],
                    tool_wear=row_dict["Tool wear [min]"],
                    failure_probability=round(prob, 5),
                    prediction="Failure" if is_failure else "Normal",
                    prediction_code=1 if is_failure else 0,
                    risk_level=risk_level,  # type: ignore[arg-type]
                    suggested_action=suggested_action,
                )
            )

        valid_count = len(results)
        return BulkPredictionResponse(
            total_rows_uploaded=int(len(df)),
            valid_rows_count=valid_count,
            invalid_rows_count=len(invalid_rows),
            normal_predictions=valid_count - failure_count,
            failure_predictions=failure_count,
            threshold_used=self.threshold,
            selected_model=self.selected_model,
            results=results,
            invalid_rows=invalid_rows,
        )


@lru_cache(maxsize=1)
def get_prediction_service() -> PredictionService:
    """Return cached PredictionService instance loaded once per process."""
    return PredictionService()
