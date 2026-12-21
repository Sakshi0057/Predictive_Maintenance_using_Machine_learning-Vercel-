"""Pydantic schemas and strict validation rules for the predictive maintenance API."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator


class MachinePredictionRequest(BaseModel):
    """Input schema for single machine prediction accepting both API and CSV column names."""

    model_config = ConfigDict(populate_by_name=True)

    type: Literal["L", "M", "H"] = Field(
        ...,
        validation_alias=AliasChoices("type", "Type"),
        description="Machine quality variant: L (Low), M (Medium), or H (High).",
    )
    air_temperature: float = Field(
        ...,
        validation_alias=AliasChoices("air_temperature", "Air temperature [K]"),
        ge=250.0,
        le=400.0,
        description="Air temperature in Kelvin [250, 400].",
    )
    process_temperature: float = Field(
        ...,
        validation_alias=AliasChoices("process_temperature", "Process temperature [K]"),
        ge=250.0,
        le=450.0,
        description="Process temperature in Kelvin [250, 450].",
    )
    rotational_speed: float = Field(
        ...,
        validation_alias=AliasChoices("rotational_speed", "Rotational speed [rpm]"),
        ge=1.0,
        le=10000.0,
        description="Rotational speed in rpm (0, 10000].",
    )
    torque: float = Field(
        ...,
        validation_alias=AliasChoices("torque", "Torque [Nm]"),
        ge=0.0,
        le=500.0,
        description="Torque in Nm [0, 500].",
    )
    tool_wear: float = Field(
        ...,
        validation_alias=AliasChoices("tool_wear", "Tool wear [min]"),
        ge=0.0,
        le=1000.0,
        description="Tool wear in minutes [0, 1000].",
    )

    @field_validator(
        "air_temperature",
        "process_temperature",
        "rotational_speed",
        "torque",
        "tool_wear",
    )
    @classmethod
    def check_finite(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("Value must be a finite number.")
        return float(v)


class ShapContribution(BaseModel):
    feature: str
    label: str
    unit: str
    value: str | float
    shap_value: float
    abs_shap: float
    direction: Literal["increases_risk", "decreases_risk"]


class SinglePredictionResponse(BaseModel):
    failure_probability: float
    prediction: Literal["Normal", "Failure"]
    prediction_code: int
    threshold_used: float
    selected_model: str
    risk_level: Literal["Low", "Moderate", "High", "Critical"]
    suggested_action: str
    inputs: dict[str, Any]
    shap_base_value: float
    shap_contributions: list[ShapContribution]


class BulkRowError(BaseModel):
    row_number: int
    error: str


class BulkRowPrediction(BaseModel):
    row_number: int
    type: str
    air_temperature: float
    process_temperature: float
    rotational_speed: float
    torque: float
    tool_wear: float
    failure_probability: float
    prediction: Literal["Normal", "Failure"]
    prediction_code: int
    risk_level: Literal["Low", "Moderate", "High", "Critical"]
    suggested_action: str


class BulkPredictionResponse(BaseModel):
    total_rows_uploaded: int
    valid_rows_count: int
    invalid_rows_count: int
    normal_predictions: int
    failure_predictions: int
    threshold_used: float
    selected_model: str
    results: list[BulkRowPrediction]
    invalid_rows: list[BulkRowError]
