"""Dataset loading, validation, and leakage-free feature extraction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from ml.config import (
    DATA_PATH,
    DROP_COLUMNS,
    EXPECTED_DATASET_COLUMNS,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    VALID_MACHINE_TYPES,
)


class DatasetValidationError(ValueError):
    """Raised when the raw dataset fails schema or integrity validation."""


def load_raw_dataset(csv_path: Path | str = DATA_PATH) -> pd.DataFrame:
    """Load the raw AI4I 2020 dataset from disk and validate required schema."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found at: {path}")

    df = pd.read_csv(path)
    validate_raw_dataset(df)
    return df


def validate_raw_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Validate columns, target values, missingness, duplicates, and value bounds."""
    if df.empty:
        raise DatasetValidationError("Dataset is empty.")

    missing_cols = [c for c in EXPECTED_DATASET_COLUMNS if c not in df.columns]
    if missing_cols:
        raise DatasetValidationError(f"Missing expected columns: {missing_cols}")

    target_values = set(df[TARGET_COLUMN].dropna().unique().tolist())
    if not target_values.issubset({0, 1}):
        raise DatasetValidationError(f"Unexpected target values in {TARGET_COLUMN}: {target_values}")

    invalid_types = set(df["Type"].dropna().unique().tolist()) - set(VALID_MACHINE_TYPES)
    if invalid_types:
        raise DatasetValidationError(f"Invalid machine Type values found: {invalid_types}")

    for col in NUMERIC_FEATURES:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise DatasetValidationError(f"Feature '{col}' must be numeric.")

    missing_by_col = {col: int(df[col].isna().sum()) for col in df.columns}
    return {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "column_names": df.columns.tolist(),
        "missing_values_total": int(sum(missing_by_col.values())),
        "missing_by_column": missing_by_col,
        "duplicate_rows": int(df.duplicated().sum()),
    }


def prepare_features_and_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Extract only the 6 permitted model features and binary target without target leakage."""
    leakage_or_id = set(DROP_COLUMNS)
    # Explicitly drop leakage/ID columns first, then select exact ordered FEATURE_COLUMNS
    cleaned = df.drop(columns=[c for c in leakage_or_id if c in df.columns], errors="ignore")

    missing_features = [c for c in FEATURE_COLUMNS if c not in cleaned.columns]
    if missing_features:
        raise DatasetValidationError(f"Missing required input features: {missing_features}")

    X = cleaned[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].astype(int).copy()

    # Safety assertion to guarantee no leakage columns ever remain in X
    for forbidden in leakage_or_id | {TARGET_COLUMN}:
        if forbidden in X.columns:
            raise DatasetValidationError(f"Forbidden column leaked into features: {forbidden}")

    return X, y
