"""Tests for dataset loading, data quality, leakage prevention, and model artifacts."""

from __future__ import annotations

import pandas as pd
import pytest

from ml.config import (
    BEST_MODEL_PATH,
    DATA_PATH,
    DROP_COLUMNS,
    FEATURE_COLUMNS,
    METADATA_PATH,
    TARGET_COLUMN,
    classify_risk,
)
from ml.data_loader import (
    DatasetValidationError,
    load_raw_dataset,
    prepare_features_and_target,
    validate_raw_dataset,
)
from ml.train import split_dataset


def test_dataset_loading_and_shape():
    df = load_raw_dataset(DATA_PATH)
    assert df.shape == (10000, 14)
    assert TARGET_COLUMN in df.columns


def test_dataset_missing_values_and_duplicates():
    df = load_raw_dataset(DATA_PATH)
    stats = validate_raw_dataset(df)
    assert stats["missing_values_total"] == 0
    assert stats["duplicate_rows"] == 0


def test_feature_validation_rejects_bad_schema():
    df = load_raw_dataset(DATA_PATH).drop(columns=["Torque [Nm]"])
    with pytest.raises(DatasetValidationError):
        validate_raw_dataset(df)

    bad_type = load_raw_dataset(DATA_PATH)
    bad_type.loc[0, "Type"] = "INVALID"
    with pytest.raises(DatasetValidationError):
        validate_raw_dataset(bad_type)


def test_data_leakage_prevention():
    df = load_raw_dataset(DATA_PATH)
    X, y = prepare_features_and_target(df)

    assert list(X.columns) == FEATURE_COLUMNS
    for forbidden in DROP_COLUMNS + [TARGET_COLUMN]:
        assert forbidden not in X.columns
    assert y.name == TARGET_COLUMN
    assert set(y.unique()) == {0, 1}


def test_stratified_split_proportions():
    df = load_raw_dataset(DATA_PATH)
    X, y = prepare_features_and_target(df)
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(X, y)

    assert len(X_train) == 6000
    assert len(X_val) == 2000
    assert len(X_test) == 2000
    # Stratified positive counts: 203 train, 68 val, 68 test (total 339)
    assert int(y_train.sum()) == 203
    assert int(y_val.sum()) == 68
    assert int(y_test.sum()) == 68


def test_saved_model_and_metadata_exist_and_predict():
    import json
    import joblib

    assert BEST_MODEL_PATH.exists()
    assert METADATA_PATH.exists()

    pipeline = joblib.load(BEST_MODEL_PATH)
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)

    assert 0.0 < float(meta["selected_threshold"]) < 1.0
    assert meta["feature_columns"] == FEATURE_COLUMNS

    normal_sample = pd.DataFrame([{
        "Type": "M",
        "Air temperature [K]": 298.2,
        "Process temperature [K]": 308.7,
        "Rotational speed [rpm]": 1550.0,
        "Torque [Nm]": 38.0,
        "Tool wear [min]": 25.0,
    }], columns=FEATURE_COLUMNS)

    high_risk_sample = pd.DataFrame([{
        "Type": "L",
        "Air temperature [K]": 303.5,
        "Process temperature [K]": 311.2,
        "Rotational speed [rpm]": 1290.0,
        "Torque [Nm]": 64.5,
        "Tool wear [min]": 215.0,
    }], columns=FEATURE_COLUMNS)

    normal_prob = float(pipeline.predict_proba(normal_sample)[0, 1])
    high_risk_prob = float(pipeline.predict_proba(high_risk_sample)[0, 1])

    assert 0.0 <= normal_prob < 0.33
    assert high_risk_prob >= 0.66
    assert high_risk_prob > normal_prob


def test_risk_classification_boundaries():
    assert classify_risk(0.10)[0] == "Low"
    assert classify_risk(0.329)[0] == "Low"
    assert classify_risk(0.33)[0] == "Moderate"
    assert classify_risk(0.659)[0] == "Moderate"
    assert classify_risk(0.66)[0] == "High"
    assert classify_risk(0.829)[0] == "High"
    assert classify_risk(0.83)[0] == "Critical"
