"""SHAP global and per-machine explainability module."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from ml.config import (
    EXPLAINABILITY_SUMMARY_PATH,
    FEATURE_COLUMNS,
    FEATURE_PLAIN_EXPLANATIONS,
    NUMERIC_FEATURES,
    PLOTS_DIR,
    RANDOM_STATE,
)
from ml.train import get_transformed_feature_names


def _extract_positive_shap_matrix(raw_values: Any) -> np.ndarray:
    """Normalize SHAP output across versions/estimators into shape (n_samples, n_transformed_features)."""
    arr = np.asarray(raw_values)
    if arr.ndim == 3:
        # (n_samples, n_features, 2) -> class 1
        return arr[:, :, 1]
    if isinstance(raw_values, list) and len(raw_values) == 2:
        return np.asarray(raw_values[1])
    return arr


def _extract_expected_value(expected_value: Any) -> float:
    """Normalize SHAP expected_value for positive class into a scalar float."""
    if isinstance(expected_value, (list, tuple, np.ndarray)):
        arr = np.asarray(expected_value).ravel()
        return float(arr[-1])
    return float(expected_value)


def aggregate_transformed_shap_to_raw(
    shap_matrix: np.ndarray,
    transformed_names: list[str],
) -> np.ndarray:
    """Aggregate one-hot encoded Type_* SHAP contributions back into the 6 raw input features.

    Because Shapley values are additive, phi(Type) = sum(phi(Type_L), phi(Type_M), phi(Type_H))
    preserves exact additivity between base_value and total output contribution.
    """
    n_samples = shap_matrix.shape[0]
    raw_shap = np.zeros((n_samples, len(FEATURE_COLUMNS)), dtype=float)
    name_to_idx = {name: i for i, name in enumerate(transformed_names)}

    for raw_idx, raw_col in enumerate(FEATURE_COLUMNS):
        if raw_col == "Type":
            type_indices = [i for n, i in name_to_idx.items() if n.startswith("Type_")]
            raw_shap[:, raw_idx] = shap_matrix[:, type_indices].sum(axis=1)
        else:
            raw_shap[:, raw_idx] = shap_matrix[:, name_to_idx[raw_col]]
    return raw_shap


def build_shap_explainer(best_pipeline: Any, X_background: pd.DataFrame) -> tuple[Any, list[str], np.ndarray]:
    """Create a SHAP TreeExplainer (with probability output) or Linear/Kernel fallback."""
    preprocessor = best_pipeline.named_steps["preprocessor"]
    classifier = best_pipeline.named_steps["classifier"]
    transformed_names = get_transformed_feature_names(preprocessor)

    bg_sample = X_background.sample(n=min(100, len(X_background)), random_state=RANDOM_STATE)
    bg_transformed = preprocessor.transform(bg_sample)

    clf_name = type(classifier).__name__
    if clf_name in {"XGBClassifier", "RandomForestClassifier", "DecisionTreeClassifier"}:
        explainer = shap.TreeExplainer(
            classifier,
            data=bg_transformed,
            feature_perturbation="interventional",
            model_output="probability",
        )
    elif clf_name == "LogisticRegression":
        explainer = shap.LinearExplainer(classifier, bg_transformed)
    else:
        explainer = shap.KernelExplainer(classifier.predict_proba, bg_transformed[:50])

    return explainer, transformed_names, bg_transformed


def explain_single_record(
    best_pipeline: Any,
    explainer: Any,
    transformed_names: list[str],
    record_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compute exact per-feature SHAP contributions for a single input DataFrame row."""
    preprocessor = best_pipeline.named_steps["preprocessor"]
    x_transformed = preprocessor.transform(record_df)
    predicted_prob = float(best_pipeline.predict_proba(record_df)[0, 1])

    shap_values_raw = explainer.shap_values(x_transformed)
    shap_matrix = _extract_positive_shap_matrix(shap_values_raw)
    if shap_matrix.ndim == 1:
        shap_matrix = shap_matrix.reshape(1, -1)

    aggregated = aggregate_transformed_shap_to_raw(shap_matrix, transformed_names)[0]
    base_value = _extract_expected_value(explainer.expected_value)

    contributions = []
    for idx, feat in enumerate(FEATURE_COLUMNS):
        raw_val = record_df.iloc[0][feat]
        contrib = float(aggregated[idx])
        meta = FEATURE_PLAIN_EXPLANATIONS[feat]
        contributions.append({
            "feature": feat,
            "label": meta["label"],
            "unit": meta["unit"],
            "value": str(raw_val) if feat == "Type" else round(float(raw_val), 3),
            "shap_value": round(contrib, 5),
            "abs_shap": round(abs(contrib), 5),
            "direction": "increases_risk" if contrib >= 0 else "decreases_risk",
        })

    contributions.sort(key=lambda item: item["abs_shap"], reverse=True)
    return {
        "base_value": round(base_value, 5),
        "predicted_probability": round(predicted_prob, 5),
        "contributions": contributions,
    }


def compute_and_save_explainability_summary(
    best_pipeline: Any,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    test_probs: np.ndarray,
    output_path: Path = EXPLAINABILITY_SUMMARY_PATH,
    plots_dir: Path = PLOTS_DIR,
) -> dict[str, Any]:
    """Compute global SHAP feature importance, summary distributions, and sample explanations."""
    explainer, transformed_names, _ = build_shap_explainer(best_pipeline, X_train)
    preprocessor = best_pipeline.named_steps["preprocessor"]

    # Evaluate global SHAP across 400 stratified/representative test samples for speed & fidelity
    sample_size = min(400, len(X_test))
    X_sample = X_test.iloc[:sample_size].copy()
    probs_sample = test_probs[:sample_size]
    y_sample = y_test.iloc[:sample_size]

    X_sample_transformed = preprocessor.transform(X_sample)
    shap_values_raw = explainer.shap_values(X_sample_transformed)
    shap_matrix = _extract_positive_shap_matrix(shap_values_raw)
    raw_shap = aggregate_transformed_shap_to_raw(shap_matrix, transformed_names)
    base_value = _extract_expected_value(explainer.expected_value)

    mean_abs_shap = np.mean(np.abs(raw_shap), axis=0)
    mean_signed_shap = np.mean(raw_shap, axis=0)
    total_importance = float(mean_abs_shap.sum()) or 1.0

    global_importance = []
    for idx, feat in enumerate(FEATURE_COLUMNS):
        meta = FEATURE_PLAIN_EXPLANATIONS[feat]
        imp = float(mean_abs_shap[idx])
        global_importance.append({
            "feature": feat,
            "label": meta["label"],
            "unit": meta["unit"],
            "mean_abs_shap": round(imp, 5),
            "importance_percentage": round((imp / total_importance) * 100.0, 2),
            "mean_signed_shap": round(float(mean_signed_shap[idx]), 5),
            "impact_summary": meta["impact_summary"],
            "high_risk_direction": meta["high_risk_direction"],
        })
    global_importance.sort(key=lambda item: item["mean_abs_shap"], reverse=True)

    # Beeswarm-like summary points (max 150 points per numeric feature for responsive frontend plot)
    summary_points: list[dict[str, Any]] = []
    point_indices = np.linspace(0, len(X_sample) - 1, min(150, len(X_sample)), dtype=int)
    type_encoding = {"L": 0.0, "M": 0.5, "H": 1.0}

    for feat_idx, feat in enumerate(FEATURE_COLUMNS):
        col_vals = X_sample[feat].iloc[point_indices]
        if feat == "Type":
            norm_vals = [type_encoding.get(str(v), 0.5) for v in col_vals]
        else:
            cmin = float(X_sample[feat].min())
            cmax = float(X_sample[feat].max())
            span = (cmax - cmin) or 1.0
            norm_vals = [(float(v) - cmin) / span for v in col_vals]

        for j, row_pos in enumerate(point_indices):
            val = col_vals.iloc[j]
            summary_points.append({
                "feature": feat,
                "label": FEATURE_PLAIN_EXPLANATIONS[feat]["label"],
                "shap_value": round(float(raw_shap[row_pos, feat_idx]), 5),
                "feature_value": str(val) if feat == "Type" else round(float(val), 2),
                "normalized_value": round(float(norm_vals[j]), 3),
            })

    # Representative individual machine explanations from untouched test set (High-Risk Failure & Normal)
    high_idx = int(np.argmax(probs_sample))
    normal_candidates = np.where((y_sample.values == 0) & (probs_sample < 0.15))[0]
    low_idx = int(normal_candidates[0]) if len(normal_candidates) > 0 else int(np.argmin(probs_sample))
    moderate_candidates = np.where((probs_sample >= 0.33) & (probs_sample < 0.70))[0]
    mod_idx = int(moderate_candidates[0]) if len(moderate_candidates) > 0 else int(np.argsort(probs_sample)[len(probs_sample) // 2])

    sample_cases = []
    for case_title, r_idx in [
        ("High-Risk Failure Case (Test Set)", high_idx),
        ("Borderline / Moderate Case (Test Set)", mod_idx),
        ("Healthy Normal Case (Test Set)", low_idx),
    ]:
        row_df = X_sample.iloc[[r_idx]]
        single_exp = explain_single_record(best_pipeline, explainer, transformed_names, row_df)
        sample_cases.append({
            "case_title": case_title,
            "actual_label": int(y_sample.iloc[r_idx]),
            "inputs": {
                col: str(row_df.iloc[0][col]) if col == "Type" else round(float(row_df.iloc[0][col]), 2)
                for col in FEATURE_COLUMNS
            },
            **single_exp,
        })

    # Save dark-themed SHAP bar + summary PNG
    plots_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "figure.facecolor": "#0b1120",
        "axes.facecolor": "#111827",
        "axes.edgecolor": "#334155",
        "axes.labelcolor": "#e2e8f0",
        "text.color": "#e2e8f0",
        "xtick.color": "#94a3b8",
        "ytick.color": "#94a3b8",
        "grid.color": "#1e293b",
    })
    fig, ax = plt.subplots(figsize=(9, 4.8))
    labels = [g["label"] for g in global_importance]
    vals = [g["mean_abs_shap"] for g in global_importance]
    y_pos = np.arange(len(labels))
    ax.barh(y_pos, vals, color="#3b82f6", height=0.55)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Mean |SHAP value| (average impact on failure probability)")
    ax.set_title("Global SHAP Feature Importance", fontweight="bold")
    plt.tight_layout()
    shap_plot_path = plots_dir / "shap_global_importance.png"
    fig.savefig(shap_plot_path, dpi=150)
    plt.close(fig)

    payload = {
        "explainer_type": type(explainer).__name__,
        "sample_size": int(sample_size),
        "base_value": round(base_value, 5),
        "global_importance": global_importance,
        "summary_points": summary_points,
        "sample_cases": sample_cases,
        "feature_guides": [
            {
                "feature": feat,
                **FEATURE_PLAIN_EXPLANATIONS[feat],
            }
            for feat in FEATURE_COLUMNS
        ],
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    return payload
