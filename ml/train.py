"""Training, model comparison, threshold tuning, and evaluation pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from ml.config import (
    BEST_MODEL_PATH,
    CATEGORICAL_FEATURES,
    DATA_PATH,
    EVALUATION_RESULTS_PATH,
    FEATURE_COLUMNS,
    METADATA_PATH,
    NUMERIC_FEATURES,
    PLOTS_DIR,
    RANDOM_STATE,
    VALID_MACHINE_TYPES,
)
from ml.data_loader import load_raw_dataset, prepare_features_and_target
from ml.eda import compute_eda_stats, generate_eda_plots, save_eda_stats


def build_preprocessor() -> ColumnTransformer:
    """Create a leakage-free ColumnTransformer for numerical and categorical features."""
    numeric_transformer = SkPipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = SkPipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    categories=[VALID_MACHINE_TYPES],
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def get_transformed_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Return ordered feature names output by the fitted ColumnTransformer."""
    num_names = list(NUMERIC_FEATURES)
    cat_encoder: OneHotEncoder = preprocessor.named_transformers_["cat"].named_steps["encoder"]
    cat_names = [f"Type_{cat}" for cat in cat_encoder.categories_[0]]
    return num_names + cat_names


def split_dataset(
    X: pd.DataFrame, y: pd.Series, random_state: int = RANDOM_STATE
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Perform stratified 60% train / 20% validation / 20% test split before preprocessing."""
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.40, stratify=y, random_state=random_state
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=random_state
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def build_candidate_pipelines(y_train: pd.Series, random_state: int = RANDOM_STATE) -> list[dict[str, Any]]:
    """Construct the 9 candidate pipelines comparing class weighting vs SMOTE inside pipelines."""
    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = float(neg_count / max(pos_count, 1))

    specs = [
        {
            "name": "Dummy Classifier (Baseline)",
            "strategy": "Baseline",
            "estimator": DummyClassifier(strategy="most_frequent"),
            "use_smote": False,
        },
        {
            "name": "Logistic Regression (Class Weight)",
            "strategy": "Class Weight",
            "estimator": LogisticRegression(class_weight="balanced", max_iter=1000, random_state=random_state),
            "use_smote": False,
        },
        {
            "name": "Logistic Regression (SMOTE)",
            "strategy": "SMOTE",
            "estimator": LogisticRegression(max_iter=1000, random_state=random_state),
            "use_smote": True,
        },
        {
            "name": "Decision Tree (Class Weight)",
            "strategy": "Class Weight",
            "estimator": DecisionTreeClassifier(class_weight="balanced", random_state=random_state),
            "use_smote": False,
        },
        {
            "name": "Decision Tree (SMOTE)",
            "strategy": "SMOTE",
            "estimator": DecisionTreeClassifier(random_state=random_state),
            "use_smote": True,
        },
        {
            "name": "Random Forest (Class Weight)",
            "strategy": "Class Weight",
            "estimator": RandomForestClassifier(
                n_estimators=200, class_weight="balanced", random_state=random_state, n_jobs=-1
            ),
            "use_smote": False,
        },
        {
            "name": "Random Forest (SMOTE)",
            "strategy": "SMOTE",
            "estimator": RandomForestClassifier(
                n_estimators=200, random_state=random_state, n_jobs=-1
            ),
            "use_smote": True,
        },
        {
            "name": "XGBoost (Class Weight)",
            "strategy": "Class Weight",
            "estimator": XGBClassifier(
                n_estimators=200,
                max_depth=5,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=scale_pos_weight,
                eval_metric="logloss",
                random_state=random_state,
                n_jobs=-1,
            ),
            "use_smote": False,
        },
        {
            "name": "XGBoost (SMOTE)",
            "strategy": "SMOTE",
            "estimator": XGBClassifier(
                n_estimators=200,
                max_depth=5,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                eval_metric="logloss",
                random_state=random_state,
                n_jobs=-1,
            ),
            "use_smote": True,
        },
    ]

    candidates = []
    for spec in specs:
        steps: list[tuple[str, Any]] = [("preprocessor", build_preprocessor())]
        if spec["use_smote"]:
            steps.append(("smote", SMOTE(random_state=random_state)))
        steps.append(("classifier", spec["estimator"]))
        candidates.append({
            "name": spec["name"],
            "strategy": spec["strategy"],
            "pipeline": ImbPipeline(steps=steps),
        })
    return candidates


def compute_classification_metrics(
    y_true: pd.Series | np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
) -> dict[str, float]:
    """Compute binary classification metrics at a specified probability threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "f2_score": round(float(fbeta_score(y_true, y_pred, beta=2, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
    }


def tune_decision_threshold(
    y_val: pd.Series | np.ndarray,
    val_probs: np.ndarray,
    min_precision: float = 0.50,
) -> tuple[float, list[dict[str, Any]]]:
    """Sweep decision thresholds on validation data to maximize F2 with precision >= 0.50."""
    thresholds = np.round(np.arange(0.05, 0.96, 0.01), 2)
    sweep_results: list[dict[str, Any]] = []

    for thr in thresholds:
        y_pred = (val_probs >= thr).astype(int)
        prec = float(precision_score(y_val, y_pred, zero_division=0))
        rec = float(recall_score(y_val, y_pred, zero_division=0))
        f1 = float(f1_score(y_val, y_pred, zero_division=0))
        f2 = float(fbeta_score(y_val, y_pred, beta=2, zero_division=0))
        sweep_results.append({
            "threshold": float(thr),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
            "f2_score": round(f2, 4),
            "meets_precision_constraint": bool(prec >= min_precision),
        })

    constrained = [r for r in sweep_results if r["meets_precision_constraint"]]
    pool = constrained if constrained else sweep_results
    best = max(pool, key=lambda r: (r["f2_score"], r["f1_score"], r["precision"]))
    return float(best["threshold"]), sweep_results


def _downsample_curve(points: list[dict[str, float]], max_points: int = 120) -> list[dict[str, float]]:
    if len(points) <= max_points:
        return points
    indices = np.linspace(0, len(points) - 1, max_points, dtype=int)
    return [points[i] for i in indices]


def generate_evaluation_plots(
    y_test: pd.Series | np.ndarray,
    test_probs: np.ndarray,
    threshold: float,
    comparison_rows: list[dict[str, Any]],
    threshold_sweep: list[dict[str, Any]],
    plots_dir: Path = PLOTS_DIR,
) -> list[str]:
    """Save dark-themed evaluation plots to models/plots/."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="darkgrid")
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
    saved: list[str] = []

    # 1. Confusion matrix & ROC/PR curves
    y_pred = (test_probs >= threshold).astype(int)
    cm = confusion_matrix(y_test, y_pred)
    fpr, tpr, _ = roc_curve(y_test, test_probs)
    precision_arr, recall_arr, _ = precision_recall_curve(y_test, test_probs)
    roc_auc = roc_auc_score(y_test, test_probs)
    pr_auc = average_precision_score(y_test, test_probs)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[0],
                xticklabels=["Normal (0)", "Failure (1)"], yticklabels=["Normal (0)", "Failure (1)"])
    axes[0].set_title(f"Test Confusion Matrix (thr={threshold:.2f})", fontweight="bold")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")

    axes[1].plot(fpr, tpr, color="#3b82f6", lw=2, label=f"ROC-AUC = {roc_auc:.4f}")
    axes[1].plot([0, 1], [0, 1], color="#64748b", linestyle="--", lw=1)
    axes[1].set_title("Test ROC Curve", fontweight="bold")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].legend(loc="lower right")

    axes[2].plot(recall_arr, precision_arr, color="#10b981", lw=2, label=f"PR-AUC = {pr_auc:.4f}")
    axes[2].set_title("Test Precision-Recall Curve", fontweight="bold")
    axes[2].set_xlabel("Recall")
    axes[2].set_ylabel("Precision")
    axes[2].legend(loc="lower left")

    plt.tight_layout()
    eval_path = plots_dir / "model_evaluation_curves.png"
    fig.savefig(eval_path, dpi=150)
    plt.close(fig)
    saved.append(str(eval_path))

    # 2. Validation Model Comparison + Threshold Sweep
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    names = [r["model"] for r in comparison_rows]
    pr_aucs = [r["val_pr_auc"] for r in comparison_rows]
    y_pos = np.arange(len(names))
    colors = ["#3b82f6" if i == 0 else "#475569" for i in range(len(names))]
    axes[0].barh(y_pos, pr_aucs, color=colors)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(names, fontsize=9)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Validation PR-AUC")
    axes[0].set_title("Model Comparison (Validation PR-AUC)", fontweight="bold")

    thrs = [r["threshold"] for r in threshold_sweep]
    axes[1].plot(thrs, [r["precision"] for r in threshold_sweep], label="Precision", color="#38bdf8")
    axes[1].plot(thrs, [r["recall"] for r in threshold_sweep], label="Recall", color="#f59e0b")
    axes[1].plot(thrs, [r["f1_score"] for r in threshold_sweep], label="F1", color="#a78bfa")
    axes[1].plot(thrs, [r["f2_score"] for r in threshold_sweep], label="F2", color="#10b981", lw=2.2)
    axes[1].axvline(threshold, color="#ef4444", linestyle="--", label=f"Selected ({threshold:.2f})")
    axes[1].axhline(0.50, color="#64748b", linestyle=":", label="Precision >= 0.50")
    axes[1].set_title("Validation Threshold Tuning (F2 Optimization)", fontweight="bold")
    axes[1].set_xlabel("Decision Threshold")
    axes[1].set_ylabel("Score")
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    comp_path = plots_dir / "model_comparison_and_threshold.png"
    fig.savefig(comp_path, dpi=150)
    plt.close(fig)
    saved.append(str(comp_path))

    return saved


def train_and_evaluate(csv_path: Path | str = DATA_PATH) -> dict[str, Any]:
    """Execute the full ML workflow end-to-end and persist model and evaluation artifacts."""
    df = load_raw_dataset(csv_path)

    # Step 1-2: Compute EDA stats & save visualizations
    eda_stats = compute_eda_stats(df)
    save_eda_stats(eda_stats)
    eda_plots = generate_eda_plots(df)

    # Step 3: Clean features without target leakage
    X, y = prepare_features_and_target(df)

    # Step 4: Stratified 60 / 20 / 20 split BEFORE preprocessing/SMOTE
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(X, y, random_state=RANDOM_STATE)

    # Step 5-7: Train and compare 9 models on validation data
    candidates = build_candidate_pipelines(y_train, random_state=RANDOM_STATE)
    comparison_results: list[dict[str, Any]] = []
    fitted_candidates: list[dict[str, Any]] = []

    for candidate in candidates:
        pipe = candidate["pipeline"]
        pipe.fit(X_train, y_train)

        train_probs = pipe.predict_proba(X_train)[:, 1]
        val_probs = pipe.predict_proba(X_val)[:, 1]

        train_metrics = compute_classification_metrics(y_train, train_probs, threshold=0.50)
        val_metrics = compute_classification_metrics(y_val, val_probs, threshold=0.50)

        comparison_results.append({
            "model": candidate["name"],
            "strategy": candidate["strategy"],
            "train_pr_auc": train_metrics["pr_auc"],
            "train_roc_auc": train_metrics["roc_auc"],
            "val_accuracy": val_metrics["accuracy"],
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "val_f1_score": val_metrics["f1_score"],
            "val_f2_score": val_metrics["f2_score"],
            "val_roc_auc": val_metrics["roc_auc"],
            "val_pr_auc": val_metrics["pr_auc"],
        })
        fitted_candidates.append({
            "name": candidate["name"],
            "strategy": candidate["strategy"],
            "pipeline": pipe,
            "val_probs": val_probs,
            "val_metrics": val_metrics,
        })

    # Rank candidates by Validation PR-AUC, using F1 and Recall as tie-breakers
    ranked_indices = sorted(
        range(len(fitted_candidates)),
        key=lambda idx: (
            fitted_candidates[idx]["val_metrics"]["pr_auc"],
            fitted_candidates[idx]["val_metrics"]["f1_score"],
            fitted_candidates[idx]["val_metrics"]["recall"],
        ),
        reverse=True,
    )
    comparison_sorted = [comparison_results[i] for i in ranked_indices]
    winner = fitted_candidates[ranked_indices[0]]
    best_pipeline: ImbPipeline = winner["pipeline"]
    selected_model_name: str = winner["name"]

    # Step 8: Tune decision threshold on validation set ONLY
    selected_threshold, threshold_sweep = tune_decision_threshold(y_val, winner["val_probs"], min_precision=0.50)
    val_at_threshold = compute_classification_metrics(y_val, winner["val_probs"], threshold=selected_threshold)
    train_probs_winner = best_pipeline.predict_proba(X_train)[:, 1]
    train_at_threshold = compute_classification_metrics(y_train, train_probs_winner, threshold=selected_threshold)

    # Step 9: Evaluate final model ONCE on untouched test set
    test_probs = best_pipeline.predict_proba(X_test)[:, 1]
    test_preds = (test_probs >= selected_threshold).astype(int)
    test_metrics = compute_classification_metrics(y_test, test_probs, threshold=selected_threshold)

    cm = confusion_matrix(y_test, test_preds)
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    cls_report = classification_report(
        y_test,
        test_preds,
        target_names=["Normal (0)", "Failure (1)"],
        output_dict=True,
        zero_division=0,
    )

    fpr, tpr, roc_thrs = roc_curve(y_test, test_probs)
    roc_curve_points = _downsample_curve([
        {
            "fpr": round(float(f), 4),
            "tpr": round(float(t), 4),
            "threshold": round(float(min(max(th, 0.0), 1.0)), 4),
        }
        for f, t, th in zip(fpr, tpr, roc_thrs)
    ])

    pr_prec, pr_rec, pr_thrs = precision_recall_curve(y_test, test_probs)
    pr_curve_points = _downsample_curve([
        {
            "recall": round(float(r), 4),
            "precision": round(float(p), 4),
            "threshold": round(float(pr_thrs[i]), 4) if i < len(pr_thrs) else 1.0,
        }
        for i, (p, r) in enumerate(zip(pr_prec, pr_rec))
    ])

    eval_plots = generate_evaluation_plots(
        y_test=y_test,
        test_probs=test_probs,
        threshold=selected_threshold,
        comparison_rows=comparison_sorted,
        threshold_sweep=threshold_sweep,
    )

    # Persist trained pipeline with Joblib
    BEST_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, BEST_MODEL_PATH)

    split_summary = {
        "train": {"rows": int(len(y_train)), "failures": int((y_train == 1).sum()), "percentage": 60},
        "validation": {"rows": int(len(y_val)), "failures": int((y_val == 1).sum()), "percentage": 20},
        "test": {"rows": int(len(y_test)), "failures": int((y_test == 1).sum()), "percentage": 20},
        "random_state": RANDOM_STATE,
    }

    evaluation_payload = {
        "selected_model": selected_model_name,
        "selection_criteria": "Validation PR-AUC (F1 and Recall as tie-breakers)",
        "selected_threshold": selected_threshold,
        "threshold_criteria": "Maximize validation F2 score subject to Precision >= 0.50",
        "split_summary": split_summary,
        "train_metrics_at_threshold": train_at_threshold,
        "validation_metrics_at_threshold": val_at_threshold,
        "test_metrics": test_metrics,
        "confusion_matrix": {
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "matrix": [[tn, fp], [fn, tp]],
        },
        "classification_report": cls_report,
        "model_comparison": comparison_sorted,
        "threshold_sweep": threshold_sweep,
        "roc_curve": roc_curve_points,
        "pr_curve": pr_curve_points,
        "plots": eda_plots + eval_plots,
    }

    with open(EVALUATION_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(evaluation_payload, f, indent=2)

    transformed_feature_names = get_transformed_feature_names(best_pipeline.named_steps["preprocessor"])
    metadata_payload = {
        "selected_model": selected_model_name,
        "strategy": winner["strategy"],
        "selected_threshold": selected_threshold,
        "feature_columns": FEATURE_COLUMNS,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "transformed_feature_names": transformed_feature_names,
        "valid_machine_types": VALID_MACHINE_TYPES,
        "split_summary": split_summary,
        "test_metrics_summary": test_metrics,
    }
    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata_payload, f, indent=2)

    return {
        "eda_stats": eda_stats,
        "evaluation": evaluation_payload,
        "metadata": metadata_payload,
        "X_train": X_train,
        "X_test": X_test,
        "y_test": y_test,
        "test_probs": test_probs,
        "best_pipeline": best_pipeline,
    }
