"""Entrypoint script to execute the full ML training and explainability pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Ensure project root is importable when invoked as python ml/run_pipeline.py
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.explainability import compute_and_save_explainability_summary
from ml.train import train_and_evaluate


def main() -> None:
    print("[1/2] Running dataset validation, EDA, 9-model comparison, threshold tuning & test evaluation...")
    result = train_and_evaluate()

    print("[2/2] Computing SHAP global & local explainability artifacts...")
    shap_summary = compute_and_save_explainability_summary(
        best_pipeline=result["best_pipeline"],
        X_train=result["X_train"],
        X_test=result["X_test"],
        y_test=result["y_test"],
        test_probs=result["test_probs"],
    )

    eval_data = result["evaluation"]
    print("\n=== TRAINING & EVALUATION COMPLETE ===")
    print(f"Selected Model     : {eval_data['selected_model']}")
    print(f"Selected Threshold : {eval_data['selected_threshold']:.2f}")
    print("Test Metrics       :", json.dumps(eval_data["test_metrics"], indent=2))
    print("Confusion Matrix   :", eval_data["confusion_matrix"])
    print("Top SHAP Features  :", [f"{g['label']}: {g['mean_abs_shap']}" for g in shap_summary["global_importance"]])


if __name__ == "__main__":
    main()
