"""Exploratory Data Analysis statistics and visualization generator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from ml.config import (
    EDA_STATS_PATH,
    FAILURE_MODE_COLUMNS,
    FAILURE_MODE_DESCRIPTIONS,
    NUMERIC_FEATURES,
    PLOTS_DIR,
    TARGET_COLUMN,
    VALID_MACHINE_TYPES,
)
from ml.data_loader import validate_raw_dataset


def compute_eda_stats(df: pd.DataFrame) -> dict[str, Any]:
    """Compute real dataset summary statistics, failure rates, distributions, and correlations."""
    validation = validate_raw_dataset(df)

    total_records = int(len(df))
    failed_machines = int((df[TARGET_COLUMN] == 1).sum())
    normal_machines = int((df[TARGET_COLUMN] == 0).sum())
    failure_percentage = round((failed_machines / total_records) * 100.0, 2)

    failure_by_type = []
    for machine_type in VALID_MACHINE_TYPES:
        subset = df[df["Type"] == machine_type]
        count = int(len(subset))
        failures = int((subset[TARGET_COLUMN] == 1).sum())
        normal = count - failures
        rate = round((failures / count) * 100.0, 2) if count > 0 else 0.0
        failure_by_type.append({
            "type": machine_type,
            "total": count,
            "normal": normal,
            "failures": failures,
            "share_percentage": round((count / total_records) * 100.0, 2),
            "failure_rate_percentage": rate,
        })

    failure_modes = []
    for mode in FAILURE_MODE_COLUMNS:
        count = int(df[mode].sum())
        failure_modes.append({
            "mode": mode,
            "count": count,
            "percentage_of_failures": round((count / failed_machines) * 100.0, 2) if failed_machines > 0 else 0.0,
            "description": FAILURE_MODE_DESCRIPTIONS[mode],
        })

    feature_summary = []
    for col in NUMERIC_FEATURES:
        s_all = df[col]
        s_norm = df[df[TARGET_COLUMN] == 0][col]
        s_fail = df[df[TARGET_COLUMN] == 1][col]
        feature_summary.append({
            "feature": col,
            "mean": round(float(s_all.mean()), 3),
            "std": round(float(s_all.std()), 3),
            "min": round(float(s_all.min()), 3),
            "median": round(float(s_all.median()), 3),
            "max": round(float(s_all.max()), 3),
            "normal_mean": round(float(s_norm.mean()), 3),
            "failure_mean": round(float(s_fail.mean()), 3),
        })

    corr_cols = NUMERIC_FEATURES + [TARGET_COLUMN]
    corr_df = df[corr_cols].corr(numeric_only=True)
    correlation_matrix = {
        "columns": corr_cols,
        "short_labels": [
            "Air Temp",
            "Process Temp",
            "Rot. Speed",
            "Torque",
            "Tool Wear",
            "Machine Failure",
        ],
        "matrix": [
            [round(float(corr_df.loc[r, c]), 4) for c in corr_cols]
            for r in corr_cols
        ],
    }

    # Precomputed histogram bins for feature distributions (Normal vs Failure)
    feature_distributions = {}
    for col in NUMERIC_FEATURES:
        counts_all, bin_edges = np.histogram(df[col], bins=16)
        counts_norm, _ = np.histogram(df[df[TARGET_COLUMN] == 0][col], bins=bin_edges)
        counts_fail, _ = np.histogram(df[df[TARGET_COLUMN] == 1][col], bins=bin_edges)
        bins_data = []
        for i in range(len(counts_all)):
            bins_data.append({
                "range": f"{bin_edges[i]:.1f}-{bin_edges[i + 1]:.1f}",
                "midpoint": round(float((bin_edges[i] + bin_edges[i + 1]) / 2.0), 2),
                "total": int(counts_all[i]),
                "normal": int(counts_norm[i]),
                "failure": int(counts_fail[i]),
            })
        feature_distributions[col] = bins_data

    return {
        "dataset_info": {
            "name": "AI4I 2020 Predictive Maintenance Dataset",
            "source": "UCI Machine Learning Repository (ID 601)",
            "total_records": total_records,
            "original_columns": validation["columns"],
            "input_features_count": len(NUMERIC_FEATURES) + 1,
            "normal_machines": normal_machines,
            "failed_machines": failed_machines,
            "failure_percentage": failure_percentage,
            "normal_percentage": round(100.0 - failure_percentage, 2),
            "missing_values": validation["missing_values_total"],
            "duplicate_rows": validation["duplicate_rows"],
            "is_synthetic": True,
        },
        "target_distribution": [
            {"label": "Normal (0)", "value": 0, "count": normal_machines, "percentage": round(100.0 - failure_percentage, 2)},
            {"label": "Failure (1)", "value": 1, "count": failed_machines, "percentage": failure_percentage},
        ],
        "failure_by_type": failure_by_type,
        "failure_modes": failure_modes,
        "feature_summary": feature_summary,
        "correlation_matrix": correlation_matrix,
        "feature_distributions": feature_distributions,
    }


def generate_eda_plots(df: pd.DataFrame, plots_dir: Path = PLOTS_DIR) -> list[str]:
    """Generate publication-style dark-themed EDA PNG charts for documentation/inspection."""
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
    saved_paths: list[str] = []

    # 1. Target Distribution & Failure by Machine Type
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    counts = df[TARGET_COLUMN].value_counts().sort_index()
    axes[0].bar(["Normal (0)", "Failure (1)"], counts.values, color=["#3b82f6", "#ef4444"], width=0.55)
    axes[0].set_title("Machine Failure Distribution (n=10,000)", fontweight="bold")
    axes[0].set_ylabel("Count")
    for idx, val in enumerate(counts.values):
        axes[0].text(idx, val + 140, f"{val:,} ({val / len(df) * 100:.2f}%)", ha="center", fontsize=10)

    type_rates = df.groupby("Type")[TARGET_COLUMN].mean().reindex(VALID_MACHINE_TYPES) * 100
    axes[1].bar(type_rates.index, type_rates.values, color=["#f59e0b", "#38bdf8", "#10b981"], width=0.55)
    axes[1].set_title("Failure Rate (%) by Machine Type", fontweight="bold")
    axes[1].set_xlabel("Machine Type")
    axes[1].set_ylabel("Failure Rate (%)")
    for idx, val in enumerate(type_rates.values):
        axes[1].text(idx, val + 0.1, f"{val:.2f}%", ha="center", fontsize=10)
    plt.tight_layout()
    target_plot = plots_dir / "eda_target_and_type.png"
    fig.savefig(target_plot, dpi=150)
    plt.close(fig)
    saved_paths.append(str(target_plot))

    # 2. Correlation Heatmap
    corr_cols = NUMERIC_FEATURES + [TARGET_COLUMN]
    corr = df[corr_cols].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Feature & Target Correlation Heatmap", fontweight="bold", pad=12)
    plt.tight_layout()
    corr_plot = plots_dir / "eda_correlation_heatmap.png"
    fig.savefig(corr_plot, dpi=150)
    plt.close(fig)
    saved_paths.append(str(corr_plot))

    # 3. Feature Distributions by Target
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes_flat = axes.flatten()
    for i, col in enumerate(NUMERIC_FEATURES):
        ax = axes_flat[i]
        sns.kdeplot(data=df, x=col, hue=TARGET_COLUMN, common_norm=False, fill=True, palette={0: "#3b82f6", 1: "#ef4444"}, ax=ax)
        ax.set_title(col, fontsize=11, fontweight="bold")
    axes_flat[-1].axis("off")
    plt.suptitle("Sensor Distributions: Normal (0) vs Failure (1)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    dist_plot = plots_dir / "eda_feature_distributions.png"
    fig.savefig(dist_plot, dpi=150)
    plt.close(fig)
    saved_paths.append(str(dist_plot))

    return saved_paths


def save_eda_stats(stats: dict[str, Any], path: Path = EDA_STATS_PATH) -> None:
    """Persist computed EDA statistics to JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
