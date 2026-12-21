"""Configuration constants for the AI4I 2020 predictive maintenance ML pipeline."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "ai4i2020.csv"
MODELS_DIR = BASE_DIR / "models"
PLOTS_DIR = MODELS_DIR / "plots"

BEST_MODEL_PATH = MODELS_DIR / "best_model.pkl"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
EDA_STATS_PATH = MODELS_DIR / "eda_stats.json"
EVALUATION_RESULTS_PATH = MODELS_DIR / "evaluation_results.json"
EXPLAINABILITY_SUMMARY_PATH = MODELS_DIR / "explainability_summary.json"

RANDOM_STATE = 42

TARGET_COLUMN = "Machine failure"

DROP_COLUMNS = [
    "UDI",
    "Product ID",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
]

FAILURE_MODE_COLUMNS = ["TWF", "HDF", "PWF", "OSF", "RNF"]

FAILURE_MODE_DESCRIPTIONS = {
    "HDF": "Heat Dissipation Failure (temp delta < 8.6 K & speed < 1380 rpm)",
    "OSF": "Overstrain Failure (tool wear × torque above type limit)",
    "PWF": "Power Failure (power outside 3500–9000 W)",
    "TWF": "Tool Wear Failure (tool wear 200–240 min threshold)",
    "RNF": "Random Failure (stochastic failure, 0.1% rate)",
}

CATEGORICAL_FEATURES = ["Type"]
NUMERIC_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES

VALID_MACHINE_TYPES = ["L", "M", "H"]

EXPECTED_DATASET_COLUMNS = [
    "UDI",
    "Product ID",
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Machine failure",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
]

FEATURE_BOUNDS = {
    "Air temperature [K]": (250.0, 400.0),
    "Process temperature [K]": (250.0, 450.0),
    "Rotational speed [rpm]": (1.0, 10000.0),
    "Torque [Nm]": (0.0, 500.0),
    "Tool wear [min]": (0.0, 1000.0),
}

RISK_THRESHOLDS = [
    (0.83, "Critical", "Immediate inspection of tooling, load and cooling."),
    (0.66, "High", "Schedule preventive inspection soon."),
    (0.33, "Moderate", "Monitor temperature, torque and tool wear."),
    (0.0, "Low", "Continue normal operation and routine monitoring."),
]

FEATURE_PLAIN_EXPLANATIONS = {
    "Torque [Nm]": {
        "label": "Torque",
        "unit": "Nm",
        "impact_summary": "High torque places heavy mechanical load on drive components and spindles, strongly driving Power Failure (PWF) and Overstrain Failure (OSF).",
        "high_risk_direction": "Higher torque generally increases failure probability, especially when paired with high tool wear or high rotational speed.",
    },
    "Air temperature [K]": {
        "label": "Air Temperature",
        "unit": "K",
        "impact_summary": "Elevated ambient air temperature narrows the cooling margin relative to the process temperature.",
        "high_risk_direction": "When air temperature rises close to process temperature (difference below 8.6 K) at low rotational speed, Heat Dissipation Failure (HDF) risk spikes.",
    },
    "Tool wear [min]": {
        "label": "Tool Wear",
        "unit": "min",
        "impact_summary": "Cumulative cutting tool degradation increases friction, vibration, and cutting forces.",
        "high_risk_direction": "Tool wear above ~200 minutes directly triggers Tool Wear Failure (TWF) and amplifies Overstrain Failure (OSF) when torque is elevated.",
    },
    "Rotational speed [rpm]": {
        "label": "Rotational Speed",
        "unit": "rpm",
        "impact_summary": "Spindle speed governs both mechanical power output and airflow/cooling efficiency.",
        "high_risk_direction": "Low rotational speed (<1380 rpm) reduces cooling and contributes to Heat Dissipation Failure, while extreme speed with high torque triggers Power Failure.",
    },
    "Process temperature [K]": {
        "label": "Process Temperature",
        "unit": "K",
        "impact_summary": "Measures heat inside the machining process zone relative to ambient air temperature.",
        "high_risk_direction": "Affects thermal transfer; insufficient separation between process and air temperature signals inadequate heat dissipation.",
    },
    "Type": {
        "label": "Machine Quality Type",
        "unit": "L / M / H",
        "impact_summary": "Represents machine product quality variant (Low 60%, Medium 30%, High 10% of fleet).",
        "high_risk_direction": "Low-quality (L) machines tolerate lower torque × tool wear strain thresholds (11,000 minNm) than Medium (12,000) or High (13,000) variants.",
    },
}


def classify_risk(probability: float) -> tuple[str, str]:
    """Map failure probability in [0, 1] to risk level and maintenance action."""
    for lower_bound, level, action in RISK_THRESHOLDS:
        if probability >= lower_bound:
            return level, action
    return "Low", "Continue normal operation and routine monitoring."
