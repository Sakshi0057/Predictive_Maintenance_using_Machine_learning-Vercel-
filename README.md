# SentinelAI — Industrial Predictive Maintenance Platform

An industry-style full-stack Machine Learning web application that predicts whether an industrial machine is likely to fail based on live operating conditions and sensor telemetry, helping maintenance engineers intervene before unexpected breakdowns occur.

> [!IMPORTANT]
> **Dataset & Safety Disclaimer:** This project uses the **AI4I 2020 Predictive Maintenance Dataset**, which is a **synthetic** benchmark dataset modeling milling machine failure physics. This application is a technical **prototype** for decision support and analytics demonstration — it is **not** a certified industrial safety or PLC control system.

---

## Table of Contents

1. [Project Overview & Business Problem](#project-overview--business-problem)
2. [Dataset & UCI Attribution](#dataset--uci-attribution)
3. [Technology Stack](#technology-stack)
4. [System Architecture](#system-architecture)
5. [Machine Learning Workflow & Actual Results](#machine-learning-workflow--actual-results)
6. [Application Pages & API Endpoints](#application-pages--api-endpoints)
7. [Project Structure](#project-structure)
8. [Local Installation & Execution](#local-installation--execution)
9. [Running Tests](#running-tests)
10. [Vercel Deployment Guide (Frontend + FastAPI Architecture)](#vercel-deployment-guide-frontend--fastapi-architecture)
11. [Project Limitations](#project-limitations)

---

## Project Overview & Business Problem

Unplanned industrial equipment downtime causes costly production halts, scrap, and emergency repair expenses. Conversely, rigid calendar-based maintenance wastes technician hours and replaces healthy tooling prematurely.

SentinelAI resolves this by combining:
- A leakage-free supervised ML classification pipeline tuned specifically for **high failure recall** (`F2` optimization with precision guardrails).
- Per-machine **SHAP explainability** so engineers understand *why* a unit is flagged (e.g., excessive torque, elevated air temperature narrowing cooling margins, or advanced tool wear).
- Both **real-time single-machine diagnostics** and **batch CSV fleet scoring**.

---

## Dataset & UCI Attribution

- **Dataset:** AI4I 2020 Predictive Maintenance Dataset
- **Source & Attribution:** Stephan Matzka, *"Explainable Artificial Intelligence for Predictive Maintenance Applications,"* Third International Conference on Artificial Intelligence for Industries (AI4I 2020), IEEE, and **UCI Machine Learning Repository (Dataset ID: 601)**.
- **Location:** `data/ai4i2020.csv` (stored unmodified in-repo for local training and dashboard EDA).
- **Records:** `10,000` cycles (`14` original columns, `0` missing values, `0` duplicates).
- **Class Balance:** `9,661` Normal (`96.61%`) vs `339` Machine Failure (`3.39%`).
- **6 Permitted Input Features:**
  1. `Type` (`L`, `M`, `H` — machine quality variant)
  2. `Air temperature [K]`
  3. `Process temperature [K]`
  4. `Rotational speed [rpm]`
  5. `Torque [Nm]`
  6. `Tool wear [min]`
- **Excluded Columns (Leakage & Identifier Prevention):** `UDI`, `Product ID`, `TWF`, `HDF`, `PWF`, `OSF`, `RNF`.

To replace or refresh the dataset, place a schema-compatible `ai4i2020.csv` in `data/ai4i2020.csv` and re-run `python ml/run_pipeline.py` locally. The raw CSV is never exposed through public frontend assets.

---

## Technology Stack

| Layer | Technologies |
| --- | --- |
| **Frontend** | Next.js 14 (App Router), React 18, TypeScript, Tailwind CSS, Recharts, Lucide Icons |
| **Backend API** | Python 3.12, FastAPI, Pydantic, Uvicorn, Joblib |
| **ML & Explainability** | Pandas, NumPy, Scikit-learn, Imbalanced-learn (SMOTE), XGBoost, SHAP, Matplotlib, Seaborn |
| **Testing** | Pytest, FastAPI `TestClient` (`httpx`) |

---

## System Architecture

```mermaid
flowchart LR
    CSV["data/ai4i2020.csv (10,000 rows)"] --> ML["Offline ML Pipeline (ml/run_pipeline.py)"]
    ML -->|"Joblib Pipeline"| PKL["models/best_model.pkl"]
    ML -->|"Metrics / EDA / SHAP JSON"| JSON["models/*.json"]

    PKL --> API["FastAPI Inference Service (backend/main.py)"]
    JSON --> API

    API <-->|"REST JSON + CORS (NEXT_PUBLIC_API_URL)"| UI["Next.js Dashboard (frontend/)"]
    UI --> P1["Home Dashboard"]
    UI --> P2["Single Prediction + SHAP"]
    UI --> P3["Bulk CSV Scoring"]
    UI --> P4["Model Performance"]
    UI --> P5["SHAP Explainability"]
```

---

## Machine Learning Workflow & Actual Results

1. **Stratified Split (Before Preprocessing/SMOTE):** `60%` Train (`6,000` rows, `203` failures), `20%` Validation (`2,000` rows, `68` failures), `20%` Untouched Test (`2,000` rows, `68` failures), `random_state=42`.
2. **ColumnTransformer Preprocessing:**
   - Numerical features: median `SimpleImputer` -> `StandardScaler`.
   - Categorical `Type`: most-frequent `SimpleImputer` -> `OneHotEncoder(categories=[["L", "M", "H"]])`.
3. **9-Model Benchmark (Class Weighting vs Training-Only SMOTE inside `imblearn.pipeline.Pipeline`):**

| Model | Strategy | Val PR-AUC | Val ROC-AUC | Val F2 | Val F1 |
| --- | --- | --- | --- | --- | --- |
| **XGBoost (Class Weight)** | **Class Weight** | **0.7500** | **0.9724** | **0.6891** | **0.6861** |
| XGBoost (SMOTE) | SMOTE | 0.7499 | 0.9707 | 0.6694 | 0.6049 |
| Random Forest (Class Weight) | Class Weight | 0.6928 | 0.9455 | 0.3987 | 0.4948 |
| Random Forest (SMOTE) | SMOTE | 0.6046 | 0.9587 | 0.6215 | 0.5867 |
| Logistic Regression (Class Weight) | Class Weight | 0.4072 | 0.8811 | 0.4286 | 0.2535 |
| Logistic Regression (SMOTE) | SMOTE | 0.3999 | 0.8804 | 0.4450 | 0.2657 |
| Decision Tree (Class Weight) | Class Weight | 0.3629 | 0.7530 | 0.5401 | 0.5833 |
| Decision Tree (SMOTE) | SMOTE | 0.3267 | 0.8377 | 0.6332 | 0.5486 |
| Dummy Classifier (Baseline) | Baseline | 0.0340 | 0.5000 | 0.0000 | 0.0000 |

4. **Validation Threshold Tuning:** Swept thresholds `0.05..0.95` maximizing `F2` subject to `Precision >= 0.50`. Actual selected threshold: **`0.41`**.
5. **Final Untouched Test Evaluation (`n=2,000`, threshold `0.41`):**
   - **Accuracy:** `97.85%`
   - **Precision:** `65.82%`
   - **Recall:** `76.47%`
   - **F1 Score:** `0.7075`
   - **F2 Score:** `0.7407`
   - **ROC-AUC:** `0.9777`
   - **PR-AUC:** `0.7632`
   - **Confusion Matrix:** `TN = 1,905`, `FP = 27`, `FN = 16`, `TP = 52`
6. **SHAP Explainability (Top Global Drivers, Mean |SHAP|):**
   Torque (`0.0298`), Air Temperature (`0.02892`), Rotational Speed (`0.02695`), Tool Wear (`0.02039`), Process Temperature (`0.01018`), Machine Quality Type (`0.00387`).

---

## Application Pages & API Endpoints

### Frontend Pages (`frontend/src/app/`)
- `/` — **Home Dashboard:** Dataset KPIs, failure class distribution, 5 failure mode counts, failure rate by Type (`L/M/H`), feature correlation matrix, sensor telemetry table, active model & threshold.
- `/predict` — **Single Machine Prediction:** 6-input diagnostic form, `Load Normal Sample`, `Load High-Risk Sample`, `Reset`, live failure probability gauge, risk tier (`Low < 0.33`, `Moderate 0.33–<0.66`, `High 0.66–<0.83`, `Critical >= 0.83`), maintenance action, and live SHAP chart.
- `/bulk` — **Bulk CSV Prediction:** CSV structure/value validation, batch scoring table, Normal/Failure totals, invalid row error reporting, downloadable results CSV, and sample CSV template download.
- `/performance` — **Model Performance Dashboard:** Test metrics KPI strip, confusion matrix, validation threshold sweep chart, test ROC & PR curves, split consistency table, and 9-model comparison table.
- `/explainability` — **Explainability Dashboard:** Global SHAP feature importance, SHAP summary beeswarm plot, interactive test-case selector, and non-technical sensor maintenance guides.

### FastAPI Endpoints (`backend/main.py`)
- `GET /api/health` — Model readiness, model name, threshold, dataset count.
- `GET /api/dashboard` — Dataset statistics, distributions, correlations, and model summary.
- `POST /api/predict` — Single machine prediction + per-sample SHAP feature attributions.
- `POST /api/predict/bulk` — Multipart CSV validation and batch inference.
- `GET /api/model-performance` — 9-model benchmark, threshold sweep, curves, confusion matrix, test report.
- `GET /api/explainability` — Global SHAP importance, summary points, and sample explanations.
- Interactive OpenAPI Docs: `/api/docs`

---

## Project Structure

```text
Machine_learning(Vercel)/
├── data/
│   └── ai4i2020.csv                 # Unmodified UCI AI4I 2020 dataset
├── ml/
│   ├── config.py                    # Feature schemas, leakage list, bounds, risk rules
│   ├── data_loader.py               # CSV validation & leakage-free target/feature split
│   ├── eda.py                       # EDA statistics & matplotlib/seaborn PNG generators
│   ├── train.py                     # 60/20/20 split, ColumnTransformer, 9 models, F2 tuning, test eval
│   ├── explainability.py            # Probability-space TreeSHAP global & per-record explainer
│   └── run_pipeline.py              # CLI entrypoint generating all artifacts in models/
├── models/
│   ├── best_model.pkl               # Persisted Joblib pipeline
│   ├── model_metadata.json          # Model identity & threshold metadata
│   ├── eda_stats.json               # Precomputed dataset statistics
│   ├── evaluation_results.json      # Benchmark, curves, threshold sweep, test evaluation
│   ├── explainability_summary.json  # Global SHAP importance, summary points, test cases
│   └── plots/                       # Saved EDA & evaluation PNGs
├── backend/
│   ├── main.py                      # FastAPI routes, CORS, OpenAPI docs
│   ├── schemas.py                   # Pydantic input validation & response contracts
│   └── service.py                   # Cached startup loader, single & bulk prediction service
├── frontend/
│   ├── src/app/                     # 5 Next.js App Router pages + dark navy layout
│   ├── src/components/              # Sidebar shell & UI cards/badges
│   ├── src/lib/                     # Env-configured API client & TypeScript types
│   └── package.json
├── tests/
│   ├── test_dataset_and_ml.py       # Dataset, missingness, leakage & model artifact tests
│   └── test_api.py                  # Health, dashboard, single/bulk predict & validation tests
├── Dockerfile.backend               # Production FastAPI + ML container image
├── requirements.txt                 # Full ML + Backend + Test dependencies
├── requirements-backend.txt         # Inference-only dependencies for backend deployment
├── package.json                     # Workspace scripts for Next.js frontend
├── vercel.json                      # Vercel Next.js build & security header configuration
├── .env.example
└── README.md
```

---

## Local Installation & Execution

### 1. Python Environment & ML Pipeline

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt

# Train models, tune threshold, evaluate test set & generate SHAP/EDA artifacts
python ml\run_pipeline.py
```

### 2. Start the FastAPI Backend

```powershell
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```
Verify health at `http://127.0.0.1:8000/api/health` and interactive docs at `http://127.0.0.1:8000/api/docs`.

### 3. Start the Next.js Frontend

```powershell
cd frontend
copy .env.example .env.local
npm install
npm run dev
```
Open `http://localhost:3000` in your browser.

---

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
cd frontend; npm run build
```

---

## Vercel Deployment Guide (Frontend + FastAPI Architecture)

### Why Backend Inference Runs Separately from Vercel Serverless
During verification, the installed Python ML/SHAP runtime (`xgboost`, `scikit-learn`, `scipy`, `pandas`, `numpy`, `imbalanced-learn`, `shap`, `numba`, `llvmlite`) totals **~540 MB** uncompressed on disk, exceeding **Vercel Python Serverless Functions' 250 MB unzipped bundle limit**.

To ensure 100% reliability in production without stripping XGBoost or SHAP:
1. **Deploy the Next.js Frontend on Vercel** (`vercel.json` is preconfigured).
2. **Deploy the FastAPI Backend (`Dockerfile.backend` / `requirements-backend.txt`)** on Render, Railway, Fly.io, or Google Cloud Run.

### Step-by-Step Deployment

1. **Deploy FastAPI Backend (Render / Railway / Cloud Run):**
   - Connect your GitHub repository or build using `Dockerfile.backend`.
   - Start command (if using Python native buildpack instead of Docker):
     ```bash
     pip install -r requirements-backend.txt && uvicorn backend.main:app --host 0.0.0.0 --port $PORT
     ```
   - Set environment variable on the backend host:
     ```env
     ALLOWED_ORIGINS=https://your-vercel-app.vercel.app
     ```
   - Verify `<BACKEND_URL>/api/health` returns `{"status": "ok", "model_loaded": true, ...}`.

2. **Deploy Next.js Frontend on Vercel:**
   - Import the repository into Vercel and set **Root Directory** to `frontend` ([vercel.json](vercel.json) configures Next.js headers cleanly for the `frontend` directory).
   - Add Environment Variable in **Vercel Project Settings -> Environment Variables**:
     - Option A (Direct CORS calls): `NEXT_PUBLIC_API_URL=https://your-fastapi-backend-url`
     - Option B (Same-origin Next.js proxy route): `BACKEND_API_URL=https://your-fastapi-backend-url` (leave `NEXT_PUBLIC_API_URL` unset so calls hit `/api/*` and `frontend/src/app/api/[...path]/route.ts` forwards requests to `BACKEND_API_URL` at runtime).
   - Trigger deployment and verify all 5 pages load live data from `/api/health`, `/api/dashboard`, `/api/predict`, `/api/predict/bulk`, `/api/model-performance`, and `/api/explainability`.

---

## Project Limitations

- **Synthetic Training Data:** AI4I 2020 simulates deterministic/stochastic milling failure modes; real industrial equipment exhibits sensor drift, unrecorded maintenance events, and distinct wear curves.
- **No Temporal Drift Monitoring:** Predictions evaluate each telemetry snapshot independently without time-series sequence memory or sliding-window trend features.
- **Prototype Scope:** Requires site-specific recalibration, field validation, and PLC/SCADA integration before any production alerting deployment.

---

## Screenshots

*(Add rendered screenshots of Home Dashboard, Single Prediction + SHAP, Bulk CSV Scoring, Model Performance, and SHAP Explainability after deployment.)*
