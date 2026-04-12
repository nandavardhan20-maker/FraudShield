![Python](https://img.shields.io/badge/Python-3.10-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-green)
![ML](https://img.shields.io/badge/ML-XGBoost-orange)

# FraudShield — Credit Card Fraud Detection System

An end-to-end machine learning system for real-time credit card fraud detection, built with XGBoost, FastAPI, and an interactive dashboard. Designed to handle highly imbalanced data and simulate real-world fraud detection scenarios.

**Live Demo:** https://credit-card-fraud-detection-bzak.onrender.com/

## Problem Statement

Detect fraudulent credit card transactions from highly imbalanced tabular data. The goal is to prioritize recall (catch frauds) while keeping precision reasonable, and to provide a lightweight REST API + UI for demonstration.

## Key Features

- Handles highly imbalanced dataset
- Uses XGBoost for fraud detection
- Custom decision threshold (`0.2`) to boost recall
- Evaluation metrics: Precision, Recall, F1-score, PR-AUC
- FastAPI backend with REST API and health check
- Interactive frontend with:
  - Real-time prediction
  - Risk level indicator (LOW → CRITICAL)
  - Probability visualization
  - CSV input support and example transactions
  - Session history tracking

## Architecture Overview

- Model training & evaluation: `src/components/model_trainer.py` (training pipeline)
- Model artifact: `models/` (trained XGBoost model)
- API: `app.py` (FastAPI app exposing prediction and health endpoints such as `/predict` and `/health`)
- Frontend: `static/index.html` (simple interactive dashboard)
- Experiment tracking: `mlruns/`

### Architecture Flow

- Data ingestion: raw CSVs in `data/` are loaded and validated by `src/components/data_ingestion.py`.
- Preprocessing: `src/components/data_transformation.py` scales and prepares features (e.g., `Amount_scaled`).
- Training & tuning: `src/components/model_trainer.py` trains XGBoost (uses `scale_pos_weight`), logs runs to MLflow, and saves the best model to `models/`.
- Serving: `app.py` loads the trained model and exposes a REST endpoint for predictions; the frontend calls this endpoint for live responses.
- Monitoring & experiments: MLflow stores params, metrics and artifacts in `mlruns/` for reproducibility.

This is intentionally simple so the repo is easy to run locally and extend for deployment.

## Project Structure

```
fraud-detection-mlops/
├─ README.md
├─ app.py                 # FastAPI service
├─ main.py
├─ requirements.txt
├─ .gitignore
├─ data/                  # raw and preprocessed datasets
│  └─ preprocessed/creditcard.csv
├─ logs/
├─ mlruns/                # MLflow experiment artifacts
├─ models/                # saved model artifacts
├─ notebooks/             # exploration and experiments
│  └─ experiment.ipynb
├─ src/
│  ├─ __init__.py
│  ├─ config.py
│  ├─ logger.py
│  ├─ exception.py
│  ├─ components/
│  │  ├─ data_ingestion.py
│  │  ├─ data_transformation.py
│  │  ├─ data_validation.py
│  │  ├─ model_trainer.py
│  │  └─ model_evaluator.py
│  └─ pipeline/
│     └─ training_pipeline.py
├─ static/
│  └─ index.html          # simple interactive dashboard
└─ venv/ (ignored)
```

If you want, I can also expand the structure with exact file line references or add a small diagram image for the architecture.

## Experiment Tracking

MLflow is used to log parameters, metrics, and model artifacts for reproducibility and easy comparison of experiments. Experiments can be explored using the MLflow UI by running:

```bash
mlflow ui
```

## Example MLFlow
![MLflow Dashboard](assets/Screenshot%20from%202026-04-12%2023-05-37.png)
## Model Approach

- Why XGBoost: strong, practical performance on tabular data and robust handling of heterogeneous features.
- Imbalance handling: used `scale_pos_weight` to compensate minority (fraud) class during training.
- Key parameters: `n_estimators`, `max_depth`, `learning_rate`, `scale_pos_weight` (these were tuned during validation).
- Decision threshold: set to `0.2` instead of `0.5` to improve recall (catch more frauds) while accepting more false positives—appropriate for fraud detection where missing fraud is costly.

This approach focuses on practical performance, where detecting fraudulent transactions is prioritized over minimizing false positives.

## Results

The following are the evaluation results from a held-out test set (reported for the fraud class and overall metrics):

- Confusion matrix:

```
[[56858     6]
 [   17    81]]
```
- Fraud class (1): Precision = 0.93, Recall = 0.83, F1-score = 0.88 (support = 98)
- Overall accuracy: 1.00 (56,962 samples)
- ROC-AUC: 0.9796
- PR-AUC (average precision): 0.8870

The model performs strongly despite extreme class imbalance, achieving high precision while successfully detecting the majority of fraudulent transactions.

## Installation

1. Clone the repo:

```bash
git clone https://github.com/Akhilesh0605/Credit-card-fraud-detection.git
cd fraud-detection-mlops
```

2. Create and activate a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

## Run Locally

1. Start the FastAPI backend:

```bash
uvicorn app:app --reload --port 8000
```

2. Open the frontend: open `static/index.html` in your browser or navigate to the mounted static endpoint if served by FastAPI (e.g. `http://localhost:8000/`).

3. Health check:

```bash
curl http://localhost:8000/health
```

## How to Use the App

- Use the dashboard to send single transactions or upload a CSV.
- The app returns a fraud probability and risk level (LOW → CRITICAL).
- Session history stores recent predictions in-browser for quick review.

## Deployment (basic, e.g. Render)

1. Push repository to GitHub.
2. Create a new Web Service on Render (or similar) and connect your repo.
3. Set the build command (if needed): `pip install -r requirements.txt`.
4. Set the start command: `uvicorn app:app --host 0.0.0.0 --port $PORT`.
5. Add any secret environment variables via the platform dashboard.

## Future Improvements

- Add automated CI to run tests and linting.
- Store model artifacts in a dedicated model registry and enable versioning.
- Add explainability (SHAP) to the dashboard for per-transaction explanations.
- Retraining pipeline with data drift detection and scheduled jobs.

## Author

    Akhilesh Kovelakuntla  
    3rd Year Computer Science Student  
    Interested in AI/ML, MLOps, and building real-world intelligent systems.
---
