# Telco Customer Churn — End-to-End MLOps Prediction Service

Production-style ML service that trains, versions, tests, monitors, and serves a Telco Customer Churn classifier via FastAPI and Docker.

## Architecture
`data/processed/*.parquet` → `src/train.py` (MLflow SQLite Registry: `@champion` / `@challenger`) → `src/api.py` (FastAPI `/health`, `/predict` + CSV prediction logging) → `pytest` + GitHub Actions CI (metric & latency gate) → Docker on Render → `src/monitor.py` (Evidently drift report)

## Model Results (Validation Split)
| Model | MLflow Alias | ROC-AUC | F1 (0.5 threshold) | Precision | Recall |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Logistic Regression (Baseline) | `@challenger` | 0.8453 | 0.6182 | 0.6459 | 0.5929 |
| LightGBM (Tuned) | `@champion` | **0.8490** | 0.5789 | 0.6682 | 0.5107 |

* **CI Metric Gate (`baseline_metrics.json`):** Fails builds if validation ROC-AUC < `0.84`, F1 < `0.55`, or single-row inference latency > `200 ms`.
* **Automated Tests:** 7 `pytest` checks covering data schema, target integrity, metric gates, latency, and FastAPI contract validation.
* **Drift Monitoring:** `src/monitor.py` compares incoming traffic against the training reference window using Evidently and alerts when drifted features exceed 30%.

## Live Demo
* **API Docs (Swagger):** `https://<your-render-service>.onrender.com/docs`
* **Health Check:** `https://<your-render-service>.onrender.com/health`
*(Hosted on Render's free tier; the first request after 15 minutes of inactivity may take ~30–60 seconds to wake up.)*

## Run Locally
```bash
pip install -r requirements.txt
python -m src.data_prep
python -m src.train
pytest -v
uvicorn src.api:app --host 127.0.0.1 --port 8000# telco-churn-mlops
