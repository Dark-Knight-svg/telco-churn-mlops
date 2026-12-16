from datetime import datetime, timezone
import mlflow
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

from src.config import MLFLOW_TRACKING_URI, MODEL_NAME, ROOT_DIR

PREDICTIONS_LOG = ROOT_DIR / "data" / "predictions_log.csv"
MODEL_URI = f"models:/{MODEL_NAME}@champion"

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
model = mlflow.sklearn.load_model(MODEL_URI)

app = FastAPI(title="Telco Churn Prediction API", version="1.0.0")


class CustomerFeatures(BaseModel):
    gender: str = "Female"
    SeniorCitizen: int = 0
    Partner: str = "Yes"
    Dependents: str = "No"
    tenure: int = 12
    PhoneService: str = "Yes"
    MultipleLines: str = "No"
    InternetService: str = "Fiber optic"
    OnlineSecurity: str = "No"
    OnlineBackup: str = "No"
    DeviceProtection: str = "No"
    TechSupport: str = "No"
    StreamingTV: str = "Yes"
    StreamingMovies: str = "Yes"
    Contract: str = "Month-to-month"
    PaperlessBilling: str = "Yes"
    PaymentMethod: str = "Electronic check"
    MonthlyCharges: float = 85.5
    TotalCharges: float = 1026.0


@app.get("/health")
def health():
    return {"status": "ok", "model_uri": MODEL_URI}


@app.post("/predict")
def predict(features: CustomerFeatures):
    row = pd.DataFrame([features.model_dump()])
    prob = float(model.predict_proba(row)[0, 1])
    pred = int(prob >= 0.5)

    # Log prediction for Week 4 drift monitoring
    log_row = row.copy()
    log_row["churn_probability"] = round(prob, 4)
    log_row["churn_prediction"] = pred
    log_row["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
    log_row.to_csv(
        PREDICTIONS_LOG,
        mode="a",
        header=not PREDICTIONS_LOG.exists(),
        index=False,
    )

    return {
        "churn_prediction": pred,
        "churn_probability": round(prob, 4),
        "model_uri": MODEL_URI,
    }