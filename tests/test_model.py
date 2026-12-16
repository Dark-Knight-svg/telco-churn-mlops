import json
import time
import mlflow
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

from src.config import MLFLOW_TRACKING_URI, MODEL_NAME, ROOT_DIR, TARGET_COL, VAL_PATH


def _load_champion():
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    return mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@champion")


def test_champion_clears_metric_gate():
    thresholds = json.loads((ROOT_DIR / "baseline_metrics.json").read_text())
    model = _load_champion()
    val_df = pd.read_parquet(VAL_PATH)

    X_val = val_df.drop(columns=[TARGET_COL])
    y_val = val_df[TARGET_COL]

    probs = model.predict_proba(X_val)[:, 1]
    preds = model.predict(X_val)

    roc_auc = roc_auc_score(y_val, probs)
    f1 = f1_score(y_val, preds)

    assert roc_auc >= thresholds["min_val_roc_auc"], (
        f"ROC-AUC {roc_auc:.4f} dropped below gate {thresholds['min_val_roc_auc']}"
    )
    assert f1 >= thresholds["min_val_f1"], (
        f"F1 {f1:.4f} dropped below gate {thresholds['min_val_f1']}"
    )


def test_single_row_inference_latency():
    thresholds = json.loads((ROOT_DIR / "baseline_metrics.json").read_text())
    model = _load_champion()
    val_df = pd.read_parquet(VAL_PATH)
    sample = val_df.drop(columns=[TARGET_COL]).iloc[[0]]

    # Warm-up call
    model.predict_proba(sample)

    start = time.perf_counter()
    model.predict_proba(sample)
    latency_ms = (time.perf_counter() - start) * 1000

    assert latency_ms <= thresholds["max_inference_latency_ms"], (
        f"Inference took {latency_ms:.1f} ms (limit: {thresholds['max_inference_latency_ms']} ms)"
    )