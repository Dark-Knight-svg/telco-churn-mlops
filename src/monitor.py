from pathlib import Path
import numpy as np
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

from src.config import ROOT_DIR, TARGET_COL, TEST_PATH, TRAIN_PATH

REPORTS_DIR = ROOT_DIR / "reports"
DRIFT_REPORT_PATH = REPORTS_DIR / "drift_report.html"
PREDICTIONS_LOG = ROOT_DIR / "data" / "predictions_log.csv"
DRIFT_SHARE_ALERT_THRESHOLD = 0.30


def simulate_drifted_traffic(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Inject realistic customer shifts to verify drift alerting."""
    rng = np.random.default_rng(seed)
    drifted = df.copy()

    # Simulate price hikes, shorter-tenure signups, and more Fiber/Month-to-month plans
    drifted["MonthlyCharges"] = (drifted["MonthlyCharges"] * 1.30).round(2)
    drifted["tenure"] = np.maximum(1, (drifted["tenure"] * 0.5).astype(int))
    drifted["TotalCharges"] = (drifted["MonthlyCharges"] * drifted["tenure"]).round(2)

    flip_mask = rng.random(len(drifted)) < 0.45
    drifted.loc[flip_mask, "Contract"] = "Month-to-month"
    drifted.loc[flip_mask, "InternetService"] = "Fiber optic"
    return drifted


def run_drift_check(use_simulated_drift: bool = True) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    ref_df = pd.read_parquet(TRAIN_PATH).drop(columns=[TARGET_COL])

    if not use_simulated_drift and PREDICTIONS_LOG.exists():
        logged = pd.read_csv(PREDICTIONS_LOG)
        if len(logged) >= 50:
            cur_df = logged[ref_df.columns].copy()
            source_label = "live predictions_log.csv"
        else:
            cur_df = simulate_drifted_traffic(pd.read_parquet(TEST_PATH).drop(columns=[TARGET_COL]))
            source_label = "simulated drifted traffic (fewer than 50 live rows)"
    else:
        cur_df = simulate_drifted_traffic(pd.read_parquet(TEST_PATH).drop(columns=[TARGET_COL]))
        source_label = "simulated drifted traffic"

    report = Report(metrics=[DataDriftPreset()], include_tests=True)
    snapshot = report.run(current_data=cur_df, reference_data=ref_df)
    snapshot.save_html(str(DRIFT_REPORT_PATH))

    summary = snapshot.dict()
    drifted_cols = 0
    total_cols = len(ref_df.columns)
    for metric in summary.get("metrics", []):
        if "DriftedColumnsCount" in metric.get("metric_id", ""):
            val = metric.get("value", {})
            drifted_cols = int(val.get("count", 0))
            share = float(val.get("share", 0.0))
            break
    else:
        share = drifted_cols / max(total_cols, 1)

    print(f"Drift check source : {source_label}")
    print(f"Drifted features   : {drifted_cols}/{total_cols} ({share:.1%})")
    print(f"Report saved to    : {DRIFT_REPORT_PATH}")

    if share >= DRIFT_SHARE_ALERT_THRESHOLD:
        print(
            f"ALERT: Data drift share ({share:.1%}) exceeded threshold "
            f"({DRIFT_SHARE_ALERT_THRESHOLD:.0%}). Trigger retraining review."
        )
    else:
        print("OK: Feature distributions are within the acceptable drift threshold.")


if __name__ == "__main__":
    run_drift_check(use_simulated_drift=True)