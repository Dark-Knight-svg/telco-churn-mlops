from pathlib import Path

# Project paths
ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = ROOT_DIR / "data" / "raw" / "telco_churn.csv"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"

TRAIN_PATH = PROCESSED_DIR / "train.parquet"
VAL_PATH = PROCESSED_DIR / "val.parquet"
TEST_PATH = PROCESSED_DIR / "test.parquet"

# Dataset source (IBM Telco Customer Churn)
DATA_URL = (
    "https://raw.githubusercontent.com/Neha-8226/Python-Projects/"
    "main/WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

# Reproducibility & target
RANDOM_STATE = 42
TARGET_COL = "Churn"
ID_COL = "customerID"

# MLflow settings
MLFLOW_TRACKING_URI = f"sqlite:///{(ROOT_DIR / 'mlflow.db').as_posix()}"
EXPERIMENT_NAME = "telco-churn-v1"
MODEL_NAME = "telco_churn_classifier"