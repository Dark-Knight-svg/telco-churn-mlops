import pandas as pd
from src.config import ID_COL, TARGET_COL, TEST_PATH, TRAIN_PATH, VAL_PATH


def test_processed_files_exist():
    assert TRAIN_PATH.exists(), "train.parquet is missing"
    assert VAL_PATH.exists(), "val.parquet is missing"
    assert TEST_PATH.exists(), "test.parquet is missing"


def test_schema_and_target():
    train_df = pd.read_parquet(TRAIN_PATH)
    val_df = pd.read_parquet(VAL_PATH)

    assert list(train_df.columns) == list(val_df.columns)
    assert ID_COL not in train_df.columns
    assert TARGET_COL in train_df.columns
    assert set(train_df[TARGET_COL].unique()).issubset({0, 1})
    assert pd.api.types.is_numeric_dtype(train_df["TotalCharges"])
    assert len(train_df) > len(val_df)