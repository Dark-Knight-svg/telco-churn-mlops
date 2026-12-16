import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    DATA_URL,
    ID_COL,
    PROCESSED_DIR,
    RANDOM_STATE,
    RAW_DATA_PATH,
    TARGET_COL,
    TEST_PATH,
    TRAIN_PATH,
    VAL_PATH,
)


def download_and_load() -> pd.DataFrame:
    RAW_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not RAW_DATA_PATH.exists():
        print(f"Downloading dataset to {RAW_DATA_PATH}...")
        df = pd.read_csv(DATA_URL)
        df.to_csv(RAW_DATA_PATH, index=False)
    else:
        print(f"Loading existing raw dataset from {RAW_DATA_PATH}...")
        df = pd.read_csv(RAW_DATA_PATH)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Drop unique customer ID (not a predictive feature)
    if ID_COL in df.columns:
        df = df.drop(columns=[ID_COL])

    # TotalCharges has blank strings for new customers -> convert to numeric
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # Convert target Yes/No -> 1/0
    df[TARGET_COL] = (df[TARGET_COL].str.strip() == "Yes").astype(int)
    return df


def split_and_save(df: pd.DataFrame) -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # 70% train, 15% validation, 15% test (stratified on target)
    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=df[TARGET_COL],
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=temp_df[TARGET_COL],
    )

    train_df.to_parquet(TRAIN_PATH, index=False)
    val_df.to_parquet(VAL_PATH, index=False)
    test_df.to_parquet(TEST_PATH, index=False)

    print(f"Saved train: {train_df.shape}, val: {val_df.shape}, test: {test_df.shape}")


if __name__ == "__main__":
    raw_df = download_and_load()
    cleaned_df = clean_data(raw_df)
    split_and_save(cleaned_df)
    