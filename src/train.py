import mlflow
from mlflow.tracking import MlflowClient
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
    MODEL_NAME,
    RANDOM_STATE,
    TARGET_COL,
    TRAIN_PATH,
    VAL_PATH,
)


def load_splits():
    train_df = pd.read_parquet(TRAIN_PATH)
    val_df = pd.read_parquet(VAL_PATH)

    X_train, y_train = train_df.drop(columns=[TARGET_COL]), train_df[TARGET_COL]
    X_val, y_val = val_df.drop(columns=[TARGET_COL]), val_df[TARGET_COL]

    num_cols = X_train.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = X_train.select_dtypes(exclude=["number"]).columns.tolist()
    return X_train, y_train, X_val, y_val, num_cols, cat_cols


def build_pipeline(num_cols, cat_cols, estimator):
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]),
                num_cols,
            ),
            (
                "cat",
                Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]),
                cat_cols,
            ),
        ]
    )
    return Pipeline([("prep", preprocessor), ("model", estimator)])


def evaluate(model, X_val, y_val):
    preds = model.predict(X_val)
    probs = model.predict_proba(X_val)[:, 1]
    return {
        "val_roc_auc": round(roc_auc_score(y_val, probs), 4),
        "val_f1": round(f1_score(y_val, preds), 4),
        "val_precision": round(precision_score(y_val, preds), 4),
        "val_recall": round(recall_score(y_val, preds), 4),
    }


def log_run(run_name, model, params, metrics):
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            registered_model_name=MODEL_NAME,
            serialization_format="cloudpickle",
        )
        return model_info.registered_model_version


def main():
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)

    X_train, y_train, X_val, y_val, num_cols, cat_cols = load_splits()

    # 1. Baseline: Logistic Regression
    print("Training baseline (LogisticRegression)...")
    base_pipe = build_pipeline(
        num_cols, cat_cols, LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    )
    base_pipe.fit(X_train, y_train)
    base_metrics = evaluate(base_pipe, X_val, y_val)
    base_version = log_run(
        run_name="baseline_logreg",
        model=base_pipe,
        params={"model_type": "LogisticRegression", "random_state": RANDOM_STATE},
        metrics=base_metrics,
    )
    print(f"Baseline v{base_version} metrics: {base_metrics}")

    # 2. Tuned Challenger: LightGBM
    print("Training tuned challenger (LightGBM)...")
    lgbm_pipe = build_pipeline(
        num_cols,
        cat_cols,
        LGBMClassifier(random_state=RANDOM_STATE, verbose=-1),
    )
    param_grid = {
        "model__n_estimators": [100, 200, 300],
        "model__learning_rate": [0.03, 0.05, 0.1],
        "model__num_leaves": [15, 31, 63],
        "model__max_depth": [-1, 5, 10],
    }
    search = RandomizedSearchCV(
        lgbm_pipe,
        param_distributions=param_grid,
        n_iter=10,
        scoring="roc_auc",
        cv=3,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    best_lgbm = search.best_estimator_
    lgbm_metrics = evaluate(best_lgbm, X_val, y_val)
    lgbm_params = {"model_type": "LightGBM", "random_state": RANDOM_STATE, **search.best_params_}
    lgbm_version = log_run(
        run_name="tuned_lightgbm",
        model=best_lgbm,
        params=lgbm_params,
        metrics=lgbm_metrics,
    )
    print(f"LightGBM v{lgbm_version} metrics: {lgbm_metrics}")

    # 3. Promote based on validation ROC-AUC
    if lgbm_metrics["val_roc_auc"] > base_metrics["val_roc_auc"]:
        client.set_registered_model_alias(MODEL_NAME, "champion", lgbm_version)
        client.set_registered_model_alias(MODEL_NAME, "challenger", base_version)
        print(f"Promoted LightGBM v{lgbm_version} to @champion (ROC-AUC: {lgbm_metrics['val_roc_auc']})")
    else:
        client.set_registered_model_alias(MODEL_NAME, "champion", base_version)
        client.set_registered_model_alias(MODEL_NAME, "challenger", lgbm_version)
        print(f"Kept Baseline v{base_version} as @champion (ROC-AUC: {base_metrics['val_roc_auc']})")


if __name__ == "__main__":
    main()