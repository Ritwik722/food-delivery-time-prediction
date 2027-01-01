"""Train and save the validated delivery-time pipeline and evaluation metrics."""
from pathlib import Path
import json
import pickle
import tempfile

import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "Food_Delivery_Times.csv"
MODEL_PATH = ROOT / "models" / "delivery_time_model.pkl"
METRICS_PATH = ROOT / "model_metrics.json"
NUMERIC = ["Distance_km", "Preparation_Time_min"]
CATEGORICAL = ["Weather", "Traffic_Level", "Time_of_Day", "Vehicle_Type"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "Delivery_Time_min"


def atomic_write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temp_path = Path(file.name)
        file.write(content)
    try:
        temp_path.replace(path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def train_and_save():
    data = pd.read_csv(DATA_PATH).drop_duplicates().copy()
    data[TARGET] = pd.to_numeric(data[TARGET], errors="coerce")
    data = data.dropna(subset=[TARGET])
    if data["Order_ID"].duplicated().any() or (data[TARGET] < 0).any():
        raise ValueError("Invalid order IDs or negative delivery times.")
    for col in NUMERIC:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    X_train, X_test, y_train, y_test = train_test_split(
        data[FEATURES], data[TARGET], test_size=0.2, random_state=42
    )
    preprocessor = ColumnTransformer([
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), NUMERIC),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), CATEGORICAL),
    ])
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("model", HuberRegressor(max_iter=1000)),
    ])
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_validate(
        model, X_train, y_train, cv=cv,
        scoring={"mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error", "r2": "r2"},
        error_score="raise",
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    metrics = {
        "model": "Huber Regression", "rows_used": len(data),
        "train_rows": len(X_train), "test_rows": len(X_test), "test_size": 0.2,
        "random_state": 42, "cv_folds": 5,
        "cv_mae": float(-scores["test_mae"].mean()),
        "cv_rmse": float(-scores["test_rmse"].mean()),
        "cv_r2": float(scores["test_r2"].mean()),
        "mae": float(mean_absolute_error(y_test, predictions)),
        "rmse": float(root_mean_squared_error(y_test, predictions)),
        "r2": float(r2_score(y_test, predictions)),
        "within_10_minutes": float((abs(y_test.to_numpy() - predictions) <= 10).mean()),
        "sklearn_version": sklearn.__version__,
        "evaluation": "Holdout metrics for the saved model trained on 80% of data",
    }
    bundle = {
        "model": model, "features": FEATURES, "target": TARGET,
        "model_name": "Huber Regression", "version": 2, "metrics": metrics,
    }
    atomic_write(MODEL_PATH, pickle.dumps(bundle, protocol=pickle.HIGHEST_PROTOCOL))
    atomic_write(METRICS_PATH, (json.dumps(metrics, indent=2) + "\n").encode("utf-8"))
    return bundle


if __name__ == "__main__":
    print(json.dumps(train_and_save()["metrics"], indent=2))
