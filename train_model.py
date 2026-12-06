"""Optional retraining helper. app.py invokes this automatically if the bundled model is missing or unreadable."""
from pathlib import Path
import pickle
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "Food_Delivery_Times.csv"
MODEL_PATH = ROOT / "models" / "delivery_time_model.pkl"
FEATURES = ["Distance_km", "Preparation_Time_min", "Weather", "Traffic_Level", "Time_of_Day", "Vehicle_Type"]
TARGET = "Delivery_Time_min"
NUMERIC = ["Distance_km", "Preparation_Time_min"]
CATEGORICAL = ["Weather", "Traffic_Level", "Time_of_Day", "Vehicle_Type"]

def train_and_save():
    df = pd.read_csv(DATA_PATH)
    data = df[FEATURES + [TARGET]].copy()
    data[TARGET] = pd.to_numeric(data[TARGET], errors="coerce")
    data = data.dropna(subset=[TARGET])
    preprocessor = ColumnTransformer([
        ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median"))]), NUMERIC),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]), CATEGORICAL)
    ])
    model = Pipeline([("preprocessor", preprocessor), ("model", Ridge(alpha=1.0))])
    model.fit(data[FEATURES], data[TARGET])
    bundle = {
        "model": model, "features": FEATURES, "target": TARGET,
        "model_name": "Ridge Regression", "version": 1,
        "metrics": {"rows_used": int(len(data))}
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
    return bundle

if __name__ == "__main__":
    trained = train_and_save()
    print(f"Trained {trained['model_name']} on {trained['metrics']['rows_used']} rows.")
    print(f"Saved model to {MODEL_PATH}")
