from pathlib import Path
import math
import pickle
import pandas as pd
from flask import Flask, jsonify, render_template, request

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "delivery_time_model.pkl"
FEATURES = ["Distance_km", "Preparation_Time_min", "Weather", "Traffic_Level", "Time_of_Day", "Vehicle_Type"]
CATEGORIES = {
    "Weather": ["Clear", "Foggy", "Rainy", "Snowy", "Windy"],
    "Traffic_Level": ["High", "Low", "Medium"],
    "Time_of_Day": ["Afternoon", "Evening", "Morning", "Night"],
    "Vehicle_Type": ["Bike", "Car", "Scooter"]
}
# Supported input ranges from the observed dataset.
INPUT_LIMITS = {
    "Distance_km": (0.59, 19.99),
    "Preparation_Time_min": (5, 29),
}
app = Flask(__name__)

def load_bundle():
    if MODEL_PATH.exists():
        try:
            with open(MODEL_PATH, "rb") as file:
                bundle = pickle.load(file)
            if isinstance(bundle, dict) and bundle.get("model") is not None:
                return bundle
        except Exception:
            app.logger.exception("Bundled model could not be loaded; rebuilding automatically.")
    from train_model import train_and_save
    return train_and_save()

BUNDLE = load_bundle()
MODEL = BUNDLE["model"]

def validate_payload(payload):
    missing = [key for key in FEATURES if key not in payload or payload[key] in (None, "")]
    if missing:
        raise ValueError("Please provide all fields: " + ", ".join(missing))
    cleaned = {}
    labels = {"Distance_km": "Distance (km)", "Preparation_Time_min": "Preparation time (minutes)"}
    for key, (lower, upper) in INPUT_LIMITS.items():
        raw = payload[key]
        if isinstance(raw, bool) or not isinstance(raw, (int, float, str)):
            raise ValueError(f"{labels[key]} must be numeric.")
        try:
            value = float(raw)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(f"{labels[key]} must be numeric.") from None
        if not math.isfinite(value) or not lower <= value <= upper:
            raise ValueError(f"{labels[key]} must be between {lower} and {upper} (supported data range).")
        cleaned[key] = value
    for key in ["Weather", "Traffic_Level", "Time_of_Day", "Vehicle_Type"]:
        value = str(payload[key]).strip()
        if value not in CATEGORIES[key]:
            raise ValueError(f"Invalid {key.replace('_', ' ').lower()} selection.")
        cleaned[key] = value
    return cleaned

@app.get("/")
def index():
    return render_template("index.html", model_name=BUNDLE.get("model_name", "Regression Model"), categories=CATEGORIES, limits=INPUT_LIMITS)

@app.get("/api/health")
def health():
    return jsonify({
        "status": "ok", "model_loaded": MODEL is not None,
        "model_name": BUNDLE.get("model_name", "Regression Model"),
        "features": FEATURES, "target": "Delivery_Time_min",
        "metrics": BUNDLE.get("metrics", {})
    })

@app.post("/api/predict")
def predict():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"success": False, "error": "Send a valid JSON request."}), 400
    try:
        cleaned = validate_payload(payload)
        row = pd.DataFrame([cleaned], columns=FEATURES)
        value = float(MODEL.predict(row)[0])
        if not math.isfinite(value):
            raise ValueError("The model returned an invalid prediction.")
        return jsonify({"success": True, "prediction": round(max(0.0, value), 2), "unit": "minutes", "input": cleaned})
    except ValueError as error:
        return jsonify({"success": False, "error": str(error)}), 400
    except Exception:
        app.logger.exception("Prediction request failed")
        return jsonify({"success": False, "error": "Prediction failed. Check the Flask server log."}), 500

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
