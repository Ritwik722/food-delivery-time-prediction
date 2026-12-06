# Food Delivery Time Prediction

A Flask web application that predicts food delivery time in minutes using route distance, preparation time, weather, traffic, time of day, and vehicle type.

![Model comparison](images/model_comparison.png)

## Features

- Interactive prediction interface built with Flask, HTML, CSS, and JavaScript
- Ridge regression model for delivery-time estimation
- Automatic model training if the bundled model is missing or cannot be loaded
- JSON prediction and health APIs
- Input validation for numeric ranges and categorical options
- Responsive interface for desktop and mobile screens

## Tech Stack

- Python 3.11+
- Flask
- pandas
- scikit-learn
- NumPy

## Project Structure

```text
.
├── app.py                                  # Flask application and prediction API
├── train_model.py                         # Model-training helper
├── requirements.txt                       # Python dependencies
├── data/
│   └── Food_Delivery_Times.csv            # Training dataset
├── models/
│   ├── delivery_time_model.pkl            # Trained Ridge regression pipeline
│   └── feature_columns.pkl                # Feature metadata
├── notebooks/
│   └── food_delivery_time_prediction.ipynb.ipynb
├── templates/
│   └── index.html                         # Web interface
├── static/
│   ├── css/style.css
│   └── js/app.js
└── images/
    ├── model_comparison.png
    ├── correlation_heatmap.png
    └── actual_vs_predicted.png
```

## Setup

From the project root, create and activate a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run the Application

```powershell
python app.py
```

Open <http://127.0.0.1:5000> in a browser.

The server loads `models/delivery_time_model.pkl` at startup. If the model is missing or invalid, `app.py` rebuilds it from `data/Food_Delivery_Times.csv`.

## Retrain the Model

To retrain manually:

```powershell
python train_model.py
```

This replaces the bundled model with a Ridge regression pipeline trained on the 1,000-row source dataset.

## API

### Health check

```text
GET /api/health
```

Example response:

```json
{
  "status": "ok",
  "model_loaded": true,
  "model_name": "Ridge Regression",
  "features": [
    "Distance_km",
    "Preparation_Time_min",
    "Weather",
    "Traffic_Level",
    "Time_of_Day",
    "Vehicle_Type"
  ],
  "target": "Delivery_Time_min",
  "metrics": {
    "rows_used": 1000
  }
}
```

### Predict delivery time

```text
POST /api/predict
Content-Type: application/json
```

Example body:

```json
{
  "Distance_km": 7.5,
  "Preparation_Time_min": 15,
  "Weather": "Clear",
  "Traffic_Level": "Medium",
  "Time_of_Day": "Evening",
  "Vehicle_Type": "Scooter"
}
```

Example response:

```json
{
  "success": true,
  "prediction": 45.38,
  "unit": "minutes",
  "input": {
    "Distance_km": 7.5,
    "Preparation_Time_min": 15,
    "Weather": "Clear",
    "Traffic_Level": "Medium",
    "Time_of_Day": "Evening",
    "Vehicle_Type": "Scooter"
  }
}
```

## Model Evaluation

The model comparison recorded by the analysis is:

| Metric | Value |
|---|---:|
| MAE | 6.25 minutes |
| RMSE | 9.09 minutes |
| R2 | 0.816 |

Additional evaluation charts are available in the `images/` directory.
