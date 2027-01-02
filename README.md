# Food Delivery Time Prediction — Flask Deployment

[Try the live predictor](https://food-delivery-time-predictor-ritwik.onrender.com/)

The first request after inactivity may take about a minute while the free Render service starts.

Predict `Delivery_Time_min` using the six requested features.

## X and y

```python
X = df[['Distance_km',
        'Preparation_Time_min',
        'Weather',
        'Traffic_Level',
        'Time_of_Day',
        'Vehicle_Type']]

y = df['Delivery_Time_min']
```

## Start the application (no manual training command)

1. Extract this ZIP.
2. Open a terminal in the extracted project directory.
3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Start Flask:

   ```bash
   python app.py
   ```

5. Visit `http://127.0.0.1:5000`.

The trained model is already included at `models/delivery_time_model.pkl`. You do **not** need to run `python train_model.py`. If the bundled model is missing or cannot be loaded, `app.py` automatically rebuilds it from the included CSV.

## Model and evaluation

- Model: Huber Regression (selected by 5-fold training cross-validation MAE)
- Rows used: 1000 (800 train / 200 holdout)
- Cross-validation MAE: 6.86 minutes
- Holdout MAE: 6.21 minutes
- Holdout RMSE: 9.16 minutes
- Holdout R2: 0.8127
- Within 10 minutes: 84.0%

The saved model is the fitted training pipeline, evaluated on the reserved holdout. The single notebook in notebooks/ contains EDA and model comparison. Huber slightly improves cross-validation MAE over Ridge; this is not a guarantee of real-world performance. Preparation time must be a prediction-time estimate available to the user, not an actual duration measured afterward. Retrain with python train_model.py; the model and evaluation metrics are saved together.

## API

- `GET /api/health` — model status and evaluation metrics.
- `POST /api/predict` — JSON prediction.

Example:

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

## Notes

- Missing categorical values in the source data are imputed with the most frequent training value.
- Categorical values are one-hot encoded; unseen categories are safely ignored by the model, though the web form restricts inputs to observed categories.
- This is an educational prediction project, not a guaranteed delivery ETA.

## Supported prediction inputs and tests

- Distance: 0.59 to 19.99 km; preparation time: 5 to 29 minutes (observed dataset ranges).
- Boolean, non-finite, missing, unsupported categorical, and out-of-range inputs are rejected with HTTP 400.
- Run the automated API tests from the project root: python -m unittest discover -s tests -v
