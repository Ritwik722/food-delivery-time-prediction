# Food Delivery Time Prediction — Flask Deployment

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

- Model: Ridge Regression
- Rows used: 1,000
- Holdout split: 80% train / 20% test (random_state=42)
- MAE: 6.251 minutes
- RMSE: 9.093 minutes
- R²: 0.8155

The supplied `Delivery Time.pkl` was inspected and contains a Pandas Series of evaluation metrics for Polynomial Regression, not a fitted estimator. A new deployable estimator was trained from the CSV. Models were compared on the same holdout split; Ridge Regression gave the best R² among the tested candidates.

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
