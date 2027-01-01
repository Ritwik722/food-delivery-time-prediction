import unittest
import math
from app import app, INPUT_LIMITS

SAMPLE = {
    "Distance_km": 7.5,
    "Preparation_Time_min": 15,
    "Weather": "Clear",
    "Traffic_Level": "Medium",
    "Time_of_Day": "Evening",
    "Vehicle_Type": "Scooter",
}


class PredictionTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def predict(self, **changes):
        return self.client.post("/api/predict", json={**SAMPLE, **changes})

    def assert_invalid(self, response):
        self.assertEqual(response.status_code, 400)
        self.assertFalse(response.get_json()["success"])
        self.assertTrue(response.get_json()["error"])

    def test_homepage(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'min="0.59" max="19.99"', response.data)
        self.assertIn(b'min="5" max="29"', response.data)

    def test_health(self):
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.get_json()["model_loaded"])

    def test_valid_prediction(self):
        response = self.predict()
        self.assertEqual(response.status_code, 200)
        result = response.get_json()
        self.assertTrue(result["success"])
        self.assertTrue(math.isfinite(result["prediction"]))
        self.assertGreaterEqual(result["prediction"], 0)
        self.assertEqual(result["unit"], "minutes")

    def test_browser_numeric_strings(self):
        self.assertEqual(self.predict(Distance_km="7.5", Preparation_Time_min="15").status_code, 200)

    def test_boundary_values(self):
        for field, limits in INPUT_LIMITS.items():
            for value in limits:
                with self.subTest(field=field, value=value):
                    self.assertEqual(self.predict(**{field: value}).status_code, 200)

    def test_missing_fields(self):
        for field in SAMPLE:
            with self.subTest(field=field):
                payload = {k: v for k, v in SAMPLE.items() if k != field}
                self.assert_invalid(self.client.post("/api/predict", json=payload))

    def test_invalid_numbers(self):
        for field in INPUT_LIMITS:
            for value in (True, False, "abc", "NaN", "Infinity", None, "", [], {}):
                with self.subTest(field=field, value=value):
                    self.assert_invalid(self.predict(**{field: value}))

    def test_out_of_range(self):
        for field, (low, high) in INPUT_LIMITS.items():
            for value in (low - 0.01, high + 0.01, 200, 300):
                with self.subTest(field=field, value=value):
                    self.assert_invalid(self.predict(**{field: value}))

    def test_invalid_category(self):
        for field in ("Weather", "Traffic_Level", "Time_of_Day", "Vehicle_Type"):
            with self.subTest(field=field):
                self.assert_invalid(self.predict(**{field: "Unknown"}))

    def test_invalid_json(self):
        self.assert_invalid(self.client.post("/api/predict", data="{", content_type="application/json"))
        self.assert_invalid(self.client.post("/api/predict", json=[]))


if __name__ == "__main__":
    unittest.main()
