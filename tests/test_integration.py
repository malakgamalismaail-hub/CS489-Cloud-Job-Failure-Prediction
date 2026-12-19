"""Read-only smoke checks against the team-approved prediction deployment."""
import os
import unittest

import requests

ROOT = os.environ.get("CS489_APP_URL", "").rstrip("/")
PREDICT = os.environ.get("CS489_PREDICT_PATH", "/predict")
HEALTH = os.environ.get("CS489_HEALTH_PATH", "/health")
# A genuine schedulable feature tuple from the Cell A trace.
FEATURES = {
    "requested_cpu": 0.04132080078125,
    "requested_ram": 0.0102081298828125,
    "priority": 105,
    "scheduling_class": 1,
}


@unittest.skipUnless(ROOT, "Set CS489_APP_URL to the verified team deployment")
class PredictionSmokeTest(unittest.TestCase):
    def test_health(self):
        response = requests.get(ROOT + HEALTH, timeout=5, allow_redirects=False)
        self.assertEqual(response.status_code, 200)

    def test_valid_prediction(self):
        response = requests.post(ROOT + PREDICT, json=FEATURES, timeout=5, allow_redirects=False)
        self.assertEqual(response.status_code, 200)
        output = response.json()
        self.assertIs(type(output["prediction"]), int)
        self.assertIn(output["prediction"], (0, 1))
        self.assertIsInstance(output["failure_probability"], (int, float))
        self.assertTrue(0 <= output["failure_probability"] <= 1)

    def test_invalid_prediction(self):
        response = requests.post(
            ROOT + PREDICT, json={**FEATURES, "requested_cpu": "invalid"}, timeout=5,
            allow_redirects=False,
        )
        self.assertIn(response.status_code, (400, 422))


if __name__ == "__main__":
    unittest.main()
