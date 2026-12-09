"""Tests for churn.py. Run: python -m unittest test_churn.py -v"""

import os
import unittest

from churn import (
    REAL_DATA_PATH,
    compare_models,
    generate_data,
    load_real_data,
    predict_churn,
)


class TestChurn(unittest.TestCase):
    def test_generate_data(self):
        data = generate_data()
        self.assertEqual(len(data), 1000)
        self.assertIn("churn", data.columns)
        # Both classes must be present, otherwise the model learns nothing.
        self.assertEqual(sorted(data["churn"].unique().tolist()), [0, 1])

    def test_load_real_data(self):
        # The real Telco CSV ships in data/ — skip if it is missing.
        if not os.path.exists(REAL_DATA_PATH):
            self.skipTest("real Telco CSV not present")
        data = load_real_data()
        self.assertEqual(len(data), 7032)  # 7043 rows minus 11 blank TotalCharges
        self.assertEqual(sorted(data["churn"].unique().tolist()), [0, 1])
        self.assertEqual(data["churn"].sum(), 1869)

    def test_compare_models(self):
        results, _models, _x, _y, _source = compare_models()
        for name in ("LogisticRegression", "RandomForest"):
            self.assertIn(name, results)
            # Better than guessing on this data.
            self.assertGreaterEqual(results[name]["accuracy"], 0.6)

    def test_predict_returns_0_or_1(self):
        _results, models, _x, _y, _source = compare_models()
        customer = {
            "tenure": 6,
            "monthly_charges": 85.0,
            "total_charges": 510.0,
            "contract": "month-to-month",
            "internet_service": "fiber optic",
        }
        self.assertIn(predict_churn(models["RandomForest"], customer), [0, 1])


if __name__ == "__main__":
    unittest.main()
