"""Behavior checks for the preprocessing/model pipeline."""

import unittest

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from data import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from pipeline import build_pipeline


def make_small_dataset(n_rows: int = 40):
    """Create data with the same feature names and types as the real dataset."""
    data = {}
    for column in NUMERIC_FEATURES:
        data[column] = np.linspace(1, 100, n_rows)

    for column in CATEGORICAL_FEATURES:
        data[column] = ["Yes" if i % 2 else "No" for i in range(n_rows)]

    # SeniorCitizen is encoded as 0/1 in the source dataset.
    data["SeniorCitizen"] = [i % 2 for i in range(n_rows)]
    X = pd.DataFrame(data)
    y = pd.Series([i % 2 for i in range(n_rows)])
    return X, y


class PipelineTests(unittest.TestCase):
    def test_pipeline_fits_and_predicts(self):
        """The full pipeline should fit and return one binary prediction per row."""
        X, y = make_small_dataset()
        model = build_pipeline(LogisticRegression(max_iter=1000))

        model.fit(X, y)
        predictions = model.predict(X)
        probabilities = model.predict_proba(X)[:, 1]

        self.assertEqual(len(predictions), len(X))
        self.assertTrue(set(predictions).issubset({0, 1}))
        self.assertTrue(np.all((probabilities >= 0) & (probabilities <= 1)))

    def test_pipeline_handles_missing_numeric_values(self):
        """The numeric imputer should handle a missing charge value."""
        X, y = make_small_dataset()
        X.loc[0, "TotalCharges"] = np.nan
        model = build_pipeline(LogisticRegression(max_iter=1000))

        model.fit(X, y)
        self.assertEqual(len(model.predict(X)), len(X))

    def test_pipeline_handles_unseen_categories(self):
        """The encoder should accept a category absent from training data."""
        X, y = make_small_dataset()
        model = build_pipeline(LogisticRegression(max_iter=1000))
        model.fit(X, y)

        new_customer = X.iloc[[0]].copy()
        new_customer.loc[new_customer.index[0], "Contract"] = "New contract type"
        prediction = model.predict(new_customer)

        self.assertEqual(len(prediction), 1)
        self.assertIn(prediction[0], {0, 1})


if __name__ == "__main__":
    unittest.main()
