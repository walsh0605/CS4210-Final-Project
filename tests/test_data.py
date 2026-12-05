"""Checks for the local Telco CSV loader and data preparation."""

import unittest

import pandas as pd

from data import ALL_FEATURES, DATA_PATH, get_train_test, load_raw, prepare_data


class DataTests(unittest.TestCase):
    def test_local_csv_loads(self):
        """The configured project path should point to the supplied CSV."""
        self.assertTrue(DATA_PATH.is_file())
        raw = load_raw()
        self.assertEqual(len(raw), 7043)
        self.assertIn("customerID", raw.columns)
        self.assertIn("Churn", raw.columns)

    def test_prepare_data_applies_documented_cohort_and_types(self):
        """Preparation excludes tenure-zero rows and creates numeric target data."""
        raw = load_raw()
        prepared = prepare_data(raw)

        self.assertEqual(int(raw["tenure"].eq(0).sum()), 11)
        self.assertEqual(len(prepared), 7032)
        self.assertTrue(prepared["tenure"].gt(0).all())
        self.assertTrue(pd.api.types.is_numeric_dtype(prepared["TotalCharges"]))
        self.assertEqual(int(prepared["TotalCharges"].isna().sum()), 0)
        self.assertSetEqual(set(prepared["Churn"].unique()), {0, 1})

    def test_train_test_split_is_stratified_and_excludes_identifiers(self):
        """The split should use the prepared cohort and model features only."""
        X_train, X_test, y_train, y_test = get_train_test()

        self.assertEqual(len(X_train) + len(X_test), 7032)
        self.assertEqual(list(X_train.columns), ALL_FEATURES)
        self.assertNotIn("customerID", X_train.columns)
        self.assertNotIn("Churn", X_train.columns)
        self.assertLess(abs(y_train.mean() - y_test.mean()), 0.02)


if __name__ == "__main__":
    unittest.main()
