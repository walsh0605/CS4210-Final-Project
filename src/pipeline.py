"""Build a model pipeline that handles preprocessing and prediction together."""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def build_preprocessor() -> ColumnTransformer:
    # Numeric features: fill any remaining missing values, then standardize.
    # Scaling is useful for models such as logistic regression.
    numeric_pipeline = Pipeline(steps=[
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])

    # Categorical features: fill missing values, then turn categories
    # into numeric indicator columns.
    # Ignore categories that were not present when the model was trained.
    categorical_pipeline = Pipeline(steps=[
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ])

    # Apply each preprocessing pipeline only to its assigned columns.
    return ColumnTransformer(transformers=[
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ])


def build_pipeline(classifier) -> Pipeline:
    # Bundle preprocessing and the selected classifier into one object.
    # For example: build_pipeline(LogisticRegression(max_iter=1000))
    return Pipeline(steps=[
        ("preprocess", build_preprocessor()),
        ("classify", classifier),
    ])