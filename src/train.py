"""Compare churn models, evaluate the selected pipeline, and save dashboard files.

Run from the project root with:
    python3 src/train.py

The exported dashboard CSV contains held-out test customers and their predictions.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score

from data import get_train_test, load_raw
from pipeline import build_pipeline

# Keep candidate models in one place so each can be compared with
# the same preprocessing and cross-validation setup.
CANDIDATES = {
    "logistic_regression": LogisticRegression(max_iter=1000, random_state=42),
    "random_forest": RandomForestClassifier(n_estimators=200, random_state=42),
    "gradient_boosting": GradientBoostingClassifier(random_state=42),
}


def compare_candidates(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_folds: int = 5,
) -> dict:
    """Compare candidates using stratified CV on training data only.

    Each fold fits a fresh copy of the full preprocessing/model pipeline,
    so imputers, scaling, and encoding do not learn from validation folds.
    """
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    results = {}

    for name, classifier in CANDIDATES.items():
        pipeline = build_pipeline(classifier)
        scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring="roc_auc",
        )
        results[name] = {
            "mean_roc_auc": float(scores.mean()),
            "std_roc_auc": float(scores.std()),
        }
        print(
            f"{name}: roc_auc={scores.mean():.4f} "
            f"(+/- {scores.std():.4f})"
        )

    return results


def train_and_evaluate(checkpoint_dir: str | Path = "checkpoints") -> dict:
    """Select a model by CV ROC-AUC, evaluate once on test data, and save outputs."""
    # The split is stratified so the churn share is similar in train and test.
    X_train, X_test, y_train, y_test = get_train_test()

    # Select the candidate using only cross-validation on the training set.
    cv_results = compare_candidates(X_train, y_train)
    best_name = max(cv_results, key=lambda name: cv_results[name]["mean_roc_auc"])
    print(f"best candidate by CV: {best_name}")

    # Fit the selected full pipeline on all training data. The test set has
    # not been used for preprocessing, model selection, or fitting.
    best_pipeline = build_pipeline(CANDIDATES[best_name])
    best_pipeline.fit(X_train, y_train)

    # Evaluate the final fitted pipeline on the held-out test set once.
    # predictions = best_pipeline.predict(X_test)
    # probabilities = best_pipeline.predict_proba(X_test)[:, 1]

    # Get churn probabilities, then classify using your chosen threshold.
    prediction_threshold = 0.40
    probabilities = best_pipeline.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= prediction_threshold).astype(int)

    test_metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision_churn": float(precision_score(y_test, predictions)),
        "recall_churn": float(recall_score(y_test, predictions)),
        "f1_churn": float(f1_score(y_test, predictions)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
    }
    report = classification_report(
        y_test,
        predictions,
        target_names=["stayed", "churned"],
        output_dict=True,
    )
    matrix = confusion_matrix(y_test, predictions).tolist()

    print(
        f"test set: accuracy={test_metrics['accuracy']:.4f} "
        f"precision_churn={test_metrics['precision_churn']:.4f} "
        f"recall_churn={test_metrics['recall_churn']:.4f} "
        f"f1_churn={test_metrics['f1_churn']:.4f} "
        f"roc_auc={test_metrics['roc_auc']:.4f}"
    )
    print("confusion matrix [[TN, FP], [FN, TP]]:")
    print(matrix)

    # Save artifacts locally. The repository's .gitignore excludes checkpoints.
    checkpoint_path = Path(checkpoint_dir)
    checkpoint_path.mkdir(parents=True, exist_ok=True)

    model_path = checkpoint_path / "best_model.joblib"
    joblib.dump(best_pipeline, model_path)

    # Preserve customerID for dashboard filtering, but it is not a model feature.
    # The test split keeps the source row indexes, which lets us align IDs.
    raw_df = load_raw()
    customer_ids = raw_df.loc[X_test.index, "customerID"]

    # Export test rows, actual outcomes, predicted outcomes, and churn scores.
    # This supports a Power BI model-performance demo without training on test rows.
    dashboard_predictions = X_test.copy()
    dashboard_predictions.insert(0, "customerID", customer_ids)
    dashboard_predictions["actual_churn"] = y_test.map({0: "No", 1: "Yes"})
    dashboard_predictions["predicted_churn"] = pd.Series(
        predictions, index=X_test.index
    ).map({0: "No", 1: "Yes"})
    dashboard_predictions["churn_probability"] = pd.Series(
        probabilities, index=X_test.index
    )
    dashboard_path = checkpoint_path / "dashboard_predictions.csv"
    dashboard_predictions.to_csv(dashboard_path, index=False)

    # Store metrics and paths alongside the fitted model and Power BI CSV.
    summary = {
        "best_candidate": best_name,
        "cv_results": cv_results,
        "test_metrics": test_metrics,
        "classification_report": report,
        "confusion_matrix": matrix,
        "model_file": model_path.name,
        "dashboard_predictions_file": dashboard_path.name,
        "prediction_threshold": prediction_threshold,
    }
    with open(checkpoint_path / "results.json", "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print(f"saved model: {model_path}")
    print(f"saved Power BI predictions: {dashboard_path}")

    return summary


if __name__ == "__main__":
    train_and_evaluate()
