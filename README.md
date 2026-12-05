# Telco Customer Churn Prediction

This project explores customer churn in the IBM Telco Customer Churn dataset and trains a scikit-learn pipeline to compare Logistic Regression, Random Forest, and Gradient Boosting. The selected model and scored holdout rows can be used for a Power BI demonstration.

## Project files

- `CS4210_FinalProject_DataExploration.ipynb` - exploration and analysis notes.
- `src/data.py` - local CSV loading, cleaning, cohort selection, and stratified split.
- `src/pipeline.py` - numeric and categorical preprocessing plus classifier pipeline.
- `src/train.py` - cross-validation comparison, held-out evaluation, and saved outputs.
- `tests/` - checks for data preparation and pipeline behavior.

## Dataset

Place `WA_Fn-UseC_-Telco-Customer-Churn.csv` in `src/`. The file is expected to come from the [IBM Telco Customer Churn dataset on Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn). The preparation code converts `TotalCharges` to numeric and defines the model cohort as customers with tenure greater than zero. Check the dataset's terms before committing the CSV to a public repository.

## Setup and run

Use Python 3 with the packages listed in `requirements.txt`:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
PYTHONPATH=src python3 -m unittest discover -s tests -v
python3 src/train.py
```

Training compares candidates with stratified cross-validation on the training split, chooses by mean ROC-AUC, then evaluates on the held-out test split. The preprocessing steps are fit inside the pipeline.

## Outputs

Running `src/train.py` creates these files under `checkpoints/`:

- `best_model.joblib` - fitted preprocessing and model pipeline.
- `results.json` - cross-validation results and held-out evaluation metrics.
- `dashboard_predictions.csv` - held-out customer features, actual outcomes, predicted outcomes, and churn probabilities for Power BI.

The current prediction threshold is 0.40. It was adjusted after reviewing held-out results, so the reported test metrics are exploratory rather than a final unbiased estimate. For a final evaluation, choose the threshold using validation data and reserve a test set for one final assessment.
