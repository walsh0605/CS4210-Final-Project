from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

# Find the project root, then build a path to the local CSV.
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "WA_Fn-UseC_-Telco-Customer-Churn.csv"

# Seperate numerical features from dataset to be used by the model.
# Exclude customerID.
NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]

# Seperate categorical features from dataset to be used by the model.
# Exclude Chrun.
# SeniorCitizen, is a binary variable where 1 and 0 represent "yes" or "no".
CATEGORICAL_FEATURES = [
                        "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
                        "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
                        "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
                        "Contract", "PaperlessBilling", "PaymentMethod"
]

# Combine numeric and categorical features.
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Load the data.
def load_raw() -> pd.DataFrame:
    """Read the original customer data from the project's local CSV."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    return pd.read_csv(DATA_PATH)

def prepare_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the data and define the model cohort as customers with
    at least one month of tenure."""
    df = df.copy()
    
    # TotalCharges is stored as a string. 11 brand-new customers (tenure = 0).
    # These customers have blank values instead of "0.00".
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    
    # Remove customers with tenure == 0.
    df = df.loc[df["tenure"] > 0].copy()

    # Encode Churn as a binary variable where 1 and 0 represent "yes" or "no".
    df["Churn"] = (df["Churn"] == "Yes").astype(int)

    return df

# Train the model.
def get_train_test(
    test_size: float = 0.2, 
    seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Prepare the data, separate features and target, and make a stratified split."""
    
    df = prepare_data(load_raw())
    X = df[ALL_FEATURES]
    y = df["Churn"]

    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)