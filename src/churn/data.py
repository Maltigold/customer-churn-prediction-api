"""Load and clean the IBM Telco customer churn data."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "telco_churn.csv"

TARGET = "Churn"
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
]
FEATURES = NUMERIC + CATEGORICAL


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fix the data issues found during exploration.

    * TotalCharges is text, with 11 blank values. All 11 are brand-new customers
      (tenure 0) who have not been billed yet, so their total is 0, not missing.
    * SeniorCitizen is 0/1 while every other yes/no column is "Yes"/"No": made consistent.
    """
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].astype(str).str.strip().replace("", "0"))
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes", "No": "No", "Yes": "Yes"})
    if TARGET in df:
        df[TARGET] = (df[TARGET] == "Yes").astype(int)
    return df


def load(path: Path = RAW) -> pd.DataFrame:
    df = clean(pd.read_csv(path))
    assert df["customerID"].is_unique
    assert df[FEATURES].notna().all().all()
    return df
