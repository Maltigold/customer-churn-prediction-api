"""FastAPI service that scores customers for churn risk and explains why.

Run locally:   uvicorn app.main:app --reload
Interactive docs at http://127.0.0.1:8000/docs
"""
import json
from functools import lru_cache
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "churn_model.joblib"
META_PATH = ROOT / "models" / "model_meta.json"

YesNo = Literal["Yes", "No"]
YesNoNoInternet = Literal["Yes", "No", "No internet service"]


class Customer(BaseModel):
    gender: Literal["Male", "Female"]
    SeniorCitizen: YesNo
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0, le=100, description="Months as a customer")
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: YesNoNoInternet
    OnlineBackup: YesNoNoInternet
    DeviceProtection: YesNoNoInternet
    TechSupport: YesNoNoInternet
    StreamingTV: YesNoNoInternet
    StreamingMovies: YesNoNoInternet
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)

    model_config = {"json_schema_extra": {"example": {
        "gender": "Female", "SeniorCitizen": "No", "Partner": "No", "Dependents": "No", "tenure": 3,
        "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
        "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
        "StreamingTV": "Yes", "StreamingMovies": "Yes", "Contract": "Month-to-month",
        "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
        "MonthlyCharges": 95.5, "TotalCharges": 280.0}}}


class Reason(BaseModel):
    feature: str
    effect: Literal["raises risk", "lowers risk"]
    impact: float


class Prediction(BaseModel):
    churn_probability: float
    will_churn: bool
    risk_band: Literal["low", "medium", "high"]
    threshold: float
    top_reasons: list[Reason]


@lru_cache
def artefacts():
    model = joblib.load(MODEL_PATH)
    meta = json.loads(META_PATH.read_text())
    explainer = shap.TreeExplainer(model.named_steps["model"])
    return model, meta, explainer


def readable(name: str) -> str:
    """'Contract_Month-to-month' -> 'Contract = Month-to-month'."""
    for col in ["PaymentMethod", "InternetService", "Contract", "MultipleLines", "OnlineSecurity", "OnlineBackup",
                "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies", "PaperlessBilling",
                "PhoneService", "SeniorCitizen", "Partner", "Dependents", "gender"]:
        if name.startswith(col + "_"):
            return f"{col} = {name[len(col) + 1:]}"
    return name


def score(customers: list[Customer]) -> list[Prediction]:
    model, meta, explainer = artefacts()
    X = pd.DataFrame([c.model_dump() for c in customers])[meta["features"]]
    proba = model.predict_proba(X)[:, 1]
    prep = model.named_steps["prep"]
    Xt = pd.DataFrame(prep.transform(X), columns=prep.get_feature_names_out())
    sv = explainer.shap_values(Xt)
    out = []
    for i, p in enumerate(proba):
        order = np.argsort(-np.abs(sv[i]))[:3]
        reasons = [Reason(feature=readable(Xt.columns[j]),
                          effect="raises risk" if sv[i][j] > 0 else "lowers risk",
                          impact=round(float(abs(sv[i][j])), 3)) for j in order]
        band = "high" if p >= 0.7 else "medium" if p >= meta["threshold"] else "low"
        out.append(Prediction(churn_probability=round(float(p), 4), will_churn=bool(p >= meta["threshold"]),
                              risk_band=band, threshold=meta["threshold"], top_reasons=reasons))
    return out


app = FastAPI(title="Customer Churn Prediction API",
              description="Scores telecom customers for churn risk and explains the top reasons, using an XGBoost model "
                          "trained on the IBM Telco dataset.", version="1.0.0")


@app.get("/health")
def health():
    _, meta, _ = artefacts()
    return {"status": "ok", "model": meta["model"], "test_roc_auc": meta["test_metrics"]["test_roc_auc"]}


@app.post("/predict", response_model=Prediction)
def predict(customer: Customer):
    return score([customer])[0]


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(customers: list[Customer]):
    return score(customers)
