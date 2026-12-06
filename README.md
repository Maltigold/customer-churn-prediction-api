# Customer Churn Prediction API

Predicts which telecom customers are about to leave, explains **why** for each customer, and serves the model through a REST API, packaged with Docker, tracked with MLflow and tested in CI.

![CI](https://github.com/Maltigold/customer-churn-prediction-api/actions/workflows/ci.yml/badge.svg)

## The business problem

About 1 in 4 customers in this dataset leave. A retention offer (for example a discount) can keep some of them, but offering it to everyone is expensive. The question is: **who should get the offer?**

## Results

| | Value |
|---|---|
| Model | XGBoost (chosen over logistic regression and random forest by 5-fold cross-validation) |
| ROC-AUC on held-out test set | **0.844** |
| Churners caught (recall) | **76%** (284 of 374) |
| Precision of flagged customers | 53% |
| Net saving on 1,409 test customers | **£15,900** with the model, against a **£14,350 loss** if everyone gets the offer |

The saving uses stated assumptions: an offer costs £50, a lost customer costs about £500 in future revenue, and an offer keeps 30% of customers who would otherwise leave. The decision threshold (0.53) was chosen to maximise that saving using out-of-fold predictions, so the test set was never used for tuning.

**An honest note:** logistic regression scored almost the same (cross-validated ROC-AUC 0.8460 against XGBoost's 0.8463, PR-AUC 0.660 against 0.667). In production I would consider the simpler, easier-to-explain model; XGBoost was kept here because it edged ahead on both metrics and SHAP explains it exactly.

| Model comparison | ROC curve |
|---|---|
| ![Model comparison](reports/figures/model_comparison.png) | ![ROC curve](reports/figures/roc_curve.png) |

## What drives churn

![SHAP summary](reports/figures/shap_summary.png)

1. **Month-to-month contracts** are the strongest signal; two-year contracts strongly protect against churn.
2. **New customers** (short tenure) are much more likely to leave.
3. **Higher monthly charges**, **fibre-optic internet** and **no online security or tech support** all raise risk.
4. Paying by **electronic check** is linked to higher churn.

**Recommendations:** offer incentives to move month-to-month customers onto annual contracts, focus onboarding on the first months, and bundle online security and tech support for fibre customers.

## The API

```bash
uvicorn app.main:app --reload      # then open http://127.0.0.1:8000/docs
```

`POST /predict` with one customer returns:

```json
{
  "churn_probability": 0.8952,
  "will_churn": true,
  "risk_band": "high",
  "threshold": 0.53,
  "top_reasons": [
    {"feature": "Contract = Month-to-month", "effect": "raises risk", "impact": 0.518},
    {"feature": "tenure", "effect": "raises risk", "impact": 0.482},
    {"feature": "MonthlyCharges", "effect": "raises risk", "impact": 0.22}
  ]
}
```

Other endpoints: `POST /predict/batch` (a list of customers) and `GET /health`. Inputs are validated, so an unknown contract type returns a clear 422 error instead of a wrong prediction.

## MLOps

* **Experiment tracking:** every model and the final run are logged to MLflow (parameters, metrics, charts and the model). Run `make mlflow-ui` to browse them.
* **Reproducible training:** fixed random seeds, stratified splits and a single `make train` command.
* **Docker:** `make docker` builds a slim image containing only the API and model, with a health check.
* **CI:** GitHub Actions runs the test suite and builds the Docker image on every push.
* **Tests:** data cleaning, API responses, input validation, and a sanity check that a risky customer scores higher than a loyal one.

## Data cleaning

The IBM Telco Customer Churn dataset (7,043 customers, 21 columns). Two issues were fixed:

* `TotalCharges` is stored as text with 11 blanks. All 11 are customers with 0 months' tenure who haven't been billed yet, so they were set to 0 rather than dropped or averaged.
* `SeniorCitizen` used 0/1 while every other yes/no column used "Yes"/"No", so it was made consistent.

## Run it yourself

```bash
pip install -r requirements.txt
make train    # trains, compares and saves the model
make test     # runs the tests
make serve    # starts the API
```

## Project structure

```
src/churn/        data cleaning and training pipeline
app/main.py       FastAPI service with per-customer SHAP explanations
models/           saved model and metadata (metrics, threshold, top drivers)
reports/figures/  charts
tests/            pytest suite
Dockerfile        API container
.github/          CI workflow
```

## Tools

Python, pandas, scikit-learn, XGBoost, SHAP, MLflow, FastAPI, Pydantic, Docker, pytest, GitHub Actions

---

Built by [Temitope Abisola](https://maltigold.github.io/Portfolio/) · [LinkedIn](https://www.linkedin.com/in/temitopeabisola)
