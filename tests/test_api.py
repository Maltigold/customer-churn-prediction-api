from fastapi.testclient import TestClient

from app.main import Customer, app

client = TestClient(app)
EXAMPLE = Customer.model_config["json_schema_extra"]["example"]
LOYAL = {**EXAMPLE, "tenure": 70, "Contract": "Two year", "InternetService": "DSL", "OnlineSecurity": "Yes",
         "TechSupport": "Yes", "PaymentMethod": "Bank transfer (automatic)", "MonthlyCharges": 60.0, "TotalCharges": 4200.0}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_returns_probability_and_reasons():
    r = client.post("/predict", json=EXAMPLE)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["churn_probability"] <= 1
    assert len(body["top_reasons"]) == 3
    assert body["risk_band"] in {"low", "medium", "high"}


def test_risky_customer_scores_higher_than_loyal_customer():
    risky = client.post("/predict", json=EXAMPLE).json()["churn_probability"]
    loyal = client.post("/predict", json=LOYAL).json()["churn_probability"]
    assert risky > loyal


def test_batch():
    r = client.post("/predict/batch", json=[EXAMPLE, LOYAL])
    assert r.status_code == 200 and len(r.json()) == 2


def test_rejects_invalid_input():
    r = client.post("/predict", json={**EXAMPLE, "Contract": "Lifetime"})
    assert r.status_code == 422
