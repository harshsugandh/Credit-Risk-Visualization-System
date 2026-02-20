from fastapi.testclient import TestClient
from main import app

client = TestClient(app)

VALID_PAYLOAD = {
    "status": 2,
    "duration": 12,
    "credit_history": 2,
    "purpose": 3,
    "amount": 1500.0,
    "savings": 1,
    "employment_duration": 2,
    "installment_rate": 2,
    "personal_status": 1,
    "other_debtors": 1,
    "present_residence": 2,
    "property": 2,
    "age": 30,
    "other_installment_plans": 1,
    "housing": 1,
    "number_credits": 1,
    "job": 2,
    "people_liable": 1,
    "telephone": 1,
    "foreign_worker": 1,
}

def test_predict_success_contract():
    r = client.post("/predict", json=VALID_PAYLOAD)
    assert r.status_code == 200
    body = r.json()

    assert "prediction" in body
    assert isinstance(body["prediction"], int)

    assert "pca" in body
    assert set(["x", "y"]).issubset(body["pca"].keys())
    assert isinstance(body["pca"]["x"], (int, float))
    assert isinstance(body["pca"]["y"], (int, float))

def test_predict_missing_field_422():
    bad = dict(VALID_PAYLOAD)
    bad.pop("age")
    r = client.post("/predict", json=bad)
    assert r.status_code == 422

def test_predict_wrong_type_422():
    bad = dict(VALID_PAYLOAD)
    bad["age"] = "thirty"
    r = client.post("/predict", json=bad)
    assert r.status_code == 422