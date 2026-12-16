from fastapi.testclient import TestClient
import src.api as api_module

client = TestClient(api_module.app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert "@champion" in body["model_uri"]


def test_predict_valid_payload(tmp_path, monkeypatch):
    # Redirect prediction logs to a temp file so tests don't pollute data/
    monkeypatch.setattr(api_module, "PREDICTIONS_LOG", tmp_path / "test_log.csv")

    payload = {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 85.5,
        "TotalCharges": 1026.0,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200

    body = response.json()
    assert body["churn_prediction"] in (0, 1)
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert (tmp_path / "test_log.csv").exists()


def test_predict_invalid_type_returns_422():
    bad_payload = {"tenure": "not_a_number", "MonthlyCharges": "invalid"}
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422