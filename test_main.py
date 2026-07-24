from fastapi.testclient import TestClient
from main import app

client = TestClient(app)

def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "models_loaded" in data

def test_predict_emissions():
    payload = {
        "production_volume_ktons": 750.0,
        "alumina_grade_pct": 98.5,
        "renewable_energy_pct": 65.0,
        "model_architecture": "xgboost"
    }
    response = client.post("/api/v1/predict/emissions", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "ghg_emissions_tCO2e_per_tAl" in data
    assert "energy_consumption_MWh_per_tAl" in data
    assert data["sustainability_rating"] in ["A+", "A", "B", "C"]

def test_predict_fraud():
    payload = {
        "transaction_amount_usd": 120.50,
        "risk_score": 0.05,
        "latency_ms": 12.4,
        "hour_of_day": 14
    }
    response = client.post("/api/v1/predict/fraud", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "is_anomaly" in data
    assert "recommendation" in data

def test_trigger_cia_retrain():
    payload = {
        "dataset_name": "GSK_Pharma_Batch_2026_Q2",
        "trigger_reason": "Automated test trigger",
        "target_environment": "Azure ML"
    }
    response = client.post("/api/v1/agent/cia/retrain", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "COMPLETED"
    assert "job_id" in data
