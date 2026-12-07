
from fastapi.testclient import TestClient
from app import app

client = TestClient(app)

SAMPLE = {
    "vehicle_age_years": 7,
    "kilometers_driven": 59017,
    "engine_cc": 2200,
    "owner_type": "first",
    "fuel_type": "petrol",
    "transmission": "manual",
    "service_history": "partial"
}


def test_predict():

    response = client.post(
        "/predict",
        json=SAMPLE
    )

    assert response.status_code == 200

    assert response.json()["price_band"] in [
        "budget",
        "mid_range",
        "premium"
    ]


def test_invalid():

    invalid_data = SAMPLE.copy()

    invalid_data["engine_cc"] = -100

    response = client.post(
        "/predict",
        json=invalid_data
    )

    assert response.status_code == 422
