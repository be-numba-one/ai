import os
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)
TEST_KEY = os.getenv("SERVICE_API_KEY", "test-secret-key")
os.environ["SERVICE_API_KEY"] = TEST_KEY
HEADERS = {"X-API-Key": TEST_KEY}

def test_health_check():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"

def test_unauthorized_access():
    res = client.post("/predict-time", json={
        "service": "cuci kiloan",
        "weight_kg": 3,
        "same_day": False,
        "active_orders_count": 2
    })
    assert res.status_code == 401

def test_predict_time():
    res = client.post("/predict-time", headers=HEADERS, json={
        "service": "cuci setrika kiloan 3 hari",
        "weight_kg": 4,
        "same_day": False,
        "active_orders_count": 4
    })
    assert res.status_code == 200
    assert "estimated_hours" in res.json()

def test_chat_booking_action_no_typo():
    res = client.post("/chat", headers=HEADERS, json={
        "message": "Saya mau pesan laundry antar jemput sekarang"
    })
    assert res.status_code == 200
    assert res.json()["action"] == "open_order_form"

def test_chat_order_status_not_booking():
    res = client.post("/chat", headers=HEADERS, json={
        "message": "Cek status pesanan saya apakah sudah selesai?"
    })
    assert res.status_code == 200
    assert res.json()["intent"] == "status_pesanan"
    assert res.json()["action"] != "open_order_form"