import os
from unittest.mock import patch
import pytest
from fastapi.testclient import TestClient

os.environ.setdefault("SERVICE_API_KEY", "test-service-key")
os.environ.setdefault("EMBEDDING_API_KEY", "dummy-embedding-key")
os.environ.setdefault("LLM_API_KEY", "dummy-llm-key")

from app.main import app

client = TestClient(app)
API_KEY = os.getenv("SERVICE_API_KEY", "test-service-key")
HEADERS = {"X-API-Key": API_KEY}


def test_health_check():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json().get("status") == "ok"


def test_unauthorized_access():
    res = client.post("/chat", json={"message": "halo"})
    assert res.status_code in (401, 403)


def test_predict_time():
    res = client.post("/predict-time", headers=HEADERS, json={
        "service": "cuci setrika kiloan 3 hari",
        "weight_kg": 4,
        "same_day": False,
        "active_orders_count": 4
    })
    assert res.status_code == 200
    assert res.json()["estimated_hours"] == 72


def test_chat_booking_action_no_typo():
    res = client.post("/chat", json={"message": "mau pesan laundry jemput dong"}, headers=HEADERS)
    assert res.status_code == 200
    data = res.json()
    assert data["intent"] == "pemesanan"
    assert data["action"] == "open_order_form"


def test_chat_order_status_not_booking():
    res = client.post("/chat", json={"message": "cek status pesanan saya sudah selesai belum?"}, headers=HEADERS)
    assert res.status_code == 200
    data = res.json()
    assert data["intent"] == "status_pesanan"
    assert data["action"] == "escalate_admin"


def test_chat_komplain_escalate():
    res = client.post("/chat", json={"message": "saya mau komplain baju saya luntur dan telat"}, headers=HEADERS)
    assert res.status_code == 200
    data = res.json()
    assert data["intent"] == "komplain"
    assert data["action"] == "escalate_admin"


@pytest.mark.parametrize(
    "user_message,expected_intent",
    [
        ("berapa harga cuci kiloan per kilo?", "harga"),
        ("jam berapa laundry buka dan tutup?", "jam_operasional"),
        ("lokasi dan alamat cabang dimana ya?", "lokasi"),
        ("apakah ada layanan cuci sepatu dan bedcover?", "layanan"),
        ("halo selamat pagi kak", "sapaan_umum"),
    ],
)
def test_chat_rag_fallback_intents(user_message: str, expected_intent: str):
    with patch("app.main.generate_rag_reply", return_value=("Jawaban simulasi RAG", "answer")):
        res = client.post("/chat", json={"message": user_message}, headers=HEADERS)
        assert res.status_code == 200
        data = res.json()
        assert data["intent"] == expected_intent
        assert data["action"] == "answer"
        assert isinstance(data["confidence"], float)


def test_chat_message_max_length_validation():
    res = client.post("/chat", json={"message": "a" * 501}, headers=HEADERS)
    assert res.status_code == 422
    
def test_chat_empty_message_validation():
    res = client.post("/chat", json={"message": ""}, headers=HEADERS)
    assert res.status_code == 422
    assert "Input tidak valid" in res.json()["detail"]


def test_chat_gemini_quota_exceeded_graceful():
    with (
        patch("app.main.predict_intent", return_value=("harga", 0.95)),
        patch("app.services.rag_service.get_embeddings", side_effect=Exception("429 RESOURCE_EXHAUSTED: quota exceeded")),
    ):
        res = client.post("/chat", json={"message": "berapa harga cuci kiloan?"}, headers=HEADERS)
        assert res.status_code == 200
        data = res.json()
        assert data["action"] == "escalate_admin"
        assert "kuota" in data["answer"].lower()
        assert "0823-1807-2723" in data["answer"]


def test_chat_gemini_timeout_graceful():
    from concurrent.futures import TimeoutError as FuturesTimeoutError

    with (
        patch("app.main.predict_intent", return_value=("jam_operasional", 0.95)),
        patch("app.services.rag_service.get_embeddings", side_effect=FuturesTimeoutError()),
    ):
        res = client.post("/chat", json={"message": "jam buka laundry jam berapa?"}, headers=HEADERS)
        assert res.status_code == 200
        data = res.json()
        assert data["action"] == "escalate_admin"
        assert "lambat" in data["answer"].lower()


def test_generate_notification_fallback_on_ai_error():
    with patch("app.services.notif_service._call_llm_notification", side_effect=Exception("429 quota exceeded")):
        res = client.post(
            "/generate-notification",
            json={
                "customer_name": "Budi",
                "order_id": "CIN20261210001",
                "service": "Cuci setrika kiloan 3 hari",
                "status": "selesai",
                "total_price": 24000,
            },
            headers=HEADERS,
        )
        assert res.status_code == 200
        msg = res.json()["message"]
        assert "Budi" in msg
        assert "CIN20261210001" in msg