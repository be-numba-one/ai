import os
import joblib

INTENT_MODEL_PATH = "models/best_intent_model.joblib"
TIME_MODEL_PATH = "models/time_estimation_model.joblib"

def predict_intent(text: str) -> tuple[str, float]:
    # Jika model .joblib dari Ramzy sudah ditaruh di folder models/, otomatis dipakai
    if os.path.exists(INTENT_MODEL_PATH):
        model = joblib.load(INTENT_MODEL_PATH)
        intent = str(model.predict([text])[0])
        confidence = float(max(model.predict_proba([text])[0])) if hasattr(model, "predict_proba") else 0.90
        return intent, round(confidence, 2)

    # Fallback rule-based sementara sebelum .joblib masuk
    msg = text.lower()
    if any(k in msg for k in ["status pesanan", "cek pesanan", "sudah selesai", "belum selesai", "lacak", "progress"]):
        return "status_pesanan", 0.85
    if any(k in msg for k in ["mau pesan", "order", "booking", "jemput cucian", "antar jemput", "laundry sekarang"]):
        return "pemesanan", 0.85
    if any(k in msg for k in ["komplain", "rusak", "hilang", "luntur", "kecewa", "telat"]):
        return "komplain", 0.85
    if any(k in msg for k in ["harga", "tarif", "biaya", "jam buka", "lokasi", "alamat", "same day", "layanan"]):
        return "tanya_layanan", 0.85
    return "tanya_umum", 0.70

def predict_completion_hours(service: str, weight_kg: float, same_day: bool, active_orders: int) -> float:
    if os.path.exists(TIME_MODEL_PATH):
        model = joblib.load(TIME_MODEL_PATH)
        pred = model.predict([[weight_kg, int(same_day), active_orders]])[0]
        return round(float(pred), 1)

    if same_day or "same day" in service.lower():
        return 4.5
    if "kemeja" in service.lower():
        return 48.0
    return 72.0