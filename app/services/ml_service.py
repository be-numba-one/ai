import os
import joblib

INTENT_MODEL_PATH = "models/intent_classifier.joblib"
TIME_MODEL_PATH = "models/random_forest_time.joblib"

def predict_intent(text: str) -> dict:
    """
    Memanggil model klasifikasi intent buatan Ramzy.
    Jika file model belum ada, menggunakan fallback sementara agar API tetap bisa dites.
    """
    if os.path.exists(INTENT_MODEL_PATH):
        model = joblib.load(INTENT_MODEL_PATH)
        intent = model.predict([text])[0]
        proba = float(max(model.predict_proba([text])[0]))
        return {"intent": intent, "confidence": round(proba, 2)}

    # Fallback sementara sebelum model Ramzy di-integrate
    lower_text = text.lower()
    if any(k in lower_text for k in ["pesan", "order", "jemput"]):
        return {"intent": "pemesanan", "confidence": 0.92}
    if any(k in lower_text for k in ["komplain", "rusak", "hilang", "kecewa"]):
        return {"intent": "komplain", "confidence": 0.90}
    if any(k in lower_text for k in ["jam", "buka", "tutup", "same day"]):
        return {"intent": "jam_operasional", "confidence": 0.89}
    if any(k in lower_text for k in ["sepatu", "bedcover", "cuci", "layanan", "harga"]):
        return {"intent": "layanan", "confidence": 0.88}
    if any(k in lower_text for k in ["halo", "hai", "pagi", "siang", "assalamualaikum"]):
        return {"intent": "sapaan_umum", "confidence": 0.95}
    return {"intent": "out_of_scope", "confidence": 0.85}

def predict_completion_hours(service: str, weight_kg: float, same_day: bool, active_orders: int) -> float:
    """
    Memprediksi estimasi waktu selesai (jam) menggunakan Random Forest.
    """
    if os.path.exists(TIME_MODEL_PATH):
        model = joblib.load(TIME_MODEL_PATH)
        pred = model.predict([[weight_kg, int(same_day), active_orders]])[0]
        return round(float(pred), 1)

    # Fallback logika dasar sebelum model Random Forest siap
    if same_day or "same day" in service.lower():
        return 4.5
    if "kemeja" in service.lower():
        return 48.0
    return 72.0