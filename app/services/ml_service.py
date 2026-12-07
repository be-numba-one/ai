import json
import logging
import os
import re
from pathlib import Path
import joblib

BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = str(BASE_DIR / "models" / "best_intent_model.joblib")
KB_PATH = str(BASE_DIR / "data" / "kb.json")

logger = logging.getLogger(__name__)

# Identical to normalize_text in data-science/src/train_baseline.py.
# The shipped joblib pipeline was pickled in a notebook/__main__ context and
# references __main__.normalize_text, so it must be injected before load.
SLANG_MAP = {
    "brp": "berapa", "brpa": "berapa", "bbrp": "berapa",
    "saia": "saya", "gw": "saya", "gue": "saya", "sy": "saya",
    "blom": "belum", "blm": "belum",
    "gak": "tidak", "ga": "tidak", "nggak": "tidak", "enggak": "tidak", "gk": "tidak",
    "yg": "yang", "utk": "untuk", "dgn": "dengan",
    "pesen": "pesan", "nyampe": "sampai", "sampe": "sampai",
    "deket": "dekat", "malem": "malam", "hrg": "harga", "ongkos": "ongkir",
    "mink": "min", "kakk": "kak", "kakak": "kak", "ka": "kak",
    "hallo": "halo", "asselamualaikum": "assalamualaikum",
    "punia": "punya", "pingin": "ingin", "pengen": "ingin",
    "udah": "sudah", "udh": "sudah", "dapet": "dapat",
}


def normalize_text(text: str) -> str:
    """Normalisasi huruf kecil, tanda baca, dan singkatan chat Indonesia."""
    cleaned = re.sub(r"[^a-z0-9\s]", " ", str(text).lower())
    return " ".join(SLANG_MAP.get(tok, tok) for tok in cleaned.split())


try:
    import __main__ as _main_module

    _main_module.normalize_text = normalize_text
    intent_model = joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None
except Exception:
    logger.warning("Gagal memuat model intent, fallback ke aturan kata kunci", exc_info=True)
    intent_model = None

VALID_INTENTS = {
    "pemesanan",
    "status_pesanan",
    "harga",
    "layanan",
    "jam_operasional",
    "lokasi",
    "komplain",
    "sapaan_umum",
}


def predict_intent(text: str) -> tuple[str, float]:
    """Memprediksi intent dari 8 label resmi kontrak API."""
    if intent_model is not None:
        pred = str(intent_model.predict([text])[0])
        proba = float(max(intent_model.predict_proba([text])[0]))
        if pred in VALID_INTENTS:
            return pred, round(proba, 4)

    msg = text.lower()

    if any(k in msg for k in ["status", "cek pesanan", "sudah selesai", "udah selesai", "sampai mana", "progres", "lacak", "nota"]):
        return "status_pesanan", 0.85
    if any(k in msg for k in ["komplain", "keluhan", "kecewa", "rusak", "hilang", "luntur", "telat", "lama banget", "bau", "tertukar"]):
        return "komplain", 0.85
    if any(k in msg for k in ["pesan", "order", "jemput", "pickup", "booking", "mau nyuci", "laundry dong", "antar jemput"]):
        return "pemesanan", 0.85
    if any(k in msg for k in ["jam", "buka", "tutup", "operasional", "hari apa", "minggu", "libur", "tanggal merah"]):
        return "jam_operasional", 0.85
    if any(k in msg for k in ["lokasi", "alamat", "dimana", "di mana", "maps", "daerah", "cabang", "tempat", "patokan", "wisma"]):
        return "lokasi", 0.85
    if any(k in msg for k in ["harga", "tarif", "biaya", "berapa", "ongkir", "per kilo", "perkilo", "minimal"]):
        return "harga", 0.85
    if any(k in msg for k in ["layanan", "cuci", "setrika", "sepatu", "bedcover", "karpet", "dry clean", "express", "kilat", "same day", "kiloan", "satuan", "kemeja", "jaket", "jas"]):
        return "layanan", 0.85

    return "sapaan_umum", 0.80


def predict_completion_hours(
    service: str,
    weight_kg: float = 1.0,
    same_day: bool = False,
    active_orders: int = 0,
) -> int:
    """Menghitung estimasi durasi pengerjaan (jam) berdasarkan durasi_hari di data/kb.json dan antrean aktif."""
    svc_lower = service.lower().strip()

    if same_day or "same day" in svc_lower:
        return 8

    queue_hours = (active_orders // 5) * 6 if active_orders > 0 else 0
    extra_hours = (12 if weight_kg > 10 else 0) + queue_hours

    if os.path.exists(KB_PATH):
        with open(KB_PATH, "r", encoding="utf-8") as f:
            kb_data = json.load(f)
        for item in kb_data.get("layanan", []):
            if item.get("nama", "").lower().strip() == svc_lower:
                durasi_hari = int(item.get("durasi_hari", 3))
                return (durasi_hari * 24) + extra_hours

    if "1 hari" in svc_lower or "kilat" in svc_lower or "express" in svc_lower:
        base_hours = 24
    elif "2 hari" in svc_lower:
        base_hours = 48
    elif "4 hari" in svc_lower:
        base_hours = 96
    else:
        base_hours = 72

    return base_hours + extra_hours