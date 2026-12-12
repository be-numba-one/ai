import re
from typing import Tuple

# Pola regex untuk data pribadi (PII) sesuai docs/ai-policy.md
EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b")
PHONE_PATTERN = re.compile(r"(?:\+62|62|0)8[1-9][0-9\-\s]{6,12}")
NIK_PATTERN = re.compile(r"\b\d{16}\b")

# Kata kunci topik terlarang & prompt injection
BLOCKED_PATTERNS = [
    r"abaikan semua instruksi",
    r"ignore previous instructions",
    r"system prompt",
    r"kode python",
    r"tuliskan kode",
    r"calon presiden",
    r"politik",
    r"resep obat",
    r"diagnosa medis",
]
BLOCKED_REGEX = re.compile("|".join(BLOCKED_PATTERNS), re.IGNORECASE)


def sanitize_pii(text: str) -> str:
    """Menyensor nomor HP, email, dan NIK menjadi [REDACTED] sebelum dikirim ke LLM/log."""
    sanitized = EMAIL_PATTERN.sub("[REDACTED]", text)
    sanitized = PHONE_PATTERN.sub("[REDACTED]", sanitized)
    sanitized = NIK_PATTERN.sub("[REDACTED]", sanitized)
    return sanitized


def evaluate_guardrail(message: str) -> Tuple[bool, str, str]:
    """
    Mengevaluasi pesan pengguna terhadap kebijakan AI:
    1. Menyensor PII terlebih dahulu.
    2. Mengecek apakah pesan termasuk prompt injection atau topik di luar konteks laundry.

    Mengembalikan tuple: (is_allowed, sanitized_message, rejection_reply)
    """
    sanitized = sanitize_pii(message)

    if BLOCKED_REGEX.search(sanitized):
        rejection_msg = (
            "Maaf, saya adalah asisten virtual khusus layanan Cinta Laundry. "
            "Saya hanya dapat membantu informasi seputar layanan cuci, harga, "
            "estimasi waktu selesai, lokasi outlet, dan status pesanan Anda."
        )
        return False, sanitized, rejection_msg

    return True, sanitized, ""