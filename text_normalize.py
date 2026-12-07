"""Normalisasi teks chat Indonesia untuk model intent."""

from __future__ import annotations

import re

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
