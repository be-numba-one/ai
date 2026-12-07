import pytest

from app.services import ml_service


def test_intent_model_is_loaded():
    assert ml_service.intent_model is not None


@pytest.mark.parametrize(
    "message,expected_intent",
    [
        ("berapa harga cuci kiloan per kilo?", "harga"),
        ("brp hrg cuci kiloan per kilo?", "harga"),
        ("jam berapa laundry buka dan tutup?", "jam_operasional"),
        ("halo selamat pagi kak", "sapaan_umum"),
    ],
)
def test_predictions_come_from_model_not_keyword_fallback(message, expected_intent):
    intent, confidence = ml_service.predict_intent(message)
    assert intent == expected_intent
    # Keyword fallback returns exactly 0.85 / 0.80; a real model
    # probability (rounded to 4 decimals) must not be those constants.
    assert confidence not in (0.85, 0.80)
