import logging
import os
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from google import genai
from google.genai import types

logger = logging.getLogger(__name__)
AI_TIMEOUT_SECONDS = int(os.getenv("AI_TIMEOUT_SECONDS", "15"))


def _call_gemini_notification(prompt: str) -> str:
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.5)
    )
    return response.text.strip()


def generate_pickup_notification(customer_name: str, order_id: str, service: str, total_price: int | None) -> str:
    price_info = f"Total tagihan: Rp{total_price:,}." if total_price is not None else "Silakan konfirmasi total tagihan ke admin."
    fallback_msg = (
        f"Halo Kak {customer_name}, pesanan laundry Anda dengan ID {order_id} ({service}) "
        f"sudah SELESAI diproses dan siap diambil/diantar. {price_info} "
        f"Terima kasih telah menggunakan Cinta Laundry!"
    )

    prompt = (
        f"Buatkan 1 pesan WhatsApp singkat, ramah, dan siap kirim untuk pelanggan Cinta Laundry dengan detail:\n"
        f"- Nama Pelanggan: {customer_name}\n"
        f"- ID Pesanan: {order_id}\n"
        f"- Layanan: {service}\n"
        f"- Info Biaya: {price_info}\n"
        f"Isi pesan harus memberitahukan bahwa cucian sudah SELESAI diproses dan siap di-pickup/diambil. "
        f"Jangan tambahkan penjelasan pembuka atau penutup di luar teks pesan WhatsApp."
    )

    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(_call_gemini_notification, prompt)
    try:
        return future.result(timeout=AI_TIMEOUT_SECONDS)
    except (FuturesTimeoutError, Exception) as exc:
        logger.warning("Gemini gagal/timeout di /generate-notification, menggunakan template fallback: %s", exc)
        return fallback_msg
    finally:
        executor.shutdown(wait=False, cancel_futures=True)