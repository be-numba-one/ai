import os
from google import genai
from google.genai import types

def generate_pickup_notification(customer_name: str, order_id: str, service: str, total_price: int | None) -> str:
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    price_info = f"Total tagihan: Rp{total_price:,}." if total_price is not None else "Silakan konfirmasi total tagihan ke admin."

    prompt = (
        f"Buatkan 1 pesan WhatsApp singkat, ramah, dan siap kirim untuk pelanggan Cinta Laundry dengan detail:\n"
        f"- Nama Pelanggan: {customer_name}\n"
        f"- ID Pesanan: {order_id}\n"
        f"- Layanan: {service}\n"
        f"- Info Biaya: {price_info}\n"
        f"Isi pesan harus memberitahukan bahwa cucian sudah SELESAI diproses dan siap di-pickup/diambil. "
        f"Jangan tambahkan penjelasan pembuka atau penutup di luar teks pesan WhatsApp."
    )

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.5)
    )
    return response.text.strip()