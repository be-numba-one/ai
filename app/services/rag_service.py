import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from pathlib import Path
import chromadb
from google import genai
from google.genai import types

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parents[2]
KB_PATH = str(BASE_DIR / "data" / "kb.json")
AI_TIMEOUT_SECONDS = int(os.getenv("AI_TIMEOUT_SECONDS", "15"))

chroma_client = chromadb.PersistentClient(path=os.getenv("CHROMA_DIR", str(BASE_DIR / "chroma_db")))
collection = chroma_client.get_or_create_collection(
    name="cinta_laundry_kb",
    embedding_function=None
)


def _run_with_timeout(fn, *args, timeout: int = AI_TIMEOUT_SECONDS):
    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(fn, *args)
    try:
        return future.result(timeout=timeout)
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


def get_embeddings(texts: list[str]) -> list[list[float]]:
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=texts,
    )
    return [emb.values for emb in response.embeddings]


def _call_gemini_rag(message: str, context_text: str) -> str:
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    system_instruction = (
        "Kamu adalah asisten customer service ramah untuk UMKM 'Cinta Laundry'. "
        "Jawab pertanyaan pelanggan HANYA berdasarkan KONTEKS berikut. "
        "Aturan ketat: "
        "1. Gunakan bahasa Indonesia yang santai, sopan, singkat (maksimal 3 kalimat), dan selalu sapa dengan sebutan 'Kak'. "
        "2. Jika pelanggan hanya menyapa (halo, selamat pagi, terima kasih), balas sapaan dengan ramah dan tawarkan bantuan seputar layanan Cinta Laundry. "
        "3. Jangan pernah menampilkan tag mentah '[TEBAKAN]' ke pelanggan; jika informasi bertanda sementara, sampaikan secara natural bahwa harga/kebijakan tersebut bersifat estimasi dan dapat dikonfirmasi ke admin WhatsApp 0823-1807-2723. "
        "4. Jika pelanggan menanyakan layanan yang belum tersedia harganya (seperti kaos, kebaya/dress, bedcover, selimut, sprei, handuk, karpet, gorden, sepatu, tas, boneka, seragam kerja/lab) atau informasi tidak ada di konteks, "
        "jawab dengan sopan bahwa tarif/informasi layanan tersebut belum tersedia dan arahkan ke admin WhatsApp 0823-1807-2723, lalu akhiri jawaban dengan kata kunci [ESCALATE]. "
        "5. Tolak dengan sopan jika pertanyaan di luar topik laundry.\n\n"
        f"KONTEKS:\n{context_text}"
    )

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=message,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.2
        )
    )
    return response.text.strip()


def _build_kb_chunks(kb: dict) -> list[str]:
    """Mengubah struktur nested kb.json v0.2 menjadi potongan teks siap-indeks."""
    chunks: list[str] = []

    profil = kb.get("profil_usaha", {})
    jam = profil.get("jam_operasional", {})
    chunks.append(
        f"Profil & Lokasi {profil.get('nama', 'Cinta Laundry')}: "
        f"Alamat lengkap di {profil.get('alamat_lengkap', '-')}. "
        f"Patokan lokasi: {profil.get('patokan_lokasi', '-')}. "
        f"Nomor WhatsApp admin: {profil.get('whatsapp', '082318072723')}. "
        f"Jam operasional Senin-Jumat pukul {jam.get('senin_jumat', '08:00-22:00')}, "
        f"Sabtu pukul {jam.get('sabtu', '08:00-22:00')}, "
        f"Minggu {jam.get('minggu', 'tutup')}, hari libur nasional {jam.get('hari_libur_nasional', 'tutup')}. "
        f"Batas maksimal order layanan same day adalah pukul {profil.get('batas_order_same_day', '13:00')}."
    )

    layanan_lines = []
    for item in kb.get("layanan", []):
        if not item.get("aktif", True):
            continue
        catatan = item.get("catatan", "")
        note_str = " (tarif/durasi estimasi sementara, konfirmasi ke admin)" if "[TEBAKAN]" in catatan else ""
        layanan_lines.append(
            f"- {item['nama']}: Rp{item['harga']:,}/{item['satuan']}, estimasi selesai {item['durasi_hari']} hari{note_str}"
        )
    if layanan_lines:
        chunks.append("Daftar Layanan dan Tarif Cinta Laundry:\n" + "\n".join(layanan_lines))

    belum_dijawab = kb.get("layanan_belum_dijawab", [])
    if belum_dijawab:
        chunks.append(
            "Layanan yang BELUM tersedia daftar harganya / belum dikonfirmasi UMKM: "
            + ", ".join(belum_dijawab)
            + ". Jika pelanggan menanyakan item-item ini, arahkan ke admin WhatsApp 0823-1807-2723."
        )

    aj = kb.get("antar_jemput", {})
    if aj:
        chunks.append(
            f"Layanan Antar-Jemput: Tersedia dengan minimal order {aj.get('minimal_order', '2 kg')}. "
            f"Biaya ongkir: {aj.get('biaya', '-')}. "
            f"Cara permintaan antar-jemput: {aj.get('cara_minta', 'konfirmasi langsung ke admin laundry')}."
        )

    bayar = kb.get("pembayaran", {})
    alur = kb.get("alur_pesanan", {})
    metode_str = ", ".join(bayar.get("metode", ["cash", "QRIS"]))
    chunks.append(
        f"Alur Pemesanan & Pembayaran: Cara pesan melalui {alur.get('cara_pesan', 'WhatsApp 0823-1807-2723')}. "
        f"Metode pembayaran yang diterima: {metode_str}. "
        f"Format nomor nota: {alur.get('format_nomor_nota', 'CIN + 11 digit')}. "
        f"Untuk cek status pesanan, hubungi admin WhatsApp 0823-1807-2723 dengan menyebutkan nama dan nomor nota."
    )

    kebijakan = kb.get("kebijakan", {})
    chunks.append(
        f"Kebijakan & Garansi Cinta Laundry: "
        f"Garansi luntur: {kebijakan.get('garansi_luntur', '-')}. "
        f"Batas waktu komplain: {kebijakan.get('batas_waktu_komplain', '24 jam setelah cucian diterima')}, "
        f"dengan menyertakan nomor nota dan foto bukti ke WhatsApp admin 0823-1807-2723."
    )

    for idx, faq_item in enumerate(kb.get("faq", []), start=1):
        pertanyaan = faq_item.get("pertanyaan", "").replace("[TEBAKAN]", "").strip()
        jawaban = faq_item.get("jawaban", "").replace("[TEBAKAN]", "").strip()
        chunks.append(f"FAQ #{idx} - Pertanyaan: {pertanyaan} | Jawaban: {jawaban}")

    return chunks


def index_knowledge_base() -> None:
    """Mengindeks ulang data/kb.json ke ChromaDB saat server menyala."""
    api_key = os.getenv("GEMINI_API_KEY", "")
    if not api_key or api_key == "dummy-gemini-key":
        return

    if not os.path.exists(KB_PATH):
        return

    with open(KB_PATH, "r", encoding="utf-8") as f:
        kb_data = json.load(f)

    chunks = _build_kb_chunks(kb_data)
    if not chunks:
        return

    try:
        embeddings = _run_with_timeout(get_embeddings, chunks, timeout=30)
        existing = collection.get()
        if existing and existing.get("ids"):
            collection.delete(ids=existing["ids"])
        ids = [f"kb_chunk_{i}" for i in range(len(chunks))]
        collection.add(documents=chunks, embeddings=embeddings, ids=ids)
    except Exception as exc:
        logger.warning("Gagal mengindeks ulang knowledge base saat startup (menggunakan indeks lama jika ada): %s", exc)


def generate_rag_reply(message: str, intent: str, confidence: float) -> tuple[str, str]:
    """Menghasilkan (answer, action) berdasarkan 8 label intent, pencarian RAG, dan fallback kegagalan AI."""
    if intent == "pemesanan":
        return (
            "Silakan isi formulir pemesanan online di halaman ini ya Kak untuk menjadwalkan penjemputan, atau hubungi admin WhatsApp 0823-1807-2723.",
            "open_order_form"
        )

    if intent in ["komplain", "status_pesanan"] or (confidence < 0.65 and intent != "sapaan_umum"):
        return (
            "Untuk pengecekan status pesanan atau keluhan, silakan hubungi admin Cinta Laundry via WhatsApp di 0823-1807-2723 (sertakan nama & nomor nota) agar segera dibantu ya Kak.",
            "escalate_admin"
        )

    try:
        query_vec = _run_with_timeout(get_embeddings, [message])
        results = collection.query(query_embeddings=query_vec, n_results=3)
        context_docs = results["documents"][0] if results["documents"] else []
        context_text = "\n\n".join(context_docs)
        reply_text = _run_with_timeout(_call_gemini_rag, message, context_text)
    except FuturesTimeoutError:
        logger.warning("Timeout saat memanggil Gemini API pada /chat")
        return (
            "Maaf Kak, asisten AI sedang merespons agak lambat. Silakan coba lagi sebentar lagi atau hubungi admin WhatsApp 0823-1807-2723 ya Kak.",
            "escalate_admin"
        )
    except Exception as exc:
        err_msg = str(exc).lower()
        logger.warning("Kegagalan layanan Gemini API pada /chat: %s", exc)
        if any(k in err_msg for k in ["429", "resource_exhausted", "quota", "rate limit"]):
            return (
                "Maaf Kak, batas kuota layanan asisten AI sedang penuh sementara. Untuk respons cepat, silakan langsung hubungi admin Cinta Laundry di WhatsApp 0823-1807-2723 ya Kak.",
                "escalate_admin"
            )
        return (
            "Maaf Kak, asisten AI sedang mengalami gangguan sementara. Silakan hubungi admin Cinta Laundry di WhatsApp 0823-1807-2723 agar tetap terbantu ya Kak.",
            "escalate_admin"
        )

    if "[ESCALATE]" in reply_text:
        clean_reply = reply_text.replace("[ESCALATE]", "").strip()
        return clean_reply, "escalate_admin"

    return reply_text, "answer"