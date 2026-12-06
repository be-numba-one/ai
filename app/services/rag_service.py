import json
import os
import chromadb
from google import genai
from google.genai import types

chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(name="cinta_laundry_kb")

def get_embeddings(texts: list[str]) -> list[list[float]]:
    """Mengubah teks menjadi vektor menggunakan Gemini Embedding API (tanpa PyTorch lokal)."""
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    result = client.models.embed_content(
        model="gemini-embedding-001",
        contents=texts,
    )
    return [emb.values for emb in result.embeddings]

def index_knowledge_base(kb_path: str = "data/kb.json"):
    """Memasukkan isi kb.json ke Vector Database saat server pertama kali menyala."""
    if not os.path.exists(kb_path):
        return
    if not os.getenv("GEMINI_API_KEY"):
        print("PERINGATAN: GEMINI_API_KEY belum diisi di .env, indexing KB dilewati sementara.")
        return

    with open(kb_path, "r", encoding="utf-8") as f:
        items = json.load(f)

    ids = [item["id"] for item in items]
    documents = [f"{item['topic']}: {item['content']}" for item in items]
    metadatas = [{"intent": item["intent"]} for item in items]
    embeddings = get_embeddings(documents)

    collection.upsert(ids=ids, documents=documents, metadatas=metadatas, embeddings=embeddings)

def generate_rag_reply(message: str, intent: str, confidence: float) -> tuple[str, str]:
    """Menghasilkan (answer, action) berdasarkan intent dan pencarian RAG."""
    if intent == "out_of_scope":
        return (
            "Maaf Kak, saya asisten virtual Cinta Laundry yang hanya bisa membantu seputar layanan, harga, jam operasional, dan pemesanan laundry ya.",
            "answer"
        )

    if intent == "pemesanan":
        return (
            "Silakan isi formulir pemesanan online di halaman ini ya Kak untuk menjadwalkan penjemputan laundry.",
            "open_order_form"
        )

    if intent in ["komplain", "status_pesanan"] or confidence < 0.65:
        return (
            "Untuk keluhan atau pengecekan detail pesanan, silakan hubungi admin Cinta Laundry secara langsung agar segera dibantu ya Kak.",
            "escalate_admin"
        )

    query_vec = get_embeddings([message])
    results = collection.query(query_embeddings=query_vec, n_results=2)
    context_docs = results["documents"][0] if results["documents"] else []
    context_text = "\n".join(context_docs)

    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    system_instruction = (
        "Kamu adalah asisten customer service ramah untuk UMKM 'Cinta Laundry'. "
        "Jawab pertanyaan pelanggan HANYA berdasarkan KONTEKS berikut. "
        "Aturan ketat: "
        "1. Jangan mengarang harga atau layanan yang tidak ada di konteks. "
        "2. Jika pelanggan menanyakan layanan yang belum ada harganya (seperti cuci sepatu atau bedcover) atau informasi tidak tersedia di konteks, "
        "jawab dengan sopan bahwa informasi tersebut belum tersedia dan akhiri jawaban dengan kata kunci [ESCALATE]. "
        "3. Tolak dengan sopan jika pertanyaan di luar topik laundry. "
        "4. Gunakan bahasa Indonesia yang santai, sopan, dan ringkas (maksimal 3 kalimat).\n\n"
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

    reply_text = response.text.strip()
    if "[ESCALATE]" in reply_text:
        clean_reply = reply_text.replace("[ESCALATE]", "").strip()
        return clean_reply, "escalate_admin"

    return reply_text, "answer"