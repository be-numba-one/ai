# Kontrak API — Cinta Laundry AI Service (v1.1.0)

Kontrak ini disepakati antara tim AI dan tim Full-Stack sebagai acuan integrasi *server-to-server* dari Backend utama ke layanan FastAPI AI.

- **Base URL Produksi:** `https://api-cinta.zuxler.my.id`
- **Base URL Lokal:** `http://127.0.0.1:8000`
- **Swagger UI:** `https://api-cinta.zuxler.my.id/docs`

## Autentikasi & Header Wajib
Seluruh endpoint (kecuali `GET /health`) wajib menyertakan header:
- `Content-Type: application/json`
- `X-API-Key: <SERVICE_API_KEY>`

## Daftar Endpoint

### 1. `GET /health`
Mengecek status kesiapan server AI (tanpa API key).
- **Response `200 OK`:**
  ```json
  {
    "status": "ok",
    "service": "cinta-laundry-ai"
  }
  ```

### 2. `POST /chat`
Klasifikasi intent (8 label resmi) + jawaban berbasis RAG (`data/kb.json`).
- **Request Body** (`message`: string wajib, 1–500 karakter):
  ```json
  { "message": "berapa harga cuci kiloan 3 hari?" }
  ```
- **Response `200 OK`:**
  ```json
  {
    "intent": "harga",
    "confidence": 0.92,
    "action": "answer",
    "answer": "Untuk cuci setrika kiloan 3 hari tarifnya Rp6.000/kg ya Kak, minimal order 2 kg."
  }
  ```
- **Nilai Valid:**
  - `intent`: `pemesanan`, `status_pesanan`, `harga`, `layanan`, `jam_operasional`, `lokasi`, `komplain`, `sapaan_umum`
  - `action`: `answer`, `open_order_form`, `escalate_admin`

### 3. `POST /predict-time`
Estimasi durasi pengerjaan cucian berdasarkan layanan, berat, status *same day*, dan antrean aktif.
- **Request Body:**
  ```json
  {
    "service": "Cuci setrika kiloan 3 hari",
    "weight_kg": 4.0,
    "same_day": false,
    "active_orders_count": 4
  }
  ```
- **Response `200 OK`:**
  ```json
  {
    "estimated_hours": 72,
    "estimated_label": "Estimasi selesai sekitar 3.0 hari"
  }
  ```

### 4. `POST /generate-notification`
Membuat draf pesan notifikasi WhatsApp otomatis saat cucian selesai.
- **Request Body** (`total_price` boleh `null` jika perlu konfirmasi admin):
  ```json
  {
    "customer_name": "Budi",
    "order_id": "CIN20261210001",
    "service": "Cuci setrika kiloan 3 hari",
    "status": "selesai",
    "total_price": 24000
  }
  ```
- **Response `200 OK`:**
  ```json
  {
    "message": "Halo Kak Budi, pesanan laundry Anda dengan ID CIN20261210001 sudah selesai..."
  }
  ```

## Kode Error & Penanganan Kegagalan AI
| HTTP Status | Penyebab | Respons / Perilaku |
| :--- | :--- | :--- |
| `401` | Header `X-API-Key` tidak ada atau salah | `{"detail": "Unauthorized: Invalid or missing X-API-Key"}` |
| `422` | Input kosong, >500 karakter, atau tipe data tidak sesuai | `{"detail": "Input tidak valid...", "errors": [...]}` |
| `503` | Variabel `SERVICE_API_KEY` belum disetel di server | `{"detail": "Layanan belum dikonfigurasi."}` |
| `500` | Kegagalan internal tak terduga | `{"detail": "Terjadi kesalahan internal..."}` |
| Fallback `200` | Gemini API *timeout* (>15 detik) atau batas kuota gratis (`429`) tercapai | `/chat` membalas pesan sopan + `action: "escalate_admin"` ke WA `0823-1807-2723`; `/generate-notification` memakai template notifikasi standar |

### Autentikasi & Hak Akses Service Account (`X-API-Key`)

Seluruh endpoint AI mewajibkan header `X-API-Key` dengan pemisahan peran layanan (*Role-Based Access Control*):

- **`backend_core`** (`SERVICE_API_KEY`): Akses penuh ke seluruh endpoint operasional (`/chat`, `/predict-time`, `/generate-notification`, dan `/health`).
- **`internal_readonly`** (`READONLY_API_KEY`): Akses terbatas hanya untuk pengecekan status/kesehatan sistem (`/health`). Mengakses endpoint AI lain menggunakan kunci ini akan mengembalikan status **`403 Forbidden`**.

---

### Guardrail, Sensor PII & Nilai Baru pada `POST /chat`

Sebelum pesan diproses oleh model klasifikasi intent maupun RAG/Gemini, sistem menjalankan lapisan *guardrail* sesuai kebijakan di `docs/ai-policy.md`:

1. **PII Redaction:** Nomor telepon/WhatsApp (`08xx` / `+628xx`), alamat email, dan NIK otomatis disensor menjadi `[REDACTED]`.
2. **Topic & Prompt Injection Filtering:** Pertanyaan di luar konteks layanan Cinta Laundry (politik, medis, pemrograman, atau percobaan *prompt injection*) langsung ditolak tanpa memanggil LLM.

**Penambahan Nilai Enum pada Response `POST /chat`:**
- **`intent`:** Ditambahkan nilai `"out_of_scope"` jika pesan terdeteksi melanggar batasan topik.
- **`action`:** Ditambahkan nilai `"reject_out_of_scope"` sebagai penanda bahwa sistem menolak menjawab topik tersebut.

**Contoh Response Guardrail (`200 OK`):**
```json
{
  "intent": "out_of_scope",
  "confidence": 1.0,
  "action": "reject_out_of_scope",
  "answer": "Maaf, saya adalah asisten virtual khusus layanan Cinta Laundry. Saya hanya dapat membantu informasi seputar layanan cuci, harga, estimasi waktu selesai, lokasi outlet, dan status pesanan Anda."
}