# Cinta Laundry AI Service

Layanan backend AI berbasis FastAPI untuk **Cinta Laundry** (Capstone A26-CS199), mencakup:
- `POST /chat`: Chatbot Customer Service berbasis RAG (ChromaDB + Gemini) & klasifikasi intent.
- `POST /predict-time`: Estimasi durasi penyelesaian pesanan laundry.
- `POST /generate-notification`: Generator draf pesan notifikasi WhatsApp otomatis.

## Cara Menjalankan Lokal
1. Salin `.env.example` menjadi `.env` lalu isi `GEMINI_API_KEY` dan `SERVICE_API_KEY`.
2. Aktifkan virtual environment & install dependensi:
   ```bash
   python -m venv venv
   source venv/Scripts/activate
   pip install -r requirements.txt