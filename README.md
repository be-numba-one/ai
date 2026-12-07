# Cinta Laundry AI Service

Layanan backend AI berbasis FastAPI untuk **Cinta Laundry** (Capstone A26-CS199), mencakup:
- `POST /chat`: Chatbot Customer Service berbasis RAG (ChromaDB + Gemini) & klasifikasi intent.
- `POST /predict-time`: Estimasi durasi penyelesaian pesanan laundry.
- `POST /generate-notification`: Generator draf pesan notifikasi WhatsApp otomatis.
- `GET /health`: Health check.

Semua endpoint AI wajib header `X-API-Key` yang sama dengan `SERVICE_API_KEY` di server.

## Cara Menjalankan Lokal

1. Salin `.env.example` menjadi `.env` lalu isi `GEMINI_API_KEY` (dari Google AI Studio) dan `SERVICE_API_KEY` (generate sendiri, mis. `openssl rand -hex 32`).
2. Aktifkan virtual environment & install dependensi:
   ```bash
   python -m venv venv
   source venv/bin/activate   # Windows: venv\Scripts\activate
   pip install -r requirements-dev.txt
   ```
3. Jalankan server:
   ```bash
   uvicorn app.main:app --reload --port 8000
   ```
4. Tes:
   ```bash
   pytest
   ```

## Deploy di server-337 (Podman + Caddy + Cloudflare Tunnel)

Arsitektur: `Cloudflare edge → cloudflared tunnel → Caddy 127.0.0.1:4181 → container 127.0.0.1:3122`. Tidak ada port yang dibuka ke LAN/NAT; akses admin via Tailscale (`100.106.12.0:3122`).

1. Build image di server:
   ```bash
   podman build --format docker -t localhost/cinta-laundry-ai:latest .
   ```
2. Pasang Quadlet & unit Caddy:
   ```bash
   cp deploy/cinta-laundry-ai.container ~/.config/containers/systemd/
   cp deploy/cinta-caddy.service ~/.config/systemd/user/
   cp deploy/Caddyfile ~/cinta-laundry-ai/Caddyfile
   systemctl --user daemon-reload
   systemctl --user start cinta-laundry-ai.service   # unit Quadlet ter-generate, tidak bisa di-enable
   systemctl --user enable --now cinta-caddy.service
   ```
3. Tambahkan ingress hostname `api-cinta.labpsiug.my.id → http://localhost:4181` pada tunnel *Server-337 Tunnel* di dashboard Cloudflare (backup konfigurasi tunnel terlebih dahulu).
4. Verifikasi berlapis: `127.0.0.1:3122/health` → `100.106.12.0:3122/health` (Tailscale) → `127.0.0.1:4181` dengan header `Host` → hostname publik.

State hanya di direktori `chroma_db/` (bind mount, dapat diregenerasi dari `data/kb.json`) dan `models/` (opsional, model intent joblib).
