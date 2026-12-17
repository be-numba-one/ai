# Cinta Laundry AI Service

Layanan backend AI berbasis FastAPI untuk **Cinta Laundry** (Capstone A26-CS199), mencakup:
- `POST /chat`: Chatbot Customer Service berbasis RAG (ChromaDB + BGE-M3 untuk retrieval, GPT Luna 6 untuk jawaban) & klasifikasi intent.
- `POST /predict-time`: Estimasi durasi penyelesaian pesanan laundry.
- `POST /generate-notification`: Generator draf pesan notifikasi WhatsApp otomatis.
- `GET /health`: Health check.

Semua endpoint AI wajib header `X-API-Key` yang sama dengan `SERVICE_API_KEY` di server.

## Cara Menjalankan Lokal

1. Salin `.env.example` menjadi `.env` lalu isi `SERVICE_API_KEY` (generate sendiri, mis. `openssl rand -hex 32`), `LLM_API_KEY` (untuk GPT Luna 6), dan `EMBEDDING_API_KEY` (untuk BGE-M3).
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

## Deploy di zuxler-vps (Podman + Caddy + Cloudflare Tunnel)

Arsitektur: `Cloudflare edge → cloudflared tunnel → Caddy container (127.0.0.1:4181) → cinta-laundry-ai:8000 (network cinta.network)`. Tidak ada port yang dibuka ke publik; akses admin via Tailscale (`100.86.112.42`).

- Lokasi project di VPS: `/home/zuxler/Capstone Project` (bukan git checkout; file deploy disalin manual).
- Quadlet: `deploy/quadlet/*.container` di-symlink ke `~/.config/containers/systemd/`.
- Hostname: `cinta.zuxler.my.id` (frontend), `backend-cinta.zuxler.my.id` (backend), `api-cinta.zuxler.my.id` (AI).
- **Autodeploy by digest**: timer `cinta-ai-autodeploy.timer` (tiap 5 menit) menjalankan `cinta-pull-deploy.py` — membaca digest `ghcr.io/be-numba-one/ai:latest`, dan hanya jika berubah: pull persis `@sha256:<digest>`, retag `localhost/cinta-laundry-ai:latest`, restart unit, health check lewat Caddy, rollback otomatis bila gagal.
- Token GHCR: `~/.config/cinta/ghcr-token` (mode 0600), tidak pernah masuk repo.
- State deploy: `~/.local/state/cinta-autodeploy/ai.{digest,imageid,lock}`.
- CI repo ini membangun dan mem-publish image ke GHCR setiap push ke `main`; VPS menariknya otomatis.
- File referensi autodeploy: `deploy/autodeploy/`.

State aplikasi hanya di direktori `chroma_db/` (bind mount, dapat diregenerasi dari `data/kb.json`); artefak model intent sudah dibakar ke dalam image (`models/`).
