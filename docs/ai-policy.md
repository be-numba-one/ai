# Kebijakan & Batasan Layanan AI (Cinta Laundry)

## 1. Batasan Topik (Scope)
- **Topik Diizinkan:** Informasi layanan laundry (kiloan, satuan, ekspres), daftar harga, estimasi waktu selesai, lokasi outlet, promo aktif, dan cara cek status pesanan Cinta Laundry.
- **Topik Ditolak (Out-of-Topic):** Politik, SARA, nasihat medis/hukum, bantuan pemrograman/coding, perbandingan dengan kompetitor, dan obrolan umum di luar konteks laundry.

## 2. Privasi & Sensor Data Pribadi (PII Redaction)
- Setiap input pengguna wajib disensor sebelum dikirim ke LLM eksternal (Gemini) maupun dicatat di log aplikasi.
- Data yang wajib disensor menjadi `[REDACTED]`:
  - Nomor telepon / WhatsApp (format `08xx` atau `+628xx`)
  - Alamat email
  - Nomor rekening bank / e-wallet / NIK

## 3. Hak Akses Service Account
- Autentikasi menggunakan header `X-API-Key` dipisah berdasarkan peran layanan:
  - `backend_core`: Akses penuh ke `/chat`, `/predict-time`, dan `/generate-notification`.
  - `internal_readonly`: Akses terbatas hanya ke endpoint informasi/health atau pengujian internal.

## 4. Fallback & Eskalasi
- Jika pertanyaan terdeteksi *out-of-topic* oleh model intent atau guardrail, sistem langsung menolak dengan sopan tanpa memanggil API Gemini.
- Jika terjadi gangguan layanan AI (*timeout* atau *quota exceeded*), sistem mengarahkan pelanggan untuk menghubungi admin WhatsApp resmi Cinta Laundry.