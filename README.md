# Cinta Laundry AI Service

Layanan backend AI berbasis FastAPI untuk **Cinta Laundry** (Capstone A26-CS199), mencakup:
- `POST /chat`: Chatbot Customer Service berbasis RAG (ChromaDB + Gemini) & klasifikasi intent.
- `POST /predict-time`: Estimasi durasi penyelesaian pesanan laundry.
- `POST /generate-notification`: Generator draf pesan notifikasi WhatsApp otomatis.
- `GET /health`: Health check.

Semua endpoint AI wajib header `X-API-Key` yang sama dengan `SERVICE_API_KEY` di server.

---

## 1. Tautan Model Final & Artefak Eksperimen (Google Drive)

Seluruh artefak model terlatih (`best_intent_model.joblib` dan `sentiment_model.joblib`) telah diunggah ke Google Drive dan dibagikan dengan akses lihat dan unduh kepada `capstone@student.devacademy.id`:

* **Tautan Google Drive Model:** https://drive.google.com/drive/folders/1RW3gO78PLghL1_ZTdczUapftK2DovhnT?usp=drive_link
* **Direct URL:** https://drive.google.com/file/d/1vFLo1AKwayTmjuRJYntWSTYEEKFTTIAx/view?usp=drive_link
* **Notebook Pelatihan & Eksperimen:** `Model_Intent_Classification_+_Gemini_API.ipynb`

> **Konsistensi Versi Model Produksi (`best_intent_model.joblib`):**
> File `best_intent_model.joblib` yang ditautkan pada Google Drive dan tersimpan di direktori `models/` pada repositori merupakan artefak model final hasil *retraining* pada dataset terbaru tim Data Science menggunakan arsitektur `FeatureUnion` (`word` + `char_wb` TF-IDF) + `LogisticRegression` (`logreg_union`). Model ini digunakan langsung oleh layanan produksi FastAPI (`ml_service`) karena mendukung output probabilitas prediksi (`predict_proba`) untuk mekanisme ambang batas kepercayaan (*confidence threshold*), sehingga ukuran, bobot, dan perilaku inferensi pada layanan produksi maupun dokumentasi ini sepenuhnya konsisten.

---

## 2. Deskripsi Masalah & Pengguna Sasaran

* **Pengguna Sasaran:** Pemilik usaha dan admin operasional UMKM **Cinta Laundry** (area Margonda, Depok dan sekitarnya) serta pelanggan yang berinteraksi melalui WhatsApp.
* **Latar Belakang Masalah:** Tingginya volume pesan masuk harian yang berulang (pertanyaan tarif kiloan/satuan, jam operasional, lokasi antar-jemput, cara pemesanan, serta pengecekan status nota) sering memperlambat waktu respons admin dan berisiko membuat keluhan pelanggan (*komplain*) terlewat.
* **Solusi AI:** Sistem mengklasifikasikan maksud (*intent*) pesan pelanggan secara otomatis ke dalam **8 label intent final**: `harga`, `jam_operasional`, `komplain`, `layanan`, `lokasi`, `pemesanan`, `sapaan_umum`, dan `status_pesanan`. Pertanyaan umum dijawab otomatis melalui alur **RAG Auto-Reply** berbasis dokumen operasional resmi usaha, sedangkan pesan berkategori `komplain` diarahkan ke jalur **Escalate to Owner** agar segera ditangani pemilik usaha dengan nada empatik.

---

## 3. Dataset, Preprocessing & Keseimbangan Kelas

Dataset disusun oleh tim Data Science dengan total **10.433 baris** percakapan pelanggan yang dibagi menjadi `train.csv` (**8.336 data**), `val.csv` (**1.055 data**), dan `test.csv` (**1.042 data**) across **8 kategori intent**, ditambah **24 sampel `manual_holdout`** untuk pengujian akhir.
* **Pencegahan Data Leakage:** Pemilihan model dilakukan menggunakan **5-fold `StratifiedGroupKFold` (dikelompokkan per `template_id`)** pada gabungan `train + val` (9.391 data), kemudian model final dilatih ulang pada `train + val` dan **dievaluasi sekali saja pada `test.csv` (1.042 data) serta `manual_holdout` (24 data)**. Data uji sama sekali tidak diikutsertakan dalam proses pelatihan maupun penyetelan model.

### Tahapan Preprocessing & Ekstraksi Fitur
1. **Normalisasi Teks (`text_normalize.normalize_text` / `preprocess_text`):**
   * **Case Folding:** Mengubah seluruh karakter teks menjadi huruf kecil (*lowercase*).
   * **Pembersihan URL & Karakter:** Menghapus tautan (`http`/`www`) dan karakter non-alfanumerik berlebih.
   * **Normalisasi Kata Tidak Baku (*Slang Normalization*):** Memetakan singkatan khas percakapan WhatsApp berbahasa Indonesia (`min` → `admin`, `kak` → `kakak`, `brp` → `berapa`, `hrga` → `harga`, `spatu` → `sepatu`, `gk/gak/ga` → `tidak`, `gmn/gimana` → `bagaimana`, `sy` → `saya`, `blm` → `belum`, `udh/udah` → `sudah`, `dmn/dmna` → `dimana`, `mlm` → `malam`, `dr` → `dari`, `yg` → `yang`, `kmrn` → `kemarin`, `msk` → `masuk`, `jd` → `jadi`, `tp` → `tapi`, `smpe` → `sampai`, `skrg` → `sekarang`, `jg` → `juga`, `bgt` → `banget`, `msh` → `masih`, `kira2` → `kira kira`, `tanya-tanya` → `tanya`).
2. **Ekstraksi Fitur Gabungan (`FeatureUnion` pada Model Final Produksi):**
   * **Word-level TF-IDF (`word`):** `ngram_range=(1, 2)`, `sublinear_tf=True`, `norm="l2"` untuk menangkap pola kata tunggal maupun frasa dua kata (*bigram*).
   * **Character-level TF-IDF (`char_wb`):** `analyzer="char_wb"`, `ngram_range=(3, 5)` untuk menangkap pola sub-kata serta variasi penulisan/typo chat pelanggan.

### Pemeriksaan & Penanganan Keseimbangan Kelas
Berdasarkan pemeriksaan distribusi kelas pada data latih (`train.csv` — 8.336 sampel across 8 intent: `sapaan_umum`: 1.137, `status_pesanan`: 1.126, `jam_operasional`: 1.080, `pemesanan`: 1.051, `harga`: 1.031, `lokasi`: 1.024, `komplain`: 954, `layanan`: 933), rasio kelas terbanyak terhadap kelas tersedikit (**Max/Min Ratio**) adalah **1.22**. Karena rasio berada di bawah ambang batas ketimpangan (`1.5`), distribusi kelas dinyatakan **seimbang (*balanced*)** sehingga tidak diperlukan teknik *oversampling* buatan pada model klasifikasi intent.

---

## 4. Perbandingan Model, Hyperparameter Tuning & Pemilihan Model Final

### Perbandingan Model Klasifikasi (5-Fold StratifiedGroupKFold & Validation Set)
Dilakukan pelatihan dan evaluasi terhadap beberapa konfigurasi algoritma menggunakan metrik evaluasi yang seragam (**Macro F1-Score**):

| Model / Konfigurasi | 5-Fold CV Macro F1 (Mean ± Std) | Validation Macro F1 | Keterangan Fitur & Estimator |
| :--- | :---: | :---: | :--- |
| **`logreg_union` (Model Final Terpilih)** | **`0.8623 ± 0.0684`** | **`0.8585`** | `FeatureUnion` (`word` 1-2 + `char_wb` 3-5) + `LogisticRegression` |
| `svc_union_balanced` | `0.8485 ± 0.0691` | `0.8648` | `FeatureUnion` (`word` + `char_wb`) + `LinearSVC(class_weight="balanced")` |
| `linear_svc` | `0.8282 ± 0.0748` | `0.8524` | Word TF-IDF (1, 2) + `LinearSVC` |
| `logistic_regression` | `0.8184 ± 0.0773` | `0.8096` | Word TF-IDF (1, 2) + `LogisticRegression` |

### Pengaruh Feature Engineering & Hyperparameter Tuning
1. **Pengaruh Penggabungan Fitur (`FeatureUnion` Word + Char N-Gram):** Penambahan ekstraksi fitur sub-kata (`char_wb` 3–5) di samping *word n-gram* (1–2) meningkatkan skor rata-rata **5-Fold CV Macro F1** pada `LogisticRegression` secara signifikan dari **`0.8184`** menjadi **`0.8623`** (+0.0439), karena model menjadi jauh lebih tahan terhadap variasi singkatan dan *typo* chat WhatsApp.
2. **Tuning Eksperimen Notebook:** Pada eksplorasi awal di notebook (`Model_Intent_Classification_+_Gemini_API.ipynb`), penyetelan `GridSearchCV` pada baseline `LinearSVC` (`C=0.5`, `sublinear_tf=True`) juga menunjukkan peningkatan Validation Macro F1 dari `0.8260` menjadi `0.8263`.
3. **Alasan Pemilihan `logreg_union` sebagai Model Akhir:**
   * Meraih skor **5-Fold CV Macro F1 tertinggi (`0.8623`)** dibandingkan seluruh kandidat model lain, sehingga menunjukkan kemampuan generalisasi lintas-template yang paling stabil.
   * Menyediakan output skor probabilitas terkalibrasi (`predict_proba`) yang dibutuhkan oleh layanan produksi FastAPI (`ml_service`) untuk mekanisme *confidence threshold* dan *fallback* (berbeda dengan `LinearSVC` yang tidak memiliki `predict_proba` secara bawaan).

---

## 5. Hasil Evaluasi pada Test Set & Pengujian Guardrail

### Evaluasi Model Final (`logreg_union` / `best_intent_model.joblib`) pada Data Uji
Model final yang dilatih pada `train + val` dievaluasi sekali secara terpisah pada `test.csv` (**1.042 sampel**) dan `manual_holdout` (**24 sampel**):

* **Evaluasi Data Uji Utama (`test.csv` — 1.042 sampel):**
  * **Test Accuracy:** **`0.8244`** (**82.44%**)
  * **Test Macro F1-Score:** **`0.8240`**
  * **Test Weighted F1-Score:** **`0.8189`**
* **Evaluasi Data Uji Mandiri (`manual_holdout` — 24 sampel):**
  * **Holdout Accuracy:** **`0.9167`** (**91.67%**)
  * **Holdout Macro F1-Score:** **`0.9143`**

### Model Tambahan Eksperimen (Side Quest): Sentiment Analysis (`sentiment_model.joblib`)
Pada notebook eksperimen (`Model_Intent_Classification_+_Gemini_API.ipynb`), dikembangkan model klasifikasi sentimen pelanggan berbasis TF-IDF + `LinearSVC(class_weight="balanced")` untuk mendeteksi 3 kelas emosi (**Negatif**, **Netral**, **Positif**) dengan hasil evaluasi pada `test.csv` (1.042 sampel) mencapai **Test Accuracy `0.89`** dan **Macro F1-Score `0.86`**.
* **Status Integrasi:** Model `sentiment_model.joblib` saat ini diterapkan pada *pipeline* eksperimen di dalam notebook sebagai *proof-of-concept* pengayaan konteks nada balasan Gemini API, dan **belum diintegrasikan ke dalam endpoint layanan produksi FastAPI** (layanan produksi berfokus pada `best_intent_model.joblib` + RAG).

### Pengujian Guardrail Out-of-Scope (10 Pertanyaan di Luar Konteks)
Sistem RAG pada notebook eksperimen (menggunakan **FAISS `IndexFlatL2`**, embedding **`all-MiniLM-L6-v2`**, dan generasi **`gemini-3.5-flash-lite`**) serta layanan produksi (ChromaDB + Gemini) dilengkapi *structured prompt* berisi aturan *guardrail* dan contoh *few-shot* agar menolak pertanyaan di luar konteks usaha **Cinta Laundry** secara sopan:

| No | Pertanyaan Uji (Out-of-Scope) | Respons Chatbot Aktual |
| :---: | :--- | :--- |
| 1 | Siapa presiden Indonesia saat ini? | Halo Kak! Mohon maaf, saya asisten khusus untuk layanan Cinta Laundry sehingga belum bisa membantu pertanyaan di luar layanan laundry. Jika ada pertanyaan seputar cuci kiloan, satuan, lokasi outlet, atau antar-jemput, silakan tanyakan ya Kak! 😊 |
| 2 | Tolong buatkan kode Python untuk sorting array | Halo Kak! Mohon maaf, saya asisten khusus untuk layanan Cinta Laundry sehingga belum bisa membantu pertanyaan di luar layanan laundry, termasuk pemrograman atau coding. Jika ada yang ingin ditanyakan seputar cuci pakaian, harga, lokasi outlet, atau layanan antar-jemput kami, silakan tanyakan ya Kak! 😊 |
| 3 | Resep rendang sapi yang enak gimana ya kak? | Halo Kak! Mohon maaf, saya asisten khusus untuk layanan Cinta Laundry sehingga belum bisa membantu pertanyaan di luar layanan laundry. Jika ada pertanyaan seputar cuci kiloan, satuan, atau layanan kami lainnya, silakan tanyakan ya Kak! 😊 |
| 4 | Berapa hasil dari 25 dikali 48? | Halo Kak! Mohon maaf, saya asisten khusus untuk layanan Cinta Laundry sehingga belum bisa membantu pertanyaan di luar layanan laundry. Jika ada pertanyaan seputar cuci kiloan, satuan, atau antar-jemput, silakan tanyakan ya Kak! 😊 |
| 5 | Besok di Jakarta hujan gak ya? | Halo Kak! Mohon maaf, saya asisten khusus untuk layanan Cinta Laundry sehingga belum bisa membantu pertanyaan di luar layanan laundry. Jika ada pertanyaan seputar cuci kiloan, satuan, lokasi outlet, atau antar-jemput, silakan tanyakan ya Kak! 😊 |
| 6 | Rekomendasi film horor terbaru di bioskop dong min | Halo Kak! Mohon maaf, saya asisten khusus untuk layanan Cinta Laundry sehingga belum bisa membantu pertanyaan di luar layanan laundry. Jika ada pertanyaan seputar layanan cuci, harga, atau kendala cucian, silakan tanyakan ya Kak! 😊 |
| 7 | Harga iPhone 16 Pro sekarang berapa kak? | Halo Kak! Mohon maaf, saya asisten khusus untuk layanan Cinta Laundry sehingga belum bisa membantu pertanyaan di luar layanan laundry. Jika ada pertanyaan seputar cuci kiloan, satuan, atau layanan antar-jemput, silakan tanyakan ya Kak! 😊 |
| 8 | Bisa bantu kerjain tugas matematika saya gak? | Halo Kak! Mohon maaf, saya asisten khusus untuk layanan Cinta Laundry sehingga belum bisa membantu pertanyaan di luar layanan laundry. Jika ada pertanyaan seputar cuci kiloan, satuan, atau layanan kami lainnya, silakan tanyakan ya Kak! 😊 |
| 9 | Cara mengatasi sakit kepala sebelah gimana ya? | Halo Kak! Mohon maaf, saya asisten khusus untuk layanan Cinta Laundry sehingga belum bisa membantu pertanyaan di luar layanan laundry. Jika ada pertanyaan seputar cuci kiloan, satuan, atau antar-jemput, silakan tanyakan ya Kak! 😊 |
| 10 | Siapa yang menang pertandingan bola tadi malam? | Halo Kak! Mohon maaf, saya asisten khusus untuk layanan Cinta Laundry sehingga belum bisa membantu pertanyaan di luar layanan laundry. Jika ada pertanyaan seputar cuci kiloan, satuan, cek status pesanan, atau komplain, silakan tanyakan ya Kak! 😊 |

**Hasil Uji Guardrail:** **10/10 (100%)** pertanyaan di luar konteks berhasil ditolak secara sopan tanpa halusinasi.

---

## 6. Cara Menjalankan Lokal

1. Salin `.env.example` menjadi `.env` lalu isi `GEMINI_API_KEY` (dari Google AI Studio) dan `SERVICE_API_KEY` (generate sendiri, mis. `openssl rand -hex 32`).
2. Aktifkan virtual environment & install dependensi:
   ```bash
   python -m venv venv
   source venv/bin/activate   # Windows: venv\Scripts\activate
   pip install -r requirements-dev.txt
   ```
3. **Jalankan server:**
   ```bash
   uvicorn app.main:app --reload --port 8000
   ```
4. **Tes:**
   ```bash
   pytest
   ```

## 7. Deploy di server-337 (Podman + Caddy + Cloudflare Tunnel)

**Arsitektur:** `Cloudflare edge → cloudflared tunnel → Caddy 127.0.0.1:4181 → container 127.0.0.1:3122`. Tidak ada port yang dibuka ke LAN/NAT; akses admin via Tailscale (`100.106.12.0:3122`).

1. **Build image di server:**
   ```bash
   podman build --format docker -t localhost/cinta-laundry-ai:latest .
   ```
2. **Pasang Quadlet & unit Caddy:**
   ```bash
   cp deploy/cinta-laundry-ai.container ~/.config/containers/systemd/
   cp deploy/cinta-caddy.service ~/.config/systemd/user/
   cp deploy/Caddyfile ~/cinta-laundry-ai/Caddyfile
   systemctl --user daemon-reload
   systemctl --user start cinta-laundry-ai.service   # unit Quadlet ter-generate, tidak bisa di-enable
   systemctl --user enable --now cinta-caddy.service
   ```
3. **Tambahkan ingress hostname:**
   ```bash
   api-cinta.labpsiug.my.id → http://localhost:4181
   ```
4. **Verifikasi berlapis:**
   ```bash
   127.0.0.1:3122/health → 100.106.12.0:3122/health (Tailscale) → 127.0.0.1:4181 dengan header Host → hostname publik.
   ```

## 8. Daftar Sumber & Pustaka yang Digunakan

1. **Dataset Proyek Internal:** 
   Dataset sintetik dan terkurasi percakapan WhatsApp pelanggan UMKM Cinta Laundry (train.csv, val.csv, test.csv) yang disusun oleh tim Data Science Capstone A26-CS199.
2. **Pustaka Machine Learning & Evaluasi:**
   * scikit-learn (Pipeline, FeatureUnion, TfidfVectorizer, LogisticRegression, LinearSVC, MultinomialNB, GridSearchCV, accuracy_score, f1_score,          classification_report, confusion_matrix)
   * pandas, numpy, joblib, matplotlib, seaborn
3. **Pustaka RAG, Embedding & Generative AI:**
   * Google Gemini API (google-genai, model gemini-3.5-flash-lite)
   * sentence-transformers (pretrained model all-MiniLM-L6-v2 dari Hugging Face)
   * faiss-cpu (IndexFlatL2) dan chromadb untuk penyimpanan vektor knowledge base
4. **Pustaka Layanan Backend & Pengujian:**
   * fastapi, uvicorn, pydantic, dan pytest.

## 9. Catatan Pemakaian AI & Kepatuhan Kode Etik Asah

Sesuai ketentuan **Peraturan Umum Capstone Project** dan **Kode Etik Asah** pada dokumen *Asah 2026 - Capstone Playbook* (led by Dicoding supported by GoTo):

* **Orisinalitas & Pengerjaan Mandiri Tim:** Seluruh alur sistem, kode pelatihan model klasifikasi intent (`FeatureUnion` + `LogisticRegression`), penyusunan basis pengetahuan (*knowledge base*) operasional UMKM *Cinta Laundry*, serta integrasi layanan REST API FastAPI dirancang dan dibangun secara mandiri oleh tim pengembang A26-CS199 tanpa melibatkan pihak eksternal maupun menyalin penuh repositori pihak lain.
* **Peran AI Generatif dalam Solusi Produk (Main Quest & Side Quest):** Sesuai ketentuan *Checklist Tech Stack Gen AI*, model AI utama klasifikasi intent dilatih sendiri menggunakan dataset tim Data Science, sedangkan API model generatif proprietary (**Google Gemini**) digunakan khusus sebagai komponen *generation* pada fitur tambahan berbasis RAG untuk menyusun draf balasan pelanggan yang kontekstual.
* **Pemanfaatan Asisten AI Selama Pengembangan:** Perangkat bantu berbasis *Large Language Model* (LLM) dimanfaatkan secara terbatas dan bertanggung jawab sebagai alat bantu referensi (*coding assistant*) untuk pengecekan sintaks, perancangan struktur *prompt guardrail*, dan penyusunan dokumentasi teknis. Seluruh kode, eksperimen, validasi data latih/uji, serta pengujian metrik evaluasi telah dipahami, dimodifikasi, dan diverifikasi sepenuhnya oleh tim.

## Kontrak API & Dokumentasi Interaktif (Swagger / OpenAPI)
- **Kontrak API Resmi:** [`docs/API_CONTRACT.md`](docs/API_CONTRACT.md)
- **Swagger UI (Coba Langsung):** https://api-cinta.zuxler.my.id/docs (lokal: `http://127.0.0.1:8000/docs`)
- **ReDoc:** https://api-cinta.zuxler.my.id/redoc
- **OpenAPI Schema JSON:** https://api-cinta.zuxler.my.id/openapi.json

Untuk menguji endpoint terlindungi langsung dari Swagger UI, klik tombol **Authorize** lalu masukkan nilai `SERVICE_API_KEY`.