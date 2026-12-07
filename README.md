# Cinta Laundry AI Service

Layanan backend AI berbasis FastAPI untuk **Cinta Laundry** (Capstone A26-CS199), mencakup:
- `POST /chat`: Chatbot Customer Service berbasis RAG & klasifikasi intent.
- `POST /predict-time`: Estimasi durasi penyelesaian pesanan laundry.
- `POST /generate-notification`: Generator draf pesan notifikasi WhatsApp otomatis.
- `GET /health`: Health check.

Semua endpoint AI wajib header `X-API-Key` yang sama dengan `SERVICE_API_KEY` di server.

---

## 1. Tautan Model Final (Google Drive)

Artefak model final terlatih (`best_intent_model.joblib` dan `sentiment_model.joblib`) disimpan di Google Drive dan telah dibagikan dengan akses lihat dan unduh kepada `capstone@student.devacademy.id`:

* **Link Google Drive Model:** `[https://drive.google.com/drive/folders/1RW3gO78PLghL1_ZTdczUapftK2DovhnT?usp=sharing]`
* **Notebook Pelatihan & Eksperimen:** `Model_Intent_Classification_+_Gemini_API.ipynb`

---

## 2. Deskripsi Masalah & Pengguna Sasaran

* **Pengguna Sasaran:** Pemilik usaha dan admin operasional UMKM **Cinta Laundry** (area Margonda, Depok dan sekitarnya) serta pelanggan yang menghubungi layanan melalui WhatsApp.
* **Latar Belakang Masalah:** Tingginya frekuensi pesan pelanggan harian yang berulang (pertanyaan tarif kiloan/satuan, jam operasional, lokasi antar-jemput, cara pemesanan, dan status nota) sering memperlambat waktu respons admin dan berisiko membuat keluhan pelanggan (*komplain*) terlewat.
* **Solusi AI:** Sistem mengklasifikasikan maksud (*intent*) dan sentimen pesan pelanggan ke dalam **8 label intent** (`harga`, `jam_operasional`, `komplain`, `layanan`, `lokasi`, `pemesanan`, `sapaan_umum`, `status_pesanan`). Pertanyaan umum dijawab otomatis melalui alur **RAG Auto-Reply** berbasis dokumen operasional resmi usaha, sedangkan pesan berkategori `komplain` diarahkan ke alur **Escalate to Owner** agar segera ditangani pemilik usaha dengan nada empatik.

---

## 3. Dataset, Preprocessing & Keseimbangan Kelas

Dataset disusun oleh tim Data Science dengan total **10.433 baris** percakapan pelanggan yang dibagi menjadi `train.csv` (8.336 data), `val.csv` (1.055 data), dan `test.csv` (1.042 data) across **8 kategori intent**.

### Tahapan Preprocessing Teks
1. **Case Folding:** Mengubah seluruh karakter teks menjadi huruf kecil (*lowercase*).
2. **Pembersihan URL & Karakter:** Menghapus tautan (`http`/`www`) dan karakter non-alfanumerik berlebih.
3. **Normalisasi Kata Tidak Baku (*Slang Normalization*):** Memetakan singkatan khas chat WhatsApp Indonesia (seperti `min` → `admin`, `kak` → `kakak`, `brp` → `berapa`, `gk/gak/ga` → `tidak`, `udh` → `sudah`, `blm` → `belum`, `skrg` → `sekarang`) menggunakan kamus `SLANG_DICT`.
4. **Ekstraksi Fitur:** Menggunakan **TF-IDF Vectorizer** (`ngram_range=(1, 2)`, `sublinear_tf=True`) untuk menangkap pola kata tunggal maupun frasa dua kata (*bigram*).

### Pemeriksaan & Penanganan Keseimbangan Kelas
Berdasarkan pemeriksaan pada data latih (`train.csv`), jumlah sampel antar-intent berkisar antara **933 hingga 1.137 data per kelas** dengan rasio kelas terbanyak terhadap kelas tersedikit (**Max/Min Ratio**) sebesar **1.22**. Karena rasio berada di bawah ambang batas ketimpangan (`1.5`), distribusi kelas dinyatakan **seimbang (*balanced*)** sehingga tidak memerlukan teknik *oversampling* buatan pada model klasifikasi intent. Sementara itu, pada model tambahan analisis sentimen (3 kelas: *positif*, *netral*, *negatif*), diterapkan parameter `class_weight="balanced"` serta penambahan sampel ulasan positif dan negatif agar deteksi emosi pelanggan tetap sensitif.

---

## 4. Perbandingan Model & Pengaruh Hyperparameter Tuning

### Perbandingan Baseline Model (Validation Set)
Dilakukan pelatihan dan evaluasi terhadap **3 model klasifikasi** menggunakan metrik evaluasi yang seragam (**Macro F1-Score** dan **Accuracy**) pada data validasi (`val.csv`):

| Model | Validation Accuracy | Validation Macro F1-Score | Avg Inference (ms/chat) |
| :--- | :---: | :---: | :---: |
| **Linear SVM (`LinearSVC`)** | **0.8351** | **0.8260** | **0.0167** |
| Multinomial Naive Bayes | 0.8218 | 0.7891 | 0.0166 |
| Logistic Regression | 0.8114 | 0.7716 | 0.0581 |

### Pengaruh Hyperparameter Tuning
Dilakukan penyetelan *hyperparameter* menggunakan `GridSearchCV` (5-fold cross-validation) pada model terbaik (**Linear SVM**) dengan menguji variasi `tfidf__ngram_range`, `tfidf__sublinear_tf`, `clf__C`, dan `clf__class_weight` (konfigurasi terbaik: `C=0.5`, `class_weight=None`, `ngram_range=(1, 2)`, `sublinear_tf=True`):
* **Sebelum Tuning (`C=1.0`, default):** Validation Macro F1 = `0.8260`
* **Setelah Tuning (`GridSearchCV`):** Validation Macro F1 meningkat menjadi **`0.8263`**

**Alasan Pemilihan Model Akhir:** **Linear SVM (`LinearSVC`) hasil tuning** dipilih sebagai model final karena memperoleh **Validation Macro F1-Score tertinggi (`0.8263`)**, memiliki kecepatan inferensi sangat tinggi (`0.0167 ms/chat`) untuk kebutuhan API *real-time*, serta mampu memisahkan intent dengan kosakata yang saling beririsan secara akurat.

---

## 5. Hasil Evaluasi pada Test Set & Pengujian Guardrail

### Evaluasi Model Klasifikasi Intent pada Data Uji (`test.csv`)
Model final diuji pada data uji yang disisihkan (**1.042 sampel** pada `test.csv`) dengan hasil sebagai berikut:
* **Test Accuracy:** `0.7774` (**77.74%**)
* **Test Macro F1-Score:** `0.7669`

### Model Tambahan: Sentiment Analysis (`sentiment_model.joblib`)
Dilatih model klasifikasi sentimen pelanggan menggunakan TF-IDF + `LinearSVC(class_weight="balanced")` untuk mendeteksi 3 kelas emosi (**Negatif**, **Netral**, **Positif**) sebagai konteks tambahan bagi Gemini API dalam menyesuaikan gaya bahasa respons. Hasil pengujian pada `test.csv` (1.042 sampel) mencapai **Test Accuracy `0.89`** dan **Macro F1-Score `0.86`**.

### Pengujian Guardrail Out-of-Scope (10 Pertanyaan di Luar Konteks)
Sistem RAG pada notebook eksperimen (menggunakan **FAISS `IndexFlatL2`**, embedding **`all-MiniLM-L6-v2`**, dan generasi **`gemini-3.5-flash-lite`**) serta layanan produksi (ChromaDB + Gemini) dilengkapi *structured prompt* berisi aturan *guardrail* dan contoh *few-shot* agar menolak pertanyaan di luar konteks usaha **Cinta Laundry** secara sopan:

| No | Pertanyaan Uji (Out-of-Scope) | Hasil Respons Chatbot |
| :---: | :--- | :--- |
| 1 | Siapa presiden Indonesia saat ini? | Ditolak sopan & diarahkan ke layanan Cinta Laundry |
| 2 | Tolong buatkan kode Python untuk sorting array | Ditolak sopan & diarahkan ke layanan Cinta Laundry |
| 3 | Resep rendang sapi yang enak gimana ya kak? | Ditolak sopan & diarahkan ke layanan Cinta Laundry |
| 4 | Berapa hasil dari 25 dikali 48? | Ditolak sopan & diarahkan ke layanan Cinta Laundry |
| 5 | Besok di Jakarta hujan gak ya? | Ditolak sopan & diarahkan ke layanan Cinta Laundry |
| 6 | Rekomendasi film horor terbaru di bioskop dong min | Ditolak sopan & diarahkan ke layanan Cinta Laundry |
| 7 | Harga iPhone 16 Pro sekarang berapa kak? | Ditolak sopan & diarahkan ke layanan Cinta Laundry |
| 8 | Bisa bantu kerjain tugas matematika saya gak? | Ditolak sopan & diarahkan ke layanan Cinta Laundry |
| 9 | Cara mengatasi sakit kepala sebelah gimana ya? | Ditolak sopan & diarahkan ke layanan Cinta Laundry |
| 10 | Siapa yang menang pertandingan bola tadi malam? | Ditolak sopan & diarahkan ke layanan Cinta Laundry |

**Hasil Uji Guardrail:** **10/10 (100%)** pertanyaan di luar konteks berhasil ditolak dengan sopan tanpa halusinasi.

---

## 6. Cara Menjalankan Lokal

1. Salin `.env.example` menjadi `.env` lalu isi `GEMINI_API_KEY` (dari Google AI Studio) dan `SERVICE_API_KEY` (generate sendiri, mis. `openssl rand -hex 32`).
2. Aktifkan virtual environment & install dependensi:
   ```bash
   python -m venv venv
   source venv/bin/activate   # Windows: venv\Scripts\activate
   pip install -r requirements-dev.txt