# 🎙️ Voice Gender Recognition

Aplikasi web (Streamlit) untuk menguji model klasifikasi gender berbasis suara menggunakan **suara asli** kamu. Rekam langsung dari mikrofon atau upload file **WAV / MP3**, lalu prediksi dilakukan oleh tiga model sekaligus: **MLP**, **SVM**, dan **Random Forest**.

> Proyek ini adalah demo untuk keperluan pembelajaran. Model mengklasifikasikan pola akustik berdasarkan dataset `voice.csv`, **bukan** penentu identitas gender seseorang.

---

## ✨ Fitur

- 🎤 Rekam suara langsung dari browser, atau upload file `.wav` / `.mp3`
- 🔍 Tombol **Prediksi** terpisah, jadi suara bisa didengar ulang sebelum dianalisis
- 🤖 Tiga model dibandingkan berdampingan (MLP, SVM, Random Forest) dengan **voting** untuk hasil akhir
- 📊 Probabilitas per model (MLP & Random Forest) dan skor margin (SVM)
- 🧮 Menampilkan 20 fitur akustik hasil ekstraksi, dibandingkan dengan rata-rata laki-laki dan perempuan pada dataset
- 📈 Visualisasi gelombang suara dan spektrum frekuensi
- ⚠️ Peringatan otomatis bila ada fitur yang berada di luar rentang umum dataset

---

## 🧠 Cara kerja

Dataset `voice.csv` berisi **angka**, bukan audio. Angka-angka itu adalah 20 fitur akustik yang diekstrak dari rekaman suara. Karena itu suara baru harus melalui tahap ekstraksi fitur yang sama sebelum masuk ke model.

```
Suara (mic / WAV / MP3)
        │
        ▼
Load & resample (16 kHz, mono) → potong hening
        │
        ▼
Ekstraksi 20 fitur akustik  (features.py)
        │
        ├── MLP            ← fitur di-scale (StandardScaler)
        ├── SVM            ← fitur di-scale (StandardScaler)
        └── Random Forest  ← fitur mentah (tanpa scaler)
        │
        ▼
Voting → hasil akhir
```

### 20 fitur akustik

| Kelompok | Fitur |
|---|---|
| Spektrum (0–280 Hz) | `meanfreq`, `sd`, `median`, `Q25`, `Q75`, `IQR`, `skew`, `kurt`, `sp.ent`, `sfm`, `mode`, `centroid` |
| Frekuensi fundamental (pitch) | `meanfun`, `minfun`, `maxfun` |
| Frekuensi dominan | `meandom`, `mindom`, `maxdom`, `dfrange`, `modindx` |

Semua nilai frekuensi dalam **kHz**, sama seperti kolom di `voice.csv`.

---

## 📁 Struktur proyek

```
voice_app/
├── app.py                              # Aplikasi Streamlit (UI + prediksi)
├── features.py                         # Ekstraksi 20 fitur akustik dari audio
├── feature_ranges.json                 # Rentang & rata-rata fitur dari dataset (untuk perbandingan)
├── requirements.txt                    # Daftar library
├── model/
│   ├── best_mlp.joblib
│   ├── best_svm.joblib
│   └── best_random_forest.joblib
└── preprocessing_untuk_pakai_model/
    ├── voice_scaler.joblib             # StandardScaler (dipakai MLP & SVM)
    └── voice_label_encoder.joblib      # female = 0, male = 1
```

---

## 🚀 Cara menjalankan

### Prasyarat

- **Python 3.10 atau lebih baru** (sudah dicoba di Python 3.12)
- `pip`
- Browser modern (Chrome / Edge / Brave / Firefox) dengan mikrofon bila ingin merekam langsung

### 1. Clone repositori

```bash
git clone https://github.com/<username>/<nama-repo>.git
cd <nama-repo>
```

> Jika kamu mengunduh ZIP, ekstrak lalu masuk ke foldernya.

### 2. Pasang dependensi

```bash
pip install -r requirements.txt
```

### 3. Jalankan aplikasi

```bash
streamlit run app.py
```

Jika muncul error `streamlit is not recognized`, gunakan:

```bash
python -m streamlit run app.py
```

Browser akan terbuka otomatis di **http://localhost:8501**. Tekan `Ctrl + C` di terminal untuk menghentikan.

---

## 🧪 Cara pakai

1. **Masukkan suara**: pilih tab *Rekam langsung* (klik ikon mikrofon, izinkan akses mikrofon, bicara, lalu stop) atau tab *Upload file* (WAV / MP3).
2. Dengarkan kembali rekaman pada pemutar audio untuk memastikan suaranya jelas.
3. Klik **🔍 Prediksi Suara**.
4. Lihat hasil: verdict akhir, kartu per model, fitur kunci, tabel 20 fitur, dan grafik sinyal.

**Tips rekaman agar hasil valid:**

- Rekam di ruangan **sepi** dengan mic dekat (±10–20 cm)
- Bicara **terus-menerus 3–6 detik** (baca kalimat biasa atau tahan vokal "aaa")
- Jangan berbisik atau berteriak, hindari musik latar
- Rekam beberapa kali dan bandingkan hasilnya
- Untuk akurasi terbaik gunakan rekaman langsung atau WAV. Kompresi MP3 bisa menggeser fitur sedikit.

---

## ⚙️ Catatan teknis

- **Scaling berbeda per model.** MLP dan SVM dilatih pada data yang di-scale, sedangkan Random Forest dilatih pada data mentah. Aplikasi sudah menyesuaikan ini di konstanta `MODELS` pada `app.py`. Jika kamu melatih ulang model, sesuaikan nilai `"scaled"`.
- **SVM tanpa probabilitas.** SVM dilatih dengan `probability=False`, jadi yang ditampilkan adalah skor jarak ke batas keputusan (positif → laki-laki, negatif → perempuan), bukan persentase.
- **Versi scikit-learn.** Model disimpan dengan scikit-learn **1.9.0**. Pakai versi yang sama (`pip install scikit-learn==1.9.0`) bila muncul peringatan `InconsistentVersionWarning`.
- **Format audio.** WAV dan MP3 dibaca lewat `soundfile` (butuh versi ≥ 0.12). Format lain seperti M4A / OGG belum didukung.

---

## ⚠️ Keterbatasan

- Dataset `voice.csv` dibuat dengan paket **R** (`seewave`, `tuneR`). Ekstraksi fitur di `features.py` adalah **aproksimasi Python** dari langkah-langkah tersebut, bukan port 1:1. Fitur yang paling mungkin bergeser: `minfun`, `maxfun`, serta fitur frekuensi dominan.
- Akibatnya akurasi pada suara asli bisa lebih rendah daripada akurasi saat evaluasi di dataset. Aplikasi menandai fitur yang keluar dari rentang umum dataset sebagai petunjuk.
- Kualitas hasil dipengaruhi mikrofon, kebisingan latar, durasi, dan cara berbicara.
- Pengujian otomatis dilakukan dengan sinyal sintetis; evaluasi pada banyak rekaman suara manusia nyata sebaiknya dilakukan sendiri.

---

## 🛠️ Troubleshooting

| Masalah | Solusi |
|---|---|
| `streamlit is not recognized` | Jalankan dengan `python -m streamlit run app.py` |
| Mikrofon tidak bisa merekam | Izinkan akses mikrofon di browser (ikon gembok di address bar). Gunakan `localhost`, bukan alamat IP |
| MP3 gagal dibaca | `pip install -U soundfile` (harus ≥ 0.12) |
| `InconsistentVersionWarning` dari scikit-learn | Samakan versi scikit-learn dengan saat training (lihat catatan teknis) |
| Error `Model belum ditemukan` | Pastikan folder `model/` dan `preprocessing_untuk_pakai_model/` berada di sebelah `app.py` |
| "Pitch (f0) tidak terdeteksi" | Rekam suara bersuara (bicara / "aaa"), lebih keras dan lebih dekat ke mic |
| Tampilan lama masih muncul setelah edit kode | Klik **Rerun** di pojok kanan atas, atau refresh dengan `F5` |

---

## 🧰 Teknologi

Python · Streamlit · scikit-learn · NumPy · SciPy · pandas · soundfile · joblib

---

## 📄 Lisensi

Tentukan lisensi sesuai kebutuhan (mis. MIT) dan tambahkan file `LICENSE` di root repositori.