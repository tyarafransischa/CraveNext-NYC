# CraveNext NYC

Aplikasi web sistem rekomendasi tempat makan dan minum (*Next Point-of-Interest Food & Beverage Recommendation*) di New York City berbasis **Qwen2.5-0.5B-Instruct + LoRA** dan **FastAPI**.

Penjelasan lengkap mengenai alur pelatihan model di Kaggle, rumus perhitungan skor, serta logika fitur web tersedia di [DOKUMENTASI_SISTEM_CRAVENEXT_NYC.md](./DOKUMENTASI_SISTEM_CRAVENEXT_NYC.md).

## Tampilan Aplikasi

**1. Rekomendasi Personal (`For You`) & Peta Interaktif NYC**
![Halaman Rekomendasi For You CraveNext NYC](./assets/preview-foryou.png)

**2. Eksplorasi Katalog Tempat Makan NYC (`Explore`)**
![Halaman Explore CraveNext NYC](./assets/preview-explore.png)

## Fitur Utama

- **Rekomendasi Personal (`For You`):** Menampilkan Top-5 rekomendasi tempat F&B dari hasil fine-tuning model `Qwen2.5-0.5B-Instruct + LoRA` dengan penyesuaian waktu (*pagi, siang, sore, malam*) serta filter kategori (*Coffee & Bakery*, *Full Meal*, dan *Nearest*).
- **Peta Interaktif NYC:** Menggunakan Leaflet & OpenStreetMap untuk melihat lokasi rekomendasi, estimasi waktu jalan kaki, dan simulasi pindah titik lokasi secara langsung di peta.
- **Explore, Custom Route, Wishlist & Check-in:** Mendukung input rute perjalanan kustom yang otomatis dicatat sebagai jejak check-in untuk diprediksi tujuan makan berikutnya oleh model LoRA, dilengkapi pencarian 565 lokasi F&B di seluruh wilayah NYC.

## Hasil Evaluasi Model

Evaluasi dilakukan menggunakan pembagian data kronologis (`80% Train / 20% Test`) pada dataset check-in Foursquare NYC khusus domain F&B:

| Skenario | Sampel Uji (`n`) | `Acc@1` | `Acc@5` | `MRR@5` |
| :--- | :---: | :---: | :---: | :---: |
| Baseline Awal | 1.500 | 18,40% | 30,60% | 0,2327 |
| Zero-Shot (Tanpa LoRA) | 500 | 26,60% | 46,40% | 0,3475 |
| Fine-Tuned LoRA (Subset Sama) | 500 | 30,60% | 62,40% | 0,4303 |
| **Fine-Tuned LoRA (Test Penuh)** | **1.500** | **29,00%** | **61,07%** | **0,4127** |

## Struktur Folder

```text
├── assets/                      # Gambar tangkapan layar tampilan web
├── backend/
│   ├── static/index.html        # Antarmuka web (Tailwind CSS + Leaflet)
│   ├── main.py                  # Server FastAPI & endpoint API
│   ├── poi_service.py           # Pengolahan katalog POI, rute, skor jarak, & filter
│   ├── live_llm.py              # Modul inferensi live Qwen2.5-0.5B + LoRA
│   └── requirements.txt
├── model/
│   ├── notebook_model.ipynb     # Notebook eksperimen & pelatihan model di Kaggle
│   ├── nyc_fnb_train.csv        # Data trajectory train (80%)
│   ├── nyc_fnb_test.csv         # Data trajectory test (20%)
│   └── out/
│       ├── lora_adapter/        # Bobot hasil fine-tuning LoRA
│       ├── recommendations.csv  # Hasil prediksi Top-5 model Fine-Tuned
│       └── results_final.json   # Ringkasan metrik evaluasi
├── DOKUMENTASI_SISTEM_CRAVENEXT_NYC.md
└── start-app.ps1
```

## Cara Menjalankan

1. Clone repositori dan masuk ke folder `backend`:
   ```powershell
   git clone https://github.com/tyarafransischa/CraveNext-NYC.git
   cd CraveNext-NYC/backend
   ```

2. Buat virtual environment dan install dependency:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

3. Jalankan server:
   ```powershell
   python main.py
   ```
   Lalu buka `http://127.0.0.1:8000` di browser (atau jalankan langsung `.\start-app.ps1` dari folder utama).

> **Catatan (Inferensi Live LoRA):** Apabila `torch`, `transformers`, dan `peft` terpasang di environment (lihat `backend/requirements.txt`), sistem otomatis mengaktifkan inferensi langsung model `Qwen2.5-0.5B-Instruct + LoRA` setiap kali pengguna melakukan *Check-in* atau memasukkan *Custom Route*. Jika belum terpasang, sistem otomatis menggunakan perhitungan skor *geo-temporal* cepat.
