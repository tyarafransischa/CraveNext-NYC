# CraveNext NYC

Aplikasi web sistem rekomendasi tempat makan dan minum (*Next Point-of-Interest Food & Beverage Recommendation*) di New York City berbasis **Qwen2.5-0.5B-Instruct + LoRA** dan **FastAPI**.

Penjelasan lengkap mengenai alur pelatihan model di Kaggle, rumus perhitungan skor, serta logika fitur web tersedia di [DOKUMENTASI_SISTEM_CRAVENEXT_NYC.md](./DOKUMENTASI_SISTEM_CRAVENEXT_NYC.md).

## Fitur Utama

- **Rekomendasi Personal (`For You`):** Menampilkan Top-5 rekomendasi tempat F&B dari hasil fine-tuning model `Qwen2.5-0.5B-Instruct + LoRA` dengan penyesuaian waktu (*pagi, siang, sore, malam*) serta filter kategori (*Coffee & Bakery*, *Full Meal*, dan *Nearest*).
- **Peta Interaktif NYC:** Menggunakan Leaflet & OpenStreetMap untuk melihat lokasi rekomendasi, estimasi waktu jalan kaki, simulasi pindah titik lokasi di peta, dan pengecekan koordinat GPS.
- **Explore, Wishlist & Check-in:** Pencarian 565 lokasi F&B berdasarkan kata kunci atau kawasan di NYC, fitur simpan tempat favorit (*Saved*), serta pencatatan riwayat kunjungan (*Activity*).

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
├── backend/
│   ├── static/index.html        # Antarmuka web (Tailwind CSS + Leaflet)
│   ├── main.py                  # Server FastAPI & endpoint API
│   ├── poi_service.py           # Pengolahan katalog POI, skor jarak, & filter
│   ├── live_llm.py              # Modul opsional inferensi live Qwen2.5 + LoRA
│   └── requirements.txt
├── model/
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

> **Catatan (Opsional):** Jika ingin mengaktifkan inferensi model LoRA secara langsung (*live*), install `torch`, `transformers`, dan `peft` (lihat `backend/requirements.txt`), lalu jalankan dengan environment variable `ENABLE_LIVE_LLM=1`.
