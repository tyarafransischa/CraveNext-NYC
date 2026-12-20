# Dokumentasi Lengkap Logika Sistem & Model — CraveNext NYC

Dokumen ini menjelaskan secara menyeluruh **alur model AI (hasil eksperimen Kaggle)**, **fungsi setiap file di folder `model/`**, serta **logika kerja, sumber data, rumus, dan output dari setiap fitur di website CraveNext NYC** (`backend/main.py`, `backend/poi_service.py`, `backend/live_llm.py`, dan `backend/static/index.html`).

---

## 1. Gambaran Arsitektur Sistem

Sistem **CraveNext NYC** adalah aplikasi web rekomendasi tempat makan dan minum (*Next Point-of-Interest Food & Beverage Recommendation*) di New York City yang menghubungkan hasil pelatihan model **LLM4POI (`Qwen2.5-0.5B-Instruct + LoRA`)** dengan antarmuka pengguna bergaya *Editorial Foodie*.

- **Model & Dataset (`model/`):** Hasil preprocessing Foursquare NYC, ekstraksi kemiripan `Llama-2-7B-LongLoRA`, bobot fine-tuning `Qwen2.5-0.5B + LoRA` (`out/lora_adapter/`), dan hasil prediksi Top-5 (`out/recommendations.csv`).
- **Backend (`backend/main.py`, `backend/poi_service.py`, `backend/live_llm.py`):** Server Python **FastAPI** yang menyajikan API rekomendasi, pencarian tempat, perhitungan jarak Haversine/GPS, manajemen akun, wishlist, check-in, serta inferensi model LoRA.
- **Frontend (`backend/static/index.html`):** Antarmuka web satu halaman berbasis HTML, Tailwind CSS, JavaScript, dan peta interaktif **Leaflet + OpenStreetMap**.

---

## 2. Alur Pembuatan Model di Kaggle (4 Tahap)

### Tahap 1 — Pembersihan Data & Pembentukan *Trajectory* F&B NYC
1. **Sumber Data Mentah:** Dataset check-in Foursquare New York City (**103.941** check-in, **1.075** user unik, **5.099** lokasi/POI, **207** kategori).
2. **Filter Domain F&B:** Menyaring target kunjungan khusus kategori makanan & minuman (*Restaurant, Coffee Shop, Cafe, Bakery, Sushi Restaurant, Burger Joint, Pizza Place, Deli / Bodega*, dll.) yang populer (**minimal 10 check-in**) sehingga diperoleh **699 target POI F&B**.
3. **Aturan Pembentukan *Trajectory* (Urutan Perjalanan User):**
   - `MIN_HIST = 4`: Sebelum tiba di tempat makan (target F&B), user wajib memiliki minimal **4 riwayat kunjungan (*check-in*)** sebelumnya sebagai konteks.
   - `MAX_BACK_DAYS = 7`: Jika kunjungan di hari yang sama belum mencapai 4 titik, sistem menarik riwayat kunjungan user hingga **maksimal 7 hari ke belakang** (menangkap pola rutinitas siklus mingguan).
   - `MAX_HIST = 12`: Membatasi panjang riwayat maksimal **12 kunjungan terakhir** agar prompt tetap ringkas dan bebas *noise*.
4. **Pembagian Kronologis (`80% Train / 20% Test`):**
   - Data diurutkan berdasarkan waktu kunjungan target (bukan diacak) agar sesuai kondisi nyata (*belajar dari masa lalu untuk memprediksi masa depan*) dan bebas *data leakage*:
     - **Train (80% awal):** **9.518** trajectory
     - **Test (20% akhir):** **2.285** trajectory (**715** user unik, **4.147** total POI unik)

### Tahap 2 — Pencarian Riwayat Mirip (*Retrieval* dengan `Llama-2-7B-LongLoRA-32k`)
- Setiap trajectory diubah menjadi kalimat bahasa Inggris standar:
  > `At {YYYY-MM-DD HH:MM:SS}, user {user_id} visited POI id {POI_id} which is a {POI_catname} and has Category id {cat_id}.`
  - **`key`**: Rangkaian kalimat riwayat perjalanan *sebelum* titik makan target.
  - **`query`**: Rangkaian kalimat lengkap *termasuk* titik makan target.
- Model **`Yukang/Llama-2-7b-longlora-32k-ft`** (4-bit NF4) mengekstrak vektor *embedding* menggunakan *attention-weighted pooling* di layer terakhir, lalu menghitung *cosine similarity* untuk mencari **Top-35 trajectory masa lalu yang paling mirip** dengan syarat waktu ketat `end_time < start_time`.

### Tahap 3 — Fine-Tuning LoRA & Prompt Prioritas User (`Qwen2.5-0.5B-Instruct`)
- **Konstruksi Prompt RAG (`HIST_CHARS = 10.000` karakter):**
  - **70% kuota awal (`7.000` karakter):** Diisi lebih dulu dengan **riwayat perjalanan masa lalu milik user itu sendiri** (`end_time < start_time`).
  - **30% kuota sisa (`3.000` karakter):** Diisi dengan **trajectory mirip lintas-user** hasil pencarian `Llama-2`.
  - Strategi ini mendongkrak metrik ketercakupan kandidat di dalam prompt (`answer_in_prompt`) dari `32,93%` menjadi **`79,40%`**.
- **Pelatihan Model:**
  - Base Model: **`Qwen/Qwen2.5-0.5B-Instruct`** + **LoRA (`r = 16, lora_alpha = 32, dropout = 0.05` pada `q_proj, k_proj, v_proj, o_proj`)**.
  - Dilatih pada hampir seluruh data latih (**`9.512 / 9.518`** sampel) secara paralel di 2x GPU T4 menggunakan `ACC = 8` (*gradient accumulation*) dan `BASE_LR = 1.5e-4` dengan **Cosine Learning Rate Decay** (warmup 30 step).

### Tahap 4 — Evaluasi *Trie-Constrained Beam Search*
- Saat inferensi, keluaran token dikunci menggunakan struktur **Prefix `TRIE`** berisi **692 ID POI F&B valid** (`" {pid}." + <EOS>`) dan **`num_beams = 5`**.
- Ini menjamin model **0% halusinasi** (hanya bisa menghasilkan ID tempat F&B yang valid) dan selalu menghasilkan **5 kandidat unik (Top-5)**.
- **Hasil Evaluasi Akhir (`out/results_final.json`):**

| Skenario Evaluasi | Jumlah Uji (`n`) | `Acc@1` | `Acc@5` | `MRR@5` | `answer_in_prompt` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline Awal (Sebelum Optimasi)** | 1.500 | 18,40% | 30,60% | 0,2327 | 32,93% |
| **Zero-Shot (Prompt Baru, Tanpa LoRA)** | 500 | 26,60% | 46,40% | 0,3475 | 77,40% |
| **Fine-Tuned LoRA (Subset Sama)** | 500 | **30,60%** | **62,40%** | **0,4303** | **77,40%** |
| **Fine-Tuned LoRA (Test Penuh)** | 1.500 | **29,00%** | **61,07%** | **0,4127** | **79,40%** |

> **Catatan:** Seluruh rekomendasi yang dipakai pada sistem implementasi web adalah hasil model **Fine-Tuned (FT)** (`Acc@5 = 61,07%`), sedangkan *Zero-Shot* hanya digunakan di Kaggle sebagai pembanding ilmiah untuk membuktikan kontribusi pelatihan LoRA.

---

## 3. Penjelasan File di Dalam Folder `model/`

| Lokasi File | Fungsi & Keterangan |
| :--- | :--- |
| `nyc_fnb_train.csv` | Dataset trajectory **Train** (80%, 9.518 trajectory) berisi `user_id`, `POI_id`, `venue_id`, `POI_catname`, `latitude`, `longitude`, `UTC_time`, `local_dt`, `trajectory_id`. **Dibaca langsung oleh backend web.** |
| `nyc_fnb_test.csv` | Dataset trajectory **Test** (20%, 2.285 trajectory). **Dibaca langsung oleh backend web** untuk titik posisi & jejak terbaru user uji. |
| `out/lora_adapter/` | **Bobot model LoRA hasil fine-tuning** (`adapter_model.safetensors` ~8,7 MB & `adapter_config.json`). Digabungkan ke base model `Qwen/Qwen2.5-0.5B-Instruct` pada `live_llm.py`. |
| `out/recommendations.csv` | Tabel **1.500 hasil prediksi Top-5** dari model Fine-Tuned (`rekomendasi_finetuned`), Zero-Shot, dan `ground_truth`. **Dibaca langsung oleh backend web** untuk menyajikan tab `For You` secara instan. |
| `out/results_final.json` | Ringkasan resmi metrik evaluasi akhir (`Acc1`, `Acc5`, `MRR5`, `answer_in_prompt`). |
| `nyc_pre/train_kq_pairs.json` & `test_kq_pairs.json` | Teks pasangan kalimat `key` dan `query` hasil konversi trajectory. |
| `nyc_pre/train_kqt.pkl` & `test_kqt.pkl` | Vektor *embedding* hasil ekstraksi `Llama-2-7B-LongLoRA`. |
| `nyc_pre/train_key_top200.json` & `test_key_top200.json` | Daftar Top-35 ID trajectory masa lalu yang paling mirip untuk tiap sampel (nama file mempertahankan konvensi repo asli LLM4POI). |
| `feat/test_scores.json` | Skor *cosine similarity* Top-35 pada data uji. |
| `out/eval_*.jsonl`, `opt.pt`, `state.json`, `train_w*.log` | Log mentah evaluasi per GPU serta checkpoint optimizer untuk fitur *auto-resume* selama pelatihan di Kaggle. |

---

## 4. Logika Kerja Setiap Fitur & Tampilan di Website (`CraveNext NYC`)

### A. Data yang Dimuat Saat Server Dijalankan (`NYCRecommenderStore` di `poi_service.py`)
Saat `python main.py` menyala, backend membangun struktur data di memori:
1. **`poi_catalog` (4.134 POI):** Memetakan setiap `POI_id` ke kategori asli (`POI_catname`), koordinat `lat/lon`, kawasan NYC (`Midtown Manhattan`, `SoHo · Greenwich Village`, `Financial District / Lower NYC`, `Brooklyn`, `Upper Manhattan`), dan total frekuensi `checkins`.
2. **`fnb_ids` (565 POI F&B aktif)** & **`recs_by_user` (189 user uji):** Mengindeks seluruh hasil rekomendasi Top-5 dari `out/recommendations.csv`.
3. **Penyimpanan Persisten (`backend/data/`):**
   - `users.json`: Menyimpan akun baru yang dibuat dari web.
   - `wishlist.json`: Menyimpan daftar tempat favorit (*Saved*) per `user_id`.
   - `checkins.json`: Menyimpan riwayat kunjungan baru ketika user menekan tombol *Check-in Here*.

---

### B. Logika Tab `For You` & 4 Tombol Filter (`GET /api/users/{user_id}/feed`)

Semua filter pada halaman utama memanggil `/api/users/{user_id}/feed?mood=...&hour=...`:

1. **Filter `For You` (Default, `mood = "all"`):**
   - **Untuk 189 User Uji NYC (misal `#708`, `#900`, `#349`, `#589`, `#277`):**
     Mengambil langsung **Top-5 POI hasil prediksi model Fine-Tuned `Qwen2.5-0.5B + LoRA`** dari `out/recommendations.csv`, lalu menyesuaikan urutan prioritasnya dengan **jam perangkat saat ini (`hour`)**:
     - Pagi (`05:00–10:59`): mengutamakan *Coffee, Cafe, Bakery, Bagel, Breakfast, Donut*.
     - Siang (`11:00–14:59`): mengutamakan *Restaurant, Sushi, Ramen, Salad, Sandwich, Deli, Diner, Burger*.
     - Sore (`15:00–17:59`): mengutamakan *Coffee, Cafe, Bakery, Dessert, Ice Cream, Tea, Snack*.
     - Malam (`18:00–04:59`): mengutamakan *Restaurant, Steakhouse, Pizza, Burger, BBQ, Ramen, Sushi, Diner*.
   - **Untuk User Baru / User di Luar 189 User Uji (*Cold-Start*, misal `#158` atau `guest_101`):**
     - **Mode Default Cepat (`ENABLE_LIVE_LLM = 0`):** Menghitung skor seluruh 565 POI F&B NYC berdasarkan kedekatan jarak dari posisi user, popularitas logaritmik, dan bonus kesesuaian jam:
       $$\text{score} = \max(0,\, 5.0 - \text{jarak\_km}) + 0.45 \cdot \ln(1 + \text{checkins}) + \text{bonus\_jam}$$
       kemudian mengambil **Top-5** tertinggi secara instan (< 20 ms).
     - **Mode Live LLM (`ENABLE_LIVE_LLM = 1`):** Menyusun prompt perjalanan user lalu menjalankan inferensi *live* menggunakan `Qwen/Qwen2.5-0.5B-Instruct` + `out/lora_adapter` + `TRIE` (`num_beams = 5`), dan menyimpan hasilnya di `_llm_cache` agar perpindahan tab berikutnya tetap instan.

2. **Filter `Coffee & Bakery` (`mood = "cafe"`):**
   - Menyaring hasil rekomendasi model yang kategorinya termasuk kafe/bakery (`cafe, coffee, bakery, dessert, donut, bagel, ice cream, tea, cupcake`).
   - Jika yang cocok kurang dari 5 tempat, sisa slot dilengkapi otomatis dari **565 katalog POI F&B** khusus kategori kafe/bakery terdekat & terpopuler:
     $$\text{score} = \max(0,\, 6.0 - \text{jarak\_km}) + 0.40 \cdot \ln(1 + \text{checkins})$$
   - **Output:** 5 tempat yang **100% kategori Coffee & Bakery**.

3. **Filter `Full Meal` (`mood = "heavy"`):**
   - Bekerja dengan mekanisme yang sama seperti `Coffee & Bakery`, namun khusus menyaring kategori makanan berat (`restaurant, burger, ramen, sushi, bbq, pizza, diner, steakhouse, noodle, taco, burrito, wings, fried chicken, deli, sandwich`).
   - **Output:** 5 tempat yang **100% kategori makanan berat**.

4. **Filter `Nearest` (`mood = "nearby"`):**
   - **Tidak memanggil model LLM.** Backend menghitung jarak permukaan bumi menggunakan rumus **Haversine** (dalam km) dari titik posisi user (`ref_lat, ref_lon`) ke seluruh **565 POI F&B**.
   - Mengurutkan murni dari jarak paling dekat (jika jarak sama, dipilih yang jumlah `checkins`-nya lebih tinggi) dan mengambil **5 tempat terdekat**.
   - **Rumus Estimasi Jalan Kaki:** Menggunakan kecepatan jalan rata-rata $4{,}5\text{ km/jam}$ ($0{,}075\text{ km/menit}$):
     $$\text{walk\_mins} = \max\left(2,\, \min\left(45,\, \text{round}\left(\frac{\text{jarak\_km}}{0.075}\right)\right)\right)$$

---

### C. Logika Peta Interaktif, GPS, & Detail Tempat

- **Tombol `Use My GPS` (`GET /api/gps-check`):**
  Membaca koordinat GPS perangkat melalui `navigator.geolocation`. Backend memeriksa apakah koordinat berada di area New York City (`40.48 <= lat <= 40.93` dan `-74.27 <= lon <= -73.68`):
  - Jika berada di NYC → memakai koordinat GPS asli pengguna.
  - Jika berada di luar NYC (misalnya dibuka dari Indonesia) → otomatis mengarahkan ke titik demo **Midtown Manhattan (`40.7549, -73.9840`)** disertai notifikasi informatif agar jarak jalan kaki tetap realistis.
- **Klik Peta untuk Memindahkan Pin (`You are here`):**
  Mengklik titik mana pun pada peta NYC memindahkan pin hijau `You are here` ke koordinat tersebut, lalu memanggil `/api/users/{uid}/feed?lat=...&lon=...` untuk memperbarui kawasan, jarak jalan kaki, dan 5 rekomendasi di sekitar titik baru secara instan.
- **Tombol `Center on Me`:** Mengarahkan ulang tampilan kamera peta (`map.flyTo`) tepat ke pin posisi user saat ini.
- **Hover Kartu & Klik Pin:** Saat tidak di-hover, popup di peta disembunyikan agar peta bersih; saat kursor diarahkan ke salah satu item daftar, pin nomor terkait berubah hijau sage dan menampilkan popup nama & waktu jalan kaki.
- **Klik Item → Pop-up Detail Tempat:**
  - **`Open in Google Maps`:** Membuka tab Google Maps langsung pada koordinat `latitude,longitude` asli tempat tersebut.
  - **`Check-in Here` (`POST /api/checkin`):** Menyimpan kunjungan baru beserta waktu saat ini ke `data/checkins.json`, memperbarui tab `Activity`, serta menyegarkan rekomendasi `For You`.
  - **`Save / Bookmark` (`POST /api/wishlist/toggle`):** Menyimpan atau menghapus tempat dari `data/wishlist.json` milik user aktif.

---

### D. Logika Tab `Explore`, `Saved`, `Activity`, & Sistem Akun

- **Tab `Explore` (`GET /api/explore`):**
  Menyediakan pencarian kata kunci (`q` dicocokkan terhadap nama, kategori, dan kawasan) serta filter kawasan (`All NYC`, `Midtown`, `SoHo & Lower`, `Brooklyn`, `Upper Manhattan`) di seluruh 565 POI F&B. Hasil diurutkan berdasarkan popularitas (`checkins` tertinggi) lalu jarak terdekat (maksimal 24 item).
- **Tab `Saved` (`GET /api/wishlist/{user_id}`):**
  Menampilkan seluruh tempat yang disimpan oleh user aktif beserta tautan langsung ke Google Maps dan tombol `Remove`.
- **Tab `Activity` (`GET /api/users/{user_id}/activity`):**
  Menggabungkan jejak kunjungan terakhir user dari dataset NYC (`nyc_fnb_train/test.csv`) dengan check-in baru dari web (`data/checkins.json`), ditampilkan urut dari yang terbaru.
- **Sistem Akun (`Guest`, `Login`, `New Account`, `Logout`):**
  - **Mode `Guest` (Default):** Saat belum login, halaman menampilkan sapaan `Guest` dengan sampel profil `#708` agar rekomendasi langsung terlihat tanpa memaksa login.
  - **`Login` (`POST /api/auth/login`):** Masuk dengan memilih salah satu profil cepat (*Maya `#708`, Sara `#900`, Leo `#349`, Nadia `#589`, Kai `#277`*) atau memasukkan `user_id` NYC mana pun dari dataset.
  - **`New Account` (`POST /api/auth/register`):** Mendaftarkan pengguna baru (*cold-start*) dengan nama & kawasan favorit di NYC (`guest_101`, dst.).
  - **`Logout` (Tombol `×` pada nama profil):** Menghapus sesi `localStorage`, mengembalikan filter ke `For You`, mereset pin peta, dan kembali ke tampilan `Guest`.

---

## 5. Contoh Nyata Alur Kerja Model (Studi Kasus `User #708`)

1. **Input Prompt ke Model:**
   Riwayat 4 kunjungan terakhir `User #708` (*Stadium → Sushi Restaurant → Sushi Restaurant → Train Station*) digabung dengan data historis (70% riwayat lampau `User #708` + 30% trajectory mirip Llama-2), diakhiri pertanyaan:
   > `... Given the data, at 2013-01-15 16:08:22, which food and beverage place POI id will user 708 visit next? <answer>: At 2013-01-15 16:08:22, user 708 will visit POI id`
2. **Proses *Trie-Constrained Beam Search* (`num_beams = 5`):**
   Model `Qwen2.5-0.5B + LoRA` membangkitkan token angka yang dibatasi oleh `Prefix TRIE` (hanya boleh mengikuti jalur 692 ID F&B valid berakhiran titik `.` + `<EOS>`), menghasilkan 5 jalur terbaik:
   `" 2193."`, `" 2660."`, `" 1191."`, `" 1193."`, `" 1195."`.
3. **Output & Pemetaan di Web:**
   - **Ground Truth (Kunjungan Asli):** `POI 2193 (Sushi Restaurant)`
   - **Top-5 Rekomendasi Model:**
     1. **`POI 2193` — Sushi Restaurant** *(Tepat di Peringkat #1 → `Acc@1 = 1`, `Acc@5 = 1`, `MRR = 1.0`)*
     2. `POI 2660` — Food & Drink Shop
     3. `POI 1191` — Mexican Restaurant
     4. `POI 1193` — Coffee Shop
     5. `POI 1195` — Coffee Shop
   - Kelima ID tersebut kemudian dipetakan oleh backend ke koordinat `latitude` & `longitude` asli di New York City untuk ditampilkan pada daftar `For You` dan peta interaktif.

---

## 6. Kumpulan Lengkap Rumus Matematika & Asal-Usulnya

Seluruh rumus yang bekerja di balik sistem ini terbagi secara tegas menjadi **dua kelompok**: **(A) Rumus Baku Ilmiah & Literatur Paper** (inti metodologi model AI & geodesi peta), dan **(B) Rumus *Heuristic Engineering*** (aturan praktis pada lapisan backend aplikasi web).

### Kelompok A — Rumus Baku Ilmiah & Literatur Paper

#### A.1 *Attention-Weighted Trajectory Pooling* (`Llama-2-7B-LongLoRA`, Kaggle Cell 8)
Untuk merangkum teks *trajectory* sepanjang $T$ token menjadi satu vektor representasi $\mathbf{v}$, bobot perhatian (*attention*) kausal dirata-ratakan di seluruh $N_h$ *attention heads* pada layer terakhir lalu dikalikan dengan *hidden state* akhir $\mathbf{h}_j$:

$$c_j = \frac{1}{N_h \cdot T} \sum_{h=1}^{N_h} \sum_{i=j}^{T} \text{softmax}\!\left(\frac{q_i^{(h)} (k^{(h)})^\top}{\sqrt{d_k}} + M_i\right)_j, \qquad \mathbf{v} = \sum_{j=1}^{T} c_j \, \mathbf{h}_j$$

- **Keterangan:** $q_i^{(h)}, k^{(h)}$ adalah vektor *query* dan *key* setelah RoPE, $d_k$ dimensi head, dan $M_i$ adalah *causal mask* ($-\infty$ untuk posisi masa depan).

#### A.2 *Temporal-Causal Cosine Similarity* (Pencarian Top-35 Riwayat Mirip, Kaggle Cell 8)
Kemiripan antara riwayat perjalanan saat ini ($\mathbf{v}_{\text{key}}$) dan trajectory masa lalu di pool data latih ($\mathbf{v}_{\text{query}}$):

$$\text{sim}(\mathbf{v}_{\text{key}}, \mathbf{v}_{\text{query}}) = \frac{\mathbf{v}_{\text{key}} \cdot \mathbf{v}_{\text{query}}}{\|\mathbf{v}_{\text{key}}\|_2 \, \|\mathbf{v}_{\text{query}}\|_2}, \qquad \text{dengan syarat } t_{\text{start}}^{\text{target}} > t_{\text{end}}^{\text{pool}}$$

- **Asal-usul:** Mengadopsi kerangka *Key-Query Trajectory Similarity* dari paper **LLM4POI (Peibo Li et al., SIGIR 2024)** dengan pembatas kausalitas waktu agar bebas kebocoran masa depan (*data leakage*).

#### A.3 *Low-Rank Adaptation / LoRA* (`Qwen2.5-0.5B-Instruct`, Kaggle Cell 11)
Bobot matriks proyeksi asli $W_0$ dibekukan, dan pembaruan bobot direpresentasikan melalui dekomposisi matriks berperingkat rendah (*low-rank*):

$$W' = W_0 + \Delta W = W_0 + \frac{\alpha}{r} B A$$

- **Keterangan:** $r = 16$ (*rank*), $\alpha = 32$ (*scaling factor*), dengan $A \in \mathbb{R}^{r \times d_{\text{in}}}$ dan $B \in \mathbb{R}^{d_{\text{out}} \times r}$ dipasang pada `q_proj, k_proj, v_proj, o_proj`.
- **Asal-usul:** Paper **LoRA (Edward J. Hu et al., ICLR 2022)**.

#### A.4 *Answer-Only Cross-Entropy Loss* (Kaggle Cell 11)
Loss pelatihan hanya dihitung pada urutan token jawaban $Y$ (`" {POI_id}." + <EOS>`), bukan pada ribuan token prompt $X$:

$$\mathcal{L}(\theta) = -\frac{1}{|Y|} \sum_{t=1}^{|Y|} \log P_\theta(y_t \mid X, y_{<t})$$

- **Asal-usul:** Fungsi objektif *Masked Causal Language Modeling* standar pada *Instruction Fine-Tuning*.

#### A.5 *Cosine Annealing Learning Rate dengan Linear Warmup* (Kaggle Cell 11)
Penjadwalan laju belajar $\eta_t$ pada langkah update ke-$t$ dari total $T_{\text{total}}$ langkah:

$$\eta_t = \begin{cases} \eta_{\max} \cdot \dfrac{t}{T_w}, & t \le T_w \\[8pt] \eta_{\min} + \dfrac{1}{2}(\eta_{\max} - \eta_{\min})\!\left(1 + \cos\!\left(\pi \dfrac{t - T_w}{T_{\text{total}} - T_w}\right)\right), & t > T_w \end{cases}$$

- **Keterangan:** $\eta_{\max} = 1{,}5 \times 10^{-4}$, $\eta_{\min} = 0{,}1\,\eta_{\max} = 1{,}5 \times 10^{-5}$, dan langkah *warmup* $T_w = 30$.
- **Asal-usul:** Paper **SGDR / Cosine Annealing (Ilya Loshchilov & Frank Hutter, ICLR 2017)**.

#### A.6 Metrik Evaluasi Rekomendasi (`Acc@K` dan `MRR@5`, Kaggle Cell 11)
Untuk $N$ sampel uji, dengan $\text{rank}_i \in \{1, 2, 3, 4, 5\}$ sebagai posisi jawaban benar (`ground_truth`) pada daftar prediksi (atau $\infty$ jika tidak masuk Top-5):

$$\text{Acc@}K = \frac{1}{N} \sum_{i=1}^{N} \mathbb{I}(\text{rank}_i \le K), \qquad \text{MRR@5} = \frac{1}{N} \sum_{i=1}^{N} \frac{\mathbb{I}(\text{rank}_i \le 5)}{\text{rank}_i}$$

- **Asal-usul:** Metrik evaluasi baku internasional di bidang *Information Retrieval & Next-POI Recommender Systems* (SIGIR/KDD).

#### A.7 Rumus Jarak *Haversine* & Waktu Jalan Kaki (`backend/poi_service.py`)
Menghitung jarak permukaan bumi melengkung $d$ (dalam km) antara koordinat pengguna $(\phi_1, \lambda_1)$ dan lokasi POI $(\phi_2, \lambda_2)$ dalam radian, dengan jari-jari rata-rata bumi $R = 6.371\text{ km}$:

$$a = \sin^2\!\left(\frac{\phi_2 - \phi_1}{2}\right) + \cos(\phi_1)\cos(\phi_2)\sin^2\!\left(\frac{\lambda_2 - \lambda_1}{2}\right), \qquad d = 2R \cdot \text{atan2}\!\left(\sqrt{a},\, \sqrt{1 - a}\right)$$

$$\text{walk\_mins} = \max\!\left(2,\, \min\!\left(45,\, \text{round}\!\left(\frac{d}{0.075}\right)\right)\right)$$

- **Asal-usul:** Rumus trigonometri bola baku di bidang Geodesi/GIS, dikombinasikan dengan kecepatan jalan kaki rata-rata perkotaan ($4{,}5\text{ km/jam} = 75\text{ m/menit} = 0{,}075\text{ km/menit}$). Dipakai pada filter **`Nearest`** dan seluruh label jarak di kartu web.

---

### Kelompok B — Rumus *Heuristic Engineering* di Backend Aplikasi Web

> **Penting:** Rumus di bawah ini **bukan bagian dari paper LLM4POI**, melainkan **aturan praktis rekayasa sistem (*heuristic fallback*)** yang ditulis di `backend/poi_service.py` khusus untuk menangani kondisi aplikasi web ketika prediksi precomputed tidak tersedia (misalnya *user baru / cold-start* saat mode tanpa GPU, serta untuk melengkapi sisa slot filter kategori `Coffee & Bakery` dan `Full Meal`).

#### B.1 *Cold-Start Spatial-Popularity-Time Fallback Score*
$$\text{score}(p) = \max(0,\, 5.0 - d_p) + 0.45 \cdot \ln(1 + \text{checkins}_p) + \text{bonus\_jam}(\text{cat}_p, h)$$

#### B.2 *Category-Specific Fill Score* (`Coffee & Bakery` & `Full Meal`)
$$\text{score}_{\text{cat}}(p) = \max(0,\, 6.0 - d_p) + 0.40 \cdot \ln(1 + \text{checkins}_p)$$

- **Rasionalitas Komponen Rumus:**
  1. **$\max(0,\, R_{\max} - d_p)$ (*Linear Distance Decay*):** Memberikan bobot tertinggi bagi tempat makan yang dekat dengan posisi pengguna dalam radius $5\text{–}6\text{ km}$; tempat di luar radius tersebut mendapat skor jarak $0$.
  2. **$\beta \cdot \ln(1 + \text{checkins}_p)$ (*Logarithmic Popularity Damping*):** Menggunakan fungsi logaritma natural (`ln(1 + x)`) — prinsip standar peredaman frekuensi di *Information Retrieval* — agar tempat yang sangat populer (ratusan check-in) tidak memonopoli hasil dan mengalahkan tempat yang jaraknya tepat di dekat pengguna. Koefisien $0{,}40\text{–}0{,}45$ menyeimbangkan rentang skor popularitas ($\approx 1{,}0\text{–}2{,}8$) terhadap skor jarak ($0\text{–}5$).
  3. **$\text{bonus\_jam}(\text{cat}_p, h)$ (*Contextual Time-of-Day Boost*, bernilai $+2{,}0$ s/d $+2{,}5$):** Menyesuaikan rekomendasi dengan jam akses pengguna (pagi untuk kopi/sarapan, siang untuk makan siang, sore untuk kafe/camilan, malam untuk makan malam).
