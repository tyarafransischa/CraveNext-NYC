# Dokumentasi Sistem dan Model: CraveNext NYC

Dokumen ini merangkum alur pengerjaan proyek CraveNext NYC secara menyeluruh, mulai dari tahap pengolahan dataset check-in Foursquare New York City, proses pelatihan dan evaluasi model rekomendasi, hingga integrasi hasil model ke dalam aplikasi web.

---

## 1. Gambaran Arsitektur Sistem

**CraveNext NYC** adalah aplikasi web sistem rekomendasi tempat makan dan minum (*Next Point-of-Interest Food & Beverage Recommendation*) di New York City yang mengintegrasikan hasil pelatihan model **LLM4POI (`Qwen2.5-0.5B-Instruct + LoRA`)** ke dalam aplikasi web interaktif.

- **Model dan Dataset (`model/`):** Berisi hasil preprocessing dataset Foursquare NYC, ekstraksi kemiripan trajectory dengan `Llama-2-7B-LongLoRA`, bobot fine-tuning `Qwen2.5-0.5B + LoRA` (`out/lora_adapter/`), serta hasil prediksi Top-5 (`out/recommendations.csv`).
- **Backend (`backend/main.py`, `backend/poi_service.py`, `backend/live_llm.py`):** Server Python berbasis **FastAPI** yang menangani API rekomendasi, pencarian tempat makan, perhitungan jarak Haversine, manajemen sesi akun, wishlist, check-in, serta inferensi model LoRA.
- **Antarmuka Web (`backend/static/index.html`):** Halaman web satu halaman berbasis HTML, Tailwind CSS, JavaScript, dan peta interaktif **Leaflet + OpenStreetMap**.

---

## 2. Alur Pembuatan Model di Kaggle (4 Tahap)

### Tahap 1: Pembersihan Data dan Pembentukan Trajectory F&B NYC
1. **Sumber Data Mentah:** Dataset check-in Foursquare New York City (**103.941** check-in, **1.075** user unik, **5.099** lokasi/POI, **207** kategori).
2. **Filter Domain F&B:** Menyaring target kunjungan khusus kategori makanan dan minuman (*Restaurant, Coffee Shop, Cafe, Bakery, Sushi Restaurant, Burger Joint, Pizza Place, Deli / Bodega*, dan lainnya) dengan minimal 10 check-in sehingga diperoleh **699 kandidat target POI F&B** (565 di antaranya muncul aktif pada katalog evaluasi dan web).
3. **Aturan Pembentukan Trajectory (Urutan Perjalanan User):**
   - `MIN_HIST = 4`: Sebelum tiba di lokasi makan target, user wajib memiliki minimal **4 riwayat kunjungan (check-in)** sebelumnya sebagai konteks perjalanan.
   - `MAX_BACK_DAYS = 7`: Jika kunjungan di hari yang sama belum mencapai 4 titik, sistem menarik riwayat kunjungan user hingga **maksimal 7 hari ke belakang** untuk menangkap pola rutinitas mingguan.
   - `MAX_HIST = 12`: Membatasi panjang riwayat maksimal **12 kunjungan terakhir** agar konteks prompt tetap fokus.
4. **Pembagian Data Kronologis (`80% Train / 20% Test`):**
   - Data diurutkan berdasarkan waktu kunjungan target agar model belajar dari data masa lalu untuk memprediksi kunjungan berikutnya tanpa *data leakage*:
     - **Train (80% awal):** **9.518** trajectory
     - **Test (20% akhir):** **2.285** trajectory (**715** user unik, **4.134** POI unik terindeks)

### Tahap 2: Pencarian Riwayat Mirip (Retrieval dengan `Llama-2-7B-LongLoRA-32k`)
- Setiap trajectory dikonversi menjadi kalimat bahasa Inggris terstruktur:
  > `At {YYYY-MM-DD HH:MM:SS}, user {user_id} visited POI id {POI_id} which is a {POI_catname} and has Category id {cat_id}.`
  - **`key`**: Rangkaian kalimat riwayat perjalanan sebelum titik makan target.
  - **`query`**: Rangkaian kalimat lengkap termasuk titik makan target.
- Model **`Yukang/Llama-2-7b-longlora-32k-ft`** (kuantisasi 4-bit NF4) mengekstrak vektor embedding melalui *attention-weighted pooling* di layer terakhir, lalu menghitung *cosine similarity* untuk mengambil **Top-35 trajectory masa lalu yang paling mirip** dengan syarat waktu ketat `end_time < start_time`.

### Tahap 3: Fine-Tuning LoRA dan Prompt Prioritas User (`Qwen2.5-0.5B-Instruct`)
- **Konstruksi Prompt RAG (`HIST_CHARS = 10.000` karakter):**
  - **70% kuota awal (`7.000` karakter):** Diisi lebih dulu dengan **riwayat perjalanan masa lalu milik user itu sendiri** (`end_time < start_time`).
  - **30% kuota sisa (`3.000` karakter):** Diisi dengan **trajectory mirip lintas-user** hasil pencarian `Llama-2`.
  - Pendekatan ini meningkatkan ketercakupan jawaban benar di dalam konteks prompt (`answer_in_prompt`) dari `32,93%` menjadi **`79,40%`**.
- **Pelatihan Model:**
  - Base Model: **`Qwen/Qwen2.5-0.5B-Instruct`** dengan **LoRA (`r = 16, lora_alpha = 32, dropout = 0.05` pada `q_proj, k_proj, v_proj, o_proj`)**.
  - Dilatih pada **`9.512 / 9.518`** sampel data latih menggunakan 2x GPU T4 dengan `ACC = 8` (*gradient accumulation*) dan `BASE_LR = 1.5e-4` (*Cosine Learning Rate Decay*, warmup 30 step).

### Tahap 4: Evaluasi Trie-Constrained Beam Search
- Saat inferensi, pembentukan token dibatasi menggunakan struktur **Prefix `TRIE`** yang hanya memuat **692 ID POI F&B valid** (`" {pid}." + <EOS>`) dengan **`num_beams = 5`**.
- Pembatasan ini memastikan output model selalu berupa ID tempat F&B yang valid di dalam katalog serta menghasilkan **5 kandidat unik (Top-5)**.
- **Hasil Evaluasi Akhir (`out/results_final.json`):**

| Skenario Evaluasi | Jumlah Uji (`n`) | `Acc@1` | `Acc@5` | `MRR@5` | `answer_in_prompt` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline Awal (Sebelum Optimasi)** | 1.500 | 18,40% | 30,60% | 0,2327 | 32,93% |
| **Zero-Shot (Prompt Baru, Tanpa LoRA)** | 500 | 26,60% | 46,40% | 0,3475 | 77,40% |
| **Fine-Tuned LoRA (Subset Sama)** | 500 | **30,60%** | **62,40%** | **0,4303** | **77,40%** |
| **Fine-Tuned LoRA (Test Penuh)** | 1.500 | **29,00%** | **61,07%** | **0,4127** | **79,40%** |

> **Catatan:** Rekomendasi yang disajikan pada aplikasi web berasal dari model **Fine-Tuned LoRA** (`Acc@5 = 61,07%`), sedangkan skenario *Zero-Shot* digunakan pada tahap eksperimen untuk mengukur peningkatan akurasi dari proses pelatihan LoRA.

---

## 3. Penjelasan File pada Folder `model/`

| Lokasi File | Fungsi dan Keterangan |
| :--- | :--- |
| `notebook_model.ipynb` | Notebook eksperimen Kaggle lengkap yang mencakup pembersihan dataset Foursquare NYC, ekstraksi embedding `Llama-2-7B-LongLoRA`, pelatihan `Qwen2.5-0.5B-Instruct + LoRA`, dan evaluasi *Trie-Constrained Beam Search*. |
| `nyc_fnb_train.csv` | Dataset trajectory **Train** (80%, 9.518 trajectory) berisi `user_id`, `POI_id`, `venue_id`, `POI_catname`, `latitude`, `longitude`, `UTC_time`, `local_dt`, dan `trajectory_id`. Dibaca langsung oleh backend web. |
| `nyc_fnb_test.csv` | Dataset trajectory **Test** (20%, 2.285 trajectory). Dibaca langsung oleh backend web untuk posisi terakhir dan riwayat perjalanan user uji. |
| `out/lora_adapter/` | Bobot model LoRA hasil fine-tuning (`adapter_model.safetensors` ~8,3 MB dan `adapter_config.json`). Digunakan bersama base model `Qwen/Qwen2.5-0.5B-Instruct` pada `live_llm.py`. |
| `out/recommendations.csv` | Tabel **1.500 hasil prediksi Top-5** dari model Fine-Tuned (`rekomendasi_finetuned`), Zero-Shot, dan `ground_truth`. Dibaca langsung oleh backend untuk menyajikan rekomendasi secara instan. |
| `out/results_final.json` | Ringkasan metrik evaluasi akhir (`Acc1`, `Acc5`, `MRR5`, `answer_in_prompt`). |
| `nyc_pre/*` dan `feat/*` *(lokal)* | File cache embedding dan skor kemiripan sementara selama pelatihan di Kaggle (tidak ikut diunggah ke GitHub karena berukuran ratusan MB dan tidak dibutuhkan saat web berjalan). |

---

## 4. Logika Fitur dan Pengolahan Data pada Aplikasi Web

### A. Katalog POI, Pembagian Wilayah NYC, Penamaan Restoran, dan Gambar
Saat server `python main.py` dijalankan, kelas `NYCRecommenderStore` pada `poi_service.py` memuat data ke memori:

1. **Pembagian Wilayah NYC (5 Borough / 6 Zona):**
   Berdasarkan koordinat `latitude` dan `longitude` asli pada dataset, seluruh **565 POI F&B aktif** (dari total 4.134 POI) dikelompokkan ke dalam wilayah geografis New York City berikut:
   - **Midtown Manhattan** (192 POI F&B)
   - **Queens** (104 POI F&B)
   - **SoHo & Lower Manhattan** (77 POI F&B)
   - **Brooklyn** (68 POI F&B)
   - **Upper Manhattan** (67 POI F&B)
   - **Bronx & Staten Island** (57 POI F&B: 55 di Bronx dan 2 di Staten Island)

2. **Penyeragaman Nama Restoran dan 54 Kategori F&B:**
   - Dataset publik Foursquare NYC hanya menyediakan `POI_id`, kode hash `venue_id`, koordinat, serta kategori asli `POI_catname` (**54 kategori F&B**, seperti *Coffee Shop, Food & Drink Shop, Deli / Bodega, American Restaurant, Cafe, Mexican Restaurant, Bakery, Burger Joint, Pizza Place, Sushi Restaurant*, dan seterusnya) tanpa menyertakan nama merek asli toko demi anonimisasi data.
   - Agar tampilan konsisten di seluruh kategori dan tidak ada dua lokasi berbeda yang memiliki nama kembar, seluruh **54 kategori F&B** dipetakan ke dalam kamus `CATEGORY_META` dengan pola penamaan seragam:
     `{Label Tempat Kategori} · {Wilayah} #{POI_id}`
     (contoh: `Roastery & Espresso Bar · Midtown #3862`, `Neighborhood Grill & Kitchen · Midtown #2375`). Kategori asli Foursquare tetap ditampilkan apa adanya pada badge kategori setiap item.

3. **Pemetaan Gambar Kuliner:**
   Karena dataset Foursquare tidak menyimpan foto tempat, bagian frontend memetakan 54 kategori F&B ke **12 kelompok foto ilustrasi makanan/minuman** berdasarkan kata kunci kategori (*coffee, bakery, sushi, burger/grill, diner, italian/european, pizza, mexican/latin, ramen/asian, salad/deli, dessert*, dan *default dining*).

---

### B. Sistem Akun: `Guest`, `Login` (User Dataset), dan `New Account`

Aplikasi membedakan perilaku tampilan berdasarkan status sesi pengguna:

1. **Mode `Guest` (Belum Login):**
   - Ketika pengguna pertama kali membuka web tanpa login, statusnya adalah **Guest**.
   - Karena Guest tidak memiliki riwayat kunjungan, **area hasil pada tab `For You` tampil kosong** (meminta pengguna untuk *Sign In* atau memasukkan *Custom Route* terlebih dahulu), **tab `Activity` kosong**, dan **tab `Saved` kosong**.
   - Jika Guest menekan tombol *Save* atau *Check-in Here* dari halaman *Explore*, sistem akan meminta pengguna untuk login terlebih dahulu agar data tidak tercampur.

2. **Login dengan User Dataset NYC (`POST /api/auth/login`):**
   - Pengguna dapat memilih salah satu dari 5 profil contoh dengan jarak jalan kaki dekat pada jendela login (**Daniel `#288`**, **Marcus `#280`**, **Chloe `#315`**, **Elena `#254`**, **Ryan `#521`**) atau mengetikkan `user_id` lainnya dari **189 user uji** di dataset NYC.
   - Setelah login, tab `For You` langsung memuat rekomendasi personal dari model Fine-Tuned LoRA dan tab `Activity` menampilkan jejak kunjungan terakhir user tersebut dari dataset.
   - Apabila pengguna menekan tombol **`Check-in Here`** pada salah satu tempat, pin lokasi pengguna (`You are here`) otomatis berpindah ke koordinat tempat yang baru dikunjungi tersebut, tempat itu masuk ke riwayat `Activity`, dan sistem menjalankan inferensi model **`Qwen2.5-0.5B-Instruct + LoRA` (`live_llm.py`)** dengan urutan kunjungan terbaru (mengecualikan lokasi tempat pengguna sedang berada serta menjaga radius jalan kaki <= 2,25 km / 30 menit) untuk memperbarui daftar rekomendasi berikutnya secara dinamis.

3. **Buat Akun Baru / `New Account` (`POST /api/auth/register`):**
   - Pengguna baru mendaftar dengan memasukkan nama (contoh: `Michael`) dan memilih wilayah favorit di NYC (*Midtown, SoHo & Lower, Upper Manhattan, Brooklyn, Queens*, atau *Bronx*). Data akun disimpan ke `backend/data/users.json` dengan ID seperti `guest_101`.
   - **Konsep Rekomendasi Akun Baru (*Cold-Start* ke Dinamis):**
     - Saat akun baru selesai dibuat, riwayat pada tab `Activity` masih kosong (0 check-in). Rekomendasi awal pada tab `For You` dihitung menggunakan mekanisme *cold-start* di sekitar titik pusat wilayah yang dipilih user berdasarkan kedekatan jarak, popularitas check-in, dan kesesuaian jam makan.
     - Begitu pengguna menekan tombol **`Check-in Here`** pada salah satu tempat makan (atau memasukkan **`Custom Route`**), kunjungan tersebut disimpan ke `backend/data/checkins.json` dan muncul di tab `Activity`. Pin lokasi `You are here` otomatis berpindah ke titik kunjungan terakhir tersebut, dan sistem beralih menjalankan inferensi model **`Qwen2.5-0.5B-Instruct + LoRA` (`live_llm.py`)** berdasarkan jejak kunjungan baru pengguna.

---

### C. Logika Tab `For You` dan 4 Filter Rekomendasi (`GET /api/users/{user_id}/feed`)

Setelah pengguna login, keempat tombol filter bekerja dengan perhitungan berikut:

1. **Filter `For You` (`mood = "all"`):**
   - **Untuk 189 User Uji Dataset NYC:** Model berjalan lebih dulu menghasilkan **Top-5 POI (`Qwen2.5-0.5B + LoRA`)** pada `out/recommendations.csv`, lalu backend hanya mengatur ulang urutan peringkat 1 sampai 5 di antara ke-5 kandidat tersebut berdasarkan jam perangkat pengguna (`hour`) tanpa mengeliminasi satu kandidat pun:
     - Pagi (`05.00 - 10.59`): mengutamakan *Coffee, Cafe, Bakery, Bagel, Breakfast, Donut*.
     - Siang (`11.00 - 14.59`): mengutamakan *Restaurant, Sushi, Ramen, Salad, Sandwich, Deli, Diner, Burger, Burrito, Taco*.
     - Sore (`15.00 - 17.59`): mengutamakan *Coffee, Cafe, Bakery, Dessert, Ice Cream, Tea, Snack, Cupcake*.
     - Malam (`18.00 - 04.59`): mengutamakan *Restaurant, Steakhouse, Pizza, Burger, BBQ, Ramen, Sushi, Diner*.
   - **Untuk Sesi Setelah Check-in Baru, Custom Route, Akun Baru (*Cold-Start*), atau Pindah Pin Peta:**
     - **Inferensi Live Model LoRA (Otomatis aktif jika `torch`, `transformers`, dan `peft` tersedia, serta user memiliki riwayat check-in / Custom Route):** Riwayat hingga 5 titik kunjungan terakhir user disusun menjadi prompt kalimat perjalanan dan dijalankan langsung melalui `Qwen2.5-0.5B-Instruct` + `out/lora_adapter` + `TRIE` (mengecualikan ID lokasi tempat user sedang berdiri serta memprioritaskan hasil dalam jangkauan jalan kaki <= 2,25 km / 30 menit).
     - **Perhitungan Skor *Cold-Start* dan Pindah Pin Manual (Saat akun baru masih 0 check-in, pin peta digeser manual, atau jika `ENABLE_LIVE_LLM = 0`):** Sistem menilai 565 POI F&B menggunakan rumus skor gabungan:

$$S = \max(0,\, 5.0 - d) + 0.45 \ln(1 + c) + b + a$$

     Keterangan variabel:
     - $d$ = jarak Haversine dari posisi user ke lokasi POI (dalam satuan km)
     - $c$ = total frekuensi check-in historis POI pada dataset NYC
     - $b$ = bonus kesesuaian kategori terhadap jam saat ini ($2.0$ hingga $2.5$ jika cocok, $0$ jika tidak)
     - $a$ = bonus afinitas kategori sebesar $1.2$ apabila kategori POI sama dengan salah satu dari 2 check-in terakhir user

2. **Filter `Coffee & Bakery` (`mood = "cafe"`):**
   - Menyaring kandidat rekomendasi yang termasuk kategori kafe dan roti (*cafe, coffee, bakery, dessert, donut, bagel, ice cream, tea, cupcake, candy*).
   - Apabila kandidat dari hasil model kurang dari 5 tempat, sisa slot dilengkapi dari katalog 565 POI F&B khusus kategori kafe/bakery menggunakan skor:

$$S_{\text{fill}} = \max(0,\, 6.0 - d) + 0.40 \ln(1 + c)$$

3. **Filter `Full Meal` (`mood = "heavy"`):**
   - Menggunakan mekanisme pengisian yang sama seperti `Coffee & Bakery`, tetapi khusus menyaring kategori makanan berat (*restaurant, burger, ramen, sushi, bbq, pizza, diner, steakhouse, noodle, taco, burrito, wings, fried chicken, deli, sandwich, falafel, hot dog*).

4. **Filter `Nearest` (`mood = "nearby"`):**
   - Mengurutkan seluruh 565 POI F&B murni berdasarkan jarak permukaan bumi (**Haversine**) paling dekat dari posisi user (apabila jarak sama, diurutkan dari nilai $c$ tertinggi), lalu mengambil 5 tempat terdekat.
   - Estimasi waktu jalan kaki ($t_{\text{walk}}$, dalam menit) dihitung menggunakan kecepatan jalan rata-rata $4.5\text{ km/jam}$ ($0.075\text{ km/menit}$):

$$t_{\text{walk}} = \max\left(2,\, \min\left(45,\, \text{round}\left(\frac{d}{0.075}\right)\right)\right)$$

---

### D. Logika Peta Interaktif

- **Klik Peta untuk Pindah Titik Lokasi (`You are here`):** Mengklik titik mana pun pada peta NYC memindahkan pin hijau `You are here` ke koordinat tersebut, lalu memperbarui informasi wilayah, jarak jalan kaki, serta 5 rekomendasi di sekitar titik baru tersebut (apabila sudah login).
- **Tombol `Center on Me`:** Mengarahkan ulang tampilan kamera peta (`map.flyTo`) kembali tepat ke pin lokasi user aktif.
- **Hover Item dan Klik Pin:** Mengarahkan kursor ke salah satu item daftar mengubah warna pin nomor terkait di peta menjadi hijau serta memunculkan info nama tempat dan estimasi waktu jalan kaki.
- **Fitur `Custom Route` (`POST /api/recommend/custom` dan `GET /api/pois/search`):**
  Memungkinkan pengguna memasukkan urutan perjalanan kustom hingga 6 titik berurutan (misalnya dari stasiun kereta, kantor, lalu taman, atau mencari lokasi spesifik berdasarkan `#POI_id` di wilayah NYC pilihan). Sistem memetakan setiap titik ke `POI_id` dan koordinat asli di dataset NYC, menggambar garis rute perjalanan hingga titik lokasi terakhir `You are here` di peta, menyimpannya sebagai rangkaian check-in berurutan ke tab `Activity` (jika sedang login), lalu menjalankan model **`Qwen2.5-0.5B-Instruct + LoRA`** secara *live* untuk merekomendasikan 5 tempat makan/minum berikutnya di sekitar titik terakhir tersebut.

---

### E. Logika Tab `Explore`, `Saved`, dan `Activity`

- **Tab `Explore` (`GET /api/explore`):**
  - Menyediakan pencarian kata kunci (mencocokkan nama tempat, kategori, atau wilayah) serta filter 6 wilayah (*All NYC, Midtown, SoHo & Lower, Upper Manhattan, Brooklyn, Queens*, dan *Bronx*).
  - **Aturan Pengurutan dan Jumlah Tampilan:** Daftar tempat diurutkan berdasarkan **popularitas jumlah check-in terbanyak** (`checkins` tertinggi ke terendah), dan jika jumlah check-in sama diurutkan dari waktu jalan kaki terdekat. Untuk menjaga performa tampilan, halaman menampilkan **24 tempat pertama** terlebih dahulu disertai indikator jumlah total (misal `Showing 24 of 565 places`) dan tombol **`Load More Places`** yang memuat 24 tempat berikutnya setiap kali diklik hingga seluruh 565 POI F&B dapat ditampilkan.
- **Tab `Saved` (`GET /api/wishlist/{user_id}`):** Menampilkan daftar tempat yang disimpan oleh akun yang sedang login beserta tautan koordinat langsung ke Google Maps.
- **Tab `Activity` (`GET /api/users/{user_id}/activity`):** Menggabungkan jejak kunjungan terakhir user dari dataset NYC (untuk user dataset) dengan riwayat check-in baru dari web (`backend/data/checkins.json`), diurutkan dari waktu terbaru.

---

## 5. Contoh Alur Kerja Model (Studi Kasus `User #288`)

1. **Konteks Perjalanan Input (`User #288` di Midtown Manhattan):**
   Riwayat 4 kunjungan terakhir `User #288` (*Train Station -> Office -> Train Station -> Mexican Restaurant*) digabungkan dengan konteks historis (70% riwayat lampau `User #288` dan 30% trajectory mirip hasil pencarian Llama-2), lalu diakhiri pertanyaan target pada pukul `07:40:35`:
   > `... Given the data, at 2012-12-14 07:40:35, which food and beverage place POI id will user 288 visit next? <answer>: At 2012-12-14 07:40:35, user 288 will visit POI id`
2. **Proses Trie-Constrained Beam Search (`num_beams = 5`):**
   Model `Qwen2.5-0.5B + LoRA` membangkitkan token angka yang dibatasi oleh `Prefix TRIE` (hanya jalur ID F&B valid berakhiran titik `.` + `<EOS>`), menghasilkan 5 kandidat teratas:
   `" 2375."`, `" 3862."`, `" 1191."`, `" 3379."`, `" 1193."`.
3. **Output dan Pemetaan pada Aplikasi Web:**
   - **Ground Truth (Kunjungan Asli pada Dataset Uji):** `POI 2375 (American Restaurant)`
   - **Top-5 Prediksi Model Fine-Tuned:**
     1. **`POI 2375` : American Restaurant** *(Tepat di Peringkat #1 -> `Acc@1 = 1`, `Acc@5 = 1`, `MRR = 1.0`)*
     2. `POI 3862` : Coffee Shop
     3. `POI 1191` : Mexican Restaurant
     4. `POI 3379` : Ice Cream Shop
     5. `POI 1193` : Coffee Shop
   - Kelima ID tersebut kemudian dipetakan oleh backend ke koordinat `latitude` dan `longitude` aslinya di Midtown Manhattan untuk disajikan pada daftar rekomendasi `For You` (dengan penyesuaian prioritas jam akses pengguna) serta titik bernomor pada peta interaktif NYC.
