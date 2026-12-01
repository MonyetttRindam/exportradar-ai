# ExportRadar AI — Dokumen Rencana Kerja & Handoff Sesi Baru

Dokumen ini dirancang sebagai **brief lengkap (*self-contained*)** agar kamu bisa langsung melanjutkan pengembangan **ExportRadar AI** di sesi chat baru tanpa perlu menjelaskan ulang sejarah audit, bug yang sudah ditemukan, maupun arahan dosen.

---

## 1. Konteks Proyek & Preferensi Kerja

- **Nama Proyek:** ExportRadar AI — *Sistem Prediksi Nilai Ekspor dan Identifikasi Peluang Pasar Berbasis Machine Learning* (Cyan Academic Competition — Machine Learning Solution Challenge 2026, EDM Lab Telkom University).
- **Tujuan Akhir (Standar "Solusi ML Bisa Diterapkan"):**
  1. **Model 1 — Forecasting Nilai Ekspor (`i, k, t → t+1`):** Memprediksi nilai ekspor tahun berikutnya per `(negara eksportir, produk HS6)` dengan validasi **Expanding Window** lintas tahun (arahan dosen), mengalahkan Naive Baseline di skala `log1p` **maupun** skala USD asli (`WAPE USD`), lalu menghasilkan proyeksi `2025` + penjelasan SHAP.
  2. **Model 2 — Bilateral Market Opportunity Radar (`i → j, k`):** Memprediksi nilai perdagangan bilateral wajar (*Gravity / Trade Potential*) dan menghitung **Export Opportunity Score (0–100)** untuk merekomendasikan **negara tujuan ekspor (`j`)** yang paling potensial dimasuki atau diekspansi (showcase utama: **Indonesia**).
  3. **Notebook yang Mudah Dibaca Juri & Siap Produksi:** Setiap tahap ditulis terstruktur (*Pertanyaan → Masalah → Metode & Alasan → Kode Inti → Penjelasan Output*) dan menghasilkan artefak model + fungsi inferensi siap pakai untuk API/Dashboard.

---

## 2. Environment Lokal, Hardware & File Referensi

- **Target Eksekusi:** **Lokal di Windows 11** (bukan Kaggle), dengan dataset sudah diunduh di komputer lokal.
- **Python Virtual Environment:** `D:\Coding Vscode\myenv` (`D:\Coding Vscode\myenv\Scripts\python.exe`).
  - *Catatan dependensi:* `kaggle` CLI `2.2.5` sudah terinstal di env ini, namun sebelumnya **`pyarrow` belum terinstal**. Di Tahap 0, sesi baru wajib cek & pastikan library inti tersedia di `D:\Coding Vscode\myenv` (`duckdb`, `pyarrow`, `pandas`, `numpy`, `scikit-learn`, `catboost`, `xgboost`, `lightgbm`, `shap`, `matplotlib`, `seaborn`).
- **Spesifikasi Hardware Lokal:** RAM **16 GB**, GPU **NVIDIA RTX 3050 Laptop (VRAM 4 GB)**, SSD drive C & D.
- **Akses Kaggle (Opsional / Jika Ingin Sync):** `D:\Coding Vscode\myenv\Scripts\kaggle.exe` + kredensial `C:\Users\ABIL KHOIRI\.kaggle\kaggle.json`, target notebook `slashss/notebook90d221d4c9`.
- **Referensi File dari Sesi Ini:**
  - Notebook asli tim: [exportradar-ai-final-proposal.ipynb](file:///C:/Users/ABIL%20KHOIRI/.gemini/antigravity/brain/485e8463-561c-4c06-9d6d-c15925c9236d/.user_uploaded/media_1795608220453_006069c6.ipynb)
  - Notebook perbaikan V4: [notebook90d221d4c9.ipynb](file:///C:/Users/ABIL%20KHOIRI/.gemini/antigravity/brain/485e8463-561c-4c06-9d6d-c15925c9236d/scratch/kaggle_nb/notebook90d221d4c9.ipynb)
  - Hasil V4: [final_model_leaderboard.csv](file:///C:/Users/ABIL%20KHOIRI/.gemini/antigravity/brain/485e8463-561c-4c06-9d6d-c15925c9236d/scratch/kaggle_out_v4/ml_models/final_model_leaderboard.csv), [bilateral_gravity_eval.json](file:///C:/Users/ABIL%20KHOIRI/.gemini/antigravity/brain/485e8463-561c-4c06-9d6d-c15925c9236d/scratch/kaggle_out_v4/market_radar/bilateral_gravity_eval.json), [indonesia_top15_opportunities.csv](file:///C:/Users/ABIL%20KHOIRI/.gemini/antigravity/brain/485e8463-561c-4c06-9d6d-c15925c9236d/scratch/kaggle_out_v4/market_radar/indonesia_top15_opportunities.csv)

> [!WARNING]
> **Peringatan Teknis Eksekusi Lokal (RAM 16 GB & RTX 3050 4 GB VRAM):**
> 1. **Ganti seluruh path hardcoded `/kaggle/input` & `/kaggle/working`** menjadi variabel konfigurasi di awal (`INPUT_DIR`, `WORK_DIR`), idealnya arahkan `WORK_DIR` dan `duckdb_temp` ke **Drive D** agar Drive C tidak penuh oleh file Parquet & spill disk.
> 2. **Manajemen Memori DuckDB & Pandas:** Gunakan DuckDB (`SET memory_limit = '6GB'`, `SET temp_directory = ...`) dan proses file BACI **per tahun** agar tidak melebihi RAM 16 GB (7 tahun BACI ≈ 70–80 juta baris bilateral).
> 3. **Batas VRAM 4 GB (RTX 3050):** CatBoost/XGBoost GPU pada data panel besar bisa kehabisan VRAM 4 GB jika *depth* tinggi + 5.600 kategori. Pasang fallback otomatis ke CPU atau batasi parameter (`max_ctr_complexity=1` di CatBoost, `max_cat_threshold=32` + `max_bin=256` di XGBoost, `max_cat_group=32` di LightGBM) dan cetak log progres (`flush=True`) di tiap fold.

---

## 3. Ringkasan Audit Notebook Asli & Benchmark Sebelumnya

### Bug Fatal Notebook Asli (Wajib Dihindari)
1. **Salah hapus fitur utama (`A.13.1`):** `log1p_trade_usd`, `log1p_qty_ton`, `importer_count`, `has_quantity_ton` dimasukkan ke `leakage_unsafe_cols` padahal targetnya tahun `t+1`. Ini penyebab skor asli mentok di `R² = 0.6788`.
2. **Fitur `lag1/lag2` 100% `NaN`:** Karena dataset asli mulai `2022`, semua fitur lag bernilai `NaN` saat training (`0.00%` importance). **Keputusan final (arahan dosen): tidak perlu pakai `lag1/lag2`**, gunakan fitur kondisi tahun `t` + validasi **Expanding Window**.
3. **Lompatan tahun tidak dicek (`A.11.3`):** `shift(-1)` tanpa cek `next_year == year + 1` menimbulkan `20.881` lompatan palsu (`2022 → 2024`).
4. **CV salah dimensi & validation leakage (`A.14`):** `TimeSeriesSplit` pada tabel yang di-sort `exporter_code` justru membelah kode negara (membuat OOF R² anjlok ke `0.0026` / `-0.0074`), lalu `val_2023` bocor ke *early stopping* dan *blending*.
5. **Tidak ada Naive Baseline & metrik USD (`A.15`), serta hilangnya negara pembeli `j` (`A.11.3`).**

### Benchmark Hasil V4 (`2022–2024`, Patokan Minimum untuk Dikalahkan)

| Model | R² (`log1p`) | RMSE (`log1p`) | MAE (`log1p`) | WAPE USD (%) | MdAPE USD (%) |
|---|---:|---:|---:|---:|---:|
| **CatBoost (Delta + Smearing)** | **0.8265** | **1.6934** | **1.0842** | 26.02% | 72.64% |
| **LightGBM (Delta + Smearing)** | 0.8254 | 1.6988 | 1.0845 | **24.90%** | 73.00% |
| **XGBoost (Delta + Smearing)** | 0.8241 | 1.7052 | 1.0864 | 26.32% | 73.08% |
| **Naive Baseline (`y_t`)** | 0.7886 | 1.8690 | 1.1267 | **18.40%** | **51.96%** |
| **Model 2 — Gravity LightGBM (1M rows)** | **0.5943** | 2.1611 | — | — | — |

**Dua target perbaikan utama dari benchmark V4:**
- **Model 1:** Menurunkan **WAPE USD** agar mengalahkan Naive (`< 18.40%`) sekaligus menjaga `MdAPE` rendah dan `R² > 0.83` (dengan eksperimen **`sample_weight` berbasis nilai perdagangan** dibanding *smearing* global yang mengerek `MdAPE` ke `72%`).
- **Model 2:** Mengangkat **Gravity `Val R²`** jauh di atas `0.5943` dengan menambahkan fitur **kedekatan dagang historis `i → j`** (total ekspor bilateral `i → j` lintas semua produk + jumlah ragam HS6 yang dikirim `i → j`) serta data **GeoDist / GDP** jika tersedia.

---

## 4. Rencana Implementasi Lengkap (Step-by-Step)

```mermaid
flowchart TD
    S0["Tahap 0: Audit Dataset Baru (Tahun, Revisi HS17/HS22, Data Eksternal)"] --> S1["Tahap 1: Cleaning & Group-based Log-IQR Outlier Validation per Tahun"]
    S1 --> S2["Tahap 2: Causal Imputation per Tahun (t pakai <= t-1) -> Merge Master Parquet"]
    S2 --> S3["Tahap 3: Panel Feature Engineering (i, k, t) + Continuity Guard + Market Exit Flag"]
    S3 --> S4["Tahap 4: Model 1 Expanding Window Forecasting (CatBoost, LightGBM, XGBoost vs Naive)"]
    S2 --> S5["Tahap 5: Model 2 Bilateral Gravity + Export Opportunity Score (i -> j, k)"]
    S4 --> S6["Tahap 6: Refit Final (-> Prediksi 2025) + SHAP + Paket Artefak Produksi"]
    S5 --> S6
```

### Tahap 0 — Pemeriksaan Dataset Lokal & Environment (`D:\Coding Vscode\myenv`)
1. Periksa lokasi & daftar file dataset lokal yang sudah didownload user.
2. Cek dependensi di `D:\Coding Vscode\myenv\Scripts\python.exe` (`duckdb`, `pyarrow`, `catboost`, `xgboost`, `lightgbm`, `shap`, `scikit-learn`) dan laporkan jika ada package yang perlu diinstal (mis. `pyarrow`).
3. Verifikasi isi dataset:
   - Rentang tahun (`YEARS`, mis. `2017–2024` atau `2018–2024`).
   - Konsistensi revisi HS: pastikan seluruh tahun memakai satu revisi yang seragam (mis. semua **`BACI_HS17`** atau hasil mapping seragam). Jangan mencampur HS17 mentah dan HS22 mentah tanpa tabel konversi.
   - Ketersediaan tabel referensi (`country_codes`, `product_codes`) dan data pendukung (`CEPII GeoDist`, `World Bank GDP` — jika belum ada, tetap lanjut dengan fitur *proxy* kedekatan dagang bilateral dari BACI).
4. Tentukan folder kerja `WORK_DIR` di Drive D agar aman untuk ruang disk Parquet & spill DuckDB.

### Tahap 1 — Data Understanding & Selective Outlier Cleaning per Tahun
- Pertahankan prinsip kuat dari **A.1–A.6**, tetapi **diringkas agar tidak bertele-tele**:
  - Audit missing value `v` & `q` per tahun (ringkas dalam 1 tabel + 1 grafik).
  - Deteksi outlier per tahun menggunakan **Group-based Log-IQR** + validasi **Unit Value (`v / q`)** agar transaksi ekonomi sah bernilai miliaran USD tidak terhapus.
  - Simpan hasil bersih terpisah per tahun (`BACI_{year}_cleaned.parquet`).

### Tahap 2 — Causal Imputation per Tahun Sebelum Merge (Wajib Kausal)
- Pertahankan arsitektur anti-leakage dari **A.7–A.9**:
  - **Aturan referensi kausal:**
    - Tahun pertama (`y_0`): referensi `[y_0]`.
    - Tahun `y_t` (`t >= 1`): referensi hanya dari tahun-tahun sebelumnya (`[y_{t-k}, ..., y_{t-1}]`, misalnya 2–3 tahun sebelumnya agar sampel tetap muat di RAM dan adaptif terhadap inflasi/harga terbaru).
  - **Perbandingan metode:** Evaluasi `XGBoost` vs `Unit Value` menggunakan ***Pattern-aware Masking*** pada metrik `mae_log10` **dan** `wape_pct` tonase. *(Catat: di notebook awal, `Unit Value` punya WAPE tonase `47.88%` vs XGBoost `69.87%` dengan bias `-37.85%`. Pertimbangkan hybrid/evaluasi dampak kedua metode agar bias agregat terkendali.)*
  - Pertahankan *structural missing* (mis. HS `271600` listrik) tetap `NaN` dan simpan `q_imputed_flag` + `q_needs_review`.
  - Setelah seluruh tahun terimputasi dan lolos validasi skema (primary key `(t, i, j, k)` unik, `v > 0`, kode negara/produk cocok), gabungkan ke **Master Dataset** berpartisi `year=YYYY/part-000.parquet`.

### Tahap 3 — Feature Engineering Panel Model 1 `(i, k, t)`
- Agregasi per tahun menggunakan **DuckDB** (`WHERE trade_value_usd > 0 GROUP BY i, k`).
- **Fitur tahun berjalan `t` (100% terisi, tanpa `lag1/lag2`):**
  - Identitas kategorikal: `exporter_code`, `product_code`, `hs2`.
  - Skala & harga: `log1p_trade_usd`, `log1p_qty_ton`, `has_quantity_ton`, `log1p_unit_value`.
  - Struktur & konsentrasi pasar: `importer_count`, `log1p_avg_trade_per_importer`, `top_importer_share`, `importer_hhi`.
  - Skala global & daya saing: `log1p_prod_global_trade`, `log1p_exp_global_trade`, `prod_market_share_pct`, `exporter_portfolio_share_pct`, `log1p_rca_index` (Balassa RCA).
  - Kualitas data: `imputed_share`, `review_share`.
- **Target & Guard:**
  - `target_log1p_trade_next` dan `target_trade_usd_next` hanya diisi jika **`next_year == year + 1`** (*Continuity Guard*).
  - **Two-Stage / Hurdle (Opsional tapi Direkomendasikan):** Buat kolom biner `is_active_next_year` (`1` jika muncul di `t+1`, `0` jika berhenti ekspor pada `year < max(YEARS)`) untuk melatih model klasifikasi *survival / market exit* pendamping agar tidak kena *survivorship bias*.

### Tahap 4 — Model 1: Expanding Window Forecasting (Arahan Dosen)
- **Skema Expanding Window** (otomatis mengikuti `YEARS`; contoh untuk `2018–2024`):
  - **Fold 1:** Train `2018→2019`, `2019→2020` | Uji **`2020 → 2021`** (Target `2021`)
  - **Fold 2:** Train `2018→2019` s.d. `2020→2021` | Uji **`2021 → 2022`** (Target `2022`)
  - **Fold 3:** Train `2018→2019` s.d. `2021→2022` | Uji **`2022 → 2023`** (Target `2023`)
  - **Fold 4:** Train `2018→2019` s.d. `2022→2023` | Uji **`2023 → 2024`** (Target `2024`)
- **Strategi Modeling & Pencegahan Leakage:**
  - **Target:** Prediksi pertumbuhan tahunan `delta = target_log1p_trade_next - log1p_trade_usd`, lalu rekonstruksi `pred_log = log1p_trade_usd + pred_delta`.
  - **Perbaikan WAPE USD:** Bandingkan model **tanpa weight** vs **`sample_weight`** berbasis skala ekspor (mis. `weight = np.clip(log1p_trade_usd / mean, ...)` atau `np.power(total_trade_usd, 0.25)`), serta konversi `expm1(pred_log)` langsung vs *calibrated smearing* (pastikan tidak merusak `MdAPE`).
  - **Sterilisasi Data Uji:** Tahun uji tiap fold **dilarang masuk `eval_set`**. Jika butuh *early stopping*, sisihkan 15% atau tahun paling akhir dari *train fold* sebagai *internal validation*, lalu refit pada 100% *train fold* untuk memprediksi tahun uji.
  - **Model yang Dibandingkan:** `Naive Baseline (y_t)`, `CatBoost`, `LightGBM`, `XGBoost` (dengan *domain interactions* & `enable_categorical=True`).
- **Evaluasi Wajib per Fold & Ringkasan Lintas Tahun:**
  - Metrik tiap fold: `R² (log1p)`, `RMSE (log1p)`, `MAE (log1p)`, **`WAPE USD (%)`**, **`MdAPE USD (%)`**.
  - Grafik garis/batang tren error per tahun (`2021` s.d. `2024`) membandingkan model ML vs Naive Baseline untuk membuktikan **error kecil dan stabil antar-tahun**.
- **Refit Final & Interpretasi:**
  - Latih ulang model pemenang menggunakan **seluruh data berlabel (`min_year` s.d. `2023→2024`)**.
  - Prediksi nilai ekspor **`2025`** memakai fitur tahun `2024`.
  - Hitung **SHAP summary & local explanation** untuk menjelaskan faktor pendorong utama.

### Tahap 5 — Model 2: Bilateral Market Opportunity Radar (`i → j, k`)
- **Fitur Bilateral yang Diperkuat (mengatasi `R² = 0.5943` di V4):**
  - Profil eksportir `i` & produk `k`: `log1p_exp_total`, `log1p_exp_prod`, `exp_prod_reach`.
  - Profil importir `j` & produk `k`: `log1p_imp_total`, `log1p_imp_prod`, `supplier_count`, `supplier_hhi`, `imp_cagr_multi_year`.
  - **Fitur Kedekatan Dagang Bilateral `i → j` (bisa langsung dari BACI!):**
    - `log1p_bilateral_all_prod_prev`: total ekspor `i → j` lintas seluruh produk di tahun `t-1` (memakai `t-1` agar bebas leakage!).
    - `bilateral_hs6_breadth_prev`: jumlah jenis produk HS6 berbeda yang sudah dikirim `i → j` di tahun `t-1`.
    - `bilateral_hs2_trade_prev`: total ekspor `i → j` pada sektor `hs2` yang sama di tahun `t-1`.
  - **Fitur Eksternal (jika tersedia):** jarak geografis, batas darat, kesamaan bahasa (`GeoDist`), GDP importir/eksportir.
- **Validasi Temporal yang Bersih:**
  - Latih model Gravity (LightGBM / CatBoost) pada sampel transaksi bilateral tahun `<= 2023`, lalu evaluasi pada transaksi bilateral **`2024`** (`Out-of-Time Val R²` & `RMSE`).
- **Scoring & Fungsi Rekomendasi:**
  - Hitung `untapped_gap_usd = max(0, expected_trade_usd - actual_trade_usd)`.
  - Hitung **Export Opportunity Score (0–100)**: kombinasi `untapped_gap_usd` (40%), pertumbuhan impor tujuan yang di-*winsorize* (25%), ukuran pasar impor tujuan (20%), dan ruang kompetisi `1 - supplier_hhi` (15%).
  - Buat fungsi `recommend_export_markets(exporter_name, hs6_filter=None, top_n=15)` dan tampilkan **Top 15 Peluang Ekspor Indonesia** (pastikan filter anomali lonjakan persentase ekstrem di-*cap* / pakai CAGR agar tampilan bersih).

### Tahap 6 — Standar Penulisan Notebook & Artefak Produksi
- **Struktur Narasi Wajib di Setiap Bagian Notebook:**
  1. **Pertanyaan:** Apa yang ingin dijawab tahap ini?
  2. **Masalah:** Kendala/risiko data atau metode yang harus ditangani.
  3. **Metode & Alasan:** Solusi yang dipilih dan *kenapa* (1–2 kalimat tegas).
  4. **Kode Inti:** Bersih & ringkas (fungsi utilitas/plot ditaruh di 1 cell helper).
  5. **Penjelasan Output:** Ringkasan angka utama + implikasi ke tahap berikutnya.
- **Artefak Siap Deployment (`<WORK_DIR>/exportradar_artifacts/`):**
  - Model final Model 1 (`.cbm` / `.txt` / `.json`) & Model 2 (`.txt`).
  - Tabel prediksi ekspor `2025` (`forecast_2025.parquet`).
  - Tabel rekomendasi peluang pasar (`indonesia_opportunities.parquet` & `indonesia_top15.csv`).
  - `manifest.json` (versi data, daftar fitur, metrik Expanding Window, tanggal training).
  - 1 modul inferensi Python siap pakai untuk dihubungkan ke FastAPI / Streamlit / Next.js.

---

## 5. Prompt Siap Copy-Paste untuk Sesi Chat Baru

Salin teks di bawah ini ke sesi chat baru (tinggal lengkapi path folder dataset lokal kamu):

```text
Kita akan melanjutkan proyek ExportRadar AI secara LOKAL berdasarkan rencana lengkap di file:
C:/Users/ABIL KHOIRI/.gemini/antigravity/brain/485e8463-561c-4c06-9d6d-c15925c9236d/exportradar_handoff_plan.md

Tolong baca file handoff tersebut terlebih dahulu.
- Lokasi folder dataset lokal saya: [ISI PATH FOLDER DATASET LOKAL DI SINI]
- Python venv yang dipakai: D:\Coding Vscode\myenv

Langkah pertama: cek isi file dataset lokal saya (tahun apa saja, revisi HS17/HS22, kolomnya) sekaligus cek library yang terinstal di D:\Coding Vscode\myenv, lalu konfirmasi ke saya sebelum mulai eksekusi Tahap 1–6.
```
