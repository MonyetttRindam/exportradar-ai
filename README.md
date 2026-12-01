# ExportRadar AI — Sistem Prediksi Nilai Ekspor & Identifikasi Peluang Pasar Berbasis Machine Learning

**ExportRadar AI** adalah platform *Trade Intelligence* full-stack yang dibangun dari **89,2 juta transaksi perdagangan bilateral global (2017–2024)** untuk memprediksi nilai ekspor tahun berikutnya, mendeteksi dini risiko *market exit* (Two-Stage Hurdle), dan mengidentifikasi peluang ekspansi maupun *new market entry* melalui **Spatial Structural Gravity Model**.

---

## Ringkasan Performa Model (Terverifikasi)

| Modul | Metode & Fitur Utama | Validasi | Metrik Utama |
|---|---|---|---|
| **Model 1A — Forecasting** | Ensemble **LightGBM + CatBoost + XGBoost** · *Macro-Demeaned Huber Delta* + *Bayesian Scale-Adaptive Shrinkage* + World Bank WDI (0 fitur lag-eksplisit) | 5-Fold Expanding Window (`2020–2024`, 4,49 juta baris panel) | Mean **R² = 0.8411 ± 0.0069**, **WAPE USD 2024 = 17.83%** *(unggul dari Naive `18.00%` di 4/5 fold)*, **MdAPE USD 2024 = 51.20%** |
| **Model 1B — Market Exit Survival** | LightGBM Classifier (`is_active_next_year`) | 5-Fold Expanding Window | Mean **ROC-AUC = 0.9290**, Mean **Brier = 0.0681** |
| **Model 2 — Market Opportunity Radar** | **Spatial Structural Gravity** (`55% LGB + 45% XGB`) + CEPII Gravity (`distw`, `fta_wto`, bahasa/koloni/batas) + Spatial Neighbor Graph (`≤ 2.000 km`) + HS4 Leave-Product-Out Corridor + WDI | Out-of-Time Strict (`Train 2021–2023 → Test 2024`, 500k pasang bilateral, 0 leakage) | **OOT 2024 R² = 0.6301** *(+0.0526 vs Baseline `0.5775`)*, **RMSE = 2.0638** |

### Hasil Kunci Showcase Indonesia
- **Realisasi Ekspor 2024:** `$296.88B` (4.830 kode HS6 ke 216 negara tujuan).
- **Proyeksi 2025 (Risk-Adjusted):** `$291.88B` (*Conditional* `$292.05B`).
- **Kandidat Peluang Pasar Strategis (`RCA ≥ 1.0`, konsisten 3 tahun, non-bullion):** **11.667 koridor** (**3.445 koridor UMKM/non-tambang** seperti kopi `090111`/`210111`/`210112`, alas kaki, garmen, kakao, perikanan, furnitur, perhiasan) dengan potensi *untapped gap* Top-100 sebesar **`$1.42B`**.

---

## Fitur Aplikasi Web

1. **Dual Persona Switcher:**
   - **Mode UMKM & Eksportir:** kurasi 921 komoditas non-tambang & 3.445 peluang strategis.
   - **Mode Analis Kebijakan / Makro:** eksplorasi penuh 226 negara eksportir, seluruh 4.830 HS6 Indonesia, dan 24.349 koridor bilateral.
2. **Peta Dunia Interaktif (Natural Earth Vector):** aliran koridor ekspor beranimasi (GPU-cached 60 FPS) dari Indonesia ke negara dengan *untapped gap* tertinggi; klik negara langsung menyaring daftar produk.
3. **Forecast & Market Exit Inspector:** pencarian instan (mendukung alias Bahasa Indonesia seperti `kopi`, `sepatu`, `kakao`, `batubara`), grafik historis 2017–2024, *Survival Gauge*, dan SHAP Global Drivers.
4. **Opportunity Radar & CSV Export:** matriks kuadran (*Untapped Gap vs CAGR Impor 3 Tahun*), filter `Expansion / New Entry / Strategic / UMKM / FTA Aktif`, serta unduh CSV real.
5. **Live ML What-If Simulator:** simulasi kebijakan real-time (~20–30 ms) yang memanggil langsung **4 model ML terlatih (`LightGBM + CatBoost + XGBoost + Survival`)** pada vektor fitur 2024.

---

## Struktur Repositori

```text
exportradar-web/
├── frontend/               # React 19 + Vite + Tailwind CSS v4 + Framer Motion + Recharts + d3-geo
├── backend/
│   ├── main.py             # FastAPI + DuckDB query engine (portabel lokal & Vercel Linux)
│   ├── ml_service.py       # Lazy-loaded 4-Model Ensemble (JSON category maps, zero pickle ABI)
│   ├── requirements.txt    # CPU-optimized Python deps (xgboost-cpu 5.8 MB di Linux)
│   └── data/               # Parquet & model final siap produksi (~120 MB total)
├── notebooks/
│   ├── ExportRadar_AI_Final_2017_2024.ipynb   # Notebook self-contained hasil eksekusi penuh
│   ├── build_notebook.py                      # Generator pipeline end-to-end (Stages 0–6)
│   └── run_notebook.py
├── docs/
│   ├── figures/            # Grafik evaluasi EDA, 5-Fold CV, SHAP, dan Gravity OOT
│   └── metrics/            # Ringkasan metrik validasi & Top-15 peluang Indonesia (.csv)
└── vercel.json             # Konfigurasi Vercel Services (Frontend Vite + Backend FastAPI)
```

---

## Visualisasi Evaluasi Model

| Stabilitas 5-Fold CV (Model 1) | Benchmark Spatial Gravity OOT 2024 (Model 2) |
|---|---|
| ![Model 1 CV](docs/figures/stage4_expanding_window_stability.png) | ![Model 2 Gravity](docs/figures/stage5_gravity_oot_eval.png) |

---

## Cara Menjalankan di Lokal

### 1. Backend FastAPI
```bash
cd backend
pip install -r requirements.txt
pip install uvicorn
uvicorn main:app --host 127.0.0.1 --port 8000
```

### 2. Frontend React (Dev / Build)
```bash
cd frontend
npm install
npm run build   # hasil dist/ otomatis dilayani di http://127.0.0.1:8000
# atau untuk mode dev terpisah:
npm run dev     # http://localhost:5173 (proxy /api -> :8000)
```

---

## Cara Deploy ke Vercel (Full-Stack 1 Project)

Proyek ini sudah dikonfigurasi dengan **Vercel Services** (`vercel.json`) untuk menjalankan Frontend Vite dan Backend Python FastAPI (Fluid Compute, Python 3.12, 2 GB RAM) dalam satu deployment:

1. Push repositori ini ke GitHub.
2. Buka **Vercel Dashboard → Add New Project → Import Git Repository**.
3. Biarkan **Root Directory** di root repositori (Vercel otomatis mendeteksi `vercel.json`).
4. Klik **Deploy**. *(Jika pada akun lama muncul batas 250/500 MB, tambahkan env `VERCEL_SUPPORT_LARGE_FUNCTIONS=1` lalu Redeploy.)*

---

## Sumber Data
- **CEPII BACI HS17 (`V202601`, 2017–2024):** Gaulier & Zignago (2010), *BACI: International Trade Database at the Product-Level*.
- **CEPII Gravity (`V202211`):** Conte, Cotterlaz & Mayer (2022), *The CEPII Gravity Database*.
- **World Bank WDI (2015–2024):** GDP, pertumbuhan GDP, GDP per kapita, dan populasi via World Bank Open API.
