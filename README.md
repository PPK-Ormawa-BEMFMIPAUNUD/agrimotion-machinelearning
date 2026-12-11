<div align="center">

# 🌾 AgriMotion Machine Learning Service
### Decision Support System (DSS) Fertigasi Presisi & Early Warning System (EWS) Hama Ulat

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110.0-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4.1-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Uvicorn](https://img.shields.io/badge/Uvicorn-0.28.0-499848?style=for-the-badge&logo=gunicorn&logoColor=white)](https://www.uvicorn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-2.2.1-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![PPK Ormawa](https://img.shields.io/badge/PPK%20Ormawa-BEM%20FMIPA%20UNUD-1E88E5?style=for-the-badge)](https://github.com/PPK-Ormawa-BEMFMIPAUNUD/agrimotion-machinelearning)

**AgriMotion Machine Learning (`agrimotion-machinelearning`)** adalah layanan *microservice* berbasis **FastAPI** yang menyediakan kapabilitas kecerdasan buatan untuk ekosistem pertanian pintar (*smart farming*) **AgriMotion**. Layanan ini menggabungkan dua model *Machine Learning* utama yang dilatih dari data telemetri sensor IoT lapangan dan aturan agronomi tervalidasi: rekomendasi dosis pupuk fertigasi presisi (**DSS**) serta sistem peringatan dini risiko serangan hama ulat (**EWS**).

</div>

---

## :ledger: Index

- [About](#beginner-about)
  - [Komoditas & Pemetaan Demplot](#komoditas--pemetaan-demplot)
  - [Arsitektur & Alur Kerja End-to-End](#arsitektur--alur-kerja-end-to-end)
  - [Alur Proses DSS (Rekomendasi Dosis Pupuk)](#alur-proses-dss-rekomendasi-dosis-pupuk)
  - [Alur Proses EWS (Peringatan Dini Hama Ulat)](#alur-proses-ews-peringatan-dini-hama-ulat)
  - [Teknologi & Pustaka yang Digunakan](#teknologi--pustaka-yang-digunakan)
- [Usage](#zap-usage)
  - [Installation](#electric_plug-installation)
  - [Commands](#package-commands)
  - [API Reference](#api-reference)
- [Development](#wrench-development)
  - [Pre-Requisites](#notebook-pre-requisites)
  - [Development Environment](#nut_and_bolt-development-environment)
  - [File Structure](#file_folder-file-structure)
  - [Build](#hammer-build)
  - [Deployment](#rocket-deployment)
- [Community](#cherry_blossom-community)
  - [Contribution](#fire-contribution)
  - [Branches](#cactus-branches)
  - [Guideline](#exclamation-guideline)
- [FAQ](#question-faq)
- [Resources](#page_facing_up-resources)
- [Gallery](#camera-gallery)
- [Credit/Acknowledgment](#star2-creditacknowledgment)
- [License](#lock-license)

---

## :beginner: About

Proyek **AgriMotion Machine Learning** merupakan komponen analitik prediktif dari sistem *smart farming* **AgriMotion** yang dikembangkan oleh **PPK Ormawa BEM FMIPA Universitas Udayana**. Layanan ini menerima data telemetri tanah dan iklim mikro dari perangkat sensor IoT di lahan demplot, lalu menghasilkan rekomendasi aksi secara *real-time* melalui REST API.

Secara fungsional, layanan ini terbagi menjadi dua modul utama:

1. **Decision Support System (DSS) — Rekomendasi Dosis Pupuk Fertigasi (`/predict`)**
   - Menggunakan algoritma **Random Forest Regressor** (`models/dss_fertilizer_model.joblib`) yang dilatih menggunakan 11 fitur kondisi tanah, iklim mikro, umur tanaman (HST), dan riwayat pemupukan.
   - Memprediksi dosis injeksi pupuk optimal dalam satuan **gram** (`recommended_grams`) dan secara otomatis menahan pemupukan (`0.0 g`) saat tanaman berada pada kondisi stres agronomis (tanah terlalu kering/jenuh, pH terlalu masam/basa, nitrogen sudah tinggi, fase adaptasi awal, menjelang panen, atau baru saja dipupuk dalam 7 hari terakhir).
   - Dilengkapi *physical guardrail* di sisi API (`max(0.0, pred)`) untuk memastikan output dosis tidak pernah bernilai negatif.

2. **Early Warning System (EWS) — Prediksi Risiko Hama Ulat (`/predict-ews`)**
   - Menggunakan algoritma **Random Forest Classifier** (`models/ews_caterpillar_model.joblib`) dengan bobot kelas seimbang (`class_weight='balanced'`) untuk menangani ketidakseimbangan kelas kejadian *Bahaya* yang langka.
   - Menggunakan 9 fitur iklim mikro dan fitur *time-series windowing* (rata-rata suhu & kelembapan 24 jam, indikator malam/redup, serta durasi jam berturut-turut dalam kondisi iklim ideal bagi hama ulat).
   - Mengklasifikasikan kondisi lahan ke dalam 3 tingkat risiko: `0` (**Aman**), `1` (**Waspada**), dan `2` (**Bahaya**), lengkap dengan skor probabilitas kepercayaan (`confidence`), serta menerapkan *safety lock* pestisida bagi komoditas Sawi pada fase panen (`>= 35 HST`).

### Komoditas & Pemetaan Demplot

Sensor IoT pada setiap demplot diidentifikasi melalui `deviceId` (UUID) yang dipetakan secara konsisten ke `demplot_id` pada seluruh pipeline:

| `demplot_id` | UUID Perangkat IoT (`deviceId`) | Komoditas | Rentang Siklus Tanam | Fokus Model |
| :---: | :--- | :--- | :---: | :--- |
| **`0`** | `10000000-0000-0000-0000-000000000001` | **Bunga Pacah** | 1 – 70 HST | Fertigasi vegetatif & inisiasi bunga + EWS hama ulat |
| **`1`** | `20000000-0000-0000-0000-000000000001` | **Sayuran Hijau (Sawi)** | 1 – 45 HST (Panen ~35 HST) | Fertigasi pemacu daun + *Safety Lock* panen (`>= 35 HST`) |
| **`2`** | `30000000-0000-0000-0000-000000000001` | **Cabai** | 1 – 90 HST | Fertigasi vegetatif, pembungaan & buah + EWS malam lembap |

### Arsitektur & Alur Kerja End-to-End

Repositori ini dirancang memisahkan **Offline Training Pipeline** (pemrosesan data lokal & pelatihan model, diabaikan dari Git demi ukuran repo yang ringan) dengan **Online Inference Service** (API produksi FastAPI + artefak model `.joblib` yang dilacak di Git).

```mermaid
flowchart TD
    subgraph OFFLINE ["1. Offline Data Engineering & Training Pipeline (Lokal)"]
        RAW["Telemetri IoT Riil<br/>data/telemetry_agrimotion_35hst.csv<br/>(460.099 baris mentah)"]

        RAW --> DSS_PIPE["data_pipeline_dss.py<br/>Cleaning, Clamping, Agregasi/Jam (1.654 baris)<br/>+ 2.400 Data Sintetis Physically-Guided"]
        RULES["Aturan Agronomi<br/>data/dss_ground_truth_rules.csv"] --> DSS_PIPE
        DSS_PIPE --> DSS_CSV["data/dataset_dss_agrimotion.csv<br/>(4.054 baris, 14 kolom)"]
        DSS_CSV --> DSS_TRAIN["train_dss_model.py<br/>Split 80/20 & Benchmark 3 Model<br/>(LR vs DT vs RandomForestRegressor)"]
        DSS_TRAIN --> DSS_MODEL["models/dss_fertilizer_model.joblib<br/>(R² = 0.9771 | MAE = 1.58 g)"]

        RAW --> EWS_TRAIN["train_ews_model.py<br/>Agregasi/Jam + Time-Series Windowing 24h<br/>+ Pelabelan Iklim Mikro"]
        EWS_SYNTH["Skenario Ekstrem 37 HST<br/>data/ews_caterpillar_dataset_37hst.csv<br/>(20 baris)"] --> EWS_TRAIN
        EWS_TRAIN --> EWS_CSV["dataset_ews_training_final.csv<br/>(1.674 baris, 13 kolom)"]
        EWS_CSV --> EWS_FIT["Stratified 80/20 Split<br/>RandomForestClassifier (balanced)"]
        EWS_FIT --> EWS_MODEL["models/ews_caterpillar_model.joblib<br/>(Accuracy = 99.7% | Sanity Checked)"]
    end

    subgraph ONLINE ["2. Online Inference Microservice (Produksi — main.py)"]
        CLIENT["Backend IoT / Dashboard AgriMotion"]
        API["FastAPI Service (main.py)<br/>Validasi Skema Pydantic"]
        HEALTH["GET /health<br/>Status Kesiapan Model"]
        EP_DSS["POST /predict<br/>Inferensi + Guardrail max(0.0, pred)"]
        EP_EWS["POST /predict-ews<br/>Inferensi + predict_proba Confidence"]

        CLIENT -->|HTTP JSON| API
        API --> HEALTH
        API --> EP_DSS
        API --> EP_EWS
        DSS_MODEL -.->|joblib.load| EP_DSS
        EWS_MODEL -.->|joblib.load| EP_EWS
        EP_DSS -->|recommended_grams| CLIENT
        EP_EWS -->|risk_level, risk_label, confidence| CLIENT
    end
```

---

### Alur Proses DSS (Rekomendasi Dosis Pupuk)

#### A. Data Engineering & Augmentasi Sintetis (`data_pipeline_dss.py`)

Pipeline ini mengubah log telemetri IoT mentah menjadi dataset siap latih melalui **5 tahap terstruktur**:

1. **Pembacaan & Pembersihan Telemetri Riil (`load_and_clean_telemetry`)**
   - Membaca `data/telemetry_agrimotion_35hst.csv` (~460.099 rekaman sensor).
   - Melakukan parsing `timestamp` (`format='mixed'`) dan menghitung umur tanaman (**HST**) berdasarkan tanggal tanam referensi `2026-08-09`, lalu memotong rentang valid `1 <= HST <= 35`.
   - Menangani anomali pembacaan sensor dengan *clamping*:
     - `soilMoisture` dibatasi pada `[0.0, 100.0]%`
     - `ph` dibatasi pada `[4.0, 8.5]`
     - `nitrogen`, `phosphorus`, `potassium` dibatasi `>= 0.0`
     - Nilai *drop-out* `temperature <= 0` dan `humidity <= 0` diubah menjadi `NaN`.
2. **Agregasi Per Jam & Imputasi Ambient (`aggregate_hourly`)**
   - Meresample data menjadi rata-rata per jam per `deviceId` (menghasilkan **1.654 baris** telemetri riil per jam).
   - Nilai `temperature` dan `humidity` yang kosong diimputasi menggunakan rata-rata ambient seluruh demplot pada jam yang sama disertai interpolasi berbasis waktu (`interpolate(method='time').bfill().ffill()`).
   - Memetakan `deviceId` ke `demplot_id` & `crop_name`, menstandarkan nama kolom (`soil_moisture`, `soil_ph`, `soil_n`, `soil_p`, `soil_k`), serta menetapkan status baseline riwayat pemupukan (`days_since_last_fert = hst`, `accum_fert_7d = 0.0`).
3. **Statistik Baseline (`compute_baseline_statistics`)**
   - Menghitung dan mencetak profil statistik (`mean`, `median`, `std`, `min`, `max`, `p10`, `p90`) untuk seluruh 7 fitur sensor pada tiap demplot.
4. **Pembangkitan Data Sintetis *Physically-Guided* (`generate_demplot_synthetic`)**
   - Karena data riil hanya mencakup 35 HST tanpa variasi seluruh fase generatif dan skenario stres ekstrem, pipeline membangkitkan **800 sampel sintetis per demplot (total 2.400 baris)** dengan proporsi terarah:
     - **45% *Eligible* (Dosis Aktif)**: mencakup seluruh fase susulan hingga akhir siklus panen (Bunga Pacah 1–70 HST, Sawi 1–45 HST, Cabai 1–90 HST).
     - **55% *Ineligible* (Dosis 0 gram)**: menyimulasikan 8 skenario penundaan/stres agronomis (`early_stage`, `harvest_stop`, `dry_soil`, `saturated_soil`, `acidic_soil`, `alkaline_soil`, `high_nitrogen`, `recent_fert`).
5. **Pelabelan *Ground Truth* & Ekspor (`compute_ground_truth` & `merge_and_export_dataset`)**
   - Menggabungkan 1.654 data riil + 2.400 data sintetis menjadi **4.054 baris** (`data/dataset_dss_agrimotion.csv`), diurutkan secara temporal.
   - Menerapkan pelabelan deterministik mengacu pada `data/dss_ground_truth_rules.csv`, dengan *Gaussian noise* terkontrol ($\sigma = 2\%$, *clipped* $\pm 5\%$) pada dosis aktif agar model mampu menggeneralisasi variasi lapangan.
   - Distribusi akhir: **2.964 baris (73,1%)** dosis `0g` dan **1.090 baris (26,9%)** dosis aktif.

#### B. Aturan Agronomi *Ground Truth* DSS

Jika tanaman baru dipupuk dalam 7 hari terakhir (`accum_fert_7d > 0`), dosis selalu ditahan menjadi **`0.0 g`**. Jika belum, dosis aktif diberikan saat seluruh syarat berikut terpenuhi:

| Demplot | Komoditas | Fase HST | Kelembapan Tanah (`%`) | pH Tanah | Nitrogen (`ppm`) | Jarak Pupuk Terakhir | Target Dosis | Catatan Agronomi |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `0` | **Bunga Pacah** | 15 – 40 | 50.0 – 75.0 | 5.5 – 6.8 | $\le 35.0$ | $\ge 10$ hari | **70.0 g** | Fertigasi susulan ke-1 (vegetatif aktif) |
| `0` | **Bunga Pacah** | 41 – 70 | 50.0 – 75.0 | 5.5 – 6.8 | $\le 30.0$ | $\ge 14$ hari | **65.0 g** | Fertigasi susulan ke-2 (inisiasi bunga) |
| `1` | **Sayuran Hijau** | 10 – 20 | 55.0 – 75.0 | 6.0 – 7.0 | $\le 45.0$ | $\ge 7$ hari | **100.0 g** | Fertigasi susulan utama pemacu daun |
| `1` | **Sayuran Hijau** | 21 – 28 | 55.0 – 75.0 | 6.0 – 7.0 | $\le 40.0$ | $\ge 7$ hari | **100.0 g** | Fertigasi susulan pelengkap (stop pada $\ge 29$ HST) |
| `2` | **Cabai** | 15 – 35 | 60.0 – 80.0 | 5.5 – 6.8 | $\le 40.0$ | $\ge 7$ hari | **35.0 g** | Fertigasi vegetatif mingguan |
| `2` | **Cabai** | 36 – 60 | 60.0 – 80.0 | 5.5 – 6.8 | $\le 35.0$ | $\ge 7$ hari | **40.0 g** | Fertigasi pembungaan & buah muda |
| `2` | **Cabai** | 61 – 90 | 60.0 – 80.0 | 5.5 – 6.8 | $\le 30.0$ | $\ge 7$ hari | **35.0 g** | Fertigasi pemeliharaan buah masa panen |

> Kondisi di luar kriteria di atas (fase awal/pupuk dasar, tanah kering/jenuh, pH masam/basa, nitrogen tinggi, atau menjelang panen) menghasilkan target **`0.0 g`**.

#### C. Pelatihan, Benchmark & Performa Model DSS (`train_dss_model.py`)

Menggunakan 11 fitur input (`demplot_id`, `hst`, `days_since_last_fert`, `accum_fert_7d`, `soil_moisture`, `soil_ph`, `soil_n`, `soil_p`, `soil_k`, `temperature`, `humidity`) dengan pembagian data **80% Training (3.243 baris)** dan **20% Testing (811 baris)** (`random_state=42`). Kriteria kelulusan: $\text{MAE} < 2.0\text{ g}$ dan $R^2 > 0.90$.

| Algoritma / Pipeline | MAE (gram) | RMSE (gram) | $R^2$ Score | Status |
| :--- | :---: | :---: | :---: | :---: |
| `StandardScaler` + `LinearRegression` | 21.6901 | 29.9684 | 0.1948 | ❌ Gagal |
| `DecisionTreeRegressor(max_depth=10)` | 1.3201 | 7.1805 | 0.9538 | ✅ Lulus |
| **`RandomForestRegressor(n_estimators=100, max_depth=12, min_samples_split=4)`** | **1.5764** | **5.0561** | **0.9771** | ✅ **Lulus (Dipilih)** |

**Kontributor Fitur Teratas (Random Forest Feature Importance):**
`soil_ph` (**24,9%**) • `hst` (**24,3%**) • `demplot_id` (**21,7%**) • `soil_moisture` (**13,1%**) • `days_since_last_fert` (**7,7%**) • `soil_n` (**5,7%**) • `accum_fert_7d` (**1,3%**) • lainnya (**1,5%**).

---

### Alur Proses EWS (Peringatan Dini Hama Ulat)

Pipeline `train_ews_model.py` berjalan dalam **6 tahap** untuk mendeteksi potensi ledakan populasi hama ulat dari pola iklim mikro:

1. **Preprocessing Telemetri Lingkungan**: Membaca `data/telemetry_agrimotion_35hst.csv` (`1 <= HST <= 35`), membersihkan nilai drop-out (`temperature <= 0`, `humidity <= 0`, `lux < 0`), agregasi per jam per demplot (1.654 baris), dan imputasi ambient berbasis waktu.
2. **Time-Series Feature Engineering**:
   - `temp_mean_24h` & `humidity_mean_24h`: *rolling moving average* 24 jam terakhir per demplot.
   - `is_night_or_dim`: bernilai `1` jika `light_lux < 300` atau jam berada pada rentang `18:00 – 05:59`, selain itu `0`.
   - `consecutive_hours_ideal`: penghitung akumulatif berapa jam berturut-turut iklim mikro berada dalam zona nyaman perkembangan hama ulat (`24°C <= temperature <= 33°C` dan `humidity >= 75%`); di-reset ke `0` begitu iklim keluar dari zona tersebut.
3. **Pelabelan Risiko 3 Tingkat (`label_risk_level`)**:
   - **`0` — Aman**: Komoditas Sawi (`demplot_id == 1`) dengan `hst >= 35` (*safety lock* masa panen — larangan penyemprotan pestisida), **atau** iklim saat ini di luar rentang ideal hama.
   - **`2` — Bahaya**: Bunga Pacah/Cabai (`demplot_id in [0, 2]`) dengan `consecutive_hours_ideal >= 48`, **atau** Cabai (`demplot_id == 2`) pada malam/redup (`is_night_or_dim == 1`) dengan `humidity_mean_24h >= 80.0%` dan `consecutive_hours_ideal >= 24`.
   - **`1` — Waspada**: Iklim mikro saat ini ideal bagi hama ulat, namun belum melewati ambang batas *Bahaya*.
4. **Penggabungan Dataset Sintetis Ekstrem**: Menggabungkan 1.654 data riil dengan 20 baris skenario ekstrem 37 HST (`data/ews_caterpillar_dataset_37hst.csv`) menjadi **`dataset_ews_training_final.csv`** (**1.674 baris**: 1.494 *Aman*, 177 *Waspada*, 3 *Bahaya*).
5. **Training & Evaluasi Klasifikasi**: Menggunakan **Stratified 80/20 Split** (1.339 train / 335 test) pada `RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')`.
   - **Akurasi Testing**: **99,7%** (`precision`/`recall`/`f1-score`: Kelas 0 = `1.00 / 1.00 / 1.00`, Kelas 1 = `0.97 / 1.00 / 0.99`, Kelas 2 = `1.00 / 1.00 / 1.00`).
   - **Feature Importance Teratas**: `consecutive_hours_ideal` (**41,8%**) • `hst` (**19,2%**) • `humidity` (**10,3%**) • `temperature` (**9,8%**) • `light_lux` (**7,5%**) • `temp_mean_24h` (**7,4%**).
6. **Sanity Check 3 Skenario Ekstrem & Serialisasi**:
   - Skenario 1 (*Cabai, 37 HST, malam lembap 85%, 38 jam berturut-turut*) → Prediksi `2` (**Bahaya**).
   - Skenario 2 (*Sawi, 37 HST, kondisi iklim identik dengan Skenario 1*) → Prediksi `0` (**Aman** — *safety lock* panen aktif).
   - Skenario 3 (*Bunga Pacah, 25 HST, siang terik 34,5°C, 55.000 lux*) → Prediksi `0` (**Aman**).
   - Model diekspor ke `models/ews_caterpillar_model.joblib`.

---

### Teknologi & Pustaka yang Digunakan

| Pustaka / Teknologi | Versi (`requirements.txt`) | Peran dalam Proyek |
| :--- | :---: | :--- |
| **Python** | `3.10+` | Bahasa pemrograman utama untuk data pipeline, pelatihan model, dan backend API |
| **FastAPI** | `0.110.0` | Framework REST API asinkron performa tinggi lengkap dengan Swagger/OpenAPI otomatis |
| **Uvicorn** | `0.28.0` | ASGI web server untuk menjalankan layanan FastAPI |
| **Pydantic** | `2.6.4` | Validasi tipe data & skema payload request JSON secara ketat |
| **scikit-learn** | `1.4.1.post1` | Pembangunan pipeline preprocessing (`StandardScaler`), `RandomForestRegressor`, `RandomForestClassifier`, dan metrik evaluasi |
| **Joblib** | `1.3.2` | Serialisasi dan pemuatan artefak model `.joblib` dengan latensi rendah |
| **Pandas** | `2.2.1` | Manipulasi data tabular, agregasi *time-series* per jam, dan konversi payload API ke DataFrame |
| **NumPy** | `1.26.4` | Operasi numerik, *clamping*, perhitungan persentil, dan pembangkitan data sintetis |

---

## :zap: Usage

### :electric_plug: Installation

Ikuti langkah berikut untuk menginstal dan menjalankan layanan pada lingkungan lokal Anda.

#### 1. Clone Repositori

```bash
git clone https://github.com/PPK-Ormawa-BEMFMIPAUNUD/agrimotion-machinelearning.git
cd agrimotion-machinelearning
```

#### 2. Buat dan Aktifkan Virtual Environment

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**

```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

#### 3. Instal Dependensi

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

Pastikan dua artefak model pra-latih sudah tersedia di direktori `models/`:
- `models/dss_fertilizer_model.joblib`
- `models/ews_caterpillar_model.joblib`

---

### :package: Commands

#### Menjalankan API Server (Development Mode dengan Auto-Reload)

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

#### Menjalankan API Server (Production Mode)

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --workers 2
```

Setelah server aktif, dokumentasi interaktif dapat diakses melalui browser:
- **Swagger UI**: `http://localhost:8000/docs`
- **ReDoc**: `http://localhost:8000/redoc`

#### Menjalankan Pipeline Offline (Khusus Lingkungan Lokal yang Memiliki Dataset & Skrip Training)

```bash
# 1. Bangun dataset gabungan DSS dari telemetri riil + sintetis
python data_pipeline_dss.py

# 2. Latih, evaluasi, dan ekspor model DSS ke models/dss_fertilizer_model.joblib
python train_dss_model.py

# 3. Proses time-series, latih, evaluasi, dan ekspor model EWS ke models/ews_caterpillar_model.joblib
python train_ews_model.py
```

---

### API Reference

#### 1. `GET /health` — Cek Kesehatan Layanan & Status Model

Memverifikasi apakah server aktif dan kedua model `.joblib` berhasil dimuat ke memori.

```bash
curl -X GET http://localhost:8000/health
```

**Contoh Respons (`200 OK`):**

```json
{
  "status": "ok",
  "dss_model_loaded": true,
  "ews_model_loaded": true
}
```

---

#### 2. `POST /predict` — Prediksi Rekomendasi Dosis Pupuk (DSS)

Menghasilkan rekomendasi dosis pupuk dalam gram berdasarkan 11 fitur kondisi tanah, lingkungan, dan riwayat pemupukan.

| Field | Tipe | Deskripsi |
| :--- | :---: | :--- |
| `demplot_id` | `int` | ID Demplot (`0`: Bunga Pacah, `1`: Sayuran Hijau/Sawi, `2`: Cabai) |
| `hst` | `int` | Hari Setelah Tanam (umur tanaman dalam hari) |
| `soil_moisture` | `float` | Kelembapan tanah (`%`, rentang valid 0–100) |
| `soil_ph` | `float` | Tingkat keasaman tanah (`pH`) |
| `soil_n` | `float` | Kadar Nitrogen tanah (`ppm`) |
| `soil_p` | `float` | Kadar Fosfor tanah (`ppm`) |
| `soil_k` | `float` | Kadar Kalium tanah (`ppm`) |
| `temperature` | `float` | Suhu udara lingkungan (`°C`) |
| `humidity` | `float` | Kelembapan relatif udara (`%`) |
| `days_since_last_fert` | `int` | Jumlah hari sejak pemupukan terakhir |
| `accum_fert_7d` | `float` | Akumulasi dosis pupuk yang telah diberikan dalam 7 hari terakhir (`gram`) |

**Contoh Request:**

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "demplot_id": 2,
    "hst": 35,
    "soil_moisture": 65.0,
    "soil_ph": 6.2,
    "soil_n": 20.0,
    "soil_p": 15.0,
    "soil_k": 25.0,
    "temperature": 25.0,
    "humidity": 80.0,
    "days_since_last_fert": 7,
    "accum_fert_7d": 0.0
  }'
```

**Contoh Respons (`200 OK`):**

```json
{
  "demplot_id": 2,
  "recommended_grams": 35.4,
  "status": "success"
}
```

> **Catatan Guardrail & Error:** Output selalu melalui batas aman fisik `max(0.0, float(pred))` dan dibulatkan 1 angka di belakang koma. Jika file model DSS gagal dimuat, endpoint mengembalikan `HTTP 500`.

---

#### 3. `POST /predict-ews` — Prediksi Risiko Serangan Hama Ulat (EWS)

Memprediksi level ancaman hama ulat beserta tingkat keyakinan (*confidence*) model dari data iklim mikro dan agregat 24 jam.

| Field | Tipe | Deskripsi |
| :--- | :---: | :--- |
| `demplot_id` | `int` | ID Demplot (`0`: Bunga Pacah, `1`: Sawi, `2`: Cabai) |
| `hst` | `int` | Hari Setelah Tanam (umur tanaman) |
| `temperature` | `float` | Suhu udara saat ini (`°C`) |
| `humidity` | `float` | Kelembapan udara saat ini (`%`) |
| `light_lux` | `float` | Intensitas cahaya (`lux`) |
| `temp_mean_24h` | `float` | Rata-rata suhu udara 24 jam terakhir (`°C`) |
| `humidity_mean_24h` | `float` | Rata-rata kelembapan udara 24 jam terakhir (`%`) |
| `consecutive_hours_ideal` | `int` | Jumlah jam berturut-turut dalam iklim mikro ideal ulat (`24–33°C`, `RH >= 75%`) |
| `is_night_or_dim` | `int` | Indikator malam atau cahaya redup (`1` jika malam/`lux < 300`, `0` jika terang) |

**Contoh Request:**

```bash
curl -X POST http://localhost:8000/predict-ews \
  -H "Content-Type: application/json" \
  -d '{
    "demplot_id": 2,
    "hst": 37,
    "temperature": 26.5,
    "humidity": 85.0,
    "light_lux": 0.0,
    "temp_mean_24h": 27.0,
    "humidity_mean_24h": 82.5,
    "consecutive_hours_ideal": 38,
    "is_night_or_dim": 1
  }'
```

**Contoh Respons (`200 OK`):**

```json
{
  "status": "success",
  "demplot_id": 2,
  "risk_level": 2,
  "risk_label": "Bahaya",
  "confidence": 1.0
}
```

**Pemetaan `risk_level` → `risk_label`:**
- `0` → `"Aman"`
- `1` → `"Waspada"`
- `2` → `"Bahaya"`

---

## :wrench: Development

Bagian ini ditujukan bagi pengembang atau *ML engineer* yang ingin memodifikasi API, memperbarui data latih, atau melatih ulang (*retrain*) model DSS maupun EWS.

### :notebook: Pre-Requisites

Pastikan lingkungan pengembangan Anda telah terpasang:
- **Python 3.10 – 3.12** (disarankan agar sepenuhnya kompatibel dengan `scikit-learn==1.4.1.post1` dan `numpy==1.26.4`)
- **pip** (manajer paket Python)
- **Git** (version control)
- **Dataset lokal** di dalam direktori `data/` (*hanya diperlukan apabila Anda ingin menjalankan ulang pipeline pelatihan secara offline*)

### :nut_and_bolt: Development Environment

1. **Unduh repositori dan siapkan lingkungan virtual:**
   ```bash
   git clone https://github.com/PPK-Ormawa-BEMFMIPAUNUD/agrimotion-machinelearning.git
   cd agrimotion-machinelearning
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. **Pemisahan Artefak Produksi vs Pelatihan Lokal (`.gitignore`):**
   Sesuai konfigurasi `.gitignore`, repositori Git **hanya melacak file layanan produksi** (`main.py`, `requirements.txt`, `models/*.joblib`, `.gitignore`, dan `README.md`). Dataset mentah (`data/`, `*.csv`), skrip pelatihan (`data_pipeline_*.py`, `train_*.py`), dan file `.joblib` di root folder sengaja dikecualikan dari pelacakan Git agar repositori tetap ringan saat di-deploy ke server produksi.
3. **Verifikasi layanan secara lokal:**
   Jalankan `uvicorn main:app --reload` lalu uji endpoint menggunakan `http://localhost:8000/docs` atau `curl`.

---

### :file_folder: File Structure

Berikut adalah struktur lengkap proyek (mencakup file yang dilacak Git untuk produksi serta file lokal untuk pelatihan offline):

```text
agrimotion-machinelearning/
├── main.py                                   # [Tracked] Entry point REST API FastAPI (DSS & EWS)
├── requirements.txt                          # [Tracked] Daftar dependensi Python (pinned versions)
├── .gitignore                                # [Tracked] Aturan pengecualian dataset & skrip training
├── README.md                                 # [Tracked] Dokumentasi lengkap proyek
├── models/                                   # [Tracked] Direktori artefak model siap produksi
│   ├── dss_fertilizer_model.joblib           # [Tracked] Model RandomForestRegressor DSS (~1.7 MB)
│   └── ews_caterpillar_model.joblib          # [Tracked] Model RandomForestClassifier EWS (~248 KB)
├── data/                                     # [Local / Gitignored] Dataset mentah, aturan & sintetis
│   ├── telemetry_agrimotion_35hst.csv        # Data telemetri sensor IoT riil (460.099 baris)
│   ├── dss_ground_truth_rules.csv            # Tabel referensi aturan agronomi pemupukan
│   ├── dataset_dss_agrimotion.csv            # Dataset gabungan siap latih DSS (4.054 baris)
│   └── ews_caterpillar_dataset_37hst.csv     # Skenario sintetis iklim ekstrem 37 HST (20 baris)
├── data_pipeline_dss.py                      # [Local / Gitignored] Pipeline cleaning & sintetis DSS
├── train_dss_model.py                        # [Local / Gitignored] Benchmark & training model DSS
├── train_ews_model.py                        # [Local / Gitignored] Feature engineering & training EWS
└── dataset_ews_training_final.csv            # [Local / Gitignored] Dataset final EWS (1.674 baris)
```

| No | File Name | Details |
| :---: | :--- | :--- |
| 1 | `main.py` | *Entry point* aplikasi FastAPI: memuat kedua model `.joblib` menggunakan resolusi path absolut (`BASE_DIR` + fallback root), validasi payload Pydantic, dan menyajikan endpoint `/health`, `/predict`, serta `/predict-ews`. |
| 2 | `requirements.txt` | Daftar versi pustaka Python yang di-pin (`fastapi`, `uvicorn`, `scikit-learn`, `joblib`, `pydantic`, `pandas`, `numpy`) untuk menjamin reproduksibilitas serialisasi model. |
| 3 | `models/dss_fertilizer_model.joblib` | Artefak `sklearn.pipeline.Pipeline` berisi `RandomForestRegressor` terlatih untuk rekomendasi dosis pupuk (gram). |
| 4 | `models/ews_caterpillar_model.joblib` | Artefak `RandomForestClassifier` (`class_weight='balanced'`) terlatih untuk klasifikasi risiko hama ulat (`Aman`, `Waspada`, `Bahaya`). |
| 5 | `data_pipeline_dss.py` | Skrip *data engineering* DSS: membersihkan telemetri riil, agregasi per jam, imputasi ambient, membangkitkan 2.400 sampel sintetis *physically-guided*, dan melabeli *ground truth*. |
| 6 | `train_dss_model.py` | Skrip pelatihan DSS: membandingkan *Linear Regression*, *Decision Tree*, dan *Random Forest*, mengevaluasi MAE/RMSE/$R^2$, mencetak *feature importance*, menjalankan *sanity check*, dan mengekspor model. |
| 7 | `train_ews_model.py` | Skrip pelatihan EWS: membangun fitur *time-series* (rolling 24 jam, indikator malam, jam ideal berturut-turut), melabeli risiko, menggabungkan data sintetis, melatih *RandomForestClassifier*, dan menguji 3 skenario ekstrem. |
| 8 | `data/telemetry_agrimotion_35hst.csv` | Data log sensor IoT mentah (NPK, pH, lengas tanah, suhu, kelembapan, lux) dari 3 demplot selama masa tanam. |
| 9 | `data/dss_ground_truth_rules.csv` | Dokumentasi aturan agronomi berbasis komoditas, HST, kelembapan tanah, pH, nitrogen, dan jarak pemupukan. |
| 10 | `data/dataset_dss_agrimotion.csv` | Keluaran `data_pipeline_dss.py` berisi 4.054 baris data gabungan untuk pelatihan model DSS. |
| 11 | `data/ews_caterpillar_dataset_37hst.csv` | 20 sampel skenario ekstrem pada 37 HST untuk memperkuat pembelajaran batas kelas *Waspada*, *Bahaya*, dan *Safety Lock* Sawi. |
| 12 | `dataset_ews_training_final.csv` | Keluaran gabungan pelatihan EWS berisi 1.674 baris dengan seluruh fitur *time-series* dan label risiko. |
| 13 | `.gitignore` | Menjaga repositori produksi tetap bersih dari file besar (`data/`, `*.csv`, skrip lokal, cache, dan `.joblib` di root). |

---

### :hammer: Build

Pada proyek layanan *Machine Learning* ini, proses **Build** merujuk pada pembangunan ulang (*retraining*) artefak model produksi dari data mentah hingga lolos evaluasi metrik dan *sanity check*:

```bash
# Langkah 1: Bangun ulang dataset DSS (output: data/dataset_dss_agrimotion.csv)
python data_pipeline_dss.py

# Langkah 2: Latih & ekspor model DSS (output: models/dss_fertilizer_model.joblib)
# Pastikan status Random Forest menunjukkan "✅ Lulus" (MAE < 2.0 g, R² > 0.90)
# serta Sanity Check Cabai 35 HST berada di rentang 30–40 gram.
python train_dss_model.py

# Langkah 3: Latih & ekspor model EWS (output: models/ews_caterpillar_model.joblib)
# Pastikan ketiga skenario Sanity Check lulus:
#   - Skenario 1 (Cabai Malam Lembap)       -> 2 (Bahaya)
#   - Skenario 2 (Sawi 37 HST Safety Lock)  -> 0 (Aman)
#   - Skenario 3 (Bunga Pacah Siang Kering) -> 0 (Aman)
python train_ews_model.py
```

Setelah artefak baru terbentuk di `models/`, verifikasi pemuatan model melalui `GET /health` sebelum melakukan *commit* dan *deployment*.

---

### :rocket: Deployment

Layanan ini didesain *stateless* dan ringan sehingga mudah dideploy di VPS, kontainer Docker, maupun platform PaaS (seperti Railway, Render, atau Google Cloud Run).

#### Opsi 1: Menjalankan Langsung dengan Uvicorn (VPS / Linux Server)

```bash
uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 2
```

#### Opsi 2: Contoh Containerization dengan Docker

Anda dapat membungkus layanan ini menggunakan `Dockerfile` minimal berikut:

```dockerfile
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY main.py .
COPY models/ ./models/

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

#### Catatan Penting Deployment
- **Resolusi Path Model**: `main.py` otomatis menggunakan `BASE_DIR = os.path.dirname(os.path.abspath(__file__))` untuk mencari `models/*.joblib` (dengan *fallback* ke direktori root jika tidak ditemukan di `models/`), sehingga aman dijalankan dari *working directory* mana pun.
- **Healthcheck / Readiness Probe**: Konfigurasikan *healthcheck* infrastruktur Anda ke `GET /health` dan pastikan `"dss_model_loaded": true` serta `"ews_model_loaded": true`.

---

## :cherry_blossom: Community

Proyek ini dikembangkan dalam kerangka program **PPK Ormawa BEM FMIPA Universitas Udayana** untuk mendukung digitalisasi pertanian presisi berbasis IoT dan *Machine Learning*. Diskusi teknis, pelaporan kendala, serta kolaborasi pengembangan dilakukan melalui repositori GitHub resmi:

- **GitHub Repository**: [PPK-Ormawa-BEMFMIPAUNUD/agrimotion-machinelearning](https://github.com/PPK-Ormawa-BEMFMIPAUNUD/agrimotion-machinelearning)
- **Issue Tracker**: [Laporkan Bug atau Ajukan Fitur](https://github.com/PPK-Ormawa-BEMFMIPAUNUD/agrimotion-machinelearning/issues)

### :fire: Contribution

Kontribusi Anda sangat diapresiasi untuk meningkatkan akurasi model agronomi dan keandalan layanan API. Berikut beberapa cara untuk berkontribusi:

1. **Report a bug** <br>
   Jika Anda menemukan bug pada validasi payload, kesalahan prediksi ekstrem, atau kendala pemuatan model, silakan laporkan melalui [GitHub Issues](https://github.com/PPK-Ormawa-BEMFMIPAUNUD/agrimotion-machinelearning/issues).

2. **Request a feature** <br>
   Anda dapat mengusulkan fitur baru—seperti dukungan komoditas demplot tambahan, model deteksi penyakit tanaman baru, atau endpoint *batch prediction*—melalui [GitHub Issues](https://github.com/PPK-Ormawa-BEMFMIPAUNUD/agrimotion-machinelearning/issues).

3. **Create a pull request** <br>
   Fork repositori ini, lakukan perubahan pada *feature branch*, pastikan seluruh *sanity check* lulus, lalu ajukan Pull Request pada [halaman Pull Requests](https://github.com/PPK-Ormawa-BEMFMIPAUNUD/agrimotion-machinelearning/pulls).

> Jika Anda baru mengenal kontribusi *open-source*, pelajari panduannya di [An Introduction to Open Source](https://www.digitalocean.com/community/tutorial_series/an-introduction-to-open-source) dan [How to Create a Pull Request on GitHub](https://www.digitalocean.com/community/tutorials/how-to-create-a-pull-request-on-github).

---

### :cactus: Branches

Repositori ini mengikuti alur kerja kolaboratif yang rapi agar versi produksi selalu stabil:

1. **`main`** adalah branch produksi utama (*production branch*) yang selalu berisi kode API dan artefak model tervalidasi.
2. **`stage`** *(opsional untuk tahap integrasi)* dapat digunakan sebagai branch pengujian pra-rilis sebelum digabung ke `main`.
3. Tidak diperkenankan membuat branch permanen lain di repositori utama; seluruh pengembangan dilakukan di *feature branch* lalu digabung melalui Pull Request.

**Langkah bekerja dengan feature branch:**

1. Buat branch baru dari `main` dengan prefiks `feat/` atau `feat-` diikuti nama fitur (contoh: `feat/batch-prediction` atau `feat-ews-humidity-alert`).
2. Gunakan format *Conventional Commits* pada pesan commit (contoh: `feat(ews): add caterpillar pest risk prediction endpoint and model`, `fix(dss): clamp negative dosage`, `chore: update dependencies`).
3. Setelah pengujian selesai, buka Pull Request ke branch tujuan (`stage` atau `main`).

**Langkah membuat Pull Request:**

1. Ajukan PR disertai deskripsi perubahan yang jelas (termasuk perubahan metrik MAE/RMSE/$R^2$ atau *classification report* apabila memperbarui model `.joblib`).
2. Pastikan seluruh panduan pada bagian *Guideline* dipenuhi dan endpoint `/health`, `/predict`, serta `/predict-ews` telah diverifikasi.
3. Setelah ditinjau dan disetujui oleh *maintainer*, perubahan akan di-merge.

---

### :exclamation: Guideline

Harap patuhi standar pengembangan berikut saat berkontribusi pada repositori ini:

- **Konsistensi Urutan Fitur (*Feature Order*)**: Urutan kolom `DataFrame` pada `main.py` **wajib sama persis** dengan daftar `features` saat pelatihan di `train_dss_model.py` (11 fitur) dan `train_ews_model.py` (9 fitur). Perubahan urutan kolom dapat memicu error atau prediksi keliru di `scikit-learn`.
- **Sinkronisasi Versi Dependensi**: Jangan mengubah versi `scikit-learn` atau `joblib` secara sepihak tanpa melatih ulang dan mengekspor ulang file `.joblib`, karena ketidakcocokan versi dapat merusak proses deserialisasi.
- **Jangan Commit Data Mentah**: Pastikan file CSV mentah dan hasil eksperimen lokal tetap berada di luar Git sesuai aturan `.gitignore`. Hanya artefak model final di dalam folder `models/` yang boleh di-commit.
- **Wajib Lolos Sanity Check**: Setiap pembaruan model DSS harus memenuhi $\text{MAE} < 2.0\text{ g}$, $R^2 > 0.90$, dan uji Cabai 35 HST; setiap pembaruan model EWS wajib meluluskan ketiga skenario ekstrem termasuk *safety lock* Sawi `>= 35 HST`.
- **Guardrail Fisik**: Pertahankan batas keamanan bisnis/agronomi pada lapisan inferensi (misalnya `max(0.0, pred)` agar rekomendasi pupuk tidak pernah negatif).

---

## :question: FAQ

**Q: Mengapa direktori `data/` dan skrip `train_*.py` tidak muncul saat repositori di-clone dari GitHub?** <br>
A: Berdasarkan `.gitignore` (commit `43ddd5b`), dataset CSV (yang ukurannya mencapai >460 ribu baris) serta skrip pelatihan offline sengaja dikecualikan dari pelacakan Git agar repositori tetap ringan dan fokus pada *deployment* layanan inferensi (`main.py` + `models/*.joblib`).

**Q: Mengapa endpoint `POST /predict` mengembalikan `recommended_grams: 0.0` padahal kadar Nitrogen tanah rendah?** <br>
A: Model DSS mengikuti aturan agronomi ketat untuk melindungi tanaman. Dosis akan bernilai `0.0` apabila salah satu kondisi pemblokir terpenuhi: tanaman baru dipupuk dalam 7 hari terakhir (`accum_fert_7d > 0`), jarak pemupukan terlalu dekat, fase HST belum memasuki masa susulan atau sudah memasuki masa stop menjelang panen, tanah terlalu kering/terlalu jenuh air, atau pH tanah berada di luar rentang ideal komoditas.

**Q: Mengapa Sawi (`demplot_id: 1`) berumur `>= 35 HST` selalu diprediksi `Aman` (`0`) pada `/predict-ews` meskipun suhu dan kelembapan sangat mendukung hama ulat?** <br>
A: Sistem menerapkan aturan **Safety Lock Masa Panen** untuk komoditas Sawi pada umur $\ge 35$ HST. Tujuannya adalah mencegah pemicuan peringatan/rekomendasi penyemprotan pestisida tepat di masa panen demi keamanan residu pangan.

**Q: Bagaimana cara memperbarui model ketika tersedia data telemetri musim tanam baru?** <br>
A: Letakkan file telemetri baru pada direktori `data/`, sesuaikan `planting_date_str` (jika tanggal tanam berubah) pada `data_pipeline_dss.py` dan `train_ews_model.py`, jalankan ketiga skrip pipeline secara berurutan, pastikan seluruh metrik & *sanity check* lulus, lalu commit artefak baru di `models/*.joblib`.

**Q: Mengapa versi `scikit-learn` dan `joblib` di `requirements.txt` dikunci (*pinned*) ke versi spesifik?** <br>
A: Model yang diserialisasi dengan `joblib` sangat sensitif terhadap perubahan struktur internal estimator antar versi `scikit-learn`. Penguncian versi menjamin model di produksi termuat dengan identik tanpa `InconsistentVersionWarning` atau error *unpickling*.

---

## :page_facing_up: Resources

- [FastAPI Official Documentation](https://fastapi.tiangolo.com/)
- [Uvicorn ASGI Server Documentation](https://www.uvicorn.org/)
- [scikit-learn — RandomForestRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html)
- [scikit-learn — RandomForestClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html)
- [Pydantic v2 Data Validation](https://docs.pydantic.dev/latest/)
- [Joblib Model Persistence Guide](https://scikit-learn.org/stable/model_persistence.html)
- [Pandas Time-Series & Rolling Window Documentation](https://pandas.pydata.org/docs/user_guide/window.html)

---

## :camera: Gallery

### Ringkasan Output Evaluasi Pipeline Training

**1. Benchmark Model DSS (`train_dss_model.py`)**

```text
---------------------------------------------------------------------------
Algoritma / Model      | MAE (g)    | RMSE (g)   | R2 Score   | Status
---------------------------------------------------------------------------
Linear Regression      | 21.6901    | 29.9684    | 0.1948     | ❌ Gagal
Decision Tree          | 1.3201     | 7.1805     | 0.9538     | ✅ Lulus
Random Forest          | 1.5764     | 5.0561     | 0.9771     | ✅ Lulus
---------------------------------------------------------------------------
```

**2. Laporan Klasifikasi EWS (`train_ews_model.py`)**

```text
              precision    recall  f1-score   support

           0       1.00      1.00      1.00       299
           1       0.97      1.00      0.99        35
           2       1.00      1.00      1.00         1

    accuracy                           1.00       335
   macro avg       0.99      1.00      0.99       335
weighted avg       1.00      1.00      0.99       335
```

> **Tip Dokumentasi Visual:** Jalankan server secara lokal (`uvicorn main:app --reload`) dan buka `http://localhost:8000/docs` untuk meninjau antarmuka interaktif Swagger UI. Anda dapat menyematkan tangkapan layar Swagger UI atau dashboard integrasi AgriMotion pada bagian ini di pembaruan mendatang.

---

## :star2: Credit/Acknowledgment

Proyek ini dikembangkan oleh tim **AgriMotion — PPK Ormawa BEM FMIPA Universitas Udayana**:

- **Organisasi**: [PPK Ormawa BEM FMIPA UNUD](https://github.com/PPK-Ormawa-BEMFMIPAUNUD)
- **Pengembang & Maintainer ML**: Atha FajriPutra
- **Struktur Dokumentasi**: Diadaptasi dari `README-Fancy-Template.md`

Terima kasih kepada seluruh tim lapangan, tim IoT/hardware, tim backend/frontend AgriMotion, serta mitra petani desa binaan yang telah berkontribusi dalam pengumpulan data telemetri dan validasi aturan agronomi.

---

## :lock: License

Hak Cipta © 2026 **PPK Ormawa BEM FMIPA Universitas Udayana — Tim AgriMotion**.

> *Catatan: Saat ini repositori belum menyertakan berkas `LICENSE` secara eksplisit. Apabila proyek ini akan dirilis sebagai perangkat lunak sumber terbuka (open-source), silakan tambahkan berkas `LICENSE` (misalnya MIT License atau Apache-2.0) pada direktori root repositori.*
