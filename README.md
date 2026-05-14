# Real-Time Vital Signs Monitoring & MLOps-Based ICU Risk Prediction System

Hệ thống giám sát sinh hiệu bệnh nhân thời gian thực, dự đoán nguy cơ nhập khoa Hồi sức tích cực (ICU) sử dụng nền tảng MLOps đầy đủ — từ data ingestion, feature engineering, model training, serving, đến monitoring và auto retraining.

---

## Mục Lục

- [Tổng Quan](#tổng-quan)
- [Kiến Trúc Hệ Thống](#kiến-trúc-hệ-thống)
- [Công Nghệ Sử Dụng](#công-nghệ-sử-dụng)
- [Cấu Trúc Thư Mục](#cấu-trúc-thư-mục)
- [Cài Đặt và Chạy](#cài-đặt-và-chạy)
- [Kết Quả Đạt Được](#kết-quả-đạt-được)
- [API Endpoints](#api-endpoints)
- [Giao Diện](#giao-diện)
- [MLOps Lifecycle](#mlops-lifecycle)

---

## Tổng Quan

### Bài Toán

Tại bệnh viện, một điều dưỡng phụ trách 8–12 bệnh nhân đồng thời và phải kiểm tra sinh hiệu thủ công mỗi 15–30 phút. Nếu SpO2 giảm xuống 85% mà không phát hiện trong 5 phút, não bắt đầu thiếu oxy — sau 10 phút gây tổn thương không hồi phục.

### Giải Pháp

Hệ thống kết hợp hai tầng phát hiện bất thường:

| Tầng | Phương pháp | Latency | Vai trò |
|---|---|---|---|
| Tầng 1 | Rule-based (ngưỡng cứng) | ~0ms | Cảnh báo tức thì |
| Tầng 2 | ML inference (RandomForest + LightGBM) | ~10ms | Dự đoán nguy cơ ICU tổng thể |

**Ngưỡng cảnh báo lâm sàng:**

| Sinh hiệu | Ký hiệu | Ngưỡng nguy hiểm |
|---|---|---|
| Độ bão hòa oxy | SpO2 | < 90% |
| Nhịp tim nhanh | HR | > 120 bpm |
| Nhịp tim chậm | HR | < 40 bpm |
| Sốt cao | Temp | > 39°C |
| Huyết áp tâm thu | SBP | < 90 mmHg |
| Lactate | Lac | > 4 mmol/L |

---

## Kiến Trúc Hệ Thống

```
┌─────────────────────────────────────────────────────────────────┐
│                     DATA INGESTION                              │
│  CSV (15k patients)  ──►  Kafka Producer  ──►  Topic: patients-data │
└────────────────────────────────┬────────────────────────────────┘
                                 │
┌────────────────────────────────▼────────────────────────────────┐
│                   STREAM PROCESSING                             │
│  Kafka Consumer                                                 │
│    ├── PatientHistoryBuffer (sliding window 3 readings)         │
│    ├── ts_features.compute() → 42 features                      │
│    ├── ML inference: icu_pred + icu_prob                        │
│    └── Rule-based alert detection                               │
└──────────┬──────────────────────────────────┬───────────────────┘
           │                                  │
┌──────────▼──────────┐          ┌────────────▼──────────────────┐
│   ONLINE STORE      │          │       OFFLINE STORE            │
│   Redis (TTL cache) │          │   Parquet + SQLite + PostgreSQL│
│   42 features/patient│         │   date-partitioned batches     │
└──────────┬──────────┘          └────────────────────────────────┘
           │
┌──────────▼──────────────────────────────────────────────────────┐
│                     MODEL SERVING                               │
│  FastAPI REST API  ──►  Redis lookup  ──►  MLflow model predict │
│  9 endpoints + Web Dashboard + Swagger UI                       │
└──────────┬──────────────────────────────────────────────────────┘
           │
┌──────────▼──────────────────────────────────────────────────────┐
│                     MONITORING                                  │
│  Prometheus (metrics) + Grafana (dashboards)                    │
│  Evidently AI (drift detection) + Auto Retraining Worker        │
└─────────────────────────────────────────────────────────────────┘
```

---

## Công Nghệ Sử Dụng

| Tầng | Công nghệ | Phiên bản | Vai trò |
|---|---|---|---|
| Message Broker | Apache Kafka (Confluent) | 7.4.0 | Real-time data ingestion |
| Online Store | Redis | 7-alpine | Feature cache (TTL 30 phút) |
| Offline Store | Apache Parquet (pyarrow) | snappy | Batch analytics |
| Database | SQLite / PostgreSQL | 16-alpine | Persistent storage |
| ML Framework | scikit-learn | latest | RandomForest (13 features) |
| ML Framework | LightGBM | 4.x | Time-series model (42 features) |
| Drift Detection | Evidently AI | latest | Data drift monitoring |
| Model Registry | MLflow | 3.1.0 | Experiment tracking + registry |
| API Server | FastAPI + Uvicorn | latest | REST serving |
| Monitoring | Prometheus + Grafana | latest / v10 | System metrics |
| Dashboard | HTML/CSS/JavaScript | — | Web UI tích hợp FastAPI |
| Containerization | Docker Compose | — | Orchestration 8 services |

---

## Cấu Trúc Thư Mục

```
├── patients_kafka.py            # Kafka producer — đọc CSV, push lên topic
├── simple_stream_processor.py   # Stream consumer — pipeline đầy đủ
├── train_model.py               # Train RandomForest (13 features)
├── train_model_lgbm.py          # Train LightGBM + time-series (42 features)
├── ts_features.py               # Feature engineering module dùng chung
├── serve_api.py                 # FastAPI REST server (9 endpoints)
├── retrain_worker.py            # Auto retraining worker (drift trigger)
├── storage_layer.py             # RedisStore, ParquetStore, PostgreSQLStore
├── monitoring.py                # Evidently drift detection
├── augment_patient.py           # Data augmentation utilities
├── dashboard.py                 # Dashboard helper
├── flask_app.py                 # Flask app (legacy)
├── docker-compose.yml           # Orchestrate 8 Docker services
├── prometheus.yml               # Prometheus scrape config
├── grafana/
│   ├── dashboards/
│   │   └── icu_monitoring.json  # Grafana dashboard (9 panels)
│   └── provisioning/            # Auto-provisioning config
├── templates/
│   ├── index.html               # Web dashboard (dark theme)
│   ├── admin.html               # Admin panel
│   ├── login.html
│   └── register.html
├── data/
│   ├── patients_10k_realistic.csv       # Dataset 15.000 bệnh nhân (7 archetypes)
│   ├── respiratory_failure_dataset.csv
│   ├── ADMISSIONS.csv                   # MIMIC-III subset
│   ├── PATIENTS.csv
│   ├── LABEVENTS.csv
│   └── D_LABITEMS.csv
└── .gitignore
```

---

## Cài Đặt và Chạy

### Yêu Cầu

- Python 3.10+
- Docker Desktop (Windows 11 / macOS / Linux)

### 1. Clone Repository

```bash
git clone https://github.com/ExtraSilly/Real-Time-Vital-Signs-Monitoring-and-MLOps-Based-Respiratory-Failure-Risk-Prediction-System.git
cd Real-Time-Vital-Signs-Monitoring-and-MLOps-Based-Respiratory-Failure-Risk-Prediction-System
```

### 2. Cài Đặt Python Dependencies

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate

pip install kafka-python mlflow==2.20.2 scikit-learn lightgbm pandas pyarrow \
            redis async-timeout fastapi uvicorn prometheus-client \
            psycopg2-binary evidently requests
```

### 3. Khởi Động Infrastructure (Docker)

```bash
docker compose up -d
```

Chờ khoảng 30 giây để các services khởi động hoàn toàn. Kiểm tra tại http://localhost:8080 (Kafka UI).

### 4. Train Model

```bash
# RandomForest baseline (13 features)
python train_model.py

# LightGBM + time-series (42 features) — khuyến nghị
python train_model_lgbm.py
```

### 5. Chạy Pipeline

Mở 3 terminal song song:

```bash
# Terminal 1 — Push dữ liệu lên Kafka
python patients_kafka.py

# Terminal 2 — Stream processor (xử lý real-time)
python simple_stream_processor.py

# Terminal 3 — API server
python serve_api.py
```

### 6. Truy Cập Giao Diện

| Service | URL | Credentials |
|---|---|---|
| Web Dashboard | http://localhost:8000/dashboard | — |
| Swagger UI | http://localhost:8000/docs | — |
| Grafana | http://localhost:3000 | admin / admin |
| Prometheus | http://localhost:9090 | — |
| MLflow | http://localhost:5000 | — |
| Kafka UI | http://localhost:8080 | — |

---

## Kết Quả Đạt Được

### Hiệu Năng Pipeline

| Metric | Kết quả |
|---|---|
| Stream throughput | ~200 records/giây |
| API prediction latency | < 50ms (avg 12ms) |
| Redis read latency | < 1ms |
| Kafka push 1.000 records | < 3 giây |
| Xử lý 1.000 records end-to-end | < 5 giây |

### Độ Chính Xác Mô Hình

| Mô hình | Accuracy | ROC-AUC | F1-Score (ICU=1) |
|---|---|---|---|
| RandomForest (13 features) | ~85% | ~0.91 | ~0.81 |
| LightGBM (42 features) | ~87% | ~0.93 | ~0.84 |

Top features quan trọng nhất: `lactate`, `spo2`, `creatinine`, `heart_rate`, `age`

### Kết Quả Demo — 1.000 Records

- 34 cảnh báo lâm sàng được phát hiện (SUY HÔ HẤP, NHỊP TIM NHANH, SỐT CAO)
- 34 bệnh nhân được phân loại ICU risk cao
- **Bệnh nhân ID 197:** xác suất nhập ICU = **84.45%** — risk level: HIGH

---

## API Endpoints

| Endpoint | Method | Mô tả |
|---|---|---|
| `/health` | GET | Health check: API + Redis + Model |
| `/predict/{subject_id}` | GET | Lookup Redis → predict (< 50ms) |
| `/predict` | POST | Raw features JSON → predict |
| `/top-risk?n=10` | GET | Top N bệnh nhân nguy hiểm nhất |
| `/alerts?limit=20` | GET | Alert log gần nhất |
| `/stats` | GET | Session counters (processed, alerts, ICU count) |
| `/drift` | GET | Evidently drift report |
| `/dashboard` | GET | Web Dashboard (HTML) |
| `/metrics` | GET | Prometheus metrics |

**Ví dụ response `/predict/197`:**

```json
{
  "subject_id": 197,
  "icu_pred": 1,
  "icu_prob": 0.8445,
  "risk_level": "HIGH",
  "source": "redis_online_store"
}
```

---

## Giao Diện

### Web Dashboard (http://localhost:8000/dashboard)

Dark theme, auto-refresh 10 giây. Bao gồm:
- **Health bar:** trạng thái API, Model, Redis
- **Stats:** Records Processed, Alerts Fired, ICU Risk Patients
- **Top 10 Risk Patients** + **Alert Log** — 2 bảng song song
- **Patient Lookup:** nhập Subject ID → ICU prediction + vitals

### Grafana Dashboard (http://localhost:3000)

9 panels được auto-provisioned:
- Total Predictions, HIGH Risk Count, Stream Processed, Total Alerts (stat panels)
- Predictions/min by risk level (time series)
- Latency p50/p95/p99 (time series)
- ICU Probability Distribution (time series)
- Drift Detected (gauge)
- Feature Drift Scores (bar gauge)

---

## MLOps Lifecycle

| Bước | Trạng thái | Công cụ |
|---|---|---|
| ① Data Ingestion | Hoàn thành | Kafka producer/consumer |
| ② Feature Store | Hoàn thành | Redis (online) + Parquet (offline) |
| ③ Model Training | Hoàn thành | train_model.py + MLflow tracking |
| ④ Model Registry | Hoàn thành | MLflow Registry (versioning, staging) |
| ⑤ Model Serving | Hoàn thành | FastAPI serve_api.py |
| ⑥ Monitoring | Hoàn thành | Prometheus + Grafana + Evidently AI |
| ⑦ Auto Retraining | Hoàn thành | retrain_worker.py (trigger drift > 30%) |
| ⑧ CI/CD Pipeline | Chưa implement | GitHub Actions (hướng phát triển) |

### Feature Engineering — 42 Features

| Nhóm | Số lượng | Mô tả |
|---|---|---|
| Base (demographics + vitals + labs) | 13 | age, bmi, hr, rr, spo2, temp, sbp, wbc, hgb, cr, lac, plt, gender_enc |
| Time-series (sliding window 3 readings) | 25 | delta1, mean, min, max, range cho 5 vitals |
| Clinical flags | 4 | spo2_below90, hr_tachycardia, lactate_high, creatinine_high |

---

## Dataset

File `data/patients_10k_realistic.csv` gồm **15.000 bệnh nhân tổng hợp** với **7 archetype lâm sàng:**

| Archetype | Tỉ lệ ICU |
|---|---|
| Normal | ~5% |
| Respiratory Failure | ~85% |
| Cardiac Stress | ~65% |
| Sepsis | ~75% |
| Renal Failure | ~50% |
| Elderly Frail | ~40% |
| Post-Surgical | ~25% |

---

## Hướng Phát Triển

- Kết nối dữ liệu thực qua HL7 FHIR API (MIMIC-IV)
- Thay LightGBM bằng LSTM/Transformer cho temporal dependency thực sự
- Thêm JWT/OAuth2 authentication cho FastAPI
- CI/CD pipeline tự động với GitHub Actions
- Kubernetes deployment với auto-scaling
- Clinician feedback loop — active learning từ xác nhận của bác sĩ
- Federated learning — train phân tán trên nhiều bệnh viện

---

*Đồ án môn học — Tháng 5/2026*
