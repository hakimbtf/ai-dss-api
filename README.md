---
title: AI-DSS MLOps Production Microservice API
emoji: ⚙️
colorFrom: blue
colorTo: green
sdk: docker
app_port: 8000
pinned: false
---

# AI-DSS & MLOps Production Microservice API 🚀

Production-grade **FastAPI MLOps Microservice** serving serialized Machine Learning inference models (`AI-DSS` Primary Aluminium GHG Emissions forecasting, `HPS` Financial Fraud Anomaly Detection, and `GSK` Continuous Improvement Agent retraining triggers).

[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688?style=for-the-badge&logo=fastapi)](https://fastapi.tiangolo.com/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit_Learn-1.3+-F7931E?style=for-the-badge&logo=scikit-learn)](https://scikit-learn.org/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=for-the-badge&logo=docker)](https://www.docker.com/)

---

## ⚡ Architecture & Endpoints

| Endpoint | Method | Focus | Description |
| :--- | :---: | :--- | :--- |
| `/health` | `GET` | System Health | Checks microservice status and verifies loaded `.joblib` model binaries. |
| `/api/v1/predict/emissions` | `POST` | Industrial AI (`AI-DSS`) | Predicts GHG emissions (`t CO₂e/t Al`) and specific energy consumption based on alumina purity and renewable hydro share. |
| `/api/v1/predict/fraud` | `POST` | Fintech Security (`HPS`) | Near-real-time financial transaction anomaly scoring via Isolation Forest / Autoencoders. |
| `/api/v1/agent/cia/retrain` | `POST` | MLOps Agent (`GSK`) | Automated Continuous Improvement Agent (CIA) retraining trigger logged to Azure ML / Weights & Biases. |

---

## 🛠️ Local Setup & Running

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train and serialize ML models (.joblib)
python train_models.py

# 3. Run production FastAPI server with Uvicorn
uvicorn main:app --port 8000 --reload
```

Interactive OpenAPI Swagger Documentation: `http://localhost:8000/docs`

---

## 🧪 Automated Testing

```bash
pytest test_main.py -v
```

---

## 🐳 Docker & Cloud Deployment

```bash
# Build Docker image
docker build -t ai-dss-mlops-api .

# Run container
docker run -p 8000:8000 ai-dss-mlops-api
```
