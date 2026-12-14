# Offline Fraud Detection Pipeline

A production-grade, 100% offline fraud detection system built using Classical ML (XGBoost) and Deep Learning (PyTorch Autoencoder). This project demonstrates how to handle imbalanced financial datasets and implement dual-model anomaly detection.

---

## Project Architecture & File Structure

```
project/
├── fraud_detection/             # Core package
│   ├── __init__.py              # Package exports
│   ├── data.py                  # Synthetic data generator (99% normal, 1% fraud)
│   ├── features.py              # StandardScaler feature engineering & transform
│   ├── models.py                # XGBoost (supervised) + PyTorch Autoencoder (unsupervised)
│   ├── pipeline.py              # Orchestration, model persistence, & hybrid scoring
│   └── evaluation.py            # Precision, Recall, F1-score, PR-AUC metrics
├── saved_models/                # Persisted artifacts (xgboost.pkl, scaler.pkl, autoencoder.pth, error_max.txt)
├── static/                      # Generated evaluation charts (confusion matrix & PR curve)
├── main.py                      # Training & inference demo entry point
├── api.py                       # FastAPI high-performance inference endpoint
├── visualize.py                 # Generates visual metrics charts
└── requirements.txt             # Project dependencies
```

---

## How It Works

1. **Synthetic Data Generation ([data.py](fraud_detection/data.py))**: Generates 10,000 realistic transactions with skewed class balance (~1% fraud), encoding amounts, time deltas, and merchant risk.
2. **Dual-Model Ensemble ([models.py](fraud_detection/models.py) & [pipeline.py](fraud_detection/pipeline.py))**:
   - **XGBoost Classifier**: Supervised model trained on all labeled data with class weighting (`scale_pos_weight=99`) to catch known fraud patterns.
   - **PyTorch Autoencoder**: Unsupervised anomaly detector trained **only on legitimate transactions**. It computes reconstruction error to catch zero-day / novel fraud patterns that supervised models miss.
   - **Hybrid Scoring**: Combines both into a final 0–1 risk score:
     $$\text{Risk} = 0.7 \times P(\text{XGBoost Fraud}) + 0.3 \times \text{Normalized Reconstruction Error}$$
3. **Model Persistence**: Automatically saves trained weights to `saved_models/` so subsequent runs skip training and instantly score new transactions.
4. **FastAPI Serving ([api.py](api.py))**: Exposes a real-time `/score` HTTP endpoint for low-latency transaction evaluation.

---

## How to Run

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Train / Test Pipeline**:
   ```bash
   python main.py
   ```

3. **Generate Visualizations (Confusion Matrix & PR Curve)**:
   ```bash
   python visualize.py
   ```

4. **Start the FastAPI Server**:
   ```bash
   python api.py
   ```
   *Test via curl or browser at 'http://127.0.0.1:8000/docs'*
