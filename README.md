# 🚦 Traffic Demand Prediction
### Gridlock Hackathon 2.0 — HackerEarth

> Predict traffic demand at urban locations using road characteristics, weather, geolocation, and time features.

---

##  Problem Summary

- **Type**: Regression
- **Target**: `demand` (continuous, 0–1)
- **Metric**: `max(0, 100 × R²_score)`
- **Train**: 77,299 rows | **Test**: 41,778 rows

---

##  Project Structure

```
traffic_demand_prediction/
├── data/
│   ├── raw/              ← train.csv, test.csv, sample_submission.csv
│   └── processed/        ← Auto-generated feature matrices
├── models/               ← Saved LightGBM, XGBoost, ensemble weights, pipeline
├── outputs/              ← submission.csv, oof_predictions.csv
├── logs/                 ← Training logs
├── src/
│   ├── config.py         ← All paths, hyperparams, constants
│   ├── preprocessing.py  ← Full feature engineering pipeline
│   ├── train.py          ← Training + CV + Optuna tuning
│   ├── predict.py        ← Inference + submission generation
│   └── utils.py          ← Logging, metrics, helpers
├── app.py                ← Streamlit dashboard
├── requirements.txt
└── README.md
```

---

## Setup

```powershell
# 1. Create & activate virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Place dataset files in data/raw/
#    - train.csv
#    - test.csv
#    - sample_submission.csv
```

---

## Running the Project

### Train (default hyperparameters):
```powershell
python -m src.train
```

### Train with Optuna hyperparameter tuning:
```powershell
python -m src.train --tune
```

### Generate submission:
```powershell
python -m src.predict
```

### Launch Streamlit dashboard:
```powershell
streamlit run app.py
```

---

## Feature Engineering

| Feature Group       | Details |
|---------------------|---------|
| **Geohash**         | lat/lon decode, prefix hierarchy (4/5/6-char), geohash-level demand stats |
| **Timestamp**       | hour, minute, time_slot, cyclical sin/cos encoding, rush hour flags |
| **Temperature**     | bins, missing flag |
| **Road**            | one-hot, interaction features (highway × lanes) |
| **Target encoding** | geohash mean/median/std demand, time-slot demand, geohash×slot demand |

---

## Models

| Model       | Role |
|-------------|------|
| LightGBM    | Primary model (fast, handles categoricals) |
| XGBoost     | Secondary model (different inductive bias) |
| Ensemble    | Weighted blend (weights optimized on OOF predictions) |

---

## Expected Results

| Model       | CV Score (100×R²) |
|-------------|------------------|
| LightGBM    | ~72–78           |
| XGBoost     | ~70–75           |
| Ensemble    | ~74–80           |

---

## 📁 Output Files

- `outputs/submission.csv` — Final submission for HackerEarth
- `outputs/oof_predictions.csv` — Out-of-fold predictions for analysis
- `models/lgbm_model.pkl` — Saved LightGBM model
- `models/xgb_model.pkl` — Saved XGBoost model
- `models/encoder.pkl` — Fitted feature pipeline
- `logs/train.log` — Training log
