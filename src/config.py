import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

#data paths
DATA_RAW_DIR       = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"

TRAIN_PATH             = DATA_RAW_DIR / "train.csv"
TEST_PATH              = DATA_RAW_DIR / "test.csv"
SAMPLE_SUBMISSION_PATH = DATA_RAW_DIR / "sample_submission.csv"
 
PROCESSED_TRAIN_PATH = DATA_PROCESSED_DIR / "train_features.pkl"
PROCESSED_TEST_PATH  = DATA_PROCESSED_DIR / "test_features.pkl"
 
#model & output paths
MODELS_DIR  = ROOT_DIR / "models"
OUTPUTS_DIR = ROOT_DIR / "outputs"
LOGS_DIR    = ROOT_DIR / "logs"
 
LGBM_MODEL_PATH     = MODELS_DIR / "lgbm_model.pkl"
XGB_MODEL_PATH      = MODELS_DIR / "xgb_model.pkl"
ENSEMBLE_MODEL_PATH = MODELS_DIR / "ensemble_weights.pkl"
SCALER_PATH         = MODELS_DIR / "scaler.pkl"
ENCODER_PATH        = MODELS_DIR / "encoder.pkl"
 
SUBMISSION_PATH     = OUTPUTS_DIR / "submission.csv"
OOF_PREDICTIONS_PATH = OUTPUTS_DIR / "oof_predictions.csv"
 
#columns
TARGET_COL = "demand"
INDEX_COL  = "Index"

CATEGORICAL_COLS = ["RoadType", "LargeVehicles", "Landmarks", "Weather"]
NUMERIC_COLS = ["NumberofLanes", "Temperature"]
COLS_TO_DROP = ["geohash", "timestamp", "Index"]
 
#feature engineering paths

GEOHASH_PRECISION = 6 #geohash precision levels for neighbor features
TOTAL_TIME_SLOTS = 96 #time slots/day (15-minute intervals= 96 slots)
SLOT_MINUTES = 15 #minutes per slot

#model hyperparameters
LGBM_PARAMS = {
    "objective":"regression",
    "metric":"rmse",
    "boosting_type":"gbdt",
    "num_leaves":127,
    "learning_rate":0.05,
    "feature_fraction": 0.8,
    "bagging_fraction":0.8,
    "bagging_freq": 5,
    "min_child_samples": 20,
    "reg_alpha": 0.1,
    "reg_lambda":0.1,
    "n_estimators":2000,
    "random_state": 42,
    "n_jobs":-1,
    "verbose":-1,
}
 
XGB_PARAMS = {
    "objective":"reg:squarederror",
    "eval_metric": "rmse",
    "max_depth": 6,
    "learning_rate":0.05,
    "n_estimators": 2000,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "random_state":42,
    "n_jobs":-1,
    "verbosity": 0,
}
 
RANDOM_SEED          = 42
N_FOLDS              = 5          #Cross-validation folds
EARLY_STOPPING_ROUNDS = 100       #Early stopping patience
OPTUNA_N_TRIALS      = 50         #Number of hyperparameter search trials
USE_LOG_TRANSFORM    = True       #Log-transform demand (highly skewed)
LOG_TRANSFORM_OFFSET = 1e-6       #Small offset to avoid log(0)

ENSEMBLE_WEIGHTS = [0.6, 0.4]
 
CATEGORICAL_IMPUTE_STRATEGY = "most_frequent"   # or "constant" with fill_value="Unknown"
NUMERIC_IMPUTE_STRATEGY     = "median"
WEATHER_ORDER = ["Sunny", "Foggy", "Rainy", "Snowy"]  # Rough severity ordering