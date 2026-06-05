import os
import time
import logging
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from contextlib import contextmanager
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
 
from src.config import LOGS_DIR, MODELS_DIR, OUTPUTS_DIR, DATA_PROCESSED_DIR
 
def ensure_dirs():
    for directory in [LOGS_DIR, MODELS_DIR, OUTPUTS_DIR, DATA_PROCESSED_DIR]:
        Path(directory).mkdir(parents=True, exist_ok=True)

def get_logger(name: str = "traffic_demand") -> logging.Logger:

    ensure_dirs()
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
 
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
 
    log_file = LOGS_DIR / f"{name}.log"
    file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
    file_handler.setLevel(logging.INFO)
 
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    console_handler.setFormatter(formatter)
    file_handler.setFormatter(formatter)
 
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    return logger
 
def competition_score(actual: np.ndarray, predicted: np.ndarray) -> float:
    r2 = r2_score(actual, predicted)
    return max(0.0, 100.0 * r2)
 
def evaluate_predictions(
    actual: np.ndarray,
    predicted: np.ndarray,
    label: str = "Validation",
    logger: logging.Logger = None
) -> dict:

    r2   = r2_score(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    mae  = mean_absolute_error(actual, predicted)
    comp = max(0.0, 100.0 * r2)
 
    metrics = {
        "R2":round(r2, 6),
        "RMSE":round(rmse, 6),
        "MAE":round(mae, 6),
        "CompetitionScore":round(comp, 4),
    }
 
    msg = (
        f"[{label}] R²={r2:.4f} | RMSE={rmse:.4f} | "
        f"MAE={mae:.4f} | CompScore={comp:.2f}"
    )
    if logger:
        logger.info(msg)
    else:
        print(msg)
 
    return metrics

def save_model(model, path: Path, logger=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    msg = f"Model saved → {path}"
    if logger:
        logger.info(msg)
    else:
        print(msg)
 
 
def load_model(path: Path, logger=None):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    model = joblib.load(path)
    msg = f"Model loaded ← {path}"
    if logger:
        logger.info(msg)
    else:
        print(msg)
    return model
 
@contextmanager
def timer(label: str = "Block", logger=None):
    start = time.time()
    try:
        yield
    finally:
        elapsed = time.time() - start
        msg = f"[TIMER] {label} completed in {elapsed:.2f}s"
        if logger:
            logger.info(msg)
        else:
            print(msg)
 
def reduce_mem_usage(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    start_mem = df.memory_usage(deep=True).sum() / 1024 ** 2
 
    for col in df.columns:
        col_type = df[col].dtype
 
        if col_type != object:
            c_min = df[col].min()
            c_max = df[col].max()
 
            if str(col_type).startswith("int"):
                if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                    df[col] = df[col].astype(np.int8)
                elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)
                elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                    df[col] = df[col].astype(np.int32)
 
            elif str(col_type).startswith("float"):
                if c_min > np.finfo(np.float32).min and c_max < np.finfo(np.float32).max:
                    df[col] = df[col].astype(np.float32)
 
    end_mem = df.memory_usage(deep=True).sum() / 1024 ** 2
    if verbose:
        print(f"Memory usage reduced: {start_mem:.2f} MB → {end_mem:.2f} MB "
              f"({100 * (start_mem - end_mem) / start_mem:.1f}% reduction)")
    return df
 
def log_transform(series: pd.Series, offset: float = 1e-6) -> pd.Series:
    return np.log1p(series + offset)

def inverse_log_transform(series: pd.Series, offset: float = 1e-6) -> pd.Series:
    return np.expm1(series) - offset