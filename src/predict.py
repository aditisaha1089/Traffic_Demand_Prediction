import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from pathlib import Path
warnings.filterwarnings("ignore")

from src.config import (
    TEST_PATH, SAMPLE_SUBMISSION_PATH, SUBMISSION_PATH,
    LGBM_MODEL_PATH, XGB_MODEL_PATH, ENCODER_PATH,
    ENSEMBLE_MODEL_PATH, INDEX_COL, TARGET_COL,
    USE_LOG_TRANSFORM, LOG_TRANSFORM_OFFSET,
)
from src.preprocessing import TrafficFeaturePipeline
from src.utils import (
    get_logger, timer, load_model,
    inverse_log_transform, ensure_dirs
)

logger = get_logger("predict")
def load_artifacts() -> tuple:
    logger.info("Loading trained artifacts...")
    lgbm_model = load_model(LGBM_MODEL_PATH, logger)
    xgb_model = load_model(XGB_MODEL_PATH, logger)
    ensemble_weights = load_model(ENSEMBLE_MODEL_PATH, logger)
    pipeline = TrafficFeaturePipeline.load(ENCODER_PATH)
    logger.info(f"Ensemble weights: LGBM={ensemble_weights[0]}, XGB={ensemble_weights[1]}")
    return lgbm_model, xgb_model, ensemble_weights, pipeline


def generate_predictions(lgbm_model,xgb_model,ensemble_weights: list,X_test: pd.DataFrame,use_log: bool = USE_LOG_TRANSFORM,) -> np.ndarray:
    logger.info("Generating LightGBM predictions...")
    lgbm_preds_raw = lgbm_model.predict(X_test)
    logger.info("Generating XGBoost predictions...")
    xgb_preds_raw = xgb_model.predict(X_test)

    if use_log:
        lgbm_preds = np.clip(inverse_log_transform(pd.Series(lgbm_preds_raw)).values, 0, 1)
        xgb_preds = np.clip(inverse_log_transform(pd.Series(xgb_preds_raw)).values, 0, 1)
    else:
        lgbm_preds = np.clip(lgbm_preds_raw, 0, 1)
        xgb_preds  = np.clip(xgb_preds_raw, 0, 1)

    w_lgbm, w_xgb = ensemble_weights
    blended = w_lgbm * lgbm_preds + w_xgb * xgb_preds
    blended = np.clip(blended, 0, 1)

    logger.info(f"Prediction stats | min={blended.min():.4f} | max={blended.max():.4f} | " f"mean={blended.mean():.4f} | std={blended.std():.4f}")
    return blended


def create_submission(test_df: pd.DataFrame,predictions: np.ndarray,output_path: Path,) -> pd.DataFrame:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission = pd.DataFrame({INDEX_COL:  test_df[INDEX_COL].values,TARGET_COL: predictions,})

    sample = pd.read_csv(SAMPLE_SUBMISSION_PATH)
    logger.info(f"Sample submission shape: {sample.shape}")
    logger.info(f"Our submission shape:    {submission.shape}")

    if submission.shape[0] != 41778:
        logger.warning(f"Submission row count mismatch! Expected 41778, got {submission.shape[0]}")

    submission.to_csv(output_path, index=False)
    logger.info(f"Submission saved → {output_path}")
    logger.info(f"Preview:\n{submission.head()}")

    return submission

def main():
    ensure_dirs()
    logger.info("=" * 60)
    logger.info("TRAFFIC DEMAND PREDICTION — INFERENCE PIPELINE")
    logger.info("=" * 60)

    with timer("Loading artifacts", logger):
        lgbm_model, xgb_model, ensemble_weights, pipeline = load_artifacts()
    with timer("Loading test data", logger):
        test_df = pd.read_csv(TEST_PATH)
        logger.info(f"Test data shape: {test_df.shape}")
    with timer("Transforming test features", logger):
        X_test = pipeline.transform(test_df)
        logger.info(f"X_test shape: {X_test.shape}")
    with timer("Generating predictions", logger):
        predictions = generate_predictions(
            lgbm_model, xgb_model, ensemble_weights, X_test
        )
    with timer("Saving submission", logger):
        submission = create_submission(test_df, predictions, SUBMISSION_PATH)

    logger.info("\n" + "=" * 60)
    logger.info("INFERENCE COMPLETE")
    logger.info(f"Submission saved to: {SUBMISSION_PATH}")
    logger.info("=" * 60)

    return submission

if __name__ == "__main__":
    main()