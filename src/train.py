import argparse
import warnings
import numpy as np
import pandas as pd
import joblib
import lightgbm as lgb
import xgboost as xgb
import optuna
from pathlib import Path
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

from src.config import (
    TRAIN_PATH, TEST_PATH,
    LGBM_MODEL_PATH, XGB_MODEL_PATH, ENCODER_PATH,
    ENSEMBLE_MODEL_PATH, OOF_PREDICTIONS_PATH,
    LGBM_PARAMS, XGB_PARAMS,
    N_FOLDS, EARLY_STOPPING_ROUNDS, RANDOM_SEED,
    USE_LOG_TRANSFORM, LOG_TRANSFORM_OFFSET,
    ENSEMBLE_WEIGHTS, OPTUNA_N_TRIALS,
)
from src.preprocessing import TrafficFeaturePipeline
from src.utils import (
    get_logger, timer, save_model, load_model,
    evaluate_predictions, competition_score,
    log_transform, inverse_log_transform,
    ensure_dirs, reduce_mem_usage
)

logger = get_logger("train")

def load_data() -> tuple:
    logger.info(f"Loading training data from: {TRAIN_PATH}")
    train_df = pd.read_csv(TRAIN_PATH)
    logger.info(f"Train shape: {train_df.shape}")

    logger.info(f"Loading test data from: {TEST_PATH}")
    test_df = pd.read_csv(TEST_PATH)
    logger.info(f"Test shape: {test_df.shape}")

    return train_df, test_df

def cross_validate_lgbm(X: pd.DataFrame,y: pd.Series,params: dict,n_folds: int = N_FOLDS,use_log: bool = USE_LOG_TRANSFORM,) -> tuple:

    kf = KFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_SEED)
    oof_preds = np.zeros(len(X))
    fold_scores    = []
    best_iters     = []
    y_target = log_transform(y) if use_log else y.values

    for fold, (train_idx, val_idx) in enumerate(kf.split(X, y), 1):
        logger.info(f"  ── LightGBM Fold {fold}/{n_folds}")

        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y_target[train_idx], y_target[val_idx]

        train_data = lgb.Dataset(X_tr, label=y_tr)
        val_data   = lgb.Dataset(X_val, label=y_val, reference=train_data)

        fold_params = params.copy()
        n_estimators = fold_params.pop("n_estimators", 2000)

        callbacks = [
            lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False),
            lgb.log_evaluation(period=-1)   # suppress per-round logs
        ]

        model = lgb.train(fold_params,train_data,num_boost_round=n_estimators,valid_sets=[val_data],callbacks=callbacks,)
        best_iters.append(model.best_iteration)
        val_preds_log = model.predict(X_val, num_iteration=model.best_iteration)

        if use_log:
            val_preds = inverse_log_transform(pd.Series(val_preds_log))
            val_preds = np.clip(val_preds, 0, 1)
        else:
            val_preds = np.clip(val_preds_log, 0, 1)

        oof_preds[val_idx] = val_preds

        score = competition_score(y.iloc[val_idx].values, val_preds)
        fold_scores.append(score)
        logger.info(f"     Fold {fold} CompScore={score:.4f} | best_iter={model.best_iteration}")

    mean_score = np.mean(fold_scores)
    std_score  = np.std(fold_scores)
    logger.info(f"  LightGBM OOF Score: {mean_score:.4f} ± {std_score:.4f}")

    return oof_preds, fold_scores, best_iters


def cross_validate_xgb(X: pd.DataFrame,y: pd.Series,params: dict,n_folds: int = N_FOLDS,use_log: bool = USE_LOG_TRANSFORM,) -> tuple:
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_SEED)
    oof_preds = np.zeros(len(X))
    fold_scores   = []
    best_iters    = []

    y_target = log_transform(y).values if use_log else y.values

    for fold, (train_idx, val_idx) in enumerate(kf.split(X, y), 1):
        logger.info(f"  ── XGBoost Fold {fold}/{n_folds}")

        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y_target[train_idx], y_target[val_idx]

        fold_params = params.copy()
        n_estimators = fold_params.pop("n_estimators", 2000)

        model = xgb.XGBRegressor(
            **fold_params,
            n_estimators=n_estimators,
            early_stopping_rounds=EARLY_STOPPING_ROUNDS,
        )

        model.fit(X_tr, y_tr,eval_set=[(X_val, y_val)],verbose=False,)

        best_iters.append(model.best_iteration)
        val_preds_log = model.predict(X_val)

        if use_log:
            val_preds = inverse_log_transform(pd.Series(val_preds_log))
            val_preds = np.clip(val_preds.values, 0, 1)
        else:
            val_preds = np.clip(val_preds_log, 0, 1)

        oof_preds[val_idx] = val_preds

        score = competition_score(y.iloc[val_idx].values, val_preds)
        fold_scores.append(score)
        logger.info(f"     Fold {fold} CompScore={score:.4f} | best_iter={model.best_iteration}")

    mean_score = np.mean(fold_scores)
    std_score  = np.std(fold_scores)
    logger.info(f"  XGBoost OOF Score: {mean_score:.4f} ± {std_score:.4f}")

    return oof_preds, fold_scores, best_iters

def train_final_lgbm(X: pd.DataFrame,y: pd.Series,params: dict,best_iterations: list,use_log: bool = USE_LOG_TRANSFORM,) -> lgb.Booster:

    avg_best_iter = int(np.mean(best_iterations) * 1.1)
    logger.info(f"Training final LightGBM | n_estimators={avg_best_iter}")

    y_target = log_transform(y) if use_log else y

    fold_params = params.copy()
    fold_params.pop("n_estimators", None)

    train_data = lgb.Dataset(X, label=y_target)
    model = lgb.train(fold_params,train_data,num_boost_round=avg_best_iter,)
    return model


def train_final_xgb(X: pd.DataFrame,y: pd.Series,params: dict,best_iterations: list,use_log: bool = USE_LOG_TRANSFORM,) -> xgb.XGBRegressor:

    avg_best_iter = int(np.mean(best_iterations) * 1.1)
    logger.info(f"Training final XGBoost | n_estimators={avg_best_iter}")

    y_target = log_transform(y).values if use_log else y.values

    fold_params = params.copy()
    fold_params.pop("n_estimators", None)

    model = xgb.XGBRegressor(**fold_params, n_estimators=avg_best_iter)
    model.fit(X, y_target, verbose=False)
    return model

def tune_lgbm(X: pd.DataFrame,y: pd.Series,n_trials: int = OPTUNA_N_TRIALS,) -> dict:

    logger.info(f"Starting Optuna search for LightGBM ({n_trials} trials)...")
    y_log = log_transform(y)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "objective":  "regression",
            "metric":"rmse",
            "verbosity":-1,
            "boosting_type":"gbdt",
            "num_leaves":trial.suggest_int("num_leaves", 63, 255),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.6, 1.0),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.6, 1.0),
            "bagging_freq": trial.suggest_int("bagging_freq", 1, 7),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 50),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
            "n_jobs":-1,
        }
        n_estimators = trial.suggest_int("n_estimators", 500, 3000)

        kf = KFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED)
        scores = []

        for train_idx, val_idx in kf.split(X):
            X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_tr, y_val = y_log.iloc[train_idx], y_log.iloc[val_idx]
            y_orig_val  = y.iloc[val_idx]

            train_data = lgb.Dataset(X_tr, label=y_tr)
            val_data   = lgb.Dataset(X_val, label=y_val, reference=train_data)

            callbacks = [lgb.early_stopping(50, verbose=False),lgb.log_evaluation(period=-1)]

            model = lgb.train(params, train_data,num_boost_round=n_estimators,valid_sets=[val_data],callbacks=callbacks,)

            preds_log = model.predict(X_val)
            preds     = np.clip(inverse_log_transform(pd.Series(preds_log)).values, 0, 1)
            scores.append(competition_score(y_orig_val.values, preds))

        return np.mean(scores)

    study = optuna.create_study(direction="maximize", study_name="lgbm_tuning")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    best_params = study.best_params
    best_score  = study.best_value
    logger.info(f"Best LightGBM score from Optuna: {best_score:.4f}")
    logger.info(f"Best params: {best_params}")

    final_params = {
        "objective": "regression",
        "metric": "rmse",
        "boosting_type": "gbdt",
        "verbosity": -1,
        "n_jobs":-1,
        "random_state":RANDOM_SEED,
    }
    final_params.update(best_params)
    return final_params

def optimize_ensemble_weights(oof_lgbm: np.ndarray,oof_xgb: np.ndarray,y_true: np.ndarray,) -> list:
    logger.info("Optimizing ensemble weights...")
    best_score  = -np.inf
    best_weights = [0.6, 0.4]

    for w_lgbm in np.arange(0.0, 1.05, 0.05):
        w_xgb = 1.0 - w_lgbm
        blended = w_lgbm * oof_lgbm + w_xgb * oof_xgb
        score   = competition_score(y_true, blended)
        if score > best_score:
            best_score   = score
            best_weights = [round(w_lgbm, 2), round(w_xgb, 2)]

    logger.info(
        f"Best ensemble weights: LGBM={best_weights[0]}, XGB={best_weights[1]} "
        f"| Score={best_score:.4f}"
    )
    return best_weights

def main(tune: bool = False):
    ensure_dirs()
    logger.info("=" * 60)
    logger.info("TRAFFIC DEMAND PREDICTION — TRAINING PIPELINE")
    logger.info("=" * 60)

    with timer("Data loading", logger):
        train_df, test_df = load_data()

    with timer("Feature engineering", logger):
        pipeline = TrafficFeaturePipeline()
        X_train, y_train = pipeline.fit_transform(train_df)
        X_test            = pipeline.transform(test_df)

        X_train = reduce_mem_usage(X_train, verbose=True)
        X_test  = reduce_mem_usage(X_test, verbose=True)

        logger.info(f"X_train shape: {X_train.shape}")
        logger.info(f"X_test shape:  {X_test.shape}")

    pipeline.save(ENCODER_PATH)

    lgbm_params = LGBM_PARAMS.copy()
    xgb_params  = XGB_PARAMS.copy()

    if tune:
        with timer("Optuna tuning", logger):
            lgbm_params = tune_lgbm(X_train, y_train)
            logger.info(f"Using tuned LGBM params: {lgbm_params}")
    else:
        logger.info("Skipping Optuna tuning — using default params (pass --tune to enable)")

    logger.info("\n--- LightGBM Cross-Validation ---")
    with timer("LightGBM CV", logger):
        oof_lgbm, lgbm_scores, lgbm_best_iters = cross_validate_lgbm(
            X_train, y_train, lgbm_params
        )

    logger.info("\nXGBoost Cross-Validation")
    with timer("XGBoost CV", logger):
        oof_xgb, xgb_scores, xgb_best_iters = cross_validate_xgb(
            X_train, y_train, xgb_params
        )

    ensemble_weights = optimize_ensemble_weights(oof_lgbm, oof_xgb, y_train.values)

    oof_blended = (ensemble_weights[0] * oof_lgbm +ensemble_weights[1] * oof_xgb)
    final_oof_score = competition_score(y_train.values, oof_blended)
    logger.info(f"\nFinal blended OOF competition score: {final_oof_score:.4f}")

    oof_df = pd.DataFrame({
        "actual":y_train.values,
        "oof_lgbm":oof_lgbm,
        "oof_xgb":oof_xgb,
        "oof_blended":oof_blended,
    })
    oof_df.to_csv(OOF_PREDICTIONS_PATH, index=False)
    logger.info(f"OOF predictions saved → {OOF_PREDICTIONS_PATH}")

    logger.info("\n--- Training Final Models on Full Dataset ---")

    with timer("Final LightGBM training", logger):
        final_lgbm = train_final_lgbm(
            X_train, y_train, lgbm_params, lgbm_best_iters
        )
        save_model(final_lgbm, LGBM_MODEL_PATH, logger)

    with timer("Final XGBoost training", logger):
        final_xgb = train_final_xgb(
            X_train, y_train, xgb_params, xgb_best_iters
        )
        save_model(final_xgb, XGB_MODEL_PATH, logger)

    save_model(ensemble_weights, ENSEMBLE_MODEL_PATH, logger)
    logger.info(f"Ensemble weights: {ensemble_weights}")

    logger.info("\n" + "=" * 60)
    logger.info("TRAINING COMPLETE")
    logger.info(f"  LightGBM CV: {np.mean(lgbm_scores):.4f} ± {np.std(lgbm_scores):.4f}")
    logger.info(f"  XGBoost CV: {np.mean(xgb_scores):.4f} ± {np.std(xgb_scores):.4f}")
    logger.info(f"  Ensemble OOF : {final_oof_score:.4f}")
    logger.info(f"  Weights : LGBM={ensemble_weights[0]}, XGB={ensemble_weights[1]}")
    logger.info("=" * 60)

    return {
        "lgbm_score":np.mean(lgbm_scores),
        "xgb_score":np.mean(xgb_scores),
        "ensemble_score":final_oof_score,
        "weights": ensemble_weights,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train traffic demand prediction models")
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Run Optuna hyperparameter tuning before training (takes longer)"
    )
    args = parser.parse_args()
    main(tune=args.tune)
