import warnings
warnings.filterwarnings("ignore")
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys
 
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.config import (
    LGBM_MODEL_PATH, XGB_MODEL_PATH, ENCODER_PATH,
    ENSEMBLE_MODEL_PATH, SUBMISSION_PATH, OOF_PREDICTIONS_PATH,
    TRAIN_PATH, TEST_PATH
)

st.set_page_config(
    page_title="Traffic Demand Prediction",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

@st.cache_resource
def load_models():
    from src.utils import load_model
    from src.preprocessing import TrafficFeaturePipeline

    try:
        lgbm_model       = load_model(LGBM_MODEL_PATH)
        xgb_model        = load_model(XGB_MODEL_PATH)
        ensemble_weights = load_model(ENSEMBLE_MODEL_PATH)
        pipeline         = TrafficFeaturePipeline.load(ENCODER_PATH)
        return lgbm_model, xgb_model, ensemble_weights, pipeline, None
    except Exception as e:
        return None, None, None, None, str(e)
 
@st.cache_data
def load_training_data():
    """Load raw training data for EDA."""
    if Path(TRAIN_PATH).exists():
        return pd.read_csv(TRAIN_PATH)
    return None

@st.cache_data
def load_oof_predictions():
    """Load out-of-fold predictions if available."""
    if Path(OOF_PREDICTIONS_PATH).exists():
        return pd.read_csv(OOF_PREDICTIONS_PATH)
    return None

def predict_from_df(df, lgbm_model, xgb_model, ensemble_weights, pipeline):
    from src.utils import inverse_log_transform
    from src.config import USE_LOG_TRANSFORM
    X = pipeline.transform(df)
    lgbm_raw = lgbm_model.predict(X)
    xgb_raw  = xgb_model.predict(X)
 
    if USE_LOG_TRANSFORM:
        lgbm_preds = np.clip(inverse_log_transform(pd.Series(lgbm_raw)).values, 0, 1)
        xgb_preds  = np.clip(inverse_log_transform(pd.Series(xgb_raw)).values, 0, 1)
    else:
        lgbm_preds = np.clip(lgbm_raw, 0, 1)
        xgb_preds  = np.clip(xgb_raw, 0, 1)
 
    w_lgbm, w_xgb = ensemble_weights
    blended = np.clip(w_lgbm * lgbm_preds + w_xgb * xgb_preds, 0, 1)
    return blended, lgbm_preds, xgb_preds

with st.sidebar:
    st.image("https://img.icons8.com/color/96/traffic-light.png", width=80)
    st.title("🚦Traffic Demand")
    st.caption("Gridlock Hackathon 2.0")
    st.markdown("---")
    page = st.radio(
        "Navigate",
        ["Dashboard", "Predict", "Model Analysis", "Data Explorer"],
        label_visibility="collapsed"
    )
    st.markdown("---")
    st.caption("Model: LightGBM + XGBoost Ensemble")

lgbm_model, xgb_model, ensemble_weights, pipeline, load_error = load_models()
models_loaded = lgbm_model is not None

if page == "Dashboard":
    st.title("Traffic Demand Prediction Dashboard")
    st.markdown("**Gridlock Hackathon 2.0** — Predict traffic demand at urban locations")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        status = "✅ Ready" if models_loaded else "❌ Not Trained"
        st.metric("Model Status", status)
    with col2:
        st.metric("Training Samples", "77,299")
    with col3:
        st.metric("Test Samples", "41,778")
    with col4:
        st.metric("Features Engineered", "~45+")
 
    st.markdown("---")
 
    oof_df = load_oof_predictions()
    if oof_df is not None:
        from sklearn.metrics import r2_score
        from src.utils import competition_score
 
        col1, col2, col3 = st.columns(3)
        oof_score_lgbm    = competition_score(oof_df["actual"], oof_df["oof_lgbm"])
        oof_score_xgb     = competition_score(oof_df["actual"], oof_df["oof_xgb"])
        oof_score_blended = competition_score(oof_df["actual"], oof_df["oof_blended"])
 
        with col1:
            st.metric("LightGBM OOF Score", f"{oof_score_lgbm:.2f}/100")
        with col2:
            st.metric("XGBoost OOF Score", f"{oof_score_xgb:.2f}/100")
        with col3:
            st.metric("Ensemble OOF Score", f"{oof_score_blended:.2f}/100",
                      delta=f"+{oof_score_blended - max(oof_score_lgbm, oof_score_xgb):.2f} vs best single")
 
        # Actual vs Predicted scatter
        st.subheader("Actual vs Predicted (OOF)")
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        for ax, col_name, label in zip(
            axes,
            ["oof_lgbm", "oof_xgb", "oof_blended"],
            ["LightGBM", "XGBoost", "Ensemble"]
        ):
            # Sample for speed
            sample = oof_df.sample(min(5000, len(oof_df)), random_state=42)
            ax.scatter(sample["actual"], sample[col_name], alpha=0.1, s=5, color="#2196F3")
            ax.plot([0, 1], [0, 1], "r--", linewidth=1)
            ax.set_xlabel("Actual Demand")
            ax.set_ylabel("Predicted Demand")
            ax.set_title(f"{label} (Score={competition_score(oof_df['actual'], oof_df[col_name]):.2f})")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
 
    else:
        st.info("Train the model first (`python -m src.train`) to see performance metrics here.")
 
    # Demand distribution from training data
    train_df = load_training_data()
    if train_df is not None:
        st.subheader("Training Data — Demand Distribution")
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
 
        axes[0].hist(train_df["demand"], bins=50, color="#4CAF50", edgecolor="white", alpha=0.8)
        axes[0].set_xlabel("Demand")
        axes[0].set_ylabel("Count")
        axes[0].set_title("Demand Distribution (Original Scale)")
 
        axes[1].hist(np.log1p(train_df["demand"]), bins=50, color="#FF9800", edgecolor="white", alpha=0.8)
        axes[1].set_xlabel("log1p(Demand)")
        axes[1].set_ylabel("Count")
        axes[1].set_title("Demand Distribution (Log Scale)")
 
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
 
elif page == "Predict":
    st.title("Generate Predictions")
 
    if not models_loaded:
        st.error(f"Models not found. Please train the model first.\n\nError: {load_error}")
        st.code("python -m src.train", language="bash")
        st.stop()
 
    tab1, tab2 = st.tabs(["Upload CSV", "Use Default Test File"])
 
    with tab1:
        st.markdown("Upload your test CSV file to generate predictions.")
        uploaded = st.file_uploader("Upload test.csv", type=["csv"])
 
        if uploaded:
            test_df = pd.read_csv(uploaded)
            st.write(f"Loaded {len(test_df)} rows")
            st.dataframe(test_df.head())
 
            if st.button("Generate Predictions", key="predict_upload"):
                with st.spinner("Running prediction pipeline..."):
                    preds, lgbm_p, xgb_p = predict_from_df(
                        test_df, lgbm_model, xgb_model, ensemble_weights, pipeline
                    )
                    sub = pd.DataFrame({"Index": test_df["Index"], "demand": preds})
 
                st.success("✅ Predictions generated!")
                st.dataframe(sub.head(10))
 
                col1, col2, col3 = st.columns(3)
                col1.metric("Min Demand", f"{preds.min():.4f}")
                col2.metric("Mean Demand", f"{preds.mean():.4f}")
                col3.metric("Max Demand", f"{preds.max():.4f}")
 
                csv_bytes = sub.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "⬇️ Download Submission CSV",
                    csv_bytes,
                    "submission.csv",
                    "text/csv"
                )
 
    with tab2:
        st.markdown(f"Using default test file: `{TEST_PATH}`")
 
        if Path(TEST_PATH).exists():
            test_df = pd.read_csv(TEST_PATH)
            st.write(f"Test file has {len(test_df)} rows")
            st.dataframe(test_df.head())
 
            if st.button("Generate Predictions", key="predict_default"):
                with st.spinner("Running prediction pipeline..."):
                    preds, lgbm_p, xgb_p = predict_from_df(
                        test_df, lgbm_model, xgb_model, ensemble_weights, pipeline
                    )
                    sub = pd.DataFrame({"Index": test_df["Index"], "demand": preds})
 
                st.success("✅ Predictions generated!")
                st.dataframe(sub.head(10))
 
                # Prediction distribution
                fig, ax = plt.subplots(figsize=(8, 3))
                ax.hist(preds, bins=50, color="#9C27B0", edgecolor="white", alpha=0.8)
                ax.set_xlabel("Predicted Demand")
                ax.set_ylabel("Count")
                ax.set_title("Prediction Distribution")
                st.pyplot(fig)
                plt.close()
 
                csv_bytes = sub.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "⬇️ Download Submission CSV",
                    csv_bytes,
                    "submission.csv",
                    "text/csv"
                )
        else:
            st.warning(f"Default test file not found at {TEST_PATH}")
 
elif page == "Model Analysis":
    st.title("Model Analysis")
    if not models_loaded:
        st.error("Models not loaded. Train the model first.")
        st.stop()
    st.subheader("Feature Importance (LightGBM)")
    try:
        import lightgbm as lgb
 
        importance_df = pd.DataFrame({
            "feature":    lgbm_model.feature_name(),
            "importance": lgbm_model.feature_importance(importance_type="gain"),
        }).sort_values("importance", ascending=False).head(30)
 
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.barplot(
            data=importance_df,
            y="feature", x="importance",
            palette="viridis", ax=ax
        )
        ax.set_title("Top 30 Feature Importances (Gain)")
        ax.set_xlabel("Importance (Gain)")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
 
        st.dataframe(importance_df)
 
    except Exception as e:
        st.error(f"Could not load feature importance: {e}")
 
    if ensemble_weights:
        st.subheader("Ensemble Weights")
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.bar(
            ["LightGBM", "XGBoost"],
            ensemble_weights,
            color=["#2196F3", "#FF5722"]
        )
        ax.set_ylabel("Weight")
        ax.set_title("Ensemble Model Weights")
        ax.set_ylim(0, 1)
        for i, v in enumerate(ensemble_weights):
            ax.text(i, v + 0.01, f"{v:.2f}", ha="center", fontweight="bold")
        st.pyplot(fig)
        plt.close()
 
elif page == "Data Explorer":
    st.title("Data Explorer")
 
    train_df = load_training_data()
    if train_df is None:
        st.warning("Training data not found.")
        st.stop()
 
    st.subheader("Dataset Overview")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Training Rows", f"{len(train_df):,}")
        st.metric("Unique Geohashes", f"{train_df['geohash'].nunique():,}")
    with col2:
        st.metric("Missing Temperature", f"{train_df['Temperature'].isna().sum():,}")
        st.metric("Missing RoadType", f"{train_df['RoadType'].isna().sum():,}")
 
    st.subheader("Demand by Weather")
    fig, ax = plt.subplots(figsize=(8, 4))
    weather_demand = train_df.groupby("Weather")["demand"].mean().sort_values(ascending=False)
    sns.barplot(x=weather_demand.index, y=weather_demand.values, palette="coolwarm", ax=ax)
    ax.set_ylabel("Mean Demand")
    ax.set_title("Average Demand by Weather")
    st.pyplot(fig)
    plt.close()
 
    st.subheader("Demand by Road Type")
    fig, ax = plt.subplots(figsize=(6, 3))
    rt_demand = train_df.groupby("RoadType")["demand"].mean().sort_values(ascending=False)
    sns.barplot(x=rt_demand.index, y=rt_demand.values, palette="Set2", ax=ax)
    ax.set_ylabel("Mean Demand")
    ax.set_title("Average Demand by Road Type")
    st.pyplot(fig)
    plt.close()
 
    st.subheader("Demand Pattern by Hour of Day")
    train_df["hour"] = train_df["timestamp"].str.split(":").str[0].astype(int)
    hourly = train_df.groupby("hour")["demand"].mean()
 
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(hourly.index, hourly.values, marker="o", color="#E91E63", linewidth=2)
    ax.fill_between(hourly.index, hourly.values, alpha=0.2, color="#E91E63")
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Mean Demand")
    ax.set_title("Average Traffic Demand by Hour")
    ax.set_xticks(range(0, 24, 2))
    ax.grid(True, alpha=0.3)
    st.pyplot(fig)
    plt.close()
 
    st.subheader("Raw Training Data Sample")
    st.dataframe(train_df.sample(min(500, len(train_df))).reset_index(drop=True))
 