import numpy as np
import pandas as pd
import pygeohash as pgh
import joblib
import warnings
from pathlib import Path
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
warnings.filterwarnings("ignore")

from src.config import (
    CATEGORICAL_COLS, NUMERIC_COLS, TARGET_COL, INDEX_COL,
    PROCESSED_TRAIN_PATH, PROCESSED_TEST_PATH, ENCODER_PATH,
    GEOHASH_PRECISION, TOTAL_TIME_SLOTS,
    CATEGORICAL_IMPUTE_STRATEGY, NUMERIC_IMPUTE_STRATEGY,
    LOG_TRANSFORM_OFFSET, USE_LOG_TRANSFORM
)
from src.utils import get_logger, timer, log_transform
logger = get_logger("preprocessing")

#1. GEOHASH FEATURES
def decode_geohash(geohash_series: pd.Series) -> pd.DataFrame:
    results = []
    for gh in geohash_series:
        try:
            lat, lon, lat_err, lon_err = pgh.decode_exactly(gh)
            results.append({
                "geo_lat":lat,
                "geo_lon": lon,
                "geo_lat_err": lat_err,
                "geo_lon_err": lon_err,
            })
        except Exception:
            # Fallback for malformed geohash
            results.append({
                "geo_lat": np.nan,
                "geo_lon": np.nan,
                "geo_lat_err": np.nan,
                "geo_lon_err": np.nan,
            })
    return pd.DataFrame(results, index=geohash_series.index)

def extract_geohash_prefix_features(geohash_series: pd.Series) -> pd.DataFrame:
    df = pd.DataFrame(index=geohash_series.index)
    df["geohash_4"] = geohash_series.str[:4]
    df["geohash_5"] = geohash_series.str[:5]
    df["geohash_6"] = geohash_series.str[:]
    return df

#2. TIMESTAMP FEATURES
def extract_timestamp_features(timestamp_series: pd.Series) -> pd.DataFrame:

    time_parts = timestamp_series.str.split(":", expand=True).astype(int)
    hour   = time_parts[0]
    minute = time_parts[1]
    time_slot = hour * 4 + minute // 15

    hour_sin = np.sin(2 * np.pi * hour   / 24)
    hour_cos = np.cos(2 * np.pi * hour   / 24)
    slot_sin = np.sin(2 * np.pi * time_slot / TOTAL_TIME_SLOTS)
    slot_cos= np.cos(2 * np.pi * time_slot / TOTAL_TIME_SLOTS)
    minute_sin= np.sin(2 * np.pi * minute / 60)
    minute_cos= np.cos(2 * np.pi * minute / 60)

    is_rush_morning = ((hour >= 7)  & (hour < 9)).astype(int)
    is_rush_evening = ((hour >= 17) & (hour < 20)).astype(int)
    is_night = ((hour >= 22) | (hour < 6)).astype(int)
    is_business_hours = ((hour >= 9) & (hour < 17)).astype(int)
    is_midday = ((hour >= 11) & (hour < 14)).astype(int)
    is_early_morning = ((hour >= 6)  & (hour < 9)).astype(int)

    df = pd.DataFrame({
        "hour": hour.values,
        "minute": minute.values,
        "time_slot": time_slot.values,
        "hour_sin": hour_sin.values,
        "hour_cos": hour_cos.values,
        "slot_sin": slot_sin.values,
        "slot_cos": slot_cos.values,
        "minute_sin": minute_sin.values,
        "minute_cos": minute_cos.values,
        "is_rush_morning": is_rush_morning.values,
        "is_rush_evening": is_rush_evening.values,
        "is_night": is_night.values,
        "is_business_hours": is_business_hours.values,
        "is_midday": is_midday.values,
        "is_early_morning": is_early_morning.values,
    }, index=timestamp_series.index)

    return df

#3. TEMPERATURE FEATURES
def extract_temperature_features(temp_series: pd.Series) -> pd.DataFrame:
    df = pd.DataFrame(index=temp_series.index)
    df["temperature_missing"] = temp_series.isna().astype(int)
    df["Temperature"] = temp_series 
    bins   = [-np.inf, 5, 15, 25, 35, np.inf]
    labels = [0, 1, 2, 3, 4]  # numeric for tree models
    df["temp_bin"] = pd.cut(
        temp_series, bins=bins, labels=labels
    ).astype("float32")  # float to handle NaN
    return df

#4. ROAD FEATURES
def extract_road_features(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    result["is_highway"] = (df["RoadType"] == "Highway").astype(int)
    result["is_residential"] = (df["RoadType"] == "Residential").astype(int)
    result["is_street"] = (df["RoadType"] == "Street").astype(int)
    result["roadtype_missing"] = df["RoadType"].isna().astype(int)
    result["large_vehicles_allowed"] = (df["LargeVehicles"] == "Allowed").astype(int)
    result["has_landmark"] = (df["Landmarks"] == "Yes").astype(int)
    result["high_capacity"] = (result["is_highway"] * df["NumberofLanes"]).astype(int)
    result["large_on_highway"] = (result["is_highway"] * result["large_vehicles_allowed"]).astype(int)

    return result

#5.GEOHASH AGGREGATION
def compute_geohash_agg_features(train_df: pd.DataFrame,geohash_col: str = "geohash",target_col: str = TARGET_COL,) -> dict:
    agg = train_df.groupby(geohash_col)[target_col].agg([
        "mean", "median", "std", "min", "max", "count"
    ]).reset_index()

    agg.columns = [geohash_col,"geo_demand_mean","geo_demand_median","geo_demand_std","geo_demand_min","geo_demand_max","geo_demand_count",]
    agg["geo_demand_std"] = agg["geo_demand_std"].fillna(0)
    return agg


def compute_geohash_prefix_agg(train_df: pd.DataFrame,target_col: str = TARGET_COL) -> dict:
    
    train_df = train_df.copy()
    train_df["geohash_4"] = train_df["geohash"].str[:4]
    train_df["geohash_5"] = train_df["geohash"].str[:5]

    geo4 = train_df.groupby("geohash_4")[target_col].agg(["mean", "std"]).reset_index()
    geo4.columns = ["geohash_4", "geo4_demand_mean", "geo4_demand_std"]
    geo4["geo4_demand_std"] = geo4["geo4_demand_std"].fillna(0)

    geo5 = train_df.groupby("geohash_5")[target_col].agg(["mean", "std"]).reset_index()
    geo5.columns = ["geohash_5", "geo5_demand_mean", "geo5_demand_std"]
    geo5["geo5_demand_std"] = geo5["geo5_demand_std"].fillna(0)
    return geo4, geo5

def compute_timeslot_agg(train_df: pd.DataFrame, target_col: str = TARGET_COL) -> pd.DataFrame:
    slot_agg = train_df.groupby("time_slot")[target_col].agg(["mean", "median"]).reset_index()
    slot_agg.columns = ["time_slot", "slot_demand_mean", "slot_demand_median"]
    return slot_agg


def compute_geohash_timeslot_agg(train_df: pd.DataFrame,target_col: str = TARGET_COL) -> pd.DataFrame: 
    gt_agg = train_df.groupby(["geohash", "time_slot"])[target_col].agg(["mean", "count"]).reset_index()
    gt_agg.columns = ["geohash", "time_slot","geo_slot_demand_mean","geo_slot_demand_count"]
    return gt_agg

# 6. LABEL ENCODING
class MultiColumnLabelEncoder:
    def __init__(self, columns: list):
        self.columns  = columns
        self.encoders = {}

    def fit(self, df: pd.DataFrame) -> "MultiColumnLabelEncoder":
        for col in self.columns:
            le = LabelEncoder()
            values = list(df[col].fillna("missing").astype(str).unique())
            if "missing" not in values:
                values.append("missing")
            le.fit(sorted(values))   # sorted for determinism
            self.encoders[col] = le
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for col in self.columns:
            le = self.encoders[col]
            filled = df[col].fillna("missing").astype(str)
            # Handle unseen categories by mapping to 'missing'
            known = set(le.classes_)
            filled = filled.apply(lambda x: x if x in known else "missing")
            df[col] = le.transform(filled)
        return df

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)

#7. IMPUTATION
class FeatureImputer:
    def __init__(self):
        self.cat_imputer  = SimpleImputer(strategy=CATEGORICAL_IMPUTE_STRATEGY)
        self.num_imputer  = SimpleImputer(strategy=NUMERIC_IMPUTE_STRATEGY)
        self.cat_columns  = []
        self.num_columns  = []

    def fit(self, df: pd.DataFrame, cat_cols: list, num_cols: list) -> "FeatureImputer":
        self.cat_columns = [c for c in cat_cols if c in df.columns]
        self.num_columns = [c for c in num_cols if c in df.columns]

        if self.cat_columns:
            self.cat_imputer.fit(df[self.cat_columns].astype(str))
        if self.num_columns:
            self.num_imputer.fit(df[self.num_columns])
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        if self.cat_columns:
            imputed = self.cat_imputer.transform(df[self.cat_columns].astype(str))
            df[self.cat_columns] = imputed

            for col in self.cat_columns:
                try:
                    df[col] = pd.to_numeric(df[col])
                except (ValueError, TypeError):
                    pass  # keep as-is if not numeric
        if self.num_columns:
            df[self.num_columns] = self.num_imputer.transform(df[self.num_columns])
        return df

    def fit_transform(self, df: pd.DataFrame, cat_cols: list, num_cols: list) -> pd.DataFrame:
        return self.fit(df, cat_cols, num_cols).transform(df)

#8. MAIN PIPELINE
class TrafficFeaturePipeline:
    def __init__(self):
        self.label_encoder = None
        self.imputer = None
        self.geo_agg= None
        self.geo4_agg= None
        self.geo5_agg= None
        self.slot_agg  = None 
        self.geo_slot_agg= None
        self.feature_columns_ = None
        self.global_demand_mean = None 
        self.is_fitted_ = False

    def _build_raw_features(self, df: pd.DataFrame) -> pd.DataFrame:
        result = df.copy()
        geo_df = decode_geohash(result["geohash"])
        result = pd.concat([result, geo_df], axis=1)
        prefix_df = extract_geohash_prefix_features(result["geohash"])
        result = pd.concat([result, prefix_df], axis=1)

        ts_df = extract_timestamp_features(result["timestamp"])
        result = pd.concat([result, ts_df], axis=1)
        temp_df = extract_temperature_features(result["Temperature"])
        result = result.drop(columns=["Temperature"])
        result = pd.concat([result, temp_df], axis=1)

        result = extract_road_features(result)
        return result

    def _merge_agg_features(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.geo_agg is not None:
            df = df.merge(self.geo_agg, on="geohash", how="left")
            agg_cols = ["geo_demand_mean", "geo_demand_median", "geo_demand_std",
                        "geo_demand_min", "geo_demand_max", "geo_demand_count"]
            for col in agg_cols:
                df[col] = df[col].fillna(self.global_demand_mean if col == "geo_demand_mean" else 0)

        if self.geo4_agg is not None:
            df = df.merge(self.geo4_agg, on="geohash_4", how="left")
            df["geo4_demand_mean"] = df["geo4_demand_mean"].fillna(self.global_demand_mean)
            df["geo4_demand_std"]  = df["geo4_demand_std"].fillna(0)

        if self.geo5_agg is not None:
            df = df.merge(self.geo5_agg, on="geohash_5", how="left")
            df["geo5_demand_mean"] = df["geo5_demand_mean"].fillna(self.global_demand_mean)
            df["geo5_demand_std"]  = df["geo5_demand_std"].fillna(0)

        if self.slot_agg is not None:
            df = df.merge(self.slot_agg, on="time_slot", how="left")
            df["slot_demand_mean"]   = df["slot_demand_mean"].fillna(self.global_demand_mean)
            df["slot_demand_median"] = df["slot_demand_median"].fillna(self.global_demand_mean)

        if self.geo_slot_agg is not None:
            df = df.merge(self.geo_slot_agg, on=["geohash", "time_slot"], how="left")
            df["geo_slot_demand_mean"]  = df["geo_slot_demand_mean"].fillna(self.global_demand_mean)
            df["geo_slot_demand_count"] = df["geo_slot_demand_count"].fillna(0)

        return df

    def _add_cross_features(self, df: pd.DataFrame) -> pd.DataFrame:
        if "geo_demand_mean" in df.columns and "slot_demand_mean" in df.columns:
            df["geo_vs_slot_ratio"] = (
                df["geo_demand_mean"] / (df["slot_demand_mean"] + 1e-8)
            )
        if "Temperature" in df.columns:
            df["temp_x_is_highway"] = df["Temperature"] * df.get("is_highway", 0)
        if "hour" in df.columns:
            df["hour_x_landmark"] = df["hour"] * df.get("has_landmark", 0)
        if "NumberofLanes" in df.columns:
            df["lane_highway_combo"] = df["NumberofLanes"] * df.get("is_highway", 0)

        return df

    def fit_transform(self,train_df: pd.DataFrame) -> tuple:
        logger.info("Starting feature pipeline fit_transform...")
        with timer("Build raw features", logger):
            df = self._build_raw_features(train_df)
        self.global_demand_mean = train_df[TARGET_COL].mean()

        with timer("Compute aggregation features", logger):
            self.geo_agg      = compute_geohash_agg_features(train_df)
            self.geo4_agg, self.geo5_agg = compute_geohash_prefix_agg(train_df)
            train_with_slots  = df[["geohash", "time_slot", TARGET_COL]].copy()
            self.slot_agg     = compute_timeslot_agg(train_with_slots)
            self.geo_slot_agg = compute_geohash_timeslot_agg(train_with_slots)

        with timer("Merge aggregation features", logger):
            df = self._merge_agg_features(df)

        with timer("Add cross-features", logger):
            df = self._add_cross_features(df)

        encode_cols = ["RoadType", "LargeVehicles", "Landmarks", "Weather","geohash_4", "geohash_5", "geohash_6"]
        encode_cols = [c for c in encode_cols if c in df.columns]

        with timer("Label encoding", logger):
            self.label_encoder = MultiColumnLabelEncoder(columns=encode_cols)
            df = self.label_encoder.fit_transform(df)

        impute_cat_cols = ["RoadType", "Weather"]
        impute_num_cols = ["Temperature", "temp_bin"]
        impute_cat_cols = [c for c in impute_cat_cols if c in df.columns]
        impute_num_cols = [c for c in impute_num_cols if c in df.columns]

        with timer("Imputation", logger):
            self.imputer = FeatureImputer()
            df = self.imputer.fit_transform(df, impute_cat_cols, impute_num_cols)

        y = df[TARGET_COL].copy()
        drop_cols = [TARGET_COL, "geohash", "timestamp", INDEX_COL,"geohash_4", "geohash_5", "geohash_6"]
        drop_cols = [c for c in drop_cols if c in df.columns]
        X = df.drop(columns=drop_cols)

        self.feature_columns_ = X.columns.tolist()
        self.is_fitted_ = True
        logger.info(f"Pipeline fitted. Feature count: {len(self.feature_columns_)}")
        logger.info(f"Features: {self.feature_columns_}")
        return X, y

    def transform(self, test_df: pd.DataFrame) -> pd.DataFrame:
        if not self.is_fitted_:
            raise RuntimeError("Pipeline is not fitted. Call fit_transform() first.")
        logger.info("Transforming test data...")

        df = self._build_raw_features(test_df)
        df = self._merge_agg_features(df)
        df = self._add_cross_features(df)
        df = self.label_encoder.transform(df)
        df = self.imputer.transform(df)

        drop_cols = ["geohash", "timestamp", INDEX_COL, TARGET_COL, "geohash_4", "geohash_5", "geohash_6"]
        drop_cols = [c for c in drop_cols if c in df.columns]
        X = df.drop(columns=drop_cols)

        missing_cols = set(self.feature_columns_) - set(X.columns)
        for col in missing_cols:
            logger.warning(f"Missing column in test: {col} — filling with 0")
            X[col] = 0

        extra_cols = set(X.columns) - set(self.feature_columns_)
        if extra_cols:
            logger.warning(f"Extra columns in test (dropping): {extra_cols}")
            X = X.drop(columns=list(extra_cols))

        X = X[self.feature_columns_]
        return X

    def save(self, path: Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        logger.info(f"Pipeline saved → {path}")

    @classmethod
    def load(cls, path: Path) -> "TrafficFeaturePipeline":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Pipeline not found: {path}")
        pipeline = joblib.load(path)
        logger.info(f"Pipeline loaded ← {path}")
        return pipeline
