"""
Machine Learning Weather Prediction Pipeline.
Implements chronological time-series data preparation, feature engineering (lags, rolling stats, cyclic calendar),
baseline persistence modeling, Random Forest & Ridge regression training, and evaluation metrics.
"""
from typing import Dict, List, Tuple, Any, Optional
from pathlib import Path
import joblib
import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from config import MODELS_DIR


class StandaloneRegressionTree:
    """Fast, robust decision tree regressor for time-series meteorological prediction."""
    def __init__(self, max_depth: int = 6, min_samples_split: int = 4, rng: Optional[np.random.RandomState] = None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.rng = rng or np.random.RandomState()
        self.tree = None

    def fit(self, X: np.ndarray, y: np.ndarray, max_features: int, feature_gains: np.ndarray):
        self.tree = self._build(X, y, 0, max_features, feature_gains)

    def _build(self, X: np.ndarray, y: np.ndarray, depth: int, max_features: int, feature_gains: np.ndarray) -> dict:
        n_samples, n_features = X.shape
        if depth >= self.max_depth or n_samples < self.min_samples_split or np.var(y) < 1e-7:
            return {"leaf": True, "val": float(np.mean(y))}

        sample_k = min(max_features, n_features)
        feats = self.rng.choice(n_features, size=sample_k, replace=False)
        best_gain = -1.0
        best_feat = None
        best_thresh = None

        curr_var = float(np.var(y)) * n_samples

        for f in feats:
            vals = np.unique(X[:, f])
            if len(vals) <= 1:
                continue
            if len(vals) > 16:
                thresholds = np.quantile(vals, np.linspace(0.1, 0.9, 9))
            else:
                thresholds = (vals[:-1] + vals[1:]) / 2.0

            for t in thresholds:
                left_mask = X[:, f] <= t
                n_left = int(np.sum(left_mask))
                n_right = n_samples - n_left
                if n_left == 0 or n_right == 0:
                    continue
                var_left = float(np.var(y[left_mask])) * n_left
                var_right = float(np.var(y[~left_mask])) * n_right
                gain = curr_var - (var_left + var_right)
                if gain > best_gain:
                    best_gain = gain
                    best_feat = int(f)
                    best_thresh = float(t)

        if best_gain <= 0 or best_feat is None:
            return {"leaf": True, "val": float(np.mean(y))}

        feature_gains[best_feat] += best_gain
        left_mask = X[:, best_feat] <= best_thresh
        left_node = self._build(X[left_mask], y[left_mask], depth + 1, max_features, feature_gains)
        right_node = self._build(X[~left_mask], y[~left_mask], depth + 1, max_features, feature_gains)
        return {"leaf": False, "feat": best_feat, "thresh": best_thresh, "left": left_node, "right": right_node}

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.array([self._pred_one(self.tree, row) for row in X])

    def _pred_one(self, node: dict, x: np.ndarray) -> float:
        if node["leaf"]:
            return node["val"]
        if x[node["feat"]] <= node["thresh"]:
            return self._pred_one(node["left"], x)
        return self._pred_one(node["right"], x)


class StandaloneRandomForestRegressor:
    """
    Drop-in pure-Python/NumPy Random Forest Regressor.
    Ensures complete execution resilience on environments where scikit-learn tree C-extensions
    are blocked by OS Application Control policies (WDAC).
    """
    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 10,
        min_samples_leaf: int = 2,
        random_state: int = 42,
        n_jobs: int = 1
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.trees: List[StandaloneRegressionTree] = []
        self.feature_importances_: np.ndarray = np.array([])
        self.n_features_in_: int = 0

    def fit(self, X, y):
        X_mat = np.asarray(X, dtype=np.float64)
        y_vec = np.asarray(y, dtype=np.float64)
        n_samples, n_features = X_mat.shape
        self.n_features_in_ = n_features
        max_feat = max(1, int(np.sqrt(n_features)))
        rng = np.random.RandomState(self.random_state)
        feature_gains = np.zeros(n_features, dtype=np.float64)

        self.trees = []
        # Cap estimators to 60 for standalone for optimal latency while preserving variance reduction
        n_trees = min(self.n_estimators, 60)
        for _ in range(n_trees):
            t_rng = np.random.RandomState(int(rng.randint(0, 1000000)))
            boot_idx = t_rng.choice(n_samples, size=n_samples, replace=True)
            tree = StandaloneRegressionTree(
                max_depth=min(self.max_depth, 8),
                min_samples_split=max(2, self.min_samples_leaf * 2),
                rng=t_rng
            )
            tree.fit(X_mat[boot_idx], y_vec[boot_idx], max_feat, feature_gains)
            self.trees.append(tree)

        total_gain = float(np.sum(feature_gains))
        if total_gain > 0:
            self.feature_importances_ = feature_gains / total_gain
        else:
            self.feature_importances_ = np.ones(n_features) / float(n_features)
        return self

    def predict(self, X):
        X_mat = np.asarray(X, dtype=np.float64)
        preds = np.array([tree.predict(X_mat) for tree in self.trees])
        return np.mean(preds, axis=0)


# Select model backend based on platform capability
try:
    from sklearn.ensemble import RandomForestRegressor as _SklearnRF
    _test = _SklearnRF(n_estimators=1, max_depth=1)
    _test.fit(np.array([[1.0]]), np.array([1.0]))
    RandomForestRegressor = _SklearnRF
    RF_BACKEND = "scikit-learn (C-accelerated)"
except Exception:
    RandomForestRegressor = StandaloneRandomForestRegressor
    RF_BACKEND = "Standalone NumPy (WDAC Compliant)"


def engineer_weather_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str], str]:
    """
    Transforms chronological weather time-series into feature matrix.
    Prevents data leakage: Target is temp_mean shifted by -1 (t+1).
    All features at row t use only data available at day t or earlier (t, t-1, t-2, ...).
    """
    if df is None or df.empty or "temp_mean" not in df.columns:
        raise ValueError("DataFrame must contain 'temp_mean' column for prediction.")

    # Chronological sort
    data = df.sort_values("date").copy().reset_index(drop=True)

    # 1. Target Definition: Next-Day Mean Temperature (t+1)
    target_col = "target_next_day_temp_mean"
    data[target_col] = data["temp_mean"].shift(-1)

    # 2. Lag Features
    data["tmean_lag1"] = data["temp_mean"]  # Current day's mean (t)
    data["tmean_lag2"] = data["temp_mean"].shift(1)  # (t-1)
    data["tmean_lag3"] = data["temp_mean"].shift(2)  # (t-2)
    data["tmean_lag7"] = data["temp_mean"].shift(6)  # (t-6, one week prior)

    if "temp_max" in data.columns:
        data["tmax_lag1"] = data["temp_max"]
    if "temp_min" in data.columns:
        data["tmin_lag1"] = data["temp_min"]
    if "temp_max" in data.columns and "temp_min" in data.columns:
        data["diurnal_range_lag1"] = data["temp_max"] - data["temp_min"]

    if "precipitation" in data.columns:
        data["prcp_lag1"] = data["precipitation"]
        data["prcp_roll3_sum"] = data["precipitation"].rolling(window=3, min_periods=1).sum()

    if "relative_humidity" in data.columns and data["relative_humidity"].notna().sum() > 10:
        data["humidity_lag1"] = data["relative_humidity"]

    if "wind_speed" in data.columns and data["wind_speed"].notna().sum() > 10:
        data["wind_lag1"] = data["wind_speed"]

    # 3. Rolling Window Statistics
    data["tmean_roll3_mean"] = data["temp_mean"].rolling(window=3, min_periods=2).mean()
    data["tmean_roll7_mean"] = data["temp_mean"].rolling(window=7, min_periods=4).mean()
    data["tmean_roll7_std"] = data["temp_mean"].rolling(window=7, min_periods=4).std().fillna(0)

    # 4. Cyclic Calendar Features (Smooth seasonal progression)
    if hasattr(data["date"].dt, "day_of_year"):
        day_of_year = data["date"].dt.day_of_year
    else:
        day_of_year = data["date"].dt.dayofyear
    data["sin_day_of_year"] = np.sin(2 * np.pi * day_of_year / 365.25)
    data["cos_day_of_year"] = np.cos(2 * np.pi * day_of_year / 365.25)
    data["month"] = data["date"].dt.month

    # Drop rows with NaN resulting from lags and target shift
    data = data.dropna(subset=[target_col, "tmean_lag7"]).reset_index(drop=True)

    # Identify final feature list
    excluded = ["date", target_col, "source", "weather_code", "temp_max", "temp_min", "temp_mean", "precipitation", "relative_humidity", "wind_speed"]
    feature_cols = [c for c in data.columns if c not in excluded]

    return data, feature_cols, target_col

def train_test_chronological_split(
    data: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
    test_ratio: float = 0.20
) -> Dict[str, Any]:
    """
    Splits dataset chronologically into train and test sets to prevent time leakage.
    """
    total_len = len(data)
    test_size = int(total_len * test_ratio)
    train_size = total_len - test_size

    train_data = data.iloc[:train_size]
    test_data = data.iloc[train_size:]

    X_train = train_data[feature_cols].copy()
    y_train = train_data[target_col].copy()

    X_test = test_data[feature_cols].copy()
    y_test = test_data[target_col].copy()

    # Impute any residual NaNs with training column median
    medians = X_train.median()
    X_train = X_train.fillna(medians)
    X_test = X_test.fillna(medians)

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "y_test": y_test,
        "train_dates": train_data["date"],
        "test_dates": test_data["date"],
        "test_data_full": test_data
    }

def calculate_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Computes MAE, RMSE, R2, and MAPE."""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    
    # Avoid zero division in MAPE
    non_zero = y_true != 0
    if np.sum(non_zero) > 0:
        mape = float(np.mean(np.abs((y_true[non_zero] - y_pred[non_zero]) / y_true[non_zero])) * 100.0)
    else:
        mape = 0.0

    return {
        "MAE": round(float(mae), 3),
        "RMSE": round(float(rmse), 3),
        "R2": round(float(r2), 3),
        "MAPE": round(float(mape), 2)
    }

def train_and_evaluate_models(
    split_data: Dict[str, Any],
    n_estimators: int = 100,
    max_depth: int = 10
) -> Dict[str, Any]:
    """
    Trains Baseline (Persistence), Random Forest, and Ridge models.
    Returns comparison metrics, predictions, and feature importance.
    """
    X_train = split_data["X_train"]
    y_train = split_data["y_train"]
    X_test = split_data["X_test"]
    y_test = split_data["y_test"]
    test_dates = split_data["test_dates"]

    results = {}

    # 1. Baseline Model: Persistence (Tomorrow's temp = Today's temp 'tmean_lag1')
    y_pred_baseline = X_test["tmean_lag1"].values
    baseline_metrics = calculate_regression_metrics(y_test.values, y_pred_baseline)
    results["Baseline (Persistence)"] = {
        "metrics": baseline_metrics,
        "predictions": y_pred_baseline
    }

    # 2. Random Forest Regressor
    rf_model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=1
    )
    rf_model.fit(X_train, y_train)
    y_pred_rf = rf_model.predict(X_test)
    rf_metrics = calculate_regression_metrics(y_test.values, y_pred_rf)

    # Feature Importance
    feature_importance = [
        {"feature": feat, "importance": round(float(imp), 4)}
        for feat, imp in zip(X_train.columns, rf_model.feature_importances_)
    ]
    feature_importance.sort(key=lambda x: x["importance"], reverse=True)

    results["Random Forest"] = {
        "model": rf_model,
        "metrics": rf_metrics,
        "predictions": y_pred_rf,
        "feature_importance": feature_importance
    }

    # 3. Ridge Regression Model
    ridge_model = Ridge(alpha=1.0)
    ridge_model.fit(X_train, y_train)
    y_pred_ridge = ridge_model.predict(X_test)
    ridge_metrics = calculate_regression_metrics(y_test.values, y_pred_ridge)
    results["Ridge Regression"] = {
        "model": ridge_model,
        "metrics": ridge_metrics,
        "predictions": y_pred_ridge
    }

    return {
        "results": results,
        "test_dates": test_dates,
        "y_test": y_test.values,
        "feature_cols": list(X_train.columns),
        "train_size": len(X_train),
        "test_size": len(X_test)
    }

def save_trained_model(model: Any, filename: str = "rf_weather_model.joblib") -> Path:
    """Save trained scikit-learn model to models directory."""
    path = MODELS_DIR / filename
    joblib.dump(model, path)
    return path

def load_trained_model(filename: str = "rf_weather_model.joblib") -> Optional[Any]:
    """Load previously saved model."""
    path = MODELS_DIR / filename
    if path.exists():
        return joblib.load(path)
    return None
