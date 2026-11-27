"""
Forecast Accuracy and Verification Engine.
Matches archived forecast snapshots with ground-truth historical observations,
calculates error metrics (MAE, RMSE, MBE), and analyzes forecast horizon degradation.
"""
from typing import Dict, Tuple, Any
import pandas as pd
import numpy as np

def align_forecast_with_actuals(
    forecast_df: pd.DataFrame,
    actual_df: pd.DataFrame,
    variable: str = "temp_max"
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Matches forecasts with corresponding actual observations by valid target date.
    Returns merged DataFrame and verification summary.
    """
    if forecast_df is None or forecast_df.empty or actual_df is None or actual_df.empty:
        return pd.DataFrame(), {"error": "Missing forecast or historical actuals dataset."}

    f_sub = forecast_df.copy()
    a_sub = actual_df.copy()

    # Normalize dates
    if "target_date" in f_sub.columns:
        f_sub["match_date"] = pd.to_datetime(f_sub["target_date"]).dt.strftime("%Y-%m-%d")
    elif "date" in f_sub.columns:
        f_sub["match_date"] = pd.to_datetime(f_sub["date"]).dt.strftime("%Y-%m-%d")
    else:
        return pd.DataFrame(), {"error": "Forecast data missing target date column."}

    if "date" in a_sub.columns:
        a_sub["match_date"] = pd.to_datetime(a_sub["date"]).dt.strftime("%Y-%m-%d")
    else:
        return pd.DataFrame(), {"error": "Actuals data missing date column."}

    # Verify requested variable exists
    if variable not in f_sub.columns:
        return pd.DataFrame(), {"error": f"Variable '{variable}' not present in forecast dataset."}
    if variable not in a_sub.columns:
        return pd.DataFrame(), {"error": f"Variable '{variable}' not present in actual observations dataset."}

    # Filter non-null
    f_sub = f_sub.dropna(subset=[variable, "match_date"])
    a_sub = a_sub.dropna(subset=[variable, "match_date"])

    # Merge on date
    merged = pd.merge(
        f_sub[["match_date", variable] + ([col for col in ["forecast_horizon_days", "forecast_generated_date"] if col in f_sub.columns])],
        a_sub[["match_date", variable]],
        on="match_date",
        suffixes=("_forecast", "_actual")
    )

    if merged.empty:
        return merged, {
            "error": "No overlapping dates found between forecast dates and actual observation dates."
        }

    # Calculate errors
    y_f = merged[f"{variable}_forecast"].values
    y_a = merged[f"{variable}_actual"].values
    errors = y_f - y_a
    abs_errors = np.abs(errors)

    mae = float(np.mean(abs_errors))
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    mbe = float(np.mean(errors))  # Mean Bias Error (positive = over-forecasting, negative = under-forecasting)

    merged["absolute_error"] = abs_errors
    merged["signed_error"] = errors

    summary = {
        "matched_days": len(merged),
        "variable": variable,
        "MAE": round(mae, 3),
        "RMSE": round(rmse, 3),
        "MBE": round(mbe, 3),
        "max_overprediction": round(float(np.max(errors)), 3),
        "max_underprediction": round(float(np.min(errors)), 3)
    }

    return merged, summary

def analyze_horizon_decay(merged_df: pd.DataFrame, variable: str = "temp_max") -> pd.DataFrame:
    """
    Computes MAE and RMSE grouped by forecast lead time (horizon days, e.g., 1 day ahead vs 7 days ahead).
    """
    if merged_df.empty or "forecast_horizon_days" not in merged_df.columns:
        return pd.DataFrame()

    def calc_group_metrics(group):
        err = group[f"{variable}_forecast"] - group[f"{variable}_actual"]
        return pd.Series({
            "sample_count": len(group),
            "MAE": round(float(np.mean(np.abs(err))), 3),
            "RMSE": round(float(np.sqrt(np.mean(err ** 2))), 3),
            "MBE": round(float(np.mean(err)), 3)
        })

    decay_df = merged_df.groupby("forecast_horizon_days").apply(calc_group_metrics).reset_index()
    return decay_df
