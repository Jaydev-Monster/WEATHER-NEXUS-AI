"""
Data Cleaning and Preprocessing Pipeline for Weather Data.
Handles column normalization, missing value imputation, outlier detection,
and generates detailed data transformation audit reports.
"""
from typing import Dict, List, Tuple, Any, Optional
import pandas as pd
import numpy as np
from src.validation import validate_weather_dataset, ValidationReport

# Common column aliases for smart auto-detection
COLUMN_ALIASES = {
    "date": ["date", "time", "timestamp", "datetime", "dt", "observation_date", "day"],
    "temp_max": ["temp_max", "temperature_2m_max", "tmax", "max_temp", "maximum_temperature", "temp_high", "highest_temperature"],
    "temp_min": ["temp_min", "temperature_2m_min", "tmin", "min_temp", "minimum_temperature", "temp_low", "lowest_temperature"],
    "temp_mean": ["temp_mean", "temperature_2m_mean", "tavg", "mean_temp", "average_temperature", "temp", "temperature"],
    "precipitation": ["precipitation", "precipitation_sum", "rain", "rainfall", "prcp", "precip", "precipitation_mm"],
    "relative_humidity": ["relative_humidity", "relative_humidity_2m_mean", "humidity", "rh", "relativehumidity_2m", "humidity_%"],
    "wind_speed": ["wind_speed", "wind_speed_10m_max", "windspeed", "wind_speed_max", "wind", "wind_speed_kmh"],
    "weather_code": ["weather_code", "weathercode", "wmo_code", "condition_code", "weather_condition"]
}

def auto_detect_column_mapping(df_columns: List[str]) -> Dict[str, Optional[str]]:
    """
    Intelligently suggest standard column mapping based on aliases.
    Returns dict: {standard_name: detected_column_name_or_None}
    """
    mapping: Dict[str, Optional[str]] = {}
    lower_cols = {col.lower().strip().replace(" ", "_").replace("-", "_"): col for col in df_columns}

    for std_name, aliases in COLUMN_ALIASES.items():
        matched = None
        for alias in aliases:
            clean_alias = alias.lower().strip().replace(" ", "_")
            if clean_alias in lower_cols:
                matched = lower_cols[clean_alias]
                break
            # Substring match if close
            for c_clean, orig_col in lower_cols.items():
                if alias in c_clean or c_clean in alias:
                    matched = orig_col
                    break
            if matched:
                break
        mapping[std_name] = matched
    return mapping

class CleaningAuditReport:
    """Audit log of all cleaning modifications performed on the dataset."""
    def __init__(self):
        self.initial_shape: Tuple[int, int] = (0, 0)
        self.final_shape: Tuple[int, int] = (0, 0)
        self.imputed_counts: Dict[str, int] = {}
        self.outliers_detected: Dict[str, int] = {}
        self.dropped_empty_rows: int = 0
        self.actions_log: List[str] = []

    def log(self, action: str):
        self.actions_log.append(action)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "initial_shape": self.initial_shape,
            "final_shape": self.final_shape,
            "imputed_counts": self.imputed_counts,
            "outliers_detected": self.outliers_detected,
            "dropped_empty_rows": self.dropped_empty_rows,
            "actions_log": self.actions_log
        }

def clean_weather_dataframe(
    df: pd.DataFrame,
    column_mapping: Optional[Dict[str, str]] = None,
    impute_missing: bool = True,
    cap_outliers: bool = False
) -> Tuple[pd.DataFrame, CleaningAuditReport, ValidationReport]:
    """
    Cleans, standardizes, and validates a weather dataframe.
    
    Steps:
    1. Rename columns according to mapping.
    2. Validate types and physical ranges.
    3. Impute missing values with domain-appropriate rules.
    4. Detect and optionally cap extreme statistical outliers.
    """
    audit = CleaningAuditReport()
    audit.initial_shape = df.shape

    if df is None or df.empty:
        v_rep = ValidationReport()
        v_rep.is_valid = False
        v_rep.errors.append("Input dataframe is empty.")
        return pd.DataFrame(), audit, v_rep

    clean_df = df.copy()

    # 1. Apply column mapping
    if column_mapping:
        rename_dict = {orig: std for std, orig in column_mapping.items() if orig and orig in clean_df.columns}
        if rename_dict:
            clean_df = clean_df.rename(columns=rename_dict)
            audit.log(f"Mapped columns: {rename_dict}")

    # 2. Run schema and bounds validation
    clean_df, val_report = validate_weather_dataset(clean_df)
    if not val_report.is_valid:
        audit.log("Validation failed during bounds and date parsing check.")
        return clean_df, audit, val_report

    # 3. Handle missing values
    if impute_missing:
        # Time-series columns: linear interpolation with ffill/bfill backup
        for col in ["temp_max", "temp_min", "temp_mean", "relative_humidity", "wind_speed"]:
            if col in clean_df.columns:
                missing_before = clean_df[col].isna().sum()
                if missing_before > 0:
                    clean_df[col] = clean_df[col].interpolate(method="linear").bfill().ffill()
                    missing_after = clean_df[col].isna().sum()
                    imputed = int(missing_before - missing_after)
                    if imputed > 0:
                        audit.imputed_counts[col] = imputed
                        audit.log(f"Imputed {imputed} missing entries in '{col}' via linear time-series interpolation.")

        # Precipitation: missing values are typically non-rainy days (0.0 mm)
        if "precipitation" in clean_df.columns:
            prcp_missing = clean_df["precipitation"].isna().sum()
            if prcp_missing > 0:
                clean_df["precipitation"] = clean_df["precipitation"].fillna(0.0)
                audit.imputed_counts["precipitation"] = int(prcp_missing)
                audit.log(f"Filled {prcp_missing} missing precipitation values with 0.0 mm.")

        # Weather code: forward fill or default to 0 (Clear)
        if "weather_code" in clean_df.columns:
            wc_missing = clean_df["weather_code"].isna().sum()
            if wc_missing > 0:
                clean_df["weather_code"] = clean_df["weather_code"].ffill().fillna(0).astype(int)
                audit.imputed_counts["weather_code"] = int(wc_missing)
                audit.log(f"Imputed {wc_missing} missing weather codes.")

    # 4. Outlier detection using IQR (1.5 * IQR)
    for col in ["temp_max", "temp_min", "precipitation", "wind_speed"]:
        if col in clean_df.columns and clean_df[col].notna().sum() > 10:
            q25 = clean_df[col].quantile(0.25)
            q75 = clean_df[col].quantile(0.75)
            iqr = q75 - q25
            lower_bound = q25 - 1.5 * iqr
            upper_bound = q75 + 1.5 * iqr

            # Adjust lower bound for precipitation & wind
            if col in ["precipitation", "wind_speed"]:
                lower_bound = max(0.0, lower_bound)

            outlier_mask = (clean_df[col] < lower_bound) | (clean_df[col] > upper_bound)
            num_outliers = int(outlier_mask.sum())
            if num_outliers > 0:
                audit.outliers_detected[col] = num_outliers
                audit.log(f"Detected {num_outliers} statistical outliers in '{col}' beyond [{lower_bound:.1f}, {upper_bound:.1f}].")
                if cap_outliers:
                    clean_df[col] = clean_df[col].clip(lower=lower_bound, upper=upper_bound)
                    audit.log(f"Capped outliers in '{col}' to boundary values.")

    # Ensure date is strictly datetime
    clean_df["date"] = pd.to_datetime(clean_df["date"])
    audit.final_shape = clean_df.shape
    return clean_df, audit, val_report
