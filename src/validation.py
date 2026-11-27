"""
Validation module for weather datasets and inputs.
Provides sanity boundary checks, schema validation, and data quality scoring.
"""
from typing import Dict, List, Tuple, Any, Optional
import pandas as pd
import numpy as np

# Physical bounds for meteorological sanity checks
METRIC_BOUNDS = {
    "temp_max": (-60.0, 60.0, "°C"),
    "temp_min": (-65.0, 55.0, "°C"),
    "temp_mean": (-60.0, 55.0, "°C"),
    "precipitation": (0.0, 500.0, "mm"),
    "relative_humidity": (0.0, 100.0, "%"),
    "wind_speed": (0.0, 350.0, "km/h"),
    "weather_code": (0, 100, "WMO Code")
}

REQUIRED_HISTORICAL_COLS = ["date", "temp_max", "temp_min"]

class ValidationReport:
    """Encapsulates data validation metrics and diagnostics."""
    def __init__(self):
        self.is_valid: bool = True
        self.total_rows: int = 0
        self.valid_rows: int = 0
        self.duplicate_dates_count: int = 0
        self.missing_summary: Dict[str, int] = {}
        self.out_of_bounds_summary: Dict[str, int] = {}
        self.errors: List[str] = []
        self.warnings: List[str] = []
        self.date_range: Optional[Tuple[str, str]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_valid": self.is_valid,
            "total_rows": self.total_rows,
            "valid_rows": self.valid_rows,
            "duplicate_dates": self.duplicate_dates_count,
            "missing_summary": self.missing_summary,
            "out_of_bounds": self.out_of_bounds_summary,
            "errors": self.errors,
            "warnings": self.warnings,
            "date_range": self.date_range
        }

def validate_dataframe_schema(df: pd.DataFrame, required_columns: Optional[List[str]] = None) -> Tuple[bool, List[str]]:
    """Verify that DataFrame contains the necessary standardized columns."""
    if df is None or df.empty:
        return False, ["Dataset is empty or could not be loaded."]

    req = required_columns or REQUIRED_HISTORICAL_COLS
    missing = [col for col in req if col not in df.columns]
    if missing:
        return False, [f"Missing mandatory column(s): {', '.join(missing)}"]
    return True, []

def validate_weather_dataset(df: pd.DataFrame) -> Tuple[pd.DataFrame, ValidationReport]:
    """
    Perform deep validation on a standardized weather dataset.
    Returns cleaned copy of DataFrame and ValidationReport.
    """
    report = ValidationReport()

    if df is None or df.empty:
        report.is_valid = False
        report.errors.append("Dataset is empty.")
        return pd.DataFrame(), report

    clean_df = df.copy()
    report.total_rows = len(clean_df)

    # 1. Date Validation
    if "date" not in clean_df.columns:
        report.is_valid = False
        report.errors.append("Column 'date' not found in dataset.")
        return clean_df, report

    # Ensure datetime parsing
    if not pd.api.types.is_datetime64_any_dtype(clean_df["date"]):
        try:
            clean_df["date"] = pd.to_datetime(clean_df["date"], errors="coerce")
        except Exception as e:
            report.errors.append(f"Date conversion error: {e}")
            report.is_valid = False
            return clean_df, report

    # Check for unparseable dates
    nat_count = clean_df["date"].isna().sum()
    if nat_count > 0:
        report.warnings.append(f"Dropped {nat_count} rows with invalid/unparseable dates.")
        clean_df = clean_df.dropna(subset=["date"])

    if clean_df.empty:
        report.is_valid = False
        report.errors.append("No valid dates remained after parsing.")
        return clean_df, report

    # 2. Check for duplicate dates
    dupes = clean_df["date"].duplicated().sum()
    report.duplicate_dates_count = int(dupes)
    if dupes > 0:
        report.warnings.append(f"Found {dupes} duplicate date entries. Retaining latest occurrence.")
        clean_df = clean_df.drop_duplicates(subset=["date"], keep="last")

    # Sort chronologically
    clean_df = clean_df.sort_values("date").reset_index(drop=True)

    report.date_range = (
        clean_df["date"].min().strftime("%Y-%m-%d"),
        clean_df["date"].max().strftime("%Y-%m-%d")
    )

    # 3. Numeric conversions & bounds checking
    for col, (min_val, max_val, unit) in METRIC_BOUNDS.items():
        if col in clean_df.columns:
            # Force numeric
            clean_df[col] = pd.to_numeric(clean_df[col], errors="coerce")
            missing = int(clean_df[col].isna().sum())
            if missing > 0:
                report.missing_summary[col] = missing

            # Bounds violation count
            out_bounds = clean_df[
                (clean_df[col].notna()) &
                ((clean_df[col] < min_val) | (clean_df[col] > max_val))
            ]
            if len(out_bounds) > 0:
                report.out_of_bounds_summary[col] = len(out_bounds)
                report.warnings.append(
                    f"{col}: {len(out_bounds)} values were outside realistic bounds [{min_val}, {max_val} {unit}] and set to NaN."
                )
                clean_df.loc[
                    (clean_df[col] < min_val) | (clean_df[col] > max_val), col
                ] = np.nan

    # 4. Logical Temperature consistency check: temp_min <= temp_max
    if "temp_min" in clean_df.columns and "temp_max" in clean_df.columns:
        inverted = clean_df[
            (clean_df["temp_min"].notna()) &
            (clean_df["temp_max"].notna()) &
            (clean_df["temp_min"] > clean_df["temp_max"])
        ]
        if len(inverted) > 0:
            report.warnings.append(
                f"Fixed {len(inverted)} rows where Min Temp > Max Temp by swapping values."
            )
            for idx in inverted.index:
                t_min = clean_df.at[idx, "temp_min"]
                t_max = clean_df.at[idx, "temp_max"]
                clean_df.at[idx, "temp_min"] = t_max
                clean_df.at[idx, "temp_max"] = t_min

    # Calculate temp_mean if missing but min & max available
    if "temp_mean" not in clean_df.columns or clean_df["temp_mean"].isna().all():
        if "temp_max" in clean_df.columns and "temp_min" in clean_df.columns:
            clean_df["temp_mean"] = (clean_df["temp_max"] + clean_df["temp_min"]) / 2.0
            report.warnings.append("Synthesized 'temp_mean' column as average of (temp_max + temp_min).")

    report.valid_rows = len(clean_df)
    report.is_valid = report.valid_rows > 0 and len(report.errors) == 0

    return clean_df, report
