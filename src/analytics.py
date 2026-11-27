"""
Weather Analytics and Pattern Analysis Engine.
Calculates meteorological statistics, seasonal aggregations, monthly comparisons,
extreme weather event detection, and multi-variable correlation analysis.
"""
from typing import Dict, Any
import pandas as pd

def compute_summary_statistics(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Computes key summary statistics for all numeric meteorological variables.
    """
    if df is None or df.empty:
        return {}

    numeric_cols = [
        col for col in ["temp_max", "temp_min", "temp_mean", "precipitation", "relative_humidity", "wind_speed"]
        if col in df.columns and df[col].notna().sum() > 0
    ]

    summary = {}
    for col in numeric_cols:
        series = df[col].dropna()
        summary[col] = {
            "count": int(series.count()),
            "mean": round(float(series.mean()), 2),
            "std": round(float(series.std()), 2) if series.count() > 1 else 0.0,
            "min": round(float(series.min()), 2),
            "q25": round(float(series.quantile(0.25)), 2),
            "median": round(float(series.median()), 2),
            "q75": round(float(series.quantile(0.75)), 2),
            "max": round(float(series.max()), 2)
        }

    # Add precipitation specific aggregations
    if "precipitation" in df.columns:
        prcp = df["precipitation"].dropna()
        summary["precipitation"]["total_sum"] = round(float(prcp.sum()), 2)
        summary["precipitation"]["rainy_days"] = int((prcp > 0.1).sum())
        summary["precipitation"]["heavy_rain_days"] = int((prcp >= 20.0).sum())

    return summary

def aggregate_monthly_weather(df: pd.DataFrame) -> pd.DataFrame:
    """
    Groups weather observations by Year and Month.
    Calculates monthly means and total rainfall.
    """
    if df is None or df.empty or "date" not in df.columns:
        return pd.DataFrame()

    m_df = df.copy()
    m_df["year"] = m_df["date"].dt.year
    m_df["month"] = m_df["date"].dt.month
    m_df["month_name"] = m_df["date"].dt.strftime("%B")
    m_df["year_month"] = m_df["date"].dt.to_period("M").astype(str)

    agg_rules = {}
    if "temp_max" in m_df.columns:
        agg_rules["temp_max"] = "mean"
    if "temp_min" in m_df.columns:
        agg_rules["temp_min"] = "mean"
    if "temp_mean" in m_df.columns:
        agg_rules["temp_mean"] = "mean"
    if "precipitation" in m_df.columns:
        agg_rules["precipitation"] = "sum"
    if "relative_humidity" in m_df.columns:
        agg_rules["relative_humidity"] = "mean"
    if "wind_speed" in m_df.columns:
        agg_rules["wind_speed"] = "mean"

    if not agg_rules:
        return pd.DataFrame()

    monthly = m_df.groupby(["year", "month", "month_name", "year_month"]).agg(agg_rules).reset_index()
    monthly = monthly.round(2)
    return monthly

def assign_meteorological_season(month: int) -> str:
    """Maps month number (1-12) to standard 4-season definition."""
    if month in [12, 1, 2]:
        return "Winter"
    elif month in [3, 4, 5]:
        return "Spring / Pre-Monsoon"
    elif month in [6, 7, 8]:
        return "Summer / Monsoon"
    else:
        return "Autumn / Post-Monsoon"

def aggregate_seasonal_weather(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregates weather data across meteorological seasons.
    """
    if df is None or df.empty or "date" not in df.columns:
        return pd.DataFrame()

    s_df = df.copy()
    s_df["season"] = s_df["date"].dt.month.apply(assign_meteorological_season)

    agg_rules = {}
    if "temp_mean" in s_df.columns:
        agg_rules["temp_mean"] = ["mean", "min", "max"]
    if "precipitation" in s_df.columns:
        agg_rules["precipitation"] = ["sum", "mean"]
    if "relative_humidity" in s_df.columns:
        agg_rules["relative_humidity"] = "mean"
    if "wind_speed" in s_df.columns:
        agg_rules["wind_speed"] = "mean"

    if not agg_rules:
        return pd.DataFrame()

    seasonal = s_df.groupby("season").agg(agg_rules)
    # Flatten column MultiIndex
    seasonal.columns = ['_'.join(c).strip('_') for c in seasonal.columns.values]
    seasonal = seasonal.reset_index().round(2)
    return seasonal

def detect_extreme_weather_events(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Detects extreme events:
    - Top 5 hottest days (by temp_max)
    - Top 5 coldest days (by temp_min)
    - Top 5 heaviest rainfall days
    - Top 5 windiest days
    - Unusually high anomaly events (> 95th percentile)
    """
    if df is None or df.empty:
        return {}

    events = {}

    # Hottest Days
    if "temp_max" in df.columns and df["temp_max"].notna().sum() > 0:
        hottest = df.dropna(subset=["temp_max"]).sort_values("temp_max", ascending=False).head(5)
        events["hottest_days"] = [
            {
                "date": row["date"].strftime("%Y-%m-%d"),
                "value": float(row["temp_max"]),
                "metric": "Max Temperature (°C)"
            } for _, row in hottest.iterrows()
        ]

    # Coldest Days
    if "temp_min" in df.columns and df["temp_min"].notna().sum() > 0:
        coldest = df.dropna(subset=["temp_min"]).sort_values("temp_min", ascending=True).head(5)
        events["coldest_days"] = [
            {
                "date": row["date"].strftime("%Y-%m-%d"),
                "value": float(row["temp_min"]),
                "metric": "Min Temperature (°C)"
            } for _, row in coldest.iterrows()
        ]

    # Heaviest Rainfall
    if "precipitation" in df.columns and df["precipitation"].notna().sum() > 0:
        heaviest_rain = df.dropna(subset=["precipitation"]).sort_values("precipitation", ascending=False).head(5)
        events["heaviest_rain_days"] = [
            {
                "date": row["date"].strftime("%Y-%m-%d"),
                "value": float(row["precipitation"]),
                "metric": "Precipitation (mm)"
            } for _, row in heaviest_rain.iterrows() if row["precipitation"] > 0
        ]

    # Windiest Days
    if "wind_speed" in df.columns and df["wind_speed"].notna().sum() > 0:
        windiest = df.dropna(subset=["wind_speed"]).sort_values("wind_speed", ascending=False).head(5)
        events["windiest_days"] = [
            {
                "date": row["date"].strftime("%Y-%m-%d"),
                "value": float(row["wind_speed"]),
                "metric": "Wind Speed (km/h)"
            } for _, row in windiest.iterrows()
        ]

    return events

def calculate_correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes Pearson correlation matrix for available numeric meteorological variables.
    """
    if df is None or df.empty:
        return pd.DataFrame()

    candidate_cols = ["temp_max", "temp_min", "temp_mean", "precipitation", "relative_humidity", "wind_speed"]
    available_cols = [c for c in candidate_cols if c in df.columns and df[c].notna().sum() > 2]

    if len(available_cols) < 2:
        return pd.DataFrame()

    col_labels = {
        "temp_max": "Max Temp",
        "temp_min": "Min Temp",
        "temp_mean": "Mean Temp",
        "precipitation": "Precipitation",
        "relative_humidity": "Humidity",
        "wind_speed": "Wind Speed"
    }

    sub_df = df[available_cols].rename(columns=col_labels)
    corr = sub_df.corr(method="pearson").round(3)
    return corr
