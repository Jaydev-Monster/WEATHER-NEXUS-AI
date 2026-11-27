"""
Open-Meteo API Integration Module.
Provides functions for Geocoding, Current Weather, 7-14 Day Forecasts,
and Historical Archive retrieval with caching, timeout, and graceful failure handling.
"""
from datetime import datetime, date
from typing import Dict, List, Optional, Tuple, Any
import requests
import pandas as pd
import streamlit as st
from config import (
    OPEN_METEO_FORECAST_URL,
    OPEN_METEO_ARCHIVE_URL,
    OPEN_METEO_GEOCODING_URL,
    REQUEST_TIMEOUT,
    CACHE_TTL,
    WMO_WEATHER_CODES,
    DEFAULT_CITIES
)

def get_wmo_description(code: Optional[int]) -> Tuple[str, str]:
    """Return (description, emoji_icon) for a given WMO weather code."""
    if code is None or pd.isna(code):
        return ("Unknown", "❓")
    code_int = int(code)
    return WMO_WEATHER_CODES.get(code_int, ("Variable", "🌤️"))

def search_locations(query: str) -> List[Dict[str, Any]]:
    """
    Search locations using Open-Meteo Geocoding API.
    Returns list of dicts: [{name, latitude, longitude, country, admin1, timezone, display_name}]
    """
    if not query or len(query.strip()) < 2:
        return []

    params = {
        "name": query.strip(),
        "count": 6,
        "language": "en",
        "format": "json"
    }

    try:
        response = requests.get(
            OPEN_METEO_GEOCODING_URL,
            params=params,
            timeout=REQUEST_TIMEOUT
        )
        response.raise_for_status()
        data = response.json()
        results = []

        if "results" in data:
            for item in data["results"]:
                name = item.get("name", "")
                country = item.get("country", "")
                admin1 = item.get("admin1", "")
                parts = [p for p in [name, admin1, country] if p]
                display_name = ", ".join(parts)

                results.append({
                    "name": name,
                    "display_name": display_name,
                    "latitude": float(item["latitude"]),
                    "longitude": float(item["longitude"]),
                    "country": country,
                    "admin1": admin1,
                    "timezone": item.get("timezone", "auto")
                })
        return results
    except requests.exceptions.RequestException as e:
        print(f"Geocoding API error for '{query}': {e}")
        return []

@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def fetch_weather_forecast(
    latitude: float,
    longitude: float,
    timezone: str = "auto",
    forecast_days: int = 7
) -> Dict[str, Any]:
    """
    Fetch current conditions, hourly forecasts, and multi-day daily forecasts from Open-Meteo.
    Returns a dictionary containing 'current', 'hourly_df', 'daily_df', 'source', 'updated_at'.
    """
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "current": [
            "temperature_2m",
            "relative_humidity_2m",
            "apparent_temperature",
            "precipitation",
            "weather_code",
            "wind_speed_10m",
            "wind_direction_10m",
            "surface_pressure",
            "cloud_cover",
            "wind_gusts_10m"
        ],
        "hourly": [
            "temperature_2m",
            "relative_humidity_2m",
            "apparent_temperature",
            "precipitation_probability",
            "precipitation",
            "weather_code",
            "wind_speed_10m",
            "cloud_cover",
            "surface_pressure",
            "wind_gusts_10m",
            "visibility"
        ],
        "daily": [
            "weather_code",
            "temperature_2m_max",
            "temperature_2m_min",
            "temperature_2m_mean",
            "precipitation_sum",
            "precipitation_probability_max",
            "wind_speed_10m_max",
            "wind_gusts_10m_max",
            "sunrise",
            "sunset"
        ],
        "timezone": timezone,
        "forecast_days": min(max(forecast_days, 1), 14)
    }

    try:
        response = requests.get(
            OPEN_METEO_FORECAST_URL,
            params=params,
            timeout=REQUEST_TIMEOUT
        )
        response.raise_for_status()
        raw = response.json()

        # Parse Current Weather
        current_data = raw.get("current", {})
        code = current_data.get("weather_code")
        desc, icon = get_wmo_description(code)

        current = {
            "time": current_data.get("time"),
            "temperature": current_data.get("temperature_2m"),
            "feels_like": current_data.get("apparent_temperature"),
            "humidity": current_data.get("relative_humidity_2m"),
            "precipitation": current_data.get("precipitation", 0.0),
            "wind_speed": current_data.get("wind_speed_10m", 0.0),
            "wind_direction": current_data.get("wind_direction_10m", 0),
            "wind_gusts": current_data.get("wind_gusts_10m", current_data.get("wind_speed_10m", 0.0)),
            "pressure": current_data.get("surface_pressure", 1013.25),
            "cloud_cover": current_data.get("cloud_cover", 25),
            "weather_code": code,
            "condition": desc,
            "icon": icon
        }

        # Parse Hourly
        hourly_raw = raw.get("hourly", {})
        hourly_df = pd.DataFrame()
        if hourly_raw and "time" in hourly_raw:
            hourly_df = pd.DataFrame({
                "time": pd.to_datetime(hourly_raw["time"]),
                "temperature": hourly_raw.get("temperature_2m", []),
                "feels_like": hourly_raw.get("apparent_temperature", []),
                "humidity": hourly_raw.get("relative_humidity_2m", []),
                "precipitation": hourly_raw.get("precipitation", []),
                "precip_probability": hourly_raw.get("precipitation_probability", []),
                "wind_speed": hourly_raw.get("wind_speed_10m", []),
                "wind_gusts": hourly_raw.get("wind_gusts_10m", hourly_raw.get("wind_speed_10m", [])),
                "pressure": hourly_raw.get("surface_pressure", [1013.25] * len(hourly_raw["time"])),
                "cloud_cover": hourly_raw.get("cloud_cover", [25] * len(hourly_raw["time"])),
                "visibility": hourly_raw.get("visibility", [10000.0] * len(hourly_raw["time"])),
                "weather_code": hourly_raw.get("weather_code", [])
            })

        # Parse Daily
        daily_raw = raw.get("daily", {})
        daily_df = pd.DataFrame()
        if daily_raw and "time" in daily_raw:
            daily_df = pd.DataFrame({
                "date": pd.to_datetime(daily_raw["time"]),
                "temp_max": daily_raw.get("temperature_2m_max", []),
                "temp_min": daily_raw.get("temperature_2m_min", []),
                "temp_mean": daily_raw.get("temperature_2m_mean", []),
                "precipitation": daily_raw.get("precipitation_sum", []),
                "precip_probability": daily_raw.get("precipitation_probability_max", []),
                "wind_speed": daily_raw.get("wind_speed_10m_max", []),
                "wind_gusts_max": daily_raw.get("wind_gusts_10m_max", daily_raw.get("wind_speed_10m_max", [])),
                "sunrise": daily_raw.get("sunrise", []),
                "sunset": daily_raw.get("sunset", []),
                "weather_code": daily_raw.get("weather_code", [])
            })

            # Add human conditions & icons
            daily_df["condition"] = daily_df["weather_code"].apply(lambda c: get_wmo_description(c)[0])
            daily_df["icon"] = daily_df["weather_code"].apply(lambda c: get_wmo_description(c)[1])

            # Attach today's sunrise & sunset to current dict for instant display
            if not daily_df.empty:
                s_rise = daily_df["sunrise"].iloc[0] if "sunrise" in daily_df.columns and len(daily_df["sunrise"]) > 0 else "06:15"
                s_set = daily_df["sunset"].iloc[0] if "sunset" in daily_df.columns and len(daily_df["sunset"]) > 0 else "18:05"
                current["sunrise"] = str(s_rise)[-5:] if len(str(s_rise)) >= 5 else "06:15"
                current["sunset"] = str(s_set)[-5:] if len(str(s_set)) >= 5 else "18:05"

        return {
            "success": True,
            "current": current,
            "hourly_df": hourly_df,
            "daily_df": daily_df,
            "elevation": raw.get("elevation", 0),
            "timezone": raw.get("timezone", timezone),
            "source": "Open-Meteo Free Weather API",
            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "error": None
        }

    except requests.exceptions.Timeout:
        return {
            "success": False,
            "error": "Request timed out while connecting to Open-Meteo API. Please verify internet connection.",
            "source": "Open-Meteo (Offline/Timeout)",
            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
    except requests.exceptions.RequestException as e:
        return {
            "success": False,
            "error": f"Failed to retrieve weather data: {str(e)}",
            "source": "Open-Meteo (Error)",
            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }

@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def fetch_historical_weather(
    latitude: float,
    longitude: float,
    start_date: str,
    end_date: str,
    timezone: str = "auto"
) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """
    Fetch observed historical weather data from Open-Meteo Historical Archive API.
    Returns (DataFrame, error_message).
    """
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date,
        "end_date": end_date,
        "daily": [
            "weather_code",
            "temperature_2m_max",
            "temperature_2m_min",
            "temperature_2m_mean",
            "precipitation_sum",
            "wind_speed_10m_max"
        ],
        "hourly": ["relative_humidity_2m"],
        "timezone": timezone
    }

    try:
        response = requests.get(
            OPEN_METEO_ARCHIVE_URL,
            params=params,
            timeout=18
        )
        response.raise_for_status()
        raw = response.json()

        daily_raw = raw.get("daily", {})
        if not daily_raw or "time" not in daily_raw:
            return None, "No historical records returned for the chosen coordinates and date range."

        df = pd.DataFrame({
            "date": pd.to_datetime(daily_raw["time"]),
            "temp_max": daily_raw.get("temperature_2m_max", []),
            "temp_min": daily_raw.get("temperature_2m_min", []),
            "temp_mean": daily_raw.get("temperature_2m_mean", []),
            "precipitation": daily_raw.get("precipitation_sum", []),
            "wind_speed": daily_raw.get("wind_speed_10m_max", []),
            "weather_code": daily_raw.get("weather_code", [])
        })

        # Calculate daily mean relative humidity if hourly is present
        hourly_raw = raw.get("hourly", {})
        if hourly_raw and "relative_humidity_2m" in hourly_raw and "time" in hourly_raw:
            hdf = pd.DataFrame({
                "time": pd.to_datetime(hourly_raw["time"]),
                "humidity": hourly_raw["relative_humidity_2m"]
            })
            hdf["date"] = hdf["time"].dt.date
            daily_humidity = hdf.groupby("date")["humidity"].mean().reset_index()
            daily_humidity["date"] = pd.to_datetime(daily_humidity["date"])
            df = df.merge(daily_humidity, on="date", how="left")
            df["relative_humidity"] = df["humidity"].round(1)
            df = df.drop(columns=["humidity"])
        else:
            df["relative_humidity"] = None

        return df, None

    except requests.exceptions.Timeout:
        return None, "Connection timed out fetching historical data from Open-Meteo Archive API."
    except requests.exceptions.RequestException as e:
        return None, f"Error communicating with Open-Meteo Archive: {str(e)}"
