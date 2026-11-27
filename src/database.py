"""
Database management module using SQLite.
Stores locations, historical weather records, forecast snapshots, and ML evaluations.
"""
import sqlite3
import json
from datetime import datetime
from typing import Dict, List, Optional, Any
import pandas as pd
from config import DB_PATH

def get_db_connection() -> sqlite3.Connection:
    """Create and return a database connection with row factory."""
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """Initialize database tables if they do not exist."""
    conn = get_db_connection()
    cursor = conn.cursor()

    # Locations table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS locations (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT UNIQUE NOT NULL,
        latitude REAL NOT NULL,
        longitude REAL NOT NULL,
        country TEXT,
        timezone TEXT DEFAULT 'UTC',
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """)

    # Historical weather records table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS historical_weather (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        location_name TEXT NOT NULL,
        date TEXT NOT NULL,
        temp_max REAL,
        temp_min REAL,
        temp_mean REAL,
        precipitation REAL,
        relative_humidity REAL,
        wind_speed REAL,
        weather_code INTEGER,
        source TEXT DEFAULT 'Open-Meteo',
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        UNIQUE(location_name, date)
    );
    """)

    # Forecast snapshots for verification and accuracy tracking
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS forecast_snapshots (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        location_name TEXT NOT NULL,
        forecast_generated_date TEXT NOT NULL,
        target_date TEXT NOT NULL,
        forecast_horizon_days INTEGER,
        temp_max REAL,
        temp_min REAL,
        temp_mean REAL,
        precipitation REAL,
        relative_humidity REAL,
        wind_speed REAL,
        weather_code INTEGER,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        UNIQUE(location_name, forecast_generated_date, target_date)
    );
    """)

    # ML Model evaluations
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS model_evaluations (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        model_name TEXT NOT NULL,
        target_variable TEXT NOT NULL,
        train_size INTEGER NOT NULL,
        test_size INTEGER NOT NULL,
        mae REAL NOT NULL,
        rmse REAL NOT NULL,
        r2 REAL NOT NULL,
        mape REAL,
        hyperparameters TEXT,
        evaluated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """)

    # Analysis runs / metadata
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS analysis_runs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        run_type TEXT NOT NULL,
        location_name TEXT,
        date_range TEXT,
        summary_json TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """)

    conn.commit()
    conn.close()

def save_location(name: str, latitude: float, longitude: float, country: str = "", timezone: str = "UTC") -> bool:
    """Save or update a location."""
    conn = get_db_connection()
    try:
        with conn:
            conn.execute("""
            INSERT INTO locations (name, latitude, longitude, country, timezone)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(name) DO UPDATE SET
                latitude = excluded.latitude,
                longitude = excluded.longitude,
                country = excluded.country,
                timezone = excluded.timezone
            """, (name, latitude, longitude, country, timezone))
        return True
    except Exception as e:
        print(f"Error saving location {name}: {e}")
        return False
    finally:
        conn.close()

def get_locations() -> List[Dict[str, Any]]:
    """Retrieve all saved locations."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM locations ORDER BY name ASC")
    rows = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return rows

def save_historical_records(df: pd.DataFrame, location_name: str, source: str = "Open-Meteo") -> int:
    """
    Save historical weather records from DataFrame to database.
    Ignores or updates duplicate (location_name, date) records.
    Returns count of records inserted/updated.
    """
    if df is None or df.empty:
        return 0

    conn = get_db_connection()
    cursor = conn.cursor()
    count = 0

    # Ensure required columns or null defaults
    records_to_insert = []
    for _, row in df.iterrows():
        date_val = str(row.get("date", ""))[:10]
        if not date_val:
            continue

        records_to_insert.append((
            location_name,
            date_val,
            float(row["temp_max"]) if pd.notna(row.get("temp_max")) else None,
            float(row["temp_min"]) if pd.notna(row.get("temp_min")) else None,
            float(row["temp_mean"]) if pd.notna(row.get("temp_mean")) else None,
            float(row["precipitation"]) if pd.notna(row.get("precipitation")) else None,
            float(row["relative_humidity"]) if pd.notna(row.get("relative_humidity")) else None,
            float(row["wind_speed"]) if pd.notna(row.get("wind_speed")) else None,
            int(row["weather_code"]) if pd.notna(row.get("weather_code")) else None,
            source
        ))

    try:
        cursor.executemany("""
        INSERT INTO historical_weather (
            location_name, date, temp_max, temp_min, temp_mean,
            precipitation, relative_humidity, wind_speed, weather_code, source
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(location_name, date) DO UPDATE SET
            temp_max = excluded.temp_max,
            temp_min = excluded.temp_min,
            temp_mean = excluded.temp_mean,
            precipitation = excluded.precipitation,
            relative_humidity = excluded.relative_humidity,
            wind_speed = excluded.wind_speed,
            weather_code = excluded.weather_code,
            source = excluded.source
        """, records_to_insert)
        conn.commit()
        count = cursor.rowcount
    except Exception as e:
        print(f"Error saving historical records: {e}")
    finally:
        conn.close()

    return count

def get_historical_records(
    location_name: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None
) -> pd.DataFrame:
    """Retrieve historical weather records as a pandas DataFrame."""
    conn = get_db_connection()
    query = "SELECT date, temp_max, temp_min, temp_mean, precipitation, relative_humidity, wind_speed, weather_code, source FROM historical_weather WHERE 1=1"
    params = []

    if location_name:
        query += " AND location_name = ?"
        params.append(location_name)
    if start_date:
        query += " AND date >= ?"
        params.append(start_date)
    if end_date:
        query += " AND date <= ?"
        params.append(end_date)

    query += " ORDER BY date ASC"

    try:
        df = pd.read_sql_query(query, conn, params=params)
        if not df.empty and "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])
    except Exception as e:
        print(f"Error reading historical records: {e}")
        df = pd.DataFrame()
    finally:
        conn.close()

    return df

def save_forecast_snapshots(df: pd.DataFrame, location_name: str, generated_date: str) -> int:
    """Save daily forecast snapshots for future accuracy verification."""
    if df is None or df.empty:
        return 0

    conn = get_db_connection()
    cursor = conn.cursor()
    records = []
    gen_dt = pd.to_datetime(generated_date)

    for _, row in df.iterrows():
        target_date = str(row.get("date", ""))[:10]
        if not target_date:
            continue
        tgt_dt = pd.to_datetime(target_date)
        horizon = max(0, (tgt_dt - gen_dt).days)

        records.append((
            location_name,
            generated_date[:10],
            target_date,
            horizon,
            float(row["temp_max"]) if pd.notna(row.get("temp_max")) else None,
            float(row["temp_min"]) if pd.notna(row.get("temp_min")) else None,
            float(row["temp_mean"]) if pd.notna(row.get("temp_mean")) else None,
            float(row["precipitation"]) if pd.notna(row.get("precipitation")) else None,
            float(row["relative_humidity"]) if pd.notna(row.get("relative_humidity")) else None,
            float(row["wind_speed"]) if pd.notna(row.get("wind_speed")) else None,
            int(row["weather_code"]) if pd.notna(row.get("weather_code")) else None
        ))

    try:
        cursor.executemany("""
        INSERT INTO forecast_snapshots (
            location_name, forecast_generated_date, target_date, forecast_horizon_days,
            temp_max, temp_min, temp_mean, precipitation, relative_humidity, wind_speed, weather_code
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(location_name, forecast_generated_date, target_date) DO UPDATE SET
            temp_max = excluded.temp_max,
            temp_min = excluded.temp_min,
            temp_mean = excluded.temp_mean,
            precipitation = excluded.precipitation,
            relative_humidity = excluded.relative_humidity,
            wind_speed = excluded.wind_speed,
            weather_code = excluded.weather_code
        """, records)
        conn.commit()
        return cursor.rowcount
    except Exception as e:
        print(f"Error saving forecast snapshot: {e}")
        return 0
    finally:
        conn.close()

def get_forecast_snapshots(location_name: Optional[str] = None) -> pd.DataFrame:
    """Retrieve saved forecast snapshots."""
    conn = get_db_connection()
    query = "SELECT * FROM forecast_snapshots WHERE 1=1"
    params = []
    if location_name:
        query += " AND location_name = ?"
        params.append(location_name)
    query += " ORDER BY target_date ASC, forecast_generated_date ASC"

    try:
        df = pd.read_sql_query(query, conn, params=params)
    except Exception as e:
        print(f"Error fetching forecast snapshots: {e}")
        df = pd.DataFrame()
    finally:
        conn.close()
    return df

def save_model_evaluation(
    model_name: str,
    target_variable: str,
    train_size: int,
    test_size: int,
    metrics: Dict[str, float],
    hyperparameters: Optional[Dict[str, Any]] = None
) -> int:
    """Save evaluation metrics of a trained machine learning model."""
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        cursor.execute("""
        INSERT INTO model_evaluations (
            model_name, target_variable, train_size, test_size,
            mae, rmse, r2, mape, hyperparameters
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            model_name,
            target_variable,
            train_size,
            test_size,
            metrics.get("MAE", 0.0),
            metrics.get("RMSE", 0.0),
            metrics.get("R2", 0.0),
            metrics.get("MAPE", 0.0),
            json.dumps(hyperparameters or {})
        ))
        conn.commit()
        return cursor.lastrowid
    except Exception as e:
        print(f"Error saving model evaluation: {e}")
        return -1
    finally:
        conn.close()

def get_model_evaluations(limit: int = 15) -> pd.DataFrame:
    """Retrieve recent model evaluations."""
    conn = get_db_connection()
    query = "SELECT * FROM model_evaluations ORDER BY evaluated_at DESC LIMIT ?"
    try:
        df = pd.read_sql_query(query, conn, params=[limit])
    except Exception as e:
        print(f"Error reading model evaluations: {e}")
        df = pd.DataFrame()
    finally:
        conn.close()
    return df

# Initialize tables on load
init_db()
