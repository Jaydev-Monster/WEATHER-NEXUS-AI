"""
Configuration and constants for Weather Forecasting and Analytics System.
"""
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
DB_PATH = DATA_DIR / "weather_system.db"
SAMPLE_DATA_PATH = DATA_DIR / "sample_weather.csv"

# Ensure directories exist
DATA_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

# Application metadata
APP_TITLE = "WEATHER NEXUS AI — Intelligent Weather Command Center"
APP_SUBTITLE = "Next-Gen Autonomous Atmospheric Intelligence & Predictive Command Center"
APP_VERSION = "3.0.0"

# Open-Meteo API Endpoints (Free, no API key required)
OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"

# API Settings
REQUEST_TIMEOUT = 12  # seconds
CACHE_TTL = 3600  # 1 hour cache

# Default Cities with coordinates for quick selection
DEFAULT_CITIES = {
    "Bengaluru, India": {"latitude": 12.9716, "longitude": 77.5946, "timezone": "Asia/Kolkata", "country": "India"},
    "New Delhi, India": {"latitude": 28.6139, "longitude": 77.2090, "timezone": "Asia/Kolkata", "country": "India"},
    "Mumbai, India": {"latitude": 19.0760, "longitude": 72.8777, "timezone": "Asia/Kolkata", "country": "India"},
    "London, United Kingdom": {"latitude": 51.5074, "longitude": -0.1278, "timezone": "Europe/London", "country": "United Kingdom"},
    "New York, USA": {"latitude": 40.7128, "longitude": -74.0060, "timezone": "America/New_York", "country": "USA"},
    "Tokyo, Japan": {"latitude": 35.6762, "longitude": 139.6503, "timezone": "Asia/Tokyo", "country": "Japan"},
    "Paris, France": {"latitude": 48.8566, "longitude": 2.3522, "timezone": "Europe/Paris", "country": "France"},
    "Sydney, Australia": {"latitude": -33.8688, "longitude": 151.2093, "timezone": "Australia/Sydney", "country": "Australia"},
    "Dubai, UAE": {"latitude": 25.2048, "longitude": 55.2708, "timezone": "Asia/Dubai", "country": "UAE"},
    "Singapore": {"latitude": 1.3521, "longitude": 103.8198, "timezone": "Asia/Singapore", "country": "Singapore"},
    "Berlin, Germany": {"latitude": 52.5200, "longitude": 13.4050, "timezone": "Europe/Berlin", "country": "Germany"},
    "Toronto, Canada": {"latitude": 43.6532, "longitude": -79.3832, "timezone": "America/Toronto", "country": "Canada"},
    "Cairo, Egypt": {"latitude": 30.0444, "longitude": 31.2357, "timezone": "Africa/Cairo", "country": "Egypt"},
    "São Paulo, Brazil": {"latitude": -23.5505, "longitude": -46.6333, "timezone": "America/Sao_Paulo", "country": "Brazil"}
}

# WMO Weather Interpretation Codes (WMO Code -> (Description, Icon/Emoji))
WMO_WEATHER_CODES = {
    0: ("Clear sky", "☀️"),
    1: ("Mainly clear", "🌤️"),
    2: ("Partly cloudy", "⛅"),
    3: ("Overcast", "☁️"),
    45: ("Fog", "🌫️"),
    48: ("Depositing rime fog", "🌫️"),
    51: ("Light drizzle", "🌦️"),
    53: ("Moderate drizzle", "🌦️"),
    55: ("Dense drizzle", "🌧️"),
    56: ("Light freezing drizzle", "🌧️❄️"),
    57: ("Dense freezing drizzle", "🌧️❄️"),
    61: ("Slight rain", "🌧️"),
    63: ("Moderate rain", "🌧️"),
    65: ("Heavy rain", "🌧️🌧️"),
    66: ("Light freezing rain", "🌨️"),
    67: ("Heavy freezing rain", "🌨️"),
    71: ("Slight snow fall", "🌨️"),
    73: ("Moderate snow fall", "❄️"),
    75: ("Heavy snow fall", "❄️❄️"),
    77: ("Snow grains", "❄️"),
    80: ("Slight rain showers", "🌦️"),
    81: ("Moderate rain showers", "🌧️"),
    82: ("Violent rain showers", "⛈️"),
    85: ("Slight snow showers", "🌨️"),
    86: ("Heavy snow showers", "❄️"),
    95: ("Thunderstorm", "⚡"),
    96: ("Thunderstorm with slight hail", "⛈️"),
    99: ("Thunderstorm with heavy hail", "⛈️💥")
}

# Alert Threshold Presets for StormVision AI
ALERT_THRESHOLDS = {
    "high_temperature": {"label": "Extreme Heat Advisory", "unit": "°C", "default": 35.0, "min": 25.0, "max": 50.0},
    "low_temperature": {"label": "Cold Freeze Warning", "unit": "°C", "default": 5.0, "min": -20.0, "max": 15.0},
    "heavy_rainfall": {"label": "Heavy Rainfall / Flood Risk", "unit": "mm", "default": 20.0, "min": 5.0, "max": 100.0},
    "strong_wind": {"label": "Severe Gale / Wind Warning", "unit": "km/h", "default": 40.0, "min": 20.0, "max": 120.0}
}

# What-If Simulator Presets
SIMULATOR_SCENARIOS = {
    "Baseline Atmosphere": {"temp_delta": 0.0, "rain_delta": 0.0, "wind_delta": 0.0, "humidity_delta": 0.0, "desc": "Current baseline reference"},
    "Supercharged Heatwave": {"temp_delta": 8.0, "rain_delta": -2.0, "wind_delta": 5.0, "humidity_delta": -15.0, "desc": "Prolonged high-pressure thermal dome"},
    "Monsoon Cloudburst": {"temp_delta": -3.0, "rain_delta": 45.0, "wind_delta": 18.0, "humidity_delta": 25.0, "desc": "Severe convective atmospheric moisture influx"},
    "Arctic Vortex Freeze": {"temp_delta": -14.0, "rain_delta": 3.0, "wind_delta": 28.0, "humidity_delta": -10.0, "desc": "Polar tropospheric jet stream displacement"},
    "Tropical Cyclone Force": {"temp_delta": -1.0, "rain_delta": 65.0, "wind_delta": 55.0, "humidity_delta": 30.0, "desc": "Intense tropical depression with squall lines"}
}

# Weather Life Assistant Benchmarks
LIFE_ASSISTANT_RULES = {
    "running_optimal_temp": (15.0, 22.0),
    "running_max_wind": 25.0,
    "running_max_rain": 1.0,
    "commute_rain_threshold": 5.0,
    "umbrella_prob_threshold": 40.0,
    "jacket_temp_threshold": 16.0
}

# Standardized Internal Column Names
STANDARD_COLUMNS = {
    "date": "Date",
    "temp_max": "Max Temperature (°C)",
    "temp_min": "Min Temperature (°C)",
    "temp_mean": "Mean Temperature (°C)",
    "precipitation": "Precipitation (mm)",
    "relative_humidity": "Relative Humidity (%)",
    "wind_speed": "Wind Speed (km/h)",
    "weather_code": "Weather Code"
}

# Standard Plotly Theme for Dark Navy & Cyan Futuristic HUD
PLOT_THEME = {
    "template": "plotly_dark",
    "paper_bgcolor": "rgba(15, 23, 42, 0.6)",
    "plot_bgcolor": "rgba(15, 23, 42, 0.4)",
    "font": {"family": "Plus Jakarta Sans, sans-serif", "color": "#f1f5f9"},
    "hoverlabel": {
        "bgcolor": "#1e293b",
        "font_size": 13,
        "font_family": "Plus Jakarta Sans, sans-serif"
    },
    "margin": {"t": 45, "b": 40, "l": 50, "r": 40}
}

# UI Custom CSS: Ultra-Futuristic Dark Navy, Cyber Cyan, Glassmorphism & High-Tech HUD Styling
CUSTOM_CSS = """
<style>
    /* Google Fonts import */
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    }

    code, pre {
        font-family: 'JetBrains Mono', monospace !important;
    }

    /* Main background & container */
    .stApp {
        background: radial-gradient(circle at 15% 15%, #0b1528 0%, #060a14 50%, #03060d 100%);
        color: #f1f5f9;
    }

    /* Futuristic HUD header banner */
    .nexus-hud-header {
        background: linear-gradient(135deg, rgba(6, 182, 212, 0.12) 0%, rgba(15, 23, 42, 0.85) 50%, rgba(59, 130, 246, 0.15) 100%);
        border: 1px solid rgba(6, 182, 212, 0.35);
        border-radius: 18px;
        padding: 24px 28px;
        margin-bottom: 24px;
        box-shadow: 0 10px 35px rgba(0, 0, 0, 0.5), inset 0 1px 0 rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(16px);
    }

    /* Card styling */
    .metric-card {
        background: rgba(15, 23, 42, 0.75);
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        border: 1px solid rgba(56, 189, 248, 0.18);
        border-radius: 16px;
        padding: 20px 24px;
        margin-bottom: 16px;
        transition: all 0.25s ease;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3);
        position: relative;
        overflow: hidden;
    }
    .metric-card::before {
        content: "";
        position: absolute;
        top: 0; left: 0; right: 0; height: 2px;
        background: linear-gradient(90deg, transparent, rgba(6, 182, 212, 0.8), transparent);
    }
    .metric-card:hover {
        transform: translateY(-3px);
        border-color: rgba(6, 182, 212, 0.55);
        box-shadow: 0 10px 30px rgba(6, 182, 212, 0.2);
    }

    .metric-title {
        color: #94a3b8;
        font-size: 0.8rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        margin-bottom: 8px;
        display: flex;
        align-items: center;
        gap: 6px;
    }
    .metric-value {
        color: #f8fafc;
        font-size: 2.1rem;
        font-weight: 800;
        line-height: 1.1;
        letter-spacing: -0.02em;
    }
    .metric-sub {
        color: #38bdf8;
        font-size: 0.82rem;
        font-weight: 500;
        margin-top: 6px;
    }

    /* Hero Weather Card */
    .hero-weather-card {
        background: linear-gradient(135deg, rgba(8, 47, 73, 0.85) 0%, rgba(15, 23, 42, 0.95) 100%);
        backdrop-filter: blur(20px);
        border: 1px solid rgba(6, 182, 212, 0.4);
        border-radius: 20px;
        padding: 30px;
        margin-bottom: 24px;
        box-shadow: 0 12px 45px rgba(0, 0, 0, 0.6), inset 0 0 25px rgba(6, 182, 212, 0.08);
        position: relative;
    }

    /* Badge styles */
    .custom-badge {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 5px 14px;
        border-radius: 9999px;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
    }
    .badge-cyan {
        background: rgba(6, 182, 212, 0.15);
        color: #00f0ff;
        border: 1px solid rgba(6, 182, 212, 0.45);
        box-shadow: 0 0 12px rgba(6, 182, 212, 0.2);
    }
    .badge-amber {
        background: rgba(245, 158, 11, 0.15);
        color: #fbbf24;
        border: 1px solid rgba(245, 158, 11, 0.45);
    }
    .badge-red {
        background: rgba(239, 68, 68, 0.18);
        color: #f87171;
        border: 1px solid rgba(239, 68, 68, 0.5);
        box-shadow: 0 0 15px rgba(239, 68, 68, 0.25);
    }
    .badge-emerald {
        background: rgba(16, 185, 129, 0.15);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.4);
    }
    .badge-purple {
        background: rgba(168, 85, 247, 0.15);
        color: #c084fc;
        border: 1px solid rgba(168, 85, 247, 0.4);
    }

    /* Alert Banners */
    .alert-banner {
        border-radius: 14px;
        padding: 16px 22px;
        margin-bottom: 18px;
        display: flex;
        align-items: center;
        gap: 16px;
        backdrop-filter: blur(10px);
    }
    .alert-banner-severe {
        background: rgba(239, 68, 68, 0.18);
        border: 1px solid rgba(239, 68, 68, 0.5);
        color: #fca5a5;
        box-shadow: 0 4px 20px rgba(239, 68, 68, 0.15);
    }
    .alert-banner-warning {
        background: rgba(245, 158, 11, 0.16);
        border: 1px solid rgba(245, 158, 11, 0.5);
        color: #fde047;
    }
    .alert-banner-info {
        background: rgba(6, 182, 212, 0.14);
        border: 1px solid rgba(6, 182, 212, 0.4);
        color: #7dd3fc;
    }

    /* Pulse dot for live telemetry */
    .pulse-dot {
        display: inline-block;
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background-color: #00f0ff;
        box-shadow: 0 0 8px #00f0ff;
        animation: pulse 1.8s infinite;
    }
    @keyframes pulse {
        0% { opacity: 0.3; transform: scale(0.9); }
        50% { opacity: 1; transform: scale(1.2); }
        100% { opacity: 0.3; transform: scale(0.9); }
    }

    /* Sidebar polish */
    section[data-testid="stSidebar"] {
        background-color: #070d18;
        border-right: 1px solid rgba(6, 182, 212, 0.15);
    }

    /* Dataframe polish */
    .stDataFrame {
        border-radius: 12px;
        overflow: hidden;
        border: 1px solid rgba(255, 255, 255, 0.05);
    }

    /* Tabs polish */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        border-bottom: 1px solid rgba(255, 255, 255, 0.1);
        padding-bottom: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        color: #94a3b8;
        padding: 8px 16px;
    }
    .stTabs [aria-selected="true"] {
        background-color: rgba(6, 182, 212, 0.15) !important;
        color: #00f0ff !important;
        border: 1px solid rgba(6, 182, 212, 0.35) !important;
    }

    /* Footer styling */
    .app-footer {
        margin-top: 50px;
        padding: 24px 20px;
        border-top: 1px solid rgba(6, 182, 212, 0.2);
        text-align: center;
        color: #64748b;
        font-size: 0.82rem;
        background: rgba(15, 23, 42, 0.4);
        border-radius: 12px;
    }
</style>
"""

def load_css():
    """Load and inject style.css into the current Streamlit page."""
    import streamlit as st
    css_file = BASE_DIR / "style.css"
    if css_file.exists():
        try:
            with open(css_file, "r", encoding="utf-8") as f:
                content = f.read()
            st.markdown(f"<style>\n{content}\n</style>", unsafe_allow_html=True)
            return
        except Exception:
            pass
    # Fallback to embedded styling
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

def inject_custom_css():
    """Helper to inject custom CSS into any Streamlit page."""
    load_css()


