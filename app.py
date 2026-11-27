"""
WEATHER NEXUS AI — Intelligent Weather Command Center
Final-Year BCA (Data Science) Project
Main Application & Interactive Live Meteorological Command Center
"""
import sys
from datetime import datetime, date, timedelta
from pathlib import Path
import pandas as pd
import numpy as np
import streamlit as st

# Ensure root directory is in sys.path
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Configuration and Theme
from config import (
    APP_TITLE,
    APP_SUBTITLE,
    APP_VERSION,
    DEFAULT_CITIES,
    ALERT_THRESHOLDS,
    SAMPLE_DATA_PATH,
    inject_custom_css
)

# Core Meteorological Services
from src.weather_api import (
    fetch_weather_forecast,
    search_locations,
    get_wmo_description
)
from src.visualizations import (
    plot_hourly_forecast,
    plot_temperature_trends,
    plot_temperature_range_band,
    plot_precipitation_bars
)
from src.datetime_service import (
    render_live_clock_html,
    get_live_datetime,
    format_event_time
)
from src.database import (
    save_location,
    save_forecast_snapshots,
    save_historical_records,
    get_locations
)

# Autonomous Intelligence Engines
try:
    from src.stormvision import evaluate_stormvision_hazards
except ImportError:
    def evaluate_stormvision_hazards(*args, **kwargs):
        return {"risk_level": "NORMAL", "composite_score": 0, "alerts": []}

try:
    from src.life_assistant import generate_activity_recommendations
except ImportError:
    def generate_activity_recommendations(*args, **kwargs):
        return {
            "recommendations": [
                {"status": "OPTIMAL", "action": "Favorable Conditions"},
                {"status": "SMOOTH", "action": "Clear Roads"}
            ]
        }

# -----------------------------------------------------------------------------
# Streamlit Page Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title=f"{APP_TITLE.split('—')[0].strip()} | Command Center",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load Central Master CSS (style.css)
inject_custom_css()

# -----------------------------------------------------------------------------
# Offline Fallback Benchmark Data Generator
# -----------------------------------------------------------------------------
def load_sample_fallback_data() -> dict:
    now = datetime.now()
    today = now.date()
    daily_dates = [pd.to_datetime(today + timedelta(days=i)) for i in range(7)]
    base_temp = 25.0
    temps_max = [round(base_temp + 4.0 + np.sin(i) * 2.5, 1) for i in range(7)]
    temps_min = [round(base_temp - 4.5 + np.cos(i) * 1.8, 1) for i in range(7)]
    temps_mean = [round((mx + mn) / 2.0, 1) for mx, mn in zip(temps_max, temps_min)]

    daily_df = pd.DataFrame({
        "date": daily_dates,
        "temp_max": temps_max,
        "temp_min": temps_min,
        "temp_mean": temps_mean,
        "precipitation": [0.0, 2.5, 14.0, 6.2, 0.0, 0.0, 1.2],
        "precip_probability": [10, 35, 75, 50, 15, 10, 25],
        "wind_speed": [12.4, 14.8, 22.0, 18.5, 11.2, 9.8, 13.0],
        "weather_code": [1, 2, 61, 80, 0, 1, 51]
    })
    daily_df["condition"] = daily_df["weather_code"].apply(lambda c: get_wmo_description(c)[0])
    daily_df["icon"] = daily_df["weather_code"].apply(lambda c: get_wmo_description(c)[1])

    hourly_times = [now + timedelta(hours=i) for i in range(48)]
    hourly_temps = [round(base_temp + 3.0 * np.sin(i * np.pi / 12), 1) for i in range(48)]
    hourly_df = pd.DataFrame({
        "time": hourly_times,
        "temperature": hourly_temps,
        "feels_like": [t + 0.8 for t in hourly_temps],
        "precip_probability": [min(100, max(0, int(30 + 40 * np.sin(i * np.pi / 24)))) for i in range(48)],
        "humidity": [int(65 + 15 * np.cos(i * np.pi / 12)) for i in range(48)],
        "wind_speed": [round(10.0 + 5.0 * np.sin(i * np.pi / 8), 1) for i in range(48)],
        "cloud_cover": [int(30 + 25 * np.sin(i * np.pi / 12)) for i in range(48)],
        "wind_gusts": [round(15.0 + 6.0 * np.sin(i * np.pi / 8), 1) for i in range(48)]
    })

    return {
        "success": True,
        "is_sample": True,
        "current": {
            "time": now.strftime("%Y-%m-%d %H:%M"),
            "temperature": 26.4,
            "feels_like": 27.2,
            "humidity": 68.0,
            "precipitation": 0.0,
            "wind_speed": 13.5,
            "wind_direction": 140,
            "pressure": 1012.4,
            "cloud_cover": 35.0,
            "wind_gusts": 21.0,
            "sunrise": "06:12 AM",
            "sunset": "06:28 PM",
            "weather_code": 2,
            "condition": "Partly cloudy",
            "icon": "⛅"
        },
        "hourly_df": hourly_df,
        "daily_df": daily_df,
        "elevation": 920,
        "timezone": "Asia/Kolkata",
        "source": "Benchmark Meteorological Baseline",
        "updated_at": now.strftime("%Y-%m-%d %H:%M:%S")
    }

# -----------------------------------------------------------------------------
# Sidebar Navigation & Location Selector
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand-box">
            <div class="sidebar-brand-title">
                <span>⚡ WEATHER NEXUS AI</span>
            </div>
            <div class="sidebar-brand-subtitle">Command Center • v3.0.0</div>
            <div class="sidebar-status-pill">
                <span style="color: #22d3ee;">●</span> TELEMETRY ACTIVE
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("##### 📍 Target Telemetry Location")
    loc_mode = st.radio(
        "Location Mode",
        ["Preset Global Cities", "Live City Search", "Manual Coordinates"],
        label_visibility="collapsed"
    )

    selected_city_name = "Bengaluru, India"
    latitude, longitude = 12.9716, 77.5946
    timezone, country_name = "Asia/Kolkata", "India"

    if loc_mode == "Preset Global Cities":
        selected_city_name = st.selectbox(
            "Target Metropolitan Center",
            list(DEFAULT_CITIES.keys()),
            index=0
        )
        city_info = DEFAULT_CITIES[selected_city_name]
        latitude = city_info["latitude"]
        longitude = city_info["longitude"]
        timezone = city_info["timezone"]
        country_name = city_info.get("country", "")

    elif loc_mode == "Live City Search":
        search_query = st.text_input(
            "Global Geocoding Search",
            placeholder="e.g., Tokyo, Berlin, Sydney, Singapore"
        )
        if search_query and len(search_query.strip()) >= 2:
            search_results = search_locations(search_query)
            if search_results:
                options = {res["display_name"]: res for res in search_results}
                selected_label = st.selectbox("Matching Global Coordinates", list(options.keys()))
                chosen = options[selected_label]
                selected_city_name = chosen["display_name"]
                latitude = chosen["latitude"]
                longitude = chosen["longitude"]
                timezone = chosen.get("timezone", "auto")
                country_name = chosen.get("country", "")
            else:
                st.warning("No geographic match found. Using Bengaluru baseline.")

    elif loc_mode == "Manual Coordinates":
        c_lat, c_lon = st.columns(2)
        with c_lat:
            latitude = st.number_input("Latitude", -90.0, 90.0, 12.9716, step=0.01)
        with c_lon:
            longitude = st.number_input("Longitude", -180.0, 180.0, 77.5946, step=0.01)
        selected_city_name = f"Custom ({latitude:.2f}°, {longitude:.2f}°)"
        timezone = "auto"
        country_name = "Custom Location"

    st.markdown("---")
    forecast_days = st.slider("Forecast Lead Horizon", min_value=3, max_value=14, value=7, help="Select forecast horizon in days.")
    force_offline = st.checkbox("Simulate Offline Benchmark Data", value=False, help="Enable to test system behavior without network connectivity.")

    if st.button("🔄 Refresh Telemetry Stream", use_container_width=True):
        st.rerun()

    st.markdown("---")
    st.markdown("##### 🎛️ Command Subsystems")
    st.markdown("""
    - [🌦️ Weather Command Center](/)
    - [📊 Historical Analytics](pages/1_📊_Historical_Analytics)
    - [🤖 Machine Learning Forecasting](pages/2_🤖_Machine_Learning_Forecasting)
    - [🧹 Data Management & Cleaning](pages/3_🧹_Data_Management_&_Cleaning)
    - [🎯 Forecast Evaluation](pages/4_🎯_Forecast_Evaluation)
    - [⚡ StormVision AI](pages/5_⚡_StormVision_AI)
    - [🧪 What If Simulator](pages/6_🧪_What_If_Simulator)
    - [🏃 Weather Life Assistant](pages/7_🏃_Weather_Life_Assistant)
    - [📤 Manual Dataset Prediction](pages/8_📤_Manual_Dataset_Prediction)
    """)

# -----------------------------------------------------------------------------
# Data Retrieval Pipeline (Live REST API with Graceful Offline Fallback)
# -----------------------------------------------------------------------------
weather_data = None
if not force_offline:
    try:
        weather_data = fetch_weather_forecast(latitude, longitude, timezone, forecast_days)
    except Exception as e:
        weather_data = None

if weather_data is None:
    weather_data = load_sample_fallback_data()

is_sample_mode = weather_data.get("is_sample", False)
current = weather_data.get("current", {})
daily_df = weather_data.get("daily_df", pd.DataFrame())
hourly_df = weather_data.get("hourly_df", pd.DataFrame())
data_source = weather_data.get("source", "Open-Meteo REST API")

# Save telemetry snapshot in database if valid
try:
    loc_id = save_location(
        selected_city_name.split(",")[0].strip(),
        country_name,
        latitude,
        longitude,
        timezone,
        weather_data.get("elevation", 0)
    )
    if loc_id and not daily_df.empty:
        save_forecast_snapshots(loc_id, daily_df)
except Exception:
    pass

# -----------------------------------------------------------------------------
# Main Dashboard Header (Futuristic HUD)
# -----------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="nexus-hud-header">
        <div style="display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap; gap: 12px;">
            <div>
                <span class="custom-badge badge-cyan">COMMAND CENTER ACTIVE</span>
                <h1 class="hud-title">⚡ {APP_TITLE}</h1>
                <p class="hud-subtitle">{APP_SUBTITLE}</p>
                <div class="hud-meta-bar">
                    <span>📍 Target: <strong style="color: #22d3ee;">{selected_city_name}</strong></span>
                    <span>🌐 Coordinates: <code>{latitude:.4f}°N, {longitude:.4f}°E</code></span>
                    <span>⛰️ Elevation: <code>{weather_data.get('elevation', 0)}m</code></span>
                    <span>🕒 Timezone: <code>{weather_data.get('timezone', 'auto')}</code></span>
                </div>
            </div>
            <div style="text-align: right;">
                {"<span class='custom-badge badge-amber'>🟡 Benchmark Telemetry</span>" if is_sample_mode else "<span class='custom-badge badge-emerald'>🟢 Live API Online</span>"}
                <div style="color: #94a3b8; font-size: 0.78rem; margin-top: 6px;">
                    Telemetry Stream: <strong style="color: #22d3ee;">{data_source}</strong>
                </div>
                <div style="color: #64748b; font-size: 0.74rem; margin-top: 2px;">
                    Updated: <code>{weather_data.get('updated_at', datetime.now().strftime('%H:%M:%S'))}</code>
                </div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

# -----------------------------------------------------------------------------
# Live Astronomical & Local Digital Clock Telemetry (IST & Multi-Timezone)
# -----------------------------------------------------------------------------
render_live_clock_html(
    timezone=weather_data.get("timezone", timezone),
    location_name=selected_city_name,
    last_data_update=weather_data.get("updated_at", ""),
    last_prediction_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S")
)

# -----------------------------------------------------------------------------
# StormVision AI Severe Weather Hazard Surveillance & Event Timeline
# -----------------------------------------------------------------------------
hazard_summary = evaluate_stormvision_hazards(current, hourly_df, daily_df)
active_alerts = hazard_summary.get("alerts", [])
official_alerts = hazard_summary.get("official_alerts", [])
timeline_events = hazard_summary.get("timeline_events", [])
cyclone_info = hazard_summary.get("cyclone_surveillance", {})

# Official CAP Alert Banners
if official_alerts:
    for o_alert in official_alerts:
        sev = o_alert.get("severity", "WARNING").upper()
        banner_cls = "alert-banner-severe" if sev in ("CRITICAL", "SEVERE", "EMERGENCY") else "alert-banner-warning"
        badge_cls = "badge-red" if sev in ("CRITICAL", "SEVERE", "EMERGENCY") else "badge-amber"
        st.markdown(
            f"""
            <div class="alert-banner {banner_cls}" style="margin-bottom: 10px;">
                <div style="font-size: 1.8rem;">🚨</div>
                <div style="flex: 1;">
                    <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap;">
                        <strong style="font-size: 1.0rem; color: #f8fafc;">{o_alert.get('title', 'Official Weather Alert')}</strong>
                        <span class="custom-badge {badge_cls}">{sev}</span>
                    </div>
                    <div style="font-size: 0.82rem; margin-top: 4px; color: #e2e8f0;">
                        <strong>Affected Area:</strong> {o_alert.get('area', selected_city_name)} • 
                        <strong>Authority:</strong> {o_alert.get('issuing_authority', 'National Meteorological Service')}
                    </div>
                    <div style="font-size: 0.80rem; margin-top: 3px; color: #cbd5e1;">
                        <strong>Effective:</strong> {o_alert.get('valid_from', 'Immediate')} &nbsp;➔&nbsp; 
                        <strong>Valid Until:</strong> {o_alert.get('valid_until', 'End time unavailable')}
                    </div>
                    <div style="font-size: 0.76rem; color: #94a3b8; margin-top: 4px;">
                        🛡️ <strong>Safety Advisory:</strong> {o_alert.get('action', 'Remain vigilant and monitor official updates.')}
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )
elif active_alerts:
    for alert in active_alerts:
        sev = alert.get("severity", "WARNING").upper()
        banner_cls = "alert-banner-severe" if sev in ("CRITICAL", "SEVERE", "EMERGENCY") else "alert-banner-warning"
        badge_cls = "badge-red" if sev in ("CRITICAL", "SEVERE", "EMERGENCY") else "badge-amber"
        st.markdown(
            f"""
            <div class="alert-banner {banner_cls}">
                <div style="font-size: 1.8rem;">⚠️</div>
                <div style="flex: 1;">
                    <div style="display: flex; justify-content: space-between; align-items: center;">
                        <strong style="font-size: 0.95rem; color: #f8fafc;">{alert.get('title', 'Atmospheric Alert')}</strong>
                        <span class="custom-badge {badge_cls}">{sev}</span>
                    </div>
                    <div style="font-size: 0.82rem; margin-top: 4px; color: #cbd5e1;">{alert.get('message', '')}</div>
                    <div style="font-size: 0.74rem; color: #94a3b8; margin-top: 2px;">
                        Trigger: <code>{alert.get('trigger_metric', 'Sensor threshold')}</code> • Recommendation: {alert.get('action', 'Monitor conditions')}
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

# Cyclone Surveillance Status Banner
if cyclone_info.get("active"):
    cyc_det = cyclone_info.get("cyclone_details", {})
    st.markdown(
        f"""
        <div class="alert-banner alert-banner-severe" style="margin-bottom: 12px;">
            <div style="font-size: 2rem;">🌀</div>
            <div style="flex: 1;">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <strong style="font-size: 1.05rem; color: #f8fafc;">CYCLONE INTELLIGENCE ALERT: {cyc_det.get('name', 'Active System')}</strong>
                    <span class="custom-badge badge-red">IMD/WMO {cyc_det.get('category_code', 'CS')}</span>
                </div>
                <div style="font-size: 0.84rem; color: #fecdd3; margin-top: 4px;">
                    <strong>Classification:</strong> {cyc_det.get('classification', 'Tropical Storm')} • 
                    <strong>Sustained Winds:</strong> {cyc_det.get('max_wind_kmh', 0)} km/h • 
                    <strong>Central Pressure:</strong> {cyc_det.get('central_pressure_hpa', 0)} hPa
                </div>
                <div style="font-size: 0.78rem; color: #fca5a5; margin-top: 2px;">
                    📍 Predicted Landfall: <strong>{cyc_det.get('landfall_location', 'Coastal Sector')}</strong> at <strong>{cyc_det.get('landfall_time', 'N/A')}</strong>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )
else:
    st.markdown(
        """
        <div style="background: rgba(15, 23, 42, 0.6); border: 1px solid rgba(34, 211, 238, 0.25); border-radius: 10px; padding: 10px 16px; margin-bottom: 12px; display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 8px;">
            <div style="display: flex; align-items: center; gap: 10px;">
                <span style="font-size: 1.3rem;">🌀</span>
                <span style="color: #94a3b8; font-size: 0.84rem;">
                    <strong>Cyclone Surveillance Status:</strong> No active cyclone detected in the selected monitoring area based on the latest available official data.
                </span>
            </div>
            <span class="custom-badge badge-cyan" style="font-size: 0.72rem;">RSMC / WMO MONITORED</span>
        </div>
        """,
        unsafe_allow_html=True
    )

# Active Weather Event Timeline Summary (Section 3 Requirement)
if timeline_events:
    with st.expander(f"⏱️ **WEATHER EVENT TIMELINE — {len(timeline_events)} Active Event(s) Detected**", expanded=True):
        st.caption("Forecast timeline derived from numerical telemetry and atmospheric anomaly models:")
        for t_evt in timeline_events:
            ev_name = t_evt.get("event", "Atmospheric Event")
            ev_loc = t_evt.get("location", selected_city_name)
            ev_start = t_evt.get("expected_start", "N/A")
            ev_peak = t_evt.get("expected_peak", "N/A")
            ev_weak = t_evt.get("expected_weakening", "N/A")
            ev_end = t_evt.get("expected_end", "End time unavailable")
            ev_dur = t_evt.get("estimated_duration", "N/A")
            ev_risk = t_evt.get("risk_level", "Moderate")
            ev_sev = t_evt.get("severity", "MODERATE")
            ev_badge = "badge-red" if ev_sev in ("SEVERE", "CRITICAL") else "badge-amber" if ev_sev in ("MODERATE", "ELEVATED") else "badge-cyan"

            st.markdown(
                f"""
                <div style="background: rgba(30, 41, 59, 0.7); border: 1px solid rgba(255,255,255,0.08); border-left: 4px solid #22d3ee; border-radius: 8px; padding: 12px 16px; margin-bottom: 10px;">
                    <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 6px;">
                        <strong style="color: #f8fafc; font-size: 1.02rem;">EVENT: {ev_name.upper()}</strong>
                        <span class="custom-badge {ev_badge}">Risk: {ev_risk}</span>
                    </div>
                    <div style="color: #94a3b8; font-size: 0.82rem; margin: 4px 0 8px 0;">Location: <strong style="color: #38bdf8;">{ev_loc}</strong></div>
                    <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 8px; font-size: 0.80rem;">
                        <div>🟢 <strong>Expected Start:</strong> <span style="color: #34d399;">{ev_start}</span></div>
                        <div>⚡ <strong>Expected Peak:</strong> <span style="color: #fbbf24;">{ev_peak}</span></div>
                        <div>📉 <strong>Expected Weakening:</strong> <span style="color: #94a3b8;">{ev_weak}</span></div>
                        <div>🔴 <strong>Expected End:</strong> <span style="color: #f87171;">{ev_end}</span></div>
                    </div>
                    <div style="margin-top: 8px; font-size: 0.78rem; color: #cbd5e1;">
                        ⏳ <strong>Estimated Duration:</strong> {ev_dur} &nbsp;•&nbsp; 
                        🛡️ <strong>Safety Precautions:</strong> {t_evt.get('safety_precautions', 'Remain informed via official meteorological channels.')}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

# -----------------------------------------------------------------------------
# Hero Weather Card & Current Condition Grid
# -----------------------------------------------------------------------------
hero_col1, hero_col2 = st.columns([1.35, 2.65])

with hero_col1:
    temp_val = current.get("temperature", 25.0)
    feels_val = current.get("feels_like", temp_val)
    cond_desc = current.get("condition", "Partly cloudy")
    cond_icon = current.get("icon", "🌤️")

    st.markdown(
        f"""
        <div class="hero-weather-card">
            <span class="custom-badge badge-cyan">REAL-TIME TELEMETRY</span>
            <div style="font-size: 3.8rem; font-weight: 800; color: #f8fafc; line-height: 1.1; margin-top: 8px;">
                {temp_val:.1f}<span style="font-size: 2.2rem; color: #22d3ee;">°C</span>
            </div>
            <div style="font-size: 1.15rem; font-weight: 600; color: #f1f5f9; margin-top: 4px;">
                {cond_desc}
            </div>
            <div style="font-size: 0.82rem; color: #94a3b8; margin-top: 4px;">
                Feels like <strong style="color: #e2e8f0;">{feels_val:.1f}°C</strong> • Diurnal Trend
            </div>
            <div style="position: absolute; right: 24px; top: 24px; font-size: 4.8rem; filter: drop-shadow(0 4px 12px rgba(0,0,0,0.5));">
                {cond_icon}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

with hero_col2:
    m1, m2, m3, m4 = st.columns(4)

    with m1:
        hum = current.get("humidity", 50.0)
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">Relative Humidity</div>
                <div class="metric-value">{hum:.1f}<span style="font-size: 1.2rem; color: #34d399;">%</span></div>
                <div class="metric-sub">Moisture saturation level</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with m2:
        wind_spd = current.get("wind_speed", 0.0)
        wind_dir = current.get("wind_direction", 0)
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">Wind Velocity</div>
                <div class="metric-value">{wind_spd:.1f}<span style="font-size: 1.2rem; color: #60a5fa;"> km/h</span></div>
                <div class="metric-sub">Bearing: {wind_dir}° compass</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with m3:
        pressure = current.get("pressure", 1013.25)
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">Barometric Pressure</div>
                <div class="metric-value">{pressure:.0f}<span style="font-size: 1.2rem; color: #a855f7;"> hPa</span></div>
                <div class="metric-sub">Sea-level equivalent</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with m4:
        rain_val = current.get("precipitation", 0.0)
        rain_prob = daily_df.iloc[0].get("precip_probability", 0) if not daily_df.empty else 0
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">Precipitation</div>
                <div class="metric-value">{rain_val:.1f}<span style="font-size: 1.2rem; color: #22d3ee;"> mm</span></div>
                <div class="metric-sub">Rain probability: {rain_prob}%</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    m5, m6, m7, m8 = st.columns(4)

    with m5:
        c_cov = current.get("cloud_cover", 35.0)
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">Cloud Cover</div>
                <div class="metric-value">{c_cov:.0f}<span style="font-size: 1.2rem; color: #94a3b8;">%</span></div>
                <div class="metric-sub">Atmospheric opacity</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with m6:
        w_gust = current.get("wind_gusts", current.get("wind_speed", 0.0) * 1.3)
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">Peak Wind Gusts</div>
                <div class="metric-value">{w_gust:.1f}<span style="font-size: 1.2rem; color: #f43f5e;"> km/h</span></div>
                <div class="metric-sub">Convective peak gusts</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with m7:
        sunrise_val = current.get("sunrise", "06:12 AM")
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">Astronomical Dawn</div>
                <div class="metric-value" style="font-size: 1.25rem; color: #fbbf24;">🌅 {sunrise_val}</div>
                <div class="metric-sub">Sunrise timing (local)</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with m8:
        sunset_val = current.get("sunset", "06:28 PM")
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">Astronomical Dusk</div>
                <div class="metric-value" style="font-size: 1.25rem; color: #f97316;">🌇 {sunset_val}</div>
                <div class="metric-sub">Sunset timing (local)</div>
            </div>
            """,
            unsafe_allow_html=True
        )

# -----------------------------------------------------------------------------
# Hourly Weather Progression Chart
# -----------------------------------------------------------------------------
if not hourly_df.empty:
    st.markdown("### ⏱️ **Hourly Temperature & Rain Probability (Next 48 Hours)**")
    fig_hourly = plot_hourly_forecast(hourly_df.head(48))
    st.plotly_chart(
        fig_hourly,
        use_container_width=True,
        key="hourly_temperature_rain_chart"
    )

# -----------------------------------------------------------------------------
# Multi-Day Forecast Grid
# -----------------------------------------------------------------------------
if not daily_df.empty:
    st.markdown(f"### 📅 **{min(len(daily_df), forecast_days)}-Day Extended Forecast Overview**")
    card_cols = st.columns(min(len(daily_df), forecast_days))
    for i, col in enumerate(card_cols):
        row = daily_df.iloc[i]
        dt = pd.to_datetime(row["date"])
        day_str = "Today" if i == 0 else dt.strftime("%a, %b %d")
        icon = row.get("icon", "🌤️")
        cond = row.get("condition", "Variable")
        t_max = row.get("temp_max", 0.0)
        t_min = row.get("temp_min", 0.0)
        rain_sum = row.get("precipitation", 0.0)
        rain_pct = row.get("precip_probability", 0)

        with col:
            st.markdown(
                f"""
                <div class="metric-card" style="text-align: center; padding: 16px 10px;">
                    <div style="font-weight: 700; color: #f8fafc; font-size: 0.88rem; margin-bottom: 6px;">{day_str}</div>
                    <div style="font-size: 2.2rem; margin: 4px 0;">{icon}</div>
                    <div style="font-size: 0.75rem; color: #94a3b8; height: 32px; overflow: hidden; display: flex; align-items: center; justify-content: center;">{cond}</div>
                    <div style="margin-top: 10px; font-size: 0.98rem; font-weight: 800;">
                        <span style="color: #fb7185;">{t_max:.0f}°</span>
                        <span style="color: #64748b; margin: 0 4px;">/</span>
                        <span style="color: #38bdf8;">{t_min:.0f}°</span>
                    </div>
                    <div style="margin-top: 8px; font-size: 0.76rem; color: #22d3ee;">
                        🌧️ {rain_pct}% ({rain_sum:.1f}mm)
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

# -----------------------------------------------------------------------------
# Forecast Visualizations: Trends & Rain
# -----------------------------------------------------------------------------
if not daily_df.empty and len(daily_df) > 1:
    st.markdown("### 📈 **Multi-Day Temperature Trends & Precipitation Bands**")
    v_tab1, v_tab2 = st.tabs(["Temperature Band (Diurnal Range)", "Daily Precipitation Sums"])

    with v_tab1:
        fig_band = plot_temperature_range_band(daily_df, title=f"Temperature Range Envelope — {selected_city_name}")
        st.plotly_chart(
            fig_band,
            use_container_width=True,
            key="command_center_temp_range_band"
        )

    with v_tab2:
        fig_precip = plot_precipitation_bars(daily_df, title=f"Precipitation Forecast — {selected_city_name}")
        st.plotly_chart(
            fig_precip,
            use_container_width=True,
            key="command_center_precip_bars"
        )

# -----------------------------------------------------------------------------
# Quick Intelligence Overview: StormVision Threat & Life Assistant Advice
# -----------------------------------------------------------------------------
st.markdown("---")
st.markdown("### 🧠 **Autonomous Atmospheric Intelligence Dispatch**")

c_disp1, c_disp2 = st.columns(2)

with c_disp1:
    risk_tier = hazard_summary.get("risk_level", "NORMAL")
    badge_col = "badge-red" if risk_tier == "CRITICAL" else "badge-amber" if risk_tier == "WARNING" else "badge-emerald"
    st.markdown(
        f"""
        <div class="metric-card" style="height: 100%;">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                <div style="font-weight: 700; color: #f8fafc; font-size: 1.05rem;">⚡ StormVision AI Surveillance</div>
                <span class="custom-badge {badge_col}">
                    {risk_tier} TIER
                </span>
            </div>
            <p style="color: #94a3b8; font-size: 0.85rem; margin-top: 6px;">
                Composite Hazard Index: <strong style="color: #22d3ee;">{hazard_summary.get('composite_score', 0)}/100</strong> &nbsp;•&nbsp; 
                Active Monitored Hazards: <strong style="color: #fb7185;">{len(active_alerts)}</strong>
            </p>
            <div style="font-size: 0.82rem; color: #cbd5e1; background: rgba(0,0,0,0.3); padding: 10px 14px; border-radius: 8px; margin: 10px 0;">
                {active_alerts[0]['trigger_metric'] if active_alerts else 'All atmospheric telemetry variables remain safely within baseline operational parameters.'}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

with c_disp2:
    life_quick = generate_activity_recommendations(current, hourly_df, daily_df)
    rec_items = life_quick.get("recommendations", [])
    top_sport = rec_items[0] if len(rec_items) > 0 else {"status": "OPTIMAL", "action": "Favorable"}
    top_commute = rec_items[1] if len(rec_items) > 1 else {"status": "SMOOTH", "action": "Clear roads"}

    st.markdown(
        f"""
        <div class="metric-card" style="height: 100%;">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                <div style="font-weight: 700; color: #f8fafc; font-size: 1.05rem;">🏃 Weather Life Assistant Dispatch</div>
                <span class="custom-badge badge-emerald">ACTIVE ADVISORY</span>
            </div>
            <p style="color: #94a3b8; font-size: 0.85rem; margin-top: 6px;">
                🏃 <strong>Outdoor Sports:</strong> {top_sport.get('action', 'Favorable conditions')}<br>
                🚗 <strong>Transit Advisory:</strong> {top_commute.get('action', 'Clear transit corridors')}
            </p>
            <div style="font-size: 0.80rem; color: #94a3b8; background: rgba(0,0,0,0.3); padding: 10px 14px; border-radius: 8px; margin-top: 10px;">
                Heuristic explainable recommendations derived from live meteorological forecast telemetry.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

# -----------------------------------------------------------------------------
# System Architecture & Modules Jump Hub
# -----------------------------------------------------------------------------
st.markdown("---")
st.markdown("### 🎛️ **Modular Atmospheric Intelligence Subsystems**")
st.caption("Access specialized analytical environments, machine learning trainers, and stress-testing simulators below:")

row1_c1, row1_c2, row1_c3 = st.columns(3)

with row1_c1:
    st.markdown(
        """
        <div class="metric-card">
            <div style="font-size: 1.8rem; margin-bottom: 8px;">⚡</div>
            <div style="font-weight: 700; color: #f8fafc; font-size: 1.05rem;">StormVision Severe Weather AI</div>
            <p style="color: #94a3b8; font-size: 0.82rem; margin-top: 6px;">
                Composite atmospheric threat matrix, heatwave & freeze early warnings, squall tracking, and emergency action checklists.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )
    if st.button("Launch StormVision AI →", key="btn_nav_storm", use_container_width=True):
        st.switch_page("pages/5_⚡_StormVision_AI.py")

with row1_c2:
    st.markdown(
        """
        <div class="metric-card">
            <div style="font-size: 1.8rem; margin-bottom: 8px;">📊</div>
            <div style="font-weight: 700; color: #f8fafc; font-size: 1.05rem;">Historical Analytics & Time Machine</div>
            <p style="color: #94a3b8; font-size: 0.82rem; margin-top: 6px;">
                Deep multi-decadal historical climate exploration, anomaly tracking, WMO distributions, and diurnal cycle decomposition.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )
    if st.button("Explore Climate History →", key="btn_nav_hist", use_container_width=True):
        st.switch_page("pages/1_📊_Historical_Analytics.py")

with row1_c3:
    st.markdown(
        """
        <div class="metric-card">
            <div style="font-size: 1.8rem; margin-bottom: 8px;">🤖</div>
            <div style="font-weight: 700; color: #f8fafc; font-size: 1.05rem;">Machine Learning Forecasting Lab</div>
            <p style="color: #94a3b8; font-size: 0.82rem; margin-top: 6px;">
                Strict zero-leakage chronological time-series machine learning: Random Forest, Ridge regression, MAE/RMSE reporting, and uncertainty bounds.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )
    if st.button("Open ML Forecasting Lab →", key="btn_nav_ml", use_container_width=True):
        st.switch_page("pages/2_🤖_Machine_Learning_Forecasting.py")

row2_c1, row2_c2, row2_c3, row2_c4 = st.columns(4)

with row2_c1:
    st.markdown(
        """
        <div class="metric-card">
            <div style="font-size: 1.6rem; margin-bottom: 6px;">🧪</div>
            <div style="font-weight: 700; color: #f8fafc; font-size: 0.95rem;">What-If Simulator</div>
            <p style="color: #94a3b8; font-size: 0.78rem; margin-top: 4px;">
                Hypothetical stress-testing for Heat Index, Wind Chill, and Severe Threat Index.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )
    if st.button("Launch Simulator →", key="btn_nav_sim", use_container_width=True):
        st.switch_page("pages/6_🧪_What_If_Simulator.py")

with row2_c2:
    st.markdown(
        """
        <div class="metric-card">
            <div style="font-size: 1.6rem; margin-bottom: 6px;">🏃</div>
            <div style="font-weight: 700; color: #f8fafc; font-size: 0.95rem;">Life Assistant</div>
            <p style="color: #94a3b8; font-size: 0.78rem; margin-top: 4px;">
                Explainable recommendations for outdoor sports, commute buffers, and thermal attire.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )
    if st.button("Open Life Assistant →", key="btn_nav_life", use_container_width=True):
        st.switch_page("pages/7_🏃_Weather_Life_Assistant.py")

with row2_c3:
    st.markdown(
        """
        <div class="metric-card">
            <div style="font-size: 1.6rem; margin-bottom: 6px;">🧹</div>
            <div style="font-weight: 700; color: #f8fafc; font-size: 0.95rem;">Data Management</div>
            <p style="color: #94a3b8; font-size: 0.78rem; margin-top: 4px;">
                File upload, physical bounds validation, time-series interpolation, and SQLite storage.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )
    if st.button("Open Data Hub →", key="btn_nav_data", use_container_width=True):
        st.switch_page("pages/3_🧹_Data_Management_&_Cleaning.py")

with row2_c4:
    st.markdown(
        """
        <div class="metric-card">
            <div style="font-size: 1.6rem; margin-bottom: 6px;">🎯</div>
            <div style="font-weight: 700; color: #f8fafc; font-size: 0.95rem;">Forecast Verification</div>
            <p style="color: #94a3b8; font-size: 0.78rem; margin-top: 4px;">
                Ground-truth snapshot matching, MAE/RMSE/MBE metrics, and lead-time horizon decay.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )
    if st.button("Open Verification →", key="btn_nav_eval", use_container_width=True):
        st.switch_page("pages/4_🎯_Forecast_Evaluation.py")

row3_c1, row3_c2 = st.columns(2)

with row3_c1:
    st.markdown(
        """
        <div class="metric-card">
            <div style="font-size: 1.6rem; margin-bottom: 6px;">📤</div>
            <div style="font-weight: 700; color: #f8fafc; font-size: 0.95rem;">Manual Dataset Prediction Lab</div>
            <p style="color: #94a3b8; font-size: 0.78rem; margin-top: 4px;">
                Upload custom CSV/Excel/JSON datasets, auto-detect weather attributes, train ML regression models, and export multi-target forecasts.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )
    if st.button("Open Dataset Prediction Lab →", key="btn_nav_manual_pred", use_container_width=True):
        st.switch_page("pages/8_📤_Manual_Dataset_Prediction.py")

with row3_c2:
    st.markdown(
        """
        <div class="metric-card">
            <div style="font-size: 1.6rem; margin-bottom: 6px;">🌀</div>
            <div style="font-weight: 700; color: #f8fafc; font-size: 0.95rem;">Cyclone Intelligence & Landfall Center</div>
            <p style="color: #94a3b8; font-size: 0.78rem; margin-top: 4px;">
                Official IMD/WMO cyclonic classifications, landfall time prediction, track uncertainty cones, and historical benchmark tracking.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )
    if st.button("Open Cyclone Intelligence →", key="btn_nav_cyclone", use_container_width=True):
        st.switch_page("pages/5_⚡_StormVision_AI.py")

# -----------------------------------------------------------------------------
# Application Footer
# -----------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="app-footer">
        <strong>{APP_TITLE}</strong> • {APP_SUBTITLE} • Version {APP_VERSION}<br>
        Meteorological observations & numerical forecasts ingested via <a href="https://open-meteo.com/" target="_blank">Open-Meteo REST Telemetry Service</a>.<br>
        Engineered for Next-Generation Autonomous Planetary Atmospheric Telemetry and Capstone Data Science.
    </div>
    """,
    unsafe_allow_html=True
)