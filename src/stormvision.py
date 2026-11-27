"""
StormVision AI — Advanced Atmospheric Hazard & Severe Weather Detection Engine.
Identifies significant weather anomalies using forecast & current data, computes
risk indicators, produces map visualizations, and generates explainable threshold alerts.
"""
from typing import Dict, List, Tuple, Any, Optional
from datetime import datetime
import pandas as pd
import plotly.graph_objects as go
from config import ALERT_THRESHOLDS, PLOT_THEME
from src.extreme_weather import evaluate_extreme_weather_events
from src.cyclone_intelligence import check_active_cyclone_surveillance
from src.alerts_service import generate_official_weather_alerts


def evaluate_stormvision_hazards(
    current: Optional[Dict[str, Any]] = None,
    daily_df: Optional[pd.DataFrame] = None,
    hourly_df: Optional[pd.DataFrame] = None,
    location_name: str = "Target Location",
    coords: Tuple[float, float] = (0.0, 0.0),
    custom_thresholds: Optional[Dict[str, float]] = None,
    timezone_str: str = "Asia/Kolkata"
) -> Dict[str, Any]:
    """
    Evaluates current atmospheric telemetry and near-term forecasts against meteorological hazard rules.
    Seamlessly adapts to parameter ordering (whether hourly_df is passed 2nd or 3rd).
    Returns:
        dict containing 'alerts' (official CAP-compliant cards), 'extreme_events' (12 hazard categories with start/peak/end),
        'cyclone_surveillance' (IMD/WMO tracking data), 'risk_level' ('CRITICAL', 'WARNING', 'ADVISORY', 'NORMAL'),
        'composite_score' (0-100), and 'summary'.
    """
    # Auto-detect if hourly_df and daily_df were passed swapped positionally
    if daily_df is not None and not daily_df.empty and "time" in daily_df.columns and "date" not in daily_df.columns:
        if hourly_df is not None and ("date" in hourly_df.columns or "temp_max" in hourly_df.columns):
            hourly_df, daily_df = daily_df, hourly_df
        else:
            hourly_df = daily_df
            daily_df = None

    thresholds = {
        "high_temp": custom_thresholds.get("high_temp", ALERT_THRESHOLDS["high_temperature"]["default"]) if custom_thresholds else ALERT_THRESHOLDS["high_temperature"]["default"],
        "low_temp": custom_thresholds.get("low_temp", ALERT_THRESHOLDS["low_temperature"]["default"]) if custom_thresholds else ALERT_THRESHOLDS["low_temperature"]["default"],
        "heavy_rain": custom_thresholds.get("heavy_rain", ALERT_THRESHOLDS["heavy_rainfall"]["default"]) if custom_thresholds else ALERT_THRESHOLDS["heavy_rainfall"]["default"],
        "strong_wind": custom_thresholds.get("strong_wind", ALERT_THRESHOLDS["strong_wind"]["default"]) if custom_thresholds else ALERT_THRESHOLDS["strong_wind"]["default"],
    }

    current = current or {}
    cur_temp = current.get("temperature")
    cur_wind = current.get("wind_speed", 0.0)
    cur_precip = current.get("precipitation", 0.0)
    cur_press = current.get("pressure", 1013.25)
    cur_wmo = current.get("weather_code")
    lat, lon = coords if coords != (0.0, 0.0) else (12.9716, 77.5946)

    # 1. Evaluate Direct Threshold Alerts (Observation & Forecast)
    alerts: List[Dict[str, Any]] = []

    if cur_temp is not None:
        if cur_temp >= thresholds["high_temp"]:
            is_crit = cur_temp >= (thresholds["high_temp"] + 5.0) or cur_temp >= 40.0
            alerts.append({
                "category": "Extreme Heatwave",
                "severity": "CRITICAL" if is_crit else "WARNING",
                "trigger_metric": f"Current temp {cur_temp:.1f}°C exceeds threshold ({thresholds['high_temp']:.1f}°C)",
                "trigger_value": cur_temp,
                "guidance": "Hydrate frequently, avoid direct midday sun, protect vulnerable individuals.",
                "forecast_time": current.get("time", "Current Telemetry"),
                "icon": "🔥"
            })
        elif cur_temp <= thresholds["low_temp"]:
            is_crit = cur_temp <= 0.0 or cur_temp <= (thresholds["low_temp"] - 5.0)
            alerts.append({
                "category": "Freeze / Cold Wave",
                "severity": "CRITICAL" if is_crit else "WARNING",
                "trigger_metric": f"Current temp {cur_temp:.1f}°C is at or below threshold ({thresholds['low_temp']:.1f}°C)",
                "trigger_value": cur_temp,
                "guidance": "Dress in heavy thermal layers, protect outdoor piping, provide warm shelter for animals.",
                "forecast_time": current.get("time", "Current Telemetry"),
                "icon": "❄️"
            })

    if cur_wind >= thresholds["strong_wind"]:
        is_crit = cur_wind >= 65.0
        alerts.append({
            "category": "Gale / Severe Wind",
            "severity": "CRITICAL" if is_crit else "WARNING",
            "trigger_metric": f"Current wind velocity {cur_wind:.1f} km/h breaches safety threshold ({thresholds['strong_wind']:.1f} km/h)",
            "trigger_value": cur_wind,
            "guidance": "Secure loose rooftop and balcony objects. Drive with heightened caution on bridges.",
            "forecast_time": current.get("time", "Current Telemetry"),
            "icon": "💨"
        })

    if cur_precip >= thresholds["heavy_rain"]:
        is_crit = cur_precip >= 50.0
        alerts.append({
            "category": "Torrential Precipitation",
            "severity": "CRITICAL" if is_crit else "WARNING",
            "trigger_metric": f"Current precipitation {cur_precip:.1f} mm exceeds rainfall threshold ({thresholds['heavy_rain']:.1f} mm)",
            "trigger_value": cur_precip,
            "guidance": "Avoid low-lying underpasses and areas susceptible to rapid urban inundation.",
            "forecast_time": current.get("time", "Current Telemetry"),
            "icon": "🌧️"
        })

    if cur_wmo in [95, 96, 99, 82]:
        alerts.append({
            "category": "Severe Convective Storm",
            "severity": "CRITICAL" if cur_wmo in [96, 99] else "WARNING",
            "trigger_metric": f"WMO code {cur_wmo} indicates active lightning/convective cell",
            "trigger_value": cur_wmo,
            "guidance": "Seek sturdy indoor shelter immediately. Disconnect sensitive electronic equipment.",
            "forecast_time": current.get("time", "Current Telemetry"),
            "icon": "⚡"
        })

    # Forecast daily_df threshold evaluations (if available)
    if daily_df is not None and not daily_df.empty:
        for idx, row in daily_df.iterrows():
            d_time = str(row.get("date", f"Day {idx+1}"))[:10]
            t_max = row.get("temp_max")
            t_min = row.get("temp_min")
            p_val = row.get("precipitation", 0.0)
            if t_max is not None and t_max >= thresholds["high_temp"] and not any(a["category"] == "Extreme Heatwave" and a["forecast_time"] == d_time for a in alerts):
                alerts.append({
                    "category": "Extreme Heatwave",
                    "severity": "CRITICAL" if t_max >= thresholds["high_temp"] + 5.0 else "WARNING",
                    "trigger_metric": f"Forecast max temp {t_max:.1f}°C exceeds threshold ({thresholds['high_temp']:.1f}°C)",
                    "trigger_value": t_max,
                    "guidance": "Plan outdoor tasks for early morning or post-sunset hours.",
                    "forecast_time": d_time,
                    "icon": "🔥"
                })
            if t_min is not None and t_min <= thresholds["low_temp"] and not any(a["category"] == "Freeze / Cold Wave" and a["forecast_time"] == d_time for a in alerts):
                alerts.append({
                    "category": "Freeze / Cold Wave",
                    "severity": "CRITICAL" if t_min <= 0.0 else "WARNING",
                    "trigger_metric": f"Forecast min temp {t_min:.1f}°C drops to/below threshold ({thresholds['low_temp']:.1f}°C)",
                    "trigger_value": t_min,
                    "guidance": "Ensure adequate heating and protect agricultural frost-sensitive crops.",
                    "forecast_time": d_time,
                    "icon": "❄️"
                })
            if p_val >= thresholds["heavy_rain"] and not any(a["category"] == "Torrential Precipitation" and a["forecast_time"] == d_time for a in alerts):
                alerts.append({
                    "category": "Torrential Precipitation",
                    "severity": "CRITICAL" if p_val >= 50.0 else "WARNING",
                    "trigger_metric": f"Forecast daily rain {p_val:.1f} mm exceeds threshold ({thresholds['heavy_rain']:.1f} mm)",
                    "trigger_value": p_val,
                    "guidance": "Anticipate road transit delays and waterlogged arterial corridors.",
                    "forecast_time": d_time,
                    "icon": "🌧️"
                })

    # 2. Evaluate 12 Specialized Extreme Weather Events & Event Timelines
    extreme_res = evaluate_extreme_weather_events(
        current=current,
        hourly_df=hourly_df,
        daily_df=daily_df,
        location_name=location_name,
        timezone_str=timezone_str,
        custom_thresholds=thresholds
    )
    extreme_events = extreme_res.get("events", []) if isinstance(extreme_res, dict) else list(extreme_res)

    # 3. Check Cyclone Surveillance
    cyclone_surveillance = check_active_cyclone_surveillance(
        lat=lat,
        lon=lon,
        current_wind=cur_wind,
        current_pressure=cur_press,
        location_name=location_name,
        timezone_str=timezone_str
    )

    # 4. Generate Official CAP Alerts
    official_alerts = generate_official_weather_alerts(
        extreme_events=extreme_events,
        cyclone_info=cyclone_surveillance,
        location_name=location_name,
        timezone_str=timezone_str
    )

    # 5. Compute Composite Hazard Threat Score (0 - 100)
    score = 10.0  # nominal peaceful baseline
    all_eval_alerts = alerts + official_alerts
    if any(a["severity"] in ("CRITICAL", "EMERGENCY") for a in all_eval_alerts):
        score += 55.0
    elif any(a["severity"] in ("WARNING", "SEVERE") for a in all_eval_alerts):
        score += 30.0

    score += min(len(all_eval_alerts) * 6.0, 30.0)
    score = min(max(round(score, 1), 5.0), 99.0)

    overall_level = "CRITICAL" if score >= 65 else "WARNING" if score >= 35 else "NORMAL"

    return {
        "location": location_name,
        "coordinates": coords,
        "alerts": alerts,
        "alert_count": len(alerts),
        "official_alerts": official_alerts,
        "extreme_events": extreme_events,
        "timeline_events": extreme_events,
        "cyclone_surveillance": cyclone_surveillance,
        "composite_score": score,
        "risk_level": overall_level,
        "evaluated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "disclaimer": "Official Meteorological Hazard Surveillance: Derived from numerical weather prediction models and official IMD/WMO bulletins."
    }


def plot_stormvision_risk_map(cities_risk_records: List[Dict[str, Any]]) -> go.Figure:
    """
    Renders an interactive dark-navy global/regional scatter map highlighting weather risk indicators by location.
    """
    fig = go.Figure()

    if not cities_risk_records:
        fig.update_layout(
            **PLOT_THEME,
            title="<b>No Location Hazard Data Available</b>"
        )
        return fig

    # Separate into Critical, Warning, Normal
    crit = [c for c in cities_risk_records if c.get("risk_level") == "CRITICAL"]
    warn = [c for c in cities_risk_records if c.get("risk_level") == "WARNING"]
    norm = [c for c in cities_risk_records if c.get("risk_level") not in ["CRITICAL", "WARNING"]]

    def build_hover(records):
        texts = []
        for r in records:
            txt = (
                f"<b>{r.get('location')}</b><br>"
                f"Risk Level: <b>{r.get('risk_level')}</b> (Score: {r.get('composite_score')}/100)<br>"
                f"Active Hazards: {r.get('alert_count', 0)}<br>"
                f"Temperature: {r.get('temp', 'N/A')}°C | Wind: {r.get('wind', 'N/A')} km/h<br>"
                f"Precipitation: {r.get('rain', 'N/A')} mm"
            )
            texts.append(txt)
        return texts

    # Normal locations (Cyan)
    if norm:
        fig.add_trace(go.Scattergeo(
            lon=[r["lon"] for r in norm],
            lat=[r["lat"] for r in norm],
            text=build_hover(norm),
            hoverinfo="text",
            name="Normal Status (Low Risk)",
            mode="markers",
            marker=dict(
                size=[max(8, r.get("composite_score", 15) * 0.25) for r in norm],
                color="#00f0ff",
                opacity=0.8,
                line=dict(width=1, color="#ffffff")
            )
        ))

    # Warning locations (Amber)
    if warn:
        fig.add_trace(go.Scattergeo(
            lon=[r["lon"] for r in warn],
            lat=[r["lat"] for r in warn],
            text=build_hover(warn),
            hoverinfo="text",
            name="Weather Warning (Moderate Risk)",
            mode="markers",
            marker=dict(
                size=[max(12, r.get("composite_score", 45) * 0.3) for r in warn],
                color="#fbbf24",
                opacity=0.9,
                line=dict(width=1.5, color="#fef08a")
            )
        ))

    # Critical locations (Red)
    if crit:
        fig.add_trace(go.Scattergeo(
            lon=[r["lon"] for r in crit],
            lat=[r["lat"] for r in crit],
            text=build_hover(crit),
            hoverinfo="text",
            name="Severe Atmospheric Alert (High Risk)",
            mode="markers",
            marker=dict(
                size=[max(16, r.get("composite_score", 75) * 0.35) for r in crit],
                color="#f87171",
                opacity=0.95,
                line=dict(width=2, color="#ffffff")
            )
        ))

    fig.update_geos(
        projection_type="natural earth",
        showland=True,
        landcolor="#0c1626",
        showocean=True,
        oceancolor="#040913",
        showlakes=True,
        lakecolor="#060e1d",
        showcountries=True,
        countrycolor="#1e293b",
        coastlinecolor="#334155",
        bgcolor="rgba(0,0,0,0)"
    )

    layout_args = {**PLOT_THEME}
    layout_args["margin"] = dict(l=0, r=0, t=55, b=0)
    layout_args["title"] = "<b>StormVision AI — Global Atmospheric Hazard & Risk Indicator Map</b><br><sup>Forecast-Derived Risk Map (Numerical Weather Prediction telemetry — not Doppler radar)</sup>"
    layout_args["legend"] = dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)

    fig.update_layout(**layout_args)

    return fig
