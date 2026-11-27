"""
What-If Weather Simulator Engine.
Simulates hypothetical atmospheric conditions, computes biological & structural indices
(Heat Index, Wind Chill, Severe Threat Index, Wildfire Risk, Outdoor Feasibility),
and generates multi-scenario comparative visualizations.
All outputs are strictly labeled as synthetic simulations.
"""
from typing import Dict, List, Any, Optional
import math
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from config import PLOT_THEME, ALERT_THRESHOLDS


def _safe_float(
    val: Any,
    default: float = 0.0,
    min_val: Optional[float] = None,
    max_val: Optional[float] = None
) -> float:
    """
    Safely casts any input value to float with optional boundary clamping and fallback.
    Handles None, NaN, inf, invalid strings, and unusual data types gracefully.
    """
    if val is None:
        f_val = default
    else:
        try:
            if isinstance(val, (int, float, np.number)):
                if np.isnan(val) or np.isinf(val):
                    f_val = default
                else:
                    f_val = float(val)
            else:
                s_val = str(val).strip()
                parsed = float(s_val)
                if math.isnan(parsed) or math.isinf(parsed):
                    f_val = default
                else:
                    f_val = parsed
        except (ValueError, TypeError):
            f_val = default

    if min_val is not None:
        f_val = max(min_val, f_val)
    if max_val is not None:
        f_val = min(max_val, f_val)

    return f_val


def compute_heat_index(temp_c: float, humidity_pct: float) -> float:
    """
    Computes apparent temperature / Heat Index using Rothfusz regression
    adapted for Celsius (applies when T >= 21.0°C and RH >= 20%).
    """
    t = _safe_float(temp_c, default=20.0)
    r = _safe_float(humidity_pct, default=50.0, min_val=0.0, max_val=100.0)

    if t < 20.0 or r < 20.0:
        return round(t, 1)

    # Convert Celsius to Fahrenheit for standard NOAA polynomial
    T = (t * 9.0 / 5.0) + 32.0
    R = r

    # Simple formula first
    hi = 0.5 * (T + 61.0 + ((T - 68.0) * 1.2) + (R * 0.094))
    if hi >= 80.0:
        # Full Rothfusz polynomial
        hi = (-42.379 + 2.04901523 * T + 10.14333127 * R
              - 0.22475541 * T * R - 0.00683783 * (T ** 2)
              - 0.05481717 * (R ** 2) + 0.00122874 * (T ** 2) * R
              + 0.00085282 * T * (R ** 2) - 0.00000199 * (T ** 2) * (R ** 2))

    # Convert back to Celsius
    hi_c = (hi - 32.0) * 5.0 / 9.0
    return round(float(hi_c), 1)


def compute_wind_chill(temp_c: float, wind_kmh: float) -> float:
    """
    Computes Wind Chill Temperature index (Environment Canada / NOAA formula)
    Valid when T <= 10.0°C and Wind >= 4.8 km/h.
    """
    t = _safe_float(temp_c, default=10.0)
    v = _safe_float(wind_kmh, default=0.0, min_val=0.0)

    if t > 10.0 or v < 4.8:
        return round(t, 1)

    wc = 13.12 + 0.6215 * t - 11.37 * (v ** 0.16) + 0.3965 * t * (v ** 0.16)
    return round(float(wc), 1)


def compute_severe_threat_index(temp_c: float, rain_mm: float, wind_kmh: float, humidity_pct: float) -> float:
    """
    Synthesizes a 0-100 composite Severe Weather Threat Index (SWTI)
    integrating thermal energy, kinematic wind shear, and moisture precipitable water.
    """
    t = _safe_float(temp_c, default=20.0)
    r = _safe_float(rain_mm, default=0.0, min_val=0.0)
    w = _safe_float(wind_kmh, default=0.0, min_val=0.0)
    h = _safe_float(humidity_pct, default=50.0, min_val=0.0, max_val=100.0)

    score = 0.0

    # Wind contribution (up to 40 pts)
    if w > 20.0:
        score += min(40.0, (w - 20.0) * 0.7)

    # Precipitation contribution (up to 35 pts)
    if r > 0.0:
        score += min(35.0, r * 1.2)

    # Thermal extremity contribution (up to 25 pts)
    if t > 32.0:
        score += min(25.0, (t - 32.0) * 2.5)
    elif t < 5.0:
        score += min(25.0, (5.0 - t) * 2.0)

    # Moisture saturation amplifier
    if h > 80.0 and r > 5.0:
        score *= 1.15

    return round(float(min(100.0, max(0.0, score))), 1)


def compute_outdoor_event_feasibility(temp_c: float, rain_mm: float, wind_kmh: float, humidity_pct: float) -> float:
    """
    Calculates outdoor activity/event viability score (0 - 100, where 100 is pristine weather).
    """
    t = _safe_float(temp_c, default=20.0)
    r = _safe_float(rain_mm, default=0.0, min_val=0.0)
    w = _safe_float(wind_kmh, default=0.0, min_val=0.0)
    h = _safe_float(humidity_pct, default=50.0, min_val=0.0, max_val=100.0)

    score = 100.0

    # Rain deductions
    if r > 0.5:
        score -= min(55.0, r * 4.5)

    # Wind deductions
    if w > 20.0:
        score -= min(35.0, (w - 20.0) * 1.1)

    # Thermal discomfort deductions
    hi = compute_heat_index(t, h)
    if hi > 28.0:
        score -= min(40.0, (hi - 28.0) * 3.0)
    elif t < 12.0:
        score -= min(35.0, (12.0 - t) * 3.0)

    return round(float(max(0.0, score)), 1)


def compute_wildfire_risk_index(temp_c: float, rain_mm: float, wind_kmh: float, humidity_pct: float) -> float:
    """
    Computes atmospheric wildfire ignition & spread danger index (0 - 100).
    High temperatures + low humidity + strong winds accelerate fire propagation.
    """
    t = _safe_float(temp_c, default=20.0)
    r = _safe_float(rain_mm, default=0.0, min_val=0.0)
    w = _safe_float(wind_kmh, default=0.0, min_val=0.0)
    h = _safe_float(humidity_pct, default=50.0, min_val=0.0, max_val=100.0)

    if r > 3.0:
        return 5.0  # Precipitation dampens fuel bed

    score = 10.0
    if t > 25.0:
        score += (t - 25.0) * 2.5
    if h < 45.0:
        score += (45.0 - h) * 1.2
    if w > 15.0:
        score += (w - 15.0) * 0.9

    return round(float(min(100.0, max(0.0, score))), 1)


def simulate_weather_scenario(
    name: str = "Custom Simulation",
    temp_c: float = 24.0,
    rain_mm: float = 0.0,
    wind_kmh: float = 14.0,
    humidity_pct: float = 60.0,
    custom_thresholds: Optional[Dict[str, float]] = None
) -> Dict[str, Any]:
    """
    Simulates complete atmospheric indices, impacts, and threshold alerts for a given hypothetical state.
    Returns a comprehensive simulation result dictionary containing all required metrics and breach calculations.
    """
    scenario_name = str(name).strip() if name is not None and str(name).strip() else "Hypothetical Scenario"
    t = _safe_float(temp_c, default=24.0)
    r = _safe_float(rain_mm, default=0.0, min_val=0.0)
    w = _safe_float(wind_kmh, default=0.0, min_val=0.0)
    h = _safe_float(humidity_pct, default=50.0, min_val=0.0, max_val=100.0)

    hi = compute_heat_index(t, h)
    wc = compute_wind_chill(t, w)
    swti = compute_severe_threat_index(t, r, w, h)
    feasibility = compute_outdoor_event_feasibility(t, r, w, h)
    wildfire = compute_wildfire_risk_index(t, r, w, h)

    # Standard default thresholds from config
    def_high_temp = 35.0
    def_low_temp = 5.0
    def_heavy_rain = 20.0
    def_strong_wind = 40.0

    if isinstance(ALERT_THRESHOLDS, dict):
        def_high_temp = _safe_float(ALERT_THRESHOLDS.get("high_temperature", {}).get("default", 35.0), default=35.0)
        def_low_temp = _safe_float(ALERT_THRESHOLDS.get("low_temperature", {}).get("default", 5.0), default=5.0)
        def_heavy_rain = _safe_float(ALERT_THRESHOLDS.get("heavy_rainfall", {}).get("default", 20.0), default=20.0)
        def_strong_wind = _safe_float(ALERT_THRESHOLDS.get("strong_wind", {}).get("default", 40.0), default=40.0)

    th_in = custom_thresholds if isinstance(custom_thresholds, dict) else {}

    # Extract thresholds with alias support and safe numeric fallback
    th_high_temp = _safe_float(
        th_in.get("high_temp", th_in.get("high_temperature", def_high_temp)),
        default=def_high_temp
    )
    th_low_temp = _safe_float(
        th_in.get("low_temp", th_in.get("low_temperature", def_low_temp)),
        default=def_low_temp
    )
    th_heavy_rain = _safe_float(
        th_in.get("heavy_rain", th_in.get("heavy_rainfall", def_heavy_rain)),
        default=def_heavy_rain,
        min_val=0.0
    )
    th_strong_wind = _safe_float(
        th_in.get("strong_wind", th_in.get("gale_wind", def_strong_wind)),
        default=def_strong_wind,
        min_val=0.0
    )

    breaches: List[str] = []

    # 1. Temperature Threshold Checks (High Heat & Cold Freeze)
    if t >= th_high_temp:
        breaches.append(f"Temperature {t:.1f}°C breaches High Heat Threshold ({th_high_temp:.1f}°C)")
    if t <= th_low_temp:
        breaches.append(f"Temperature {t:.1f}°C breaches Cold Freeze Threshold ({th_low_temp:.1f}°C)")

    # 2. Precipitation Threshold Check
    if r >= th_heavy_rain:
        breaches.append(f"Precipitation {r:.1f} mm breaches Heavy Rain Threshold ({th_heavy_rain:.1f} mm)")

    # 3. Wind Velocity Threshold Check
    if w >= th_strong_wind:
        breaches.append(f"Wind Velocity {w:.1f} km/h breaches Gale Threshold ({th_strong_wind:.1f} km/h)")

    # 4. Optional Humidity Threshold Checks (when provided in thresholds)
    if "high_humidity" in th_in and th_in["high_humidity"] is not None:
        th_high_hum = _safe_float(th_in["high_humidity"], default=85.0, min_val=0.0, max_val=100.0)
        if h >= th_high_hum:
            breaches.append(f"Relative Humidity {h:.1f}% breaches High Humidity Threshold ({th_high_hum:.1f}%)")
    elif "humidity" in th_in and th_in["humidity"] is not None:
        th_hum = _safe_float(th_in["humidity"], default=85.0, min_val=0.0, max_val=100.0)
        if h >= th_hum:
            breaches.append(f"Relative Humidity {h:.1f}% breaches Humidity Threshold ({th_hum:.1f}%)")

    if "low_humidity" in th_in and th_in["low_humidity"] is not None:
        th_low_hum = _safe_float(th_in["low_humidity"], default=20.0, min_val=0.0, max_val=100.0)
        if h <= th_low_hum:
            breaches.append(f"Relative Humidity {h:.1f}% breaches Low Humidity Threshold ({th_low_hum:.1f}%)")

    risk_category = "CRITICAL" if swti >= 65.0 else "WARNING" if swti >= 35.0 else "NORMAL"

    active_thresholds = {
        "high_temp": th_high_temp,
        "low_temp": th_low_temp,
        "heavy_rain": th_heavy_rain,
        "strong_wind": th_strong_wind
    }
    if "high_humidity" in th_in:
        active_thresholds["high_humidity"] = _safe_float(th_in["high_humidity"], default=85.0)
    if "low_humidity" in th_in:
        active_thresholds["low_humidity"] = _safe_float(th_in["low_humidity"], default=20.0)

    return {
        "scenario_name": scenario_name,
        "is_simulation": True,
        "temperature": round(t, 1),
        "rain": round(r, 1),
        "wind_speed": round(w, 1),
        "humidity": round(h, 1),
        "heat_index": hi,
        "wind_chill": wc,
        "threat_index": swti,
        "event_feasibility": feasibility,
        "wildfire_risk": wildfire,
        "risk_category": risk_category,
        "breaches": breaches,               # Primary key accessed by UI: sim_results['breaches']
        "threshold_breaches": breaches,     # Also available: sim_results['threshold_breaches']
        "breach_count": len(breaches),      # Integer count of active breaches
        "has_breaches": len(breaches) > 0,  # Boolean convenience flag
        "active_thresholds": active_thresholds,
        "label": "SIMULATED HYPOTHETICAL PROJECTION"
    }


def plot_scenario_radar_chart(scenarios: Optional[List[Dict[str, Any]]] = None) -> go.Figure:
    """
    Renders multi-scenario spider/radar chart comparing simulated indices.
    Safely handles empty datasets or malformed input dictionaries.
    """
    fig = go.Figure()

    categories = [
        "Severe Threat Index",
        "Heat Stress (Heat Index)",
        "Wind Intensity",
        "Precipitation Intensity",
        "Wildfire Danger",
        "Outdoor Feasibility"
    ]

    colors = ["#38bdf8", "#f43f5e", "#f59e0b", "#a855f7", "#10b981"]

    if not scenarios:
        fig.update_layout(
            **PLOT_THEME,
            polar=dict(
                radialaxis=dict(visible=True, range=[0, 100], color="#64748b", gridcolor="#1e293b"),
                angularaxis=dict(color="#f8fafc", gridcolor="#1e293b")
            ),
            title="<b>What-If Simulator: Multi-Scenario Comparative Radar</b><br><sup>Synthetic Projections — Hypothetical Simulation</sup>"
        )
        return fig

    for idx, sc in enumerate(scenarios):
        if not isinstance(sc, dict):
            continue

        hi = _safe_float(sc.get("heat_index"), default=20.0)
        w = _safe_float(sc.get("wind_speed"), default=0.0, min_val=0.0)
        r = _safe_float(sc.get("rain"), default=0.0, min_val=0.0)
        threat = _safe_float(sc.get("threat_index"), default=0.0, min_val=0.0, max_val=100.0)
        wildfire = _safe_float(sc.get("wildfire_risk"), default=0.0, min_val=0.0, max_val=100.0)
        feas = _safe_float(sc.get("event_feasibility"), default=100.0, min_val=0.0, max_val=100.0)
        s_name = str(sc.get("scenario_name", f"Scenario {idx + 1}")).strip() or f"Scenario {idx + 1}"

        # Scale values to normalized 0-100 for radar presentation
        t_heat_norm = min(100.0, max(0.0, (hi - 15.0) * 2.8))
        w_norm = min(100.0, w * 1.2)
        r_norm = min(100.0, r * 2.0)

        values = [
            threat,
            t_heat_norm,
            w_norm,
            r_norm,
            wildfire,
            feas
        ]
        # Close radar loop
        values.append(values[0])
        radar_cats = categories + [categories[0]]

        c = colors[idx % len(colors)]
        fig.add_trace(go.Scatterpolar(
            r=values,
            theta=radar_cats,
            fill="toself",
            name=f"⚡ {s_name}",
            line=dict(color=c, width=2),
            opacity=0.65
        ))

    fig.update_layout(
        **PLOT_THEME,
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 100], color="#64748b", gridcolor="#1e293b"),
            angularaxis=dict(color="#f8fafc", gridcolor="#1e293b")
        ),
        title="<b>What-If Simulator: Multi-Scenario Comparative Radar</b><br><sup>Synthetic Projections — Hypothetical Simulation</sup>",
        legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="right", x=1)
    )

    return fig
