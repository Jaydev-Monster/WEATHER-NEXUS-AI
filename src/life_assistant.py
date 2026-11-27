"""
Weather Life Assistant Engine.
Generates explainable, context-aware lifestyle recommendations based on real forecast data:
outdoor running/sports windows, rain-aware commute windows, umbrella guidance, clothing layering,
and thermal comfort advisories. All recommendations include meteorological explanations.
"""
from typing import Dict, Any, Optional
from datetime import datetime
import pandas as pd


def generate_activity_recommendations(
    current: Optional[Dict[str, Any]],
    hourly_df: Optional[pd.DataFrame] = None,
    daily_df: Optional[pd.DataFrame] = None
) -> Dict[str, Any]:
    """
    Synthesizes meteorological forecast telemetry into explainable lifestyle recommendations.
    """
    current = current or {}
    cur_temp = current.get("temperature", 22.0)
    cur_feels = current.get("feels_like", cur_temp)
    cur_rain = current.get("precipitation", 0.0)
    cur_wind = current.get("wind_speed", 10.0)
    cur_humidity = current.get("humidity", 60.0)
    cur_code = current.get("weather_code", 1)

    recommendations = []

    # -------------------------------------------------------------------------
    # 1. Outdoor Sports & Running Windows
    # -------------------------------------------------------------------------
    # Analyze hourly forecast for best sports hours
    best_hours = []
    if hourly_df is not None and not hourly_df.empty:
        h_slice = hourly_df.head(24).copy()
        for _, h_row in h_slice.iterrows():
            t = float(h_row.get("temperature", cur_temp))
            p_prob = float(h_row.get("precip_probability", 0))
            w = float(h_row.get("wind_speed", 10))
            time_dt = pd.to_datetime(h_row["time"])

            # Ideal window: 14°C to 23°C, rain chance < 25%, wind < 22 km/h
            if 14.0 <= t <= 23.0 and p_prob < 25.0 and w < 22.0:
                best_hours.append(time_dt.strftime("%H:%M"))

    run_status = "OPTIMAL" if best_hours or (14.0 <= cur_temp <= 24.0 and cur_rain == 0 and cur_wind < 20) else "CAUTION"
    if cur_rain > 2.0 or cur_wind > 35.0 or cur_temp > 33.0 or cur_temp < 6.0:
        run_status = "UNFAVORABLE"

    if run_status == "OPTIMAL":
        hours_str = f" Prime periods: {', '.join(best_hours[:4])}." if best_hours else ""
        run_reason = f"Current ambient temperature ({cur_temp:.1f}°C) is in the ideal human thermoregulation zone (14-23°C) with low wind ({cur_wind:.1f} km/h) and dry conditions.{hours_str}"
        run_action = "Excellent conditions for outdoor jogging, cycling, or tennis."
    elif run_status == "CAUTION":
        run_reason = f"Temperature ({cur_temp:.1f}°C) or wind ({cur_wind:.1f} km/h) deviates slightly from optimal comfort, or light rain probability is elevated."
        run_action = "Outdoor exercise feasible with proper warm-up and hydration. Choose shaded routes if hot."
    else:
        run_reason = f"Inclement atmospheric conditions: Rain ({cur_rain:.1f} mm), strong gusts ({cur_wind:.1f} km/h), or thermal extremes ({cur_temp:.1f}°C)."
        run_action = "Consider indoor treadmill, gym, or postpone vigorous outdoor training."

    recommendations.append({
        "category": "Outdoor Sports & Running",
        "icon": "🏃",
        "status": run_status,
        "action": run_action,
        "reasoning": run_reason
    })

    # -------------------------------------------------------------------------
    # 2. Rain-Aware Commute Windows
    # -------------------------------------------------------------------------
    commute_rain_prob = 0
    max_day_rain = cur_rain
    if daily_df is not None and not daily_df.empty:
        commute_rain_prob = float(daily_df.iloc[0].get("precip_probability", 0))
        max_day_rain = float(daily_df.iloc[0].get("precipitation", cur_rain))

    if max_day_rain >= 15.0 or commute_rain_prob >= 70:
        commute_status = "HIGH IMPACT"
        commute_action = "Expect waterlogging, slowed highway transit, and prolonged traffic signal cycles. Allocate 20-30 minutes extra travel buffer."
        commute_reason = f"Expected daily precipitation of {max_day_rain:.1f} mm with a {commute_rain_prob:.0f}% rain probability during peak transit hours."
    elif max_day_rain >= 3.0 or commute_rain_prob >= 40:
        commute_status = "MODERATE IMPACT"
        commute_action = "Wet pavement and slick road surfaces. Maintain increased following distance and check transit routes."
        commute_reason = f"Elevated rain probability of {commute_rain_prob:.0f}% ({max_day_rain:.1f} mm precipitation expected)."
    else:
        commute_status = "SMOOTH"
        commute_action = "Clear roadway conditions. Standard commute schedules are favorable."
        commute_reason = f"Minimal rain probability ({commute_rain_prob:.0f}%) and good visibility conditions."

    recommendations.append({
        "category": "Commute & Travel Advisory",
        "icon": "🚗",
        "status": commute_status,
        "action": commute_action,
        "reasoning": commute_reason
    })

    # -------------------------------------------------------------------------
    # 3. Umbrella & Precipitation Gear
    # -------------------------------------------------------------------------
    need_umbrella = commute_rain_prob >= 40.0 or cur_rain > 0.1 or max_day_rain > 1.0
    if need_umbrella:
        umb_status = "BRING UMBRELLA"
        umb_action = "Carry a compact umbrella or keep waterproof rainwear in your vehicle."
        umb_reason = f"Precipitation probability is {commute_rain_prob:.0f}% with forecast accumulation of {max_day_rain:.1f} mm."
    else:
        umb_status = "NOT REQUIRED"
        umb_action = "No rain protection gear needed today."
        umb_reason = f"Precipitation probability is very low ({commute_rain_prob:.0f}%), sunny or partly cloudy skies prevailing."

    recommendations.append({
        "category": "Umbrella & Rain Gear",
        "icon": "☂️",
        "status": umb_status,
        "action": umb_action,
        "reasoning": umb_reason
    })

    # -------------------------------------------------------------------------
    # 4. Clothing & Layering Advisory
    # -------------------------------------------------------------------------
    if cur_feels >= 28.0:
        cloth_status = "LIGHT & BREATHABLE"
        cloth_action = "Wear loose-fitting, breathable cotton or linen fabrics, sunglasses, and sun hat."
        cloth_reason = f"Feels-like temperature is {cur_feels:.1f}°C with relative humidity at {cur_humidity:.0f}%, causing higher perceived heat."
    elif cur_feels >= 19.0:
        cloth_status = "COMFORTABLE CASUAL"
        cloth_action = "Standard short-sleeve shirt or light casual clothing."
        cloth_reason = f"Feels-like temperature is a pleasant {cur_feels:.1f}°C."
    elif cur_feels >= 13.0:
        cloth_status = "LIGHT LAYERING"
        cloth_action = "Wear a light jacket, cardigan, or hoodie, especially for early morning and evening hours."
        cloth_reason = f"Ambient feels-like temperature ({cur_feels:.1f}°C) brings a slight chill."
    elif cur_feels >= 5.0:
        cloth_status = "WARM JACKET"
        cloth_action = "Heavy sweater, insulated jacket, and long trousers recommended."
        cloth_reason = f"Chilly conditions ({cur_feels:.1f}°C feels-like) with convective wind cooling."
    else:
        cloth_status = "HEAVY THERMAL INSULATION"
        cloth_action = "Multi-layer thermal undergarments, winter down coat, gloves, and warm beanie."
        cloth_reason = f"Freezing temperatures ({cur_feels:.1f}°C feels-like) pose hypothermia discomfort."

    recommendations.append({
        "category": "Clothing & Layering Advice",
        "icon": "🧥",
        "status": cloth_status,
        "action": cloth_action,
        "reasoning": cloth_reason
    })

    # -------------------------------------------------------------------------
    # 5. Sun & UV Protection
    # -------------------------------------------------------------------------
    if cur_temp >= 28.0 and cur_code in [0, 1]:
        sun_status = "HIGH UV EXPOSURE"
        sun_action = "Apply SPF 30+ sunscreen, seek shade between 11:00 AM and 3:00 PM, and drink plenty of water."
        sun_reason = "Clear skies and high solar irradiance elevate ultraviolet exposure risks."
    else:
        sun_status = "MODERATE / LOW UV"
        sun_action = "Standard sun protection for extended outdoor exposure."
        sun_reason = "Overcast, cloudy skies or moderate solar angles mitigate intense ultraviolet radiation."

    recommendations.append({
        "category": "UV & Solar Exposure",
        "icon": "🧴",
        "status": sun_status,
        "action": sun_action,
        "reasoning": sun_reason
    })

    return {
        "recommendations": recommendations,
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "disclaimer": "Advisory Notice: These recommendations are heuristic lifestyle guidance derived from numerical weather predictions. They do not constitute guaranteed safety directives or emergency instructions."
    }
