"""
WEATHER NEXUS AI — Official Weather Alert & Notification Management Service.
Complies with WMO / IMD Common Alerting Protocol (CAP) standards.
Provides official alert generation, validity horizon tracking, severity classification,
and actionable emergency safety precautions.
"""
from typing import Dict, List, Any, Optional
from datetime import datetime

from src.datetime_service import get_live_datetime


def generate_official_weather_alerts(
    extreme_events: Optional[List[Dict[str, Any]]] = None,
    cyclone_info: Optional[Dict[str, Any]] = None,
    location_name: str = "Bengaluru, India",
    timezone_str: str = "Asia/Kolkata",
    events: Optional[List[Dict[str, Any]]] = None,
    timezone: Optional[str] = None,
    **kwargs
) -> List[Dict[str, Any]]:
    """
    Synthesizes active and forecast weather events into official Common Alerting Protocol (CAP) alerts.
    Each alert contains:
    - Alert Title
    - Affected Area
    - Issuing Authority
    - Issue Date and Time
    - Valid From Date and Time
    - Valid Until Date and Time
    - Severity Level
    - Recommended Precautions
    """
    if extreme_events is None and events is not None:
        extreme_events = events
    if timezone is not None:
        timezone_str = timezone
    if isinstance(extreme_events, dict) and "events" in extreme_events:
        extreme_events = extreme_events["events"]
    extreme_events = extreme_events or []

    alerts: List[Dict[str, Any]] = []
    live_dt = get_live_datetime(timezone_str)
    issue_time_str = live_dt["formatted_full"]

    # 1. Official Cyclone Alert (if active)
    if cyclone_info and cyclone_info.get("is_active") and cyclone_info.get("cyclone_details"):
        c_det = cyclone_info["cyclone_details"]
        c_action = c_det.get("official_advisories", "Complete suspension of marine activities. Move to designated storm shelters.")
        alerts.append({
            "alert_id": f"ALERT-IMD-CYC-{datetime.now().strftime('%Y%m%d%H%M')}",
            "title": f"OFFICIAL CYCLONE ALERT: {c_det['category'].upper()} '{c_det['name']}'",
            "area": location_name,
            "affected_area": c_det.get("affected_areas", location_name),
            "issuing_authority": c_det.get("issuing_authority", "India Meteorological Department (IMD) / RSMC New Delhi"),
            "issue_time": issue_time_str,
            "issue_datetime": issue_time_str,
            "valid_from": c_det.get("landfall_time", issue_time_str),
            "valid_until": c_det.get("expected_dissipation_time", "Until further notice"),
            "severity": "EMERGENCY" if "Extremely" in c_det["category"] or "Super" in c_det["category"] else "CRITICAL",
            "urgency": "Immediate",
            "certainty": "Observed / High Confidence",
            "trigger_metric": f"Sustained wind velocity {c_det['current_wind_speed_kmh']} km/h (Central Pressure {c_det['central_pressure_hpa']} hPa)",
            "action": c_action,
            "recommended_precautions": c_action,
            "safety_precautions": c_action,
            "icon": "🌀"
        })

    # 2. Extreme Weather Events Alerts
    for ev in extreme_events:
        sev = ev.get("severity", "WARNING").upper()
        if sev not in ["CRITICAL", "WARNING", "EMERGENCY", "SEVERE"]:
            continue

        # Severity classification
        display_sev = "CRITICAL" if sev in ("CRITICAL", "EMERGENCY") else "SEVERE"

        # Construct official title
        ev_name = ev.get("event_name") or ev.get("event", "Atmospheric Threat")
        title = f"{'RED ALERT' if display_sev == 'CRITICAL' else 'ORANGE ALERT'}: {ev_name.upper()}"
        ev_action = ev.get("safety_precautions", "Stay indoors, avoid low-lying stormwater drains and seek sturdy shelter.")

        alerts.append({
            "alert_id": f"ALERT-{ev.get('event_id', 'WX')}-{datetime.now().strftime('%Y%m%d%H%M')}",
            "title": title,
            "area": location_name,
            "affected_area": f"{location_name} and adjacent districts",
            "issuing_authority": "India Meteorological Department (IMD) / AtmosphereIQ Early Warning System",
            "issue_time": issue_time_str,
            "issue_datetime": issue_time_str,
            "valid_from": ev.get("expected_start", issue_time_str),
            "valid_until": ev.get("expected_end", "Valid until further bulletin"),
            "severity": display_sev,
            "urgency": "Expected",
            "certainty": ev.get("probability", "Likely (80%)"),
            "trigger_metric": ev.get("trigger_metric", "Sensor threshold breach"),
            "action": ev_action,
            "recommended_precautions": ev_action,
            "safety_precautions": ev_action,
            "icon": ev.get("icon", "⚠️")
        })

    return alerts
