"""
WEATHER NEXUS AI — Live Date & Time Intelligence Service.
Provides real-time local wall-clock tracking across worldwide time zones,
robust datetime parsing and human-readable meteorological event timestamps.
Default timezone: Asia/Kolkata (IST), with dynamic regional adaptation.
"""
from typing import Dict, Any, Optional
from datetime import datetime
import zoneinfo
import pandas as pd


# Common timezone alias mappings
TIMEZONE_ALIASES: Dict[str, str] = {
    "ist": "Asia/Kolkata",
    "kolkata": "Asia/Kolkata",
    "india": "Asia/Kolkata",
    "asia/calcutta": "Asia/Kolkata",
    "utc": "UTC",
    "gmt": "Europe/London",
    "bst": "Europe/London",
    "cet": "Europe/Berlin",
    "cest": "Europe/Berlin",
    "est": "America/New_York",
    "edt": "America/New_York",
    "cst": "America/Chicago",
    "cdt": "America/Chicago",
    "mst": "America/Denver",
    "mdt": "America/Denver",
    "pst": "America/Los_Angeles",
    "pdt": "America/Los_Angeles",
    "jst": "Asia/Tokyo",
    "aest": "Australia/Sydney",
    "aedt": "Australia/Sydney",
    "sgt": "Asia/Singapore",
    "gst": "Asia/Dubai",
    "eet": "Africa/Cairo"
}


def resolve_timezone(tz_input: Optional[str] = "Asia/Kolkata") -> zoneinfo.ZoneInfo:
    """
    Safely resolves any timezone string, abbreviation or alias into a valid zoneinfo.ZoneInfo object.
    Defaults to 'Asia/Kolkata' (IST) if invalid or unspecified.
    """
    if not tz_input or str(tz_input).strip().lower() in ["", "none", "auto", "default"]:
        return zoneinfo.ZoneInfo("Asia/Kolkata")

    clean_str = str(tz_input).strip()
    lower_str = clean_str.lower()

    # Check alias dictionary
    if lower_str in TIMEZONE_ALIASES:
        return zoneinfo.ZoneInfo(TIMEZONE_ALIASES[lower_str])

    # Try direct IANA name lookup
    try:
        return zoneinfo.ZoneInfo(clean_str)
    except Exception:
        pass

    # Try case-insensitive matching in available zoneinfo keys
    try:
        available = zoneinfo.available_timezones()
        for tz in available:
            if tz.lower() == lower_str or lower_str in tz.lower():
                return zoneinfo.ZoneInfo(tz)
    except Exception:
        pass

    return zoneinfo.ZoneInfo("Asia/Kolkata")


def get_live_datetime(tz_input: Optional[str] = "Asia/Kolkata") -> Dict[str, Any]:
    """
    Computes current local time information for the specified timezone.
    Returns:
        dict containing 'current_date', 'current_time', 'day_of_week',
        'timezone_name', 'timezone_abbr', 'formatted_full', 'datetime_obj'.
    """
    tz = resolve_timezone(tz_input)
    now = datetime.now(tz)

    tz_abbr = now.strftime("%Z")
    # Clean fallback if abbr is numeric offset
    if not tz_abbr or tz_abbr.startswith(("+", "-")):
        tz_abbr = "IST" if tz.key == "Asia/Kolkata" else tz.key.split("/")[-1].replace("_", " ")

    d_str = now.strftime("%d %B %Y")
    t_str = now.strftime("%I:%M:%S %p")

    return {
        "datetime_obj": now,
        "day_of_week": now.strftime("%A"),
        "current_date": d_str,
        "date_str": d_str,
        "current_time": t_str,
        "time_str": t_str,
        "current_time_short": now.strftime("%I:%M %p"),
        "timezone_name": tz.key,
        "timezone": tz.key,
        "timezone_abbr": tz_abbr,
        "tz_abbr": tz_abbr,
        "formatted_full": f"{now.strftime('%A, %d %B %Y')} • {t_str} {tz_abbr}",
        "iso_timestamp": now.isoformat()
    }


def format_event_time(
    dt_val: Any,
    tz_input: Optional[str] = "Asia/Kolkata",
    show_seconds: bool = False
) -> str:
    """
    Formats a meteorological event timestamp into the official human-readable layout:
    e.g. '26 November 2026 – 02:30 PM IST'.
    Returns 'End time unavailable' or 'Time unavailable' when input is missing or invalid.
    """
    if dt_val is None or pd.isna(dt_val) or str(dt_val).strip() in ["", "None", "NaT"]:
        return "End time unavailable"

    tz = resolve_timezone(tz_input)

    try:
        # Convert pandas Timestamp or string to datetime
        if isinstance(dt_val, pd.Timestamp):
            dt = dt_val.to_pydatetime()
        elif isinstance(dt_val, str):
            dt = pd.to_datetime(dt_val).to_pydatetime()
        elif isinstance(dt_val, datetime):
            dt = dt_val
        else:
            return "End time unavailable"

        # Apply timezone if naive
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=tz)
        else:
            dt = dt.astimezone(tz)

        tz_abbr = dt.strftime("%Z")
        if not tz_abbr or tz_abbr.startswith(("+", "-")):
            tz_abbr = "IST" if tz.key == "Asia/Kolkata" else tz.key.split("/")[-1].replace("_", " ")

        time_fmt = "%I:%M:%S %p" if show_seconds else "%I:%M %p"
        return f"{dt.strftime('%d %B %Y')} – {dt.strftime(time_fmt)} {tz_abbr}"

    except Exception:
        return "End time unavailable"


def render_live_clock_html(
    tz_input: str = "Asia/Kolkata",
    location_name: str = "Bengaluru, India",
    last_update_str: str = "",
    last_prediction_str: str = "",
    timezone: Optional[str] = None,
    last_data_update: Optional[str] = None,
    last_prediction_time: Optional[str] = None,
    **kwargs
) -> str:
    """
    Renders an ultra-modern futuristic HUD live digital clock component.
    Executes in-browser JavaScript to update seconds and minutes seamlessly every 1,000 ms.
    """
    if timezone is not None:
        tz_input = timezone
    if last_data_update is not None:
        last_update_str = last_data_update
    if last_prediction_time is not None:
        last_prediction_str = last_prediction_time
    live_info = get_live_datetime(tz_input)
    tz_name = live_info["timezone_name"]
    tz_abbr = live_info["timezone_abbr"]
    cur_date = live_info["current_date"]
    cur_day = live_info["day_of_week"]
    cur_time = live_info["current_time"]

    update_disp = last_update_str.strip() or f"{cur_date} • {live_info['current_time_short']} {tz_abbr}"
    pred_disp = last_prediction_str.strip() or f"{cur_date} • {live_info['current_time_short']} {tz_abbr}"

    return f"""
    <div class="metric-card nexus-live-clock-container" style="margin-bottom: 20px; padding: 18px 24px; border: 1px solid rgba(34, 211, 238, 0.35); background: linear-gradient(135deg, rgba(15, 23, 42, 0.85) 0%, rgba(7, 11, 20, 0.95) 100%);">
        <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 16px;">
            <!-- Live Clock Display -->
            <div style="display: flex; align-items: center; gap: 18px;">
                <div style="background: rgba(34, 211, 238, 0.1); border: 1px solid rgba(34, 211, 238, 0.3); border-radius: 12px; padding: 10px 16px; text-align: center;">
                    <div id="nexus-live-day" style="font-size: 0.82rem; font-weight: 700; color: #22d3ee; text-transform: uppercase; letter-spacing: 0.08em;">{cur_day}</div>
                    <div id="nexus-live-date" style="font-size: 0.95rem; font-weight: 600; color: #f8fafc; white-space: nowrap;">{cur_date}</div>
                </div>
                <div>
                    <div style="display: flex; align-items: baseline; gap: 8px;">
                        <span id="nexus-live-time" style="font-family: 'JetBrains Mono', Consolas, monospace; font-size: 2.2rem; font-weight: 800; color: #f8fafc; letter-spacing: 0.02em;">{cur_time}</span>
                        <span style="font-size: 0.95rem; font-weight: 700; color: #22d3ee;">{tz_abbr}</span>
                    </div>
                    <div style="font-size: 0.8rem; color: #94a3b8; margin-top: 2px;">
                        📍 <strong>{location_name}</strong> &nbsp;•&nbsp; Timezone: <code>{tz_name}</code>
                    </div>
                </div>
            </div>

            <!-- Telemetry & Prediction Synchronization Timestamps -->
            <div style="display: flex; gap: 24px; flex-wrap: wrap;">
                <div style="border-left: 2px solid rgba(52, 211, 153, 0.5); padding-left: 12px;">
                    <div style="font-size: 0.72rem; font-weight: 700; color: #34d399; text-transform: uppercase; letter-spacing: 0.05em;">📡 Weather Telemetry Update</div>
                    <div style="font-size: 0.88rem; font-weight: 600; color: #e2e8f0; margin-top: 2px;">{update_disp}</div>
                    <div style="font-size: 0.72rem; color: #64748b;">Live Observation Stream</div>
                </div>
                <div style="border-left: 2px solid rgba(168, 85, 247, 0.5); padding-left: 12px;">
                    <div style="font-size: 0.72rem; font-weight: 700; color: #a855f7; text-transform: uppercase; letter-spacing: 0.05em;">🤖 AI Prediction Generation</div>
                    <div style="font-size: 0.88rem; font-weight: 600; color: #e2e8f0; margin-top: 2px;">{pred_disp}</div>
                    <div style="font-size: 0.72rem; color: #64748b;">Latest Model Run</div>
                </div>
            </div>
        </div>
    </div>

    <!-- Client-Side Auto-Updating JavaScript Clock -->
    <script>
    (function() {{
        try {{
            const targetTz = "{tz_name}";
            function updateClock() {{
                const now = new Date();
                const options = {{
                    timeZone: targetTz,
                    hour: '2-digit',
                    minute: '2-digit',
                    second: '2-digit',
                    hour12: true
                }};
                const timeElem = document.getElementById("nexus-live-time");
                if (timeElem) {{
                    timeElem.innerText = now.toLocaleTimeString('en-US', options);
                }}
            }}
            setInterval(updateClock, 1000);
        }} catch (e) {{
            console.error("Live clock init error:", e);
        }}
    }})();
    </script>
    """
