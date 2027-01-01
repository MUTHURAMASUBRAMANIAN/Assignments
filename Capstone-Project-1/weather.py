"""Real-time weather lookup for the shipment route via Open-Meteo (free, no API key).

- Geocoding:  https://geocoding-api.open-meteo.com/v1/search
- Forecast:   https://api.open-meteo.com/v1/forecast  (past 7 days + next 16 days, daily)

The model was trained on three weather inputs: temperature, rainfall_mm and a binary
storm_warning. Open-Meteo has no official "storm warning" field, so one is derived from
the daily forecast using standard meteorological thresholds (see STORM_* below).
"""

from datetime import date

import pandas as pd
import requests

# On corporate networks that inspect HTTPS, Python's bundled CA list rejects the proxy's
# certificate. `truststore` (pip install truststore) makes Python use the OS certificate
# store instead, which already trusts the corporate CA. Optional: skipped if not installed.
try:
    import truststore

    truststore.inject_into_ssl()
except ImportError:
    pass

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
TIMEOUT_S = 10

# WMO weather codes 95/96/99 = thunderstorm (with/without hail).
STORM_WEATHER_CODES = {95, 96, 99}
# Wind gusts >= 75 km/h ~ Beaufort 9 (strong/severe gale).
STORM_GUST_KMH = 75.0
# >= 64.5 mm/day is the IMD "heavy rainfall" threshold.
STORM_RAIN_MM = 64.5


class WeatherError(Exception):
    pass


def geocode(city: str) -> list[dict]:
    """Return up to 5 matching places: name, country, admin1, latitude, longitude."""
    try:
        resp = requests.get(
            GEOCODE_URL, params={"name": city, "count": 5, "language": "en", "format": "json"},
            timeout=TIMEOUT_S,
        )
        resp.raise_for_status()
    except requests.RequestException as exc:
        raise WeatherError(f"Could not reach the geocoding service: {exc}") from exc
    return resp.json().get("results", []) or []


def fetch_daily_forecast(latitude: float, longitude: float) -> pd.DataFrame:
    """Daily weather (past 7 days + next 16 days) with a derived storm_warning flag.

    Columns: date, temperature, rainfall_mm, wind_gusts_kmh, weather_code, storm_warning, storm_reason
    """
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "daily": "temperature_2m_mean,temperature_2m_max,precipitation_sum,"
                 "wind_gusts_10m_max,weather_code",
        "timezone": "auto",
        "past_days": 7,
        "forecast_days": 16,
    }
    try:
        resp = requests.get(FORECAST_URL, params=params, timeout=TIMEOUT_S)
        resp.raise_for_status()
    except requests.RequestException as exc:
        raise WeatherError(f"Could not reach the weather service: {exc}") from exc

    daily = resp.json().get("daily")
    if not daily or "time" not in daily:
        raise WeatherError("Weather service returned no daily data for this location.")

    df = pd.DataFrame(daily)
    temp = df["temperature_2m_mean"] if "temperature_2m_mean" in df else df["temperature_2m_max"]
    out = pd.DataFrame({
        "date": pd.to_datetime(df["time"]).dt.date,
        "temperature": temp.astype(float),
        "rainfall_mm": df["precipitation_sum"].fillna(0.0).astype(float),
        "wind_gusts_kmh": df["wind_gusts_10m_max"].fillna(0.0).astype(float),
        "weather_code": df["weather_code"].fillna(0).astype(int),
    })
    out[["storm_warning", "storm_reason"]] = out.apply(_storm_flag, axis=1, result_type="expand")
    return out.dropna(subset=["temperature"]).reset_index(drop=True)


def _storm_flag(row) -> tuple[int, str]:
    reasons = []
    if row["weather_code"] in STORM_WEATHER_CODES:
        reasons.append("thunderstorm forecast")
    if row["wind_gusts_kmh"] >= STORM_GUST_KMH:
        reasons.append(f"gusts {row['wind_gusts_kmh']:.0f} km/h")
    if row["rainfall_mm"] >= STORM_RAIN_MM:
        reasons.append(f"heavy rain {row['rainfall_mm']:.0f} mm")
    return (1 if reasons else 0), ", ".join(reasons)


def weather_for_date(forecast: pd.DataFrame, day: date) -> dict | None:
    """The forecast row for `day`, or None if it's outside the forecast window."""
    match = forecast[forecast["date"] == day]
    if match.empty:
        return None
    return match.iloc[0].to_dict()
