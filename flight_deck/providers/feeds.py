"""Keyless data adapters: the weather now, hour by hour, and at sea.

Each lane's ``data`` dict uses metric units and plain keys; the script stage
converts units for the audience. Every adapter rounds coordinates to 4
decimals in its URLs so recorded fixtures stay stable.
"""
from __future__ import annotations

import math
import urllib.parse
from datetime import datetime, timezone

from ..contracts import Lane, Location
from ..geo import haversine_km
from . import base
from .base import Provider, register, unavailable

# ---------------------------------------------------------------------------
# shared helpers
# ---------------------------------------------------------------------------
WMO_CODES = {
    0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast",
    45: "fog", 48: "freezing fog", 51: "light drizzle", 53: "drizzle", 55: "heavy drizzle",
    56: "light freezing drizzle", 57: "freezing drizzle", 61: "light rain", 63: "rain",
    65: "heavy rain", 66: "light freezing rain", 67: "freezing rain", 71: "light snow",
    73: "snow", 75: "heavy snow", 77: "snow grains", 80: "light showers", 81: "showers",
    82: "heavy showers", 85: "light snow showers", 86: "snow showers", 95: "thunderstorm",
    96: "thunderstorm with hail", 99: "thunderstorm with heavy hail",
}


#: Weather in an airport report, the most important first (its codes run together: "-SHRA").
_METAR = (("TS", "thunderstorm"), ("SHSN", "snow showers"), ("SN", "snow"), ("SG", "snow grains"), ("PL", "ice pellets"),
          ("FZRA", "freezing rain"), ("FZDZ", "freezing drizzle"), ("SH", "showers"), ("RA", "rain"), ("DZ", "drizzle"),
          ("FG", "fog"), ("BR", "mist"), ("FU", "smoke"), ("DU", "dust"), ("SA", "blowing sand"), ("HZ", "haze"))


def metar_condition(said: str) -> str:
    """The weather of an airport report in the words of WMO_CODES: "-RA BR" is light rain."""
    here = [code for code in (said or "").upper().split() if not code.startswith("VC")]      # VC: only in the vicinity
    for code, words in _METAR:
        for group in here:
            if code in group:
                falls = words not in ("thunderstorm", "fog", "mist", "smoke", "dust", "blowing sand", "haze")
                return ("light " if group[0] == "-" else "heavy " if group[0] == "+" else "") * falls + words
    return "no weather reported"


def rain_falls(condition: str) -> bool:
    """True when it rains in a weather condition of WMO_CODES. Snow showers are snow."""
    said = (condition or "").lower()
    return "snow" not in said and any(word in said for word in ("rain", "drizzle", "shower", "thunder"))


def _r4(x: float) -> str:
    return f"{round(x, 4):.4f}".rstrip("0").rstrip(".")


def _q(params: dict) -> str:
    return urllib.parse.urlencode(params, safe=",")


def _iso_to_unix(text: str | None) -> float | None:
    if not text:
        return None
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def _num(v):
    return None if v is None else (round(v, 1) if isinstance(v, float) else v)


def relative_humidity(temp_c: float, dewpoint_c: float) -> int:
    """Magnus formula, good to about 1% in normal weather."""
    a, b = 17.625, 243.04
    rh = 100 * math.exp(a * dewpoint_c / (b + dewpoint_c) - a * temp_c / (b + temp_c))
    return int(round(max(0.0, min(100.0, rh))))


# ---------------------------------------------------------------------------
# weather
# ---------------------------------------------------------------------------
@register
class OpenMeteoWeather(Provider):
    id = "open_meteo"
    lane = "weather"
    hosts = ("api.open-meteo.com",)
    credit = "Weather: Open-Meteo.com (CC BY 4.0)"
    max_age_s = 3 * 3600

    FIELDS = ("temperature_2m,relative_humidity_2m,apparent_temperature,is_day,precipitation,"
              "weather_code,cloud_cover,wind_speed_10m,wind_direction_10m,wind_gusts_10m,snow_depth")

    def url(self, loc: Location) -> str:
        return "https://api.open-meteo.com/v1/forecast?" + _q({
            "latitude": _r4(loc["lat"]), "longitude": _r4(loc["lon"]), "current": self.FIELDS,
            "timezone": "GMT", "timeformat": "unixtime"})

    def fetch(self, loc: Location) -> Lane:
        c = (self.get_json(self.url(loc)) or {}).get("current") or {}
        if c.get("temperature_2m") is None:
            return unavailable(self.lane, self.id, "no current weather in the response")
        code = c.get("weather_code")
        data = {
            "temp_c": _num(c.get("temperature_2m")), "feels_c": _num(c.get("apparent_temperature")),
            "humidity_pct": c.get("relative_humidity_2m"), "wind_kmh": _num(c.get("wind_speed_10m")),
            "wind_dir_deg": c.get("wind_direction_10m"), "gust_kmh": _num(c.get("wind_gusts_10m")),
            "precip_mm": _num(c.get("precipitation")), "cloud_pct": c.get("cloud_cover"), "snow_m": c.get("snow_depth"),
            "is_day": bool(c.get("is_day", 1)), "code": code,
            "condition": WMO_CODES.get(code, "unknown"), "station": "",
        }
        return self.make_lane(data, float(c["time"]) if c.get("time") else None)


@register
class OpenMeteoHours(Provider):
    """The last day hour by hour, for the shots in which the day passes."""

    id = "open_meteo_hours"
    lane = "hours"
    hosts = ("api.open-meteo.com",)
    credit = OpenMeteoWeather.credit
    max_age_s = 3 * 3600
    FIELDS = {"temp_c": "temperature_2m", "humidity_pct": "relative_humidity_2m", "code": "weather_code",
              "cloud_pct": "cloud_cover", "wind_kmh": "wind_speed_10m", "snow_m": "snow_depth"}

    ahead = 2        # hours of forecast

    def url(self, loc: Location) -> str:
        return "https://api.open-meteo.com/v1/forecast?" + _q({
            "latitude": _r4(loc["lat"]), "longitude": _r4(loc["lon"]), "hourly": ",".join(self.FIELDS.values()),
            "past_hours": 30, "forecast_hours": self.ahead, "timezone": "GMT", "timeformat": "unixtime"})

    def fetch(self, loc: Location) -> Lane:
        h = (self.get_json(self.url(loc)) or {}).get("hourly") or {}
        times = h.get("time") or []
        if len(times) < 24 or not any(v is not None for v in h.get("temperature_2m") or []):
            return unavailable(self.lane, self.id, "no hourly weather in the response")
        data = {"time": times, **{name: h.get(field) or [] for name, field in self.FIELDS.items()}}
        return self.make_lane(data, float(max((t for t in times if t <= base.now()), default=times[0])))


@register
class AviationWeatherMetar(Provider):
    """Fallback: the nearest airport's METAR observation (US NOAA, worldwide)."""

    id = "aviationweather_metar"
    lane = "weather"
    hosts = ("aviationweather.gov",)
    credit = ""
    max_age_s = 3 * 3600

    def url(self, loc: Location) -> str:
        d = max(0.5, min(3.0, loc["radius_km"] / 50.0))
        bbox = ",".join(_r4(v) for v in (loc["lat"] - d, loc["lon"] - d, loc["lat"] + d, loc["lon"] + d))
        return "https://aviationweather.gov/api/data/metar?" + _q({"bbox": bbox, "format": "json"})

    def fetch(self, loc: Location) -> Lane:
        obs = self.get_json(self.url(loc)) or []
        obs = [o for o in obs if o.get("temp") is not None and o.get("lat") is not None]
        if not obs:
            return unavailable(self.lane, self.id, "no airport report nearby")
        o = min(obs, key=lambda o: haversine_km(loc["lat"], loc["lon"], o["lat"], o["lon"]))
        temp, dew = float(o["temp"]), o.get("dewp")
        wspd = o.get("wspd") if isinstance(o.get("wspd"), (int, float)) else None
        data = {
            "temp_c": round(temp, 1), "feels_c": None,
            "humidity_pct": relative_humidity(temp, float(dew)) if dew is not None else None,
            "wind_kmh": round(wspd * 1.852, 1) if wspd is not None else None,
            "wind_dir_deg": o.get("wdir") if isinstance(o.get("wdir"), (int, float)) else None,
            "gust_kmh": round(o["wgst"] * 1.852, 1) if isinstance(o.get("wgst"), (int, float)) else None,
            "precip_mm": None, "cloud_pct": None, "is_day": None, "code": None,
            "condition": metar_condition(o.get("wxString")),
            "station": o.get("name") or o.get("icaoId", ""),
        }
        return self.make_lane(data, float(o["obsTime"]) if o.get("obsTime") else None)


# ---------------------------------------------------------------------------
# air quality and sea
# ---------------------------------------------------------------------------
@register
class OpenMeteoMarine(Provider):
    id = "open_meteo_marine"
    lane = "marine"
    hosts = ("marine-api.open-meteo.com",)
    credit = "Sea state: Open-Meteo.com (CC BY 4.0)"
    max_age_s = 6 * 3600

    def url(self, loc: Location) -> str:
        return "https://marine-api.open-meteo.com/v1/marine?" + _q({
            "latitude": _r4(loc["lat"]), "longitude": _r4(loc["lon"]),
            "current": "wave_height,wave_direction,wave_period,sea_surface_temperature",
            "timezone": "GMT", "timeformat": "unixtime"})

    def fetch(self, loc: Location) -> Lane:
        c = (self.get_json(self.url(loc)) or {}).get("current") or {}
        if c.get("wave_height") is None:
            return unavailable(self.lane, self.id, "no sea data at this spot")
        data = {"wave_m": _num(c.get("wave_height")), "wave_dir_deg": c.get("wave_direction"),
                "wave_period_s": _num(c.get("wave_period")), "sea_temp_c": _num(c.get("sea_surface_temperature"))}
        return self.make_lane(data, float(c["time"]) if c.get("time") else None)
