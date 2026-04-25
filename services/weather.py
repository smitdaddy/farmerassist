"""Weather service wrapper around OpenWeatherMap with caching."""

from __future__ import annotations

import asyncio
import logging
import os
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import httpx
from pydantic import BaseModel, Field, validator


LOGGER = logging.getLogger(__name__)


class WeatherSnapshot(BaseModel):
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    temperature_c: Optional[float] = None
    humidity_pct: Optional[int] = None
    wind_speed_mps: Optional[float] = None
    precipitation_probability: Optional[float] = None
    description: Optional[str] = None

    @validator("precipitation_probability")
    def clamp_probability(cls, value: Optional[float]) -> Optional[float]:  # noqa: D417
        if value is None:
            return None
        if value < 0:
            return 0.0
        if value > 1:
            return 1.0
        return value


class WeatherForecastEntry(BaseModel):
    timestamp: datetime
    temperature_c: Optional[float] = None
    wind_speed_mps: Optional[float] = None
    precipitation_probability: Optional[float] = None
    description: Optional[str] = None


class WeatherReport(BaseModel):
    location: str
    source: str
    current: Optional[WeatherSnapshot] = None
    forecast: List[WeatherForecastEntry] = Field(default_factory=list)
    alerts: List[str] = Field(default_factory=list)
    advice: Optional[str] = None


class WeatherService:
    """Async weather helper with TTL caching and unit normalization."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = "https://api.openweathermap.org/data/2.5",
        ttl_seconds: int = 900,
        timeout_seconds: float = 10.0,
    ) -> None:
        self.api_key = api_key or os.getenv("OPENWEATHER_API_KEY")
        self.base_url = base_url.rstrip("/")
        self.ttl = ttl_seconds
        self.timeout_seconds = timeout_seconds
        self._cache: Dict[str, Tuple[datetime, WeatherReport]] = {}

    async def get_weather(self, location: str) -> WeatherReport:
        key = location.strip().lower()
        if not key:
            raise ValueError("Location must be provided for weather lookup")

        cached = self._cache.get(key)
        now = datetime.utcnow()
        if cached and now - cached[0] < timedelta(seconds=self.ttl):
            LOGGER.debug("Weather cache hit for %s", location)
            return cached[1]

        if not self.api_key:
            LOGGER.info("Weather API key missing; returning placeholder data")
            report = WeatherReport(
                location=location,
                source="unconfigured",
                advice="Weather service not configured. Provide OPENWEATHER_API_KEY in .env.",
            )
            self._cache[key] = (now, report)
            return report

        params = {"q": location, "appid": self.api_key, "units": "metric"}
        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                current_req = client.get(f"{self.base_url}/weather", params=params)
                forecast_req = client.get(f"{self.base_url}/forecast", params=params)
                current_resp, forecast_resp = await asyncio.gather(current_req, forecast_req)
                current_resp.raise_for_status()
                forecast_resp.raise_for_status()
        except httpx.HTTPError as exc:
            LOGGER.warning("Weather API call failed for %s: %s", location, exc)
            report = WeatherReport(
                location=location,
                source="error",
                advice="Weather data temporarily unavailable.",
            )
            self._cache[key] = (now, report)
            return report

        current_payload = current_resp.json()
        forecast_payload = forecast_resp.json()
        report = WeatherReport(
            location=location,
            source="openweathermap",
            current=self._parse_current(current_payload),
            forecast=self._parse_forecast(forecast_payload),
            advice=self._build_advice(current_payload, forecast_payload),
        )
        self._cache[key] = (now, report)
        return report

    def _parse_current(self, payload: dict) -> WeatherSnapshot:
        main = payload.get("main", {})
        wind = payload.get("wind", {})
        weather = (payload.get("weather") or [{}])[0]
        pop = payload.get("pop")  # not always present on current endpoint
        timestamp = payload.get("dt")
        return WeatherSnapshot(
            timestamp=datetime.utcfromtimestamp(timestamp) if timestamp else datetime.utcnow(),
            temperature_c=self._safe_float(main.get("temp")),
            humidity_pct=self._safe_int(main.get("humidity")),
            wind_speed_mps=self._safe_float(wind.get("speed")),
            precipitation_probability=self._normalize_probability(pop),
            description=weather.get("description"),
        )

    def _parse_forecast(self, payload: dict) -> List[WeatherForecastEntry]:
        entries: List[WeatherForecastEntry] = []
        for item in payload.get("list", [])[:6]:  # keep first ~18h for brevity
            timestamp = item.get("dt")
            weather = (item.get("weather") or [{}])[0]
            entries.append(
                WeatherForecastEntry(
                    timestamp=datetime.utcfromtimestamp(timestamp) if timestamp else datetime.utcnow(),
                    temperature_c=self._safe_float(item.get("main", {}).get("temp")),
                    wind_speed_mps=self._safe_float(item.get("wind", {}).get("speed")),
                    precipitation_probability=self._normalize_probability(item.get("pop")),
                    description=weather.get("description"),
                )
            )
        return entries

    @staticmethod
    def _build_advice(current_payload: dict, forecast_payload: dict) -> Optional[str]:
        current_wind = float(current_payload.get("wind", {}).get("speed", 0))
        current_temp = float(current_payload.get("main", {}).get("temp", 0))
        rain_volume = float((current_payload.get("rain") or {}).get("1h", 0))
        
        advice_parts: List[str] = []
        if rain_volume > 5:
            advice_parts.append("Heavy rainfall right now. Delay pesticide spraying.")

        # Check next 24 hours (8 elements of 3h increments)
        forecast_list = forecast_payload.get("list", [])[:8]
        max_wind = current_wind
        max_temp = current_temp
        rain_expected = False
        
        for item in forecast_list:
            item_wind = float(item.get("wind", {}).get("speed", 0))
            max_wind = max(max_wind, item_wind)
            
            item_temp = float(item.get("main", {}).get("temp", 0))
            max_temp = max(max_temp, item_temp)
            
            item_weather = (item.get("weather") or [{}])[0].get("main", "").lower()
            if item_weather in {"rain", "thunderstorm", "drizzle"} or float(item.get("pop", 0)) > 0.4:
                rain_expected = True

        if rain_expected and rain_volume <= 5:
            advice_parts.append("🌧 Rain expected in the next 24h → Do NOT spray pesticides today.")
            
        if max_wind > 8:
            advice_parts.append("💨 Strong winds forecast → Secure greenhouse covers and tie tall saplings.")
            
        if max_temp > 35:
            advice_parts.append("🔥 High temperatures approaching → Irrigate crops deeply during early morning.")

        return " | ".join(advice_parts) or None

    @staticmethod
    def _normalize_probability(value: Optional[float]) -> Optional[float]:
        if value is None:
            return None
        try:
            normalized = float(value)
            if normalized > 1:
                normalized /= 100.0
            return max(0.0, min(1.0, normalized))
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _safe_float(value) -> Optional[float]:
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _safe_int(value) -> Optional[int]:
        try:
            return int(value)
        except (TypeError, ValueError):
            return None


def get_weather_service() -> WeatherService:
    """Helper for cached Streamlit usage."""
    from dotenv import load_dotenv
    load_dotenv(override=True)
    return WeatherService()
