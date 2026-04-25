from datetime import datetime

import pytest
import respx
from httpx import Response

from services.market import MarketService
from services.weather import WeatherService


@pytest.mark.asyncio
@respx.mock
async def test_weather_service_parses_payload(monkeypatch):
    monkeypatch.setenv("OPENWEATHER_API_KEY", "dummy")
    base_url = "https://api.openweathermap.org/data/2.5"
    current_route = respx.get(f"{base_url}/weather").mock(
        return_value=Response(
            200,
            json={
                "dt": 1710000000,
                "main": {"temp": 30.5, "humidity": 40},
                "wind": {"speed": 12},
                "weather": [{"description": "light rain", "main": "Rain"}],
            },
        )
    )
    forecast_route = respx.get(f"{base_url}/forecast").mock(
        return_value=Response(
            200,
            json={
                "list": [
                    {
                        "dt": 1710003600,
                        "main": {"temp": 29},
                        "wind": {"speed": 8},
                        "pop": 0.4,
                        "weather": [{"description": "cloudy"}],
                    }
                ]
            },
        )
    )
    service = WeatherService(ttl_seconds=0)
    report = await service.get_weather("Pune")
    assert report.current is not None
    assert report.current.temperature_c == 30.5
    assert report.advice is not None
    assert current_route.called and forecast_route.called


@pytest.mark.asyncio
@respx.mock
async def test_market_service_parses_payload(monkeypatch):
    monkeypatch.setenv("MARKET_API_BASE_URL", "https://market.local")
    respx.get("https://market.local/prices").mock(
        return_value=Response(
            200,
            json={
                "data": [
                    {
                        "market": "Lasalgaon",
                        "commodity": "Onion",
                        "modal_price": 1200,
                        "unit": "quintal",
                        "timestamp": datetime.utcnow().isoformat(),
                    }
                ]
            },
        )
    )
    service = MarketService(ttl_seconds=0)
    report = await service.get_prices("onion", region="Nashik")
    assert report.quotes
    assert report.quotes[0].market == "Lasalgaon"
    assert report.source == "market-api"
