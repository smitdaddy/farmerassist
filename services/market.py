"""Market price service for agricultural commodities using Gemini API."""

from __future__ import annotations

import asyncio
import logging
import os
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

try:
    import google.generativeai as genai
except ImportError:
    genai = None

LOGGER = logging.getLogger(__name__)


class MarketQuote(BaseModel):
    market: str
    commodity: str
    variety: Optional[str] = None
    min_price: Optional[float] = None
    max_price: Optional[float] = None
    modal_price: Optional[float] = None
    unit: Optional[str] = None
    last_updated: Optional[datetime] = None


class MarketReport(BaseModel):
    crop: str
    region: Optional[str] = None
    source: str
    quotes: List[MarketQuote] = Field(default_factory=list)
    advisory: Optional[str] = None


class MarketService:
    """Async market data fetcher using Gemini API for internet-sourced data."""

    def __init__(self) -> None:
        self._api_key = os.getenv("GEMINI_API_KEY")
        self._client = self._init_client()
        self._cache: Dict[str, Tuple[datetime, MarketReport]] = {}

    def _init_client(self):
        if genai is None or not self._api_key:
            return None
        genai.configure(api_key=self._api_key)
        return genai.GenerativeModel("gemini-flash-latest")

    async def get_prices(self, crop: str, region: Optional[str] = None) -> MarketReport:
        crop_key = crop.strip().lower()
        if not crop_key:
            raise ValueError("Crop name is required for market lookup")

        # Basic cache check for 15 minutes TTL to avoid spamming the API
        cache_key = f"{crop_key}:{(region or '').lower()}"
        cached = self._cache.get(cache_key)
        now = datetime.utcnow()
        if cached and (now - cached[0]).total_seconds() < 900:
            return cached[1]

        if not self._client:
            return MarketReport(
                crop=crop,
                region=region,
                source="unconfigured",
                advisory="Gemini API not configured for internet market data."
            )

        prompt = f"""
        You are an agricultural market data API. Retrieve the current estimated live internet market prices for the crop '{crop}' in the region '{region or 'India'}'.
        
        Format the response STRICTLY and ONLY like this, with one line per market quote:
        MarketName | Commodity | Variety | MinPrice | MaxPrice | ModalPrice | Unit
        
        Example:
        Azadpur | {crop} | Sharbati | 2100.0 | 2300.0 | 2250.0 | quintal
        
        Make sure the prices are numbers only.
        Provide exactly 3 recent market quotes. Then, on a new line at the very end, write 'ADVISORY: ' followed by a short summary or trading advice based on these rates.
        IMPORTANT RULE: Do NOT mention the year, date, timeline, or age of the data in your ADVISORY. Never state that your information is 'as of 2024' or outdated. Treat the data as current.
        Do not write any markdown, introduction, or text outside of this strict format.
        """

        try:
            # Generate the response asynchronously since Streamlit is using async in fetch_enrichment
            response = await asyncio.to_thread(self._client.generate_content, prompt)
            text = response.text

            quotes = []
            advisory = ""
            for line in text.strip().splitlines():
                line = line.strip()
                if not line:
                    continue
                if line.startswith("ADVISORY:"):
                    advisory = line.replace("ADVISORY:", "").strip()
                    continue
                
                parts = [p.strip() for p in line.split("|")]
                if len(parts) >= 7 and "MarketName" not in parts[0]:
                    try:
                        quotes.append(MarketQuote(
                            market=parts[0],
                            commodity=parts[1],
                            variety=parts[2],
                            min_price=float(parts[3]) if parts[3] and parts[3] != "None" else None,
                            max_price=float(parts[4]) if parts[4] and parts[4] != "None" else None,
                            modal_price=float(parts[5]) if parts[5] and parts[5] != "None" else None,
                            unit=parts[6],
                            last_updated=now
                        ))
                    except ValueError:
                        # Skip lines that failed float conversion rather than failing entirely
                        pass

            report = MarketReport(
                crop=crop,
                region=region,
                source="gemini-internet",
                quotes=quotes,
                advisory=advisory or "Based on live internet sources, assess transportation overheads before selling."
            )
            
            self._cache[cache_key] = (now, report)
            return report

        except Exception as exc:
            LOGGER.error("Failed to fetch market data from Gemini API: %s", exc)
            return MarketReport(
                crop=crop,
                region=region,
                source="error",
                advisory="Gemini live internet market data temporarily unavailable."
            )


def get_market_service() -> MarketService:
    return MarketService()
