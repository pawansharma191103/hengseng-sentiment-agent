"""Market OHLCV fetcher using Yahoo Finance v8 Chart API (no extra SDK required)."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

import requests

from src.models_schema import AssetConfig, PriceBar

logger = logging.getLogger(__name__)

YAHOO_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; CrowdWisdomSentimentAgent/1.0)"
}


def fetch_yahoo_bars(
    asset: AssetConfig,
    interval: str = "1h",
    range_str: str = "1mo",
    cache_dir: Optional[Path] = None,
    use_cache: bool = True,
) -> List[PriceBar]:
    """Fetch OHLCV price bars aligned to UTC timestamps from Yahoo Finance chart API."""
    cache_file = None
    if cache_dir:
        cache_dir.mkdir(parents=True, exist_ok=True)
        safe_ticker = asset.ticker.replace(".", "_")
        cache_file = cache_dir / f"yf_{safe_ticker}_{interval}_{range_str}.json"

    if use_cache and cache_file and cache_file.exists():
        with open(cache_file, "r", encoding="utf-8") as f:
            payload = json.load(f)
    else:
        resp = requests.get(
            YAHOO_CHART_URL.format(ticker=asset.ticker),
            params={"interval": interval, "range": range_str, "includePrePost": "false"},
            headers=HEADERS,
            timeout=20,
        )
        resp.raise_for_status()
        payload = resp.json()
        if cache_file:
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(payload, f)

    result_list = payload.get("chart", {}).get("result") or []
    if not result_list:
        raise RuntimeError(f"Empty Yahoo Finance chart payload for {asset.ticker}")

    res = result_list[0]
    timestamps = res.get("timestamp") or []
    quote = (res.get("indicators", {}).get("quote") or [{}])[0]
    opens = quote.get("open") or []
    highs = quote.get("high") or []
    lows = quote.get("low") or []
    closes = quote.get("close") or []
    volumes = quote.get("volume") or []

    bars: List[PriceBar] = []
    for i, ts in enumerate(timestamps):
        c = closes[i] if i < len(closes) else None
        o = opens[i] if i < len(opens) else None
        h = highs[i] if i < len(highs) else None
        l = lows[i] if i < len(lows) else None
        v = volumes[i] if i < len(volumes) else 0
        if None in (c, o, h, l) or c <= 0:
            continue
        bars.append(
            PriceBar(
                ticker=asset.ticker,
                exchange=asset.exchange,
                timestamp_utc=datetime.fromtimestamp(int(ts), tz=timezone.utc),
                open=float(o),
                high=float(h),
                low=float(l),
                close=float(c),
                volume=float(v or 0.0),
                interval=interval,
                origin="yahoo_live",
            )
        )
    bars.sort(key=lambda b: b.timestamp_utc)
    return bars
