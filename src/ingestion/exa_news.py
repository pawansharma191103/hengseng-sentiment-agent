"""Exa.ai News Sentiment Ingestion Client (REST API with caching and UTC alignment)."""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import requests

from src.ingestion.social_sources import parse_timestamp_utc
from src.models_schema import AssetConfig, NewsArticle

logger = logging.getLogger(__name__)


class ExaNewsClient:
    """Queries https://api.exa.ai/search for recent, domain-curated financial news."""

    def __init__(
        self,
        api_key: str,
        endpoint: str = "https://api.exa.ai/search",
        search_type: str = "auto",
        num_results: int = 12,
        cache_dir: Optional[Path] = None,
        use_cache: bool = True,
    ) -> None:
        self.api_key = api_key.strip()
        self.endpoint = endpoint
        self.search_type = search_type
        self.num_results = num_results
        self.cache_dir = cache_dir
        self.use_cache = use_cache
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_path(self, payload: Dict[str, Any]) -> Optional[Path]:
        if not self.cache_dir:
            return None
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]
        return self.cache_dir / f"exa_{digest}.json"

    def fetch_ticker_news(
        self,
        asset: AssetConfig,
        start_utc: datetime,
        end_utc: datetime,
        include_domains: Optional[List[str]] = None,
    ) -> List[NewsArticle]:
        """Fetch recent news articles for a single ticker within [start_utc, end_utc]."""
        if not self.api_key:
            raise ValueError("EXA_API_KEY is not configured. Add it to .env or run with --mode demo.")

        query = f"{asset.name} {asset.ticker} stock earnings guidance analyst news"
        payload: Dict[str, Any] = {
            "query": query,
            "type": self.search_type,
            "numResults": self.num_results,
            "startPublishedDate": start_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "endPublishedDate": end_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "contents": {
                "highlights": {"numSentences": 3, "highlightsPerUrl": 2},
            },
        }
        if include_domains:
            payload["includeDomains"] = include_domains

        cache_file = self._cache_path(payload)
        if self.use_cache and cache_file and cache_file.exists():
            with open(cache_file, "r", encoding="utf-8") as f:
                data = json.load(f)
        else:
            headers = {
                "Content-Type": "application/json",
                "x-api-key": self.api_key,
            }
            resp = requests.post(self.endpoint, headers=headers, json=payload, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            if cache_file:
                with open(cache_file, "w", encoding="utf-8") as f:
                    json.dump(data, f, ensure_ascii=False, indent=2)

        articles: List[NewsArticle] = []
        for idx, res in enumerate(data.get("results", [])):
            url = str(res.get("url") or "")
            domain = urlparse(url).netloc.replace("www.", "") if url else ""
            title = str(res.get("title") or "").strip()
            highlights = res.get("highlights") or []
            if isinstance(highlights, list):
                snippet = " ".join(str(h).strip() for h in highlights if h)
            else:
                snippet = str(highlights)
            if not snippet:
                snippet = str(res.get("text") or title)[:400]

            pub_dt = (
                parse_timestamp_utc(res.get("publishedDate"))
                or datetime.now(timezone.utc)
            )
            aid = hashlib.sha1(f"{asset.ticker}|{url}|{title}".encode("utf-8")).hexdigest()[:12]
            articles.append(
                NewsArticle(
                    article_id=f"exa_{aid}",
                    exchange=asset.exchange,
                    ticker=asset.ticker,
                    source="exa_news",
                    domain=domain,
                    published_at_utc=pub_dt,
                    title=title or f"{asset.name} news update #{idx + 1}",
                    snippet=snippet[:600],
                    url=url,
                    origin="exa_live",
                    relevance_score=float(res.get("score") or 1.0),
                )
            )
        return articles

    def fetch_all_news(
        self,
        assets: List[AssetConfig],
        start_utc: datetime,
        end_utc: datetime,
        preferred_domains_by_exchange: Dict[str, List[str]],
    ) -> List[NewsArticle]:
        all_articles: List[NewsArticle] = []
        for asset in assets:
            domains = preferred_domains_by_exchange.get(asset.exchange, [])
            try:
                items = self.fetch_ticker_news(asset, start_utc, end_utc, include_domains=domains or None)
                logger.info("Exa returned %d articles for %s", len(items), asset.ticker)
                all_articles.extend(items)
            except Exception as exc:
                logger.warning("Exa fetch failed for %s: %s", asset.ticker, exc)
        return all_articles
