"""Lightweight, cached REST wrapper for Apify Actors (zero SDK hard dependency)."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

logger = logging.getLogger(__name__)


class ApifyRunner:
    """Runs Apify Store actors synchronously and caches dataset items locally."""

    def __init__(
        self,
        token: str,
        base_url: str = "https://api.apify.com/v2",
        timeout_seconds: int = 180,
        cache_dir: Optional[Path] = None,
        use_cache: bool = True,
    ) -> None:
        self.token = token.strip()
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.cache_dir = cache_dir
        self.use_cache = use_cache
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _normalize_actor_slug(actor_id: str) -> str:
        """Apify REST API uses `username~actor-name` in URL paths."""
        return actor_id.strip().replace("/", "~")

    def _cache_path(self, actor_id: str, run_input: Dict[str, Any]) -> Optional[Path]:
        if not self.cache_dir:
            return None
        payload = json.dumps({"actor": actor_id, "input": run_input}, sort_keys=True, ensure_ascii=False)
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
        safe_actor = actor_id.replace("/", "_").replace("~", "_")
        return self.cache_dir / f"apify_{safe_actor}_{digest}.json"

    def run_actor(
        self,
        actor_id: str,
        run_input: Dict[str, Any],
        max_retries: int = 2,
    ) -> List[Dict[str, Any]]:
        """Execute an Apify Actor synchronously and return its dataset items."""
        if not self.token:
            raise ValueError("APIFY_TOKEN is not configured. Add it to .env or run with --mode demo.")

        cache_file = self._cache_path(actor_id, run_input)
        if self.use_cache and cache_file and cache_file.exists():
            logger.info("Loaded cached Apify output for %s from %s", actor_id, cache_file.name)
            with open(cache_file, "r", encoding="utf-8") as f:
                return json.load(f)

        slug = self._normalize_actor_slug(actor_id)
        url = f"{self.base_url}/actors/{slug}/run-sync-get-dataset-items"
        params = {"clean": "true", "format": "json"}
        headers = {"Authorization": f"Bearer {self.token}"}

        last_err: Optional[Exception] = None
        for attempt in range(1, max_retries + 2):
            try:
                logger.info("Calling Apify actor %s (attempt %d)...", actor_id, attempt)
                resp = requests.post(
                    url,
                    params=params,
                    headers=headers,
                    json=run_input,
                    timeout=self.timeout_seconds,
                )
                if resp.status_code == 403:
                    # Do NOT retry permanent permission errors; surface approvalUrl clearly
                    raise PermissionError(f"Apify 403 for {actor_id}: {resp.text[:350]}")
                if resp.status_code == 429 or resp.status_code >= 500:
                    raise requests.HTTPError(f"HTTP {resp.status_code}: {resp.text[:300]}", response=resp)
                resp.raise_for_status()
                items = resp.json()
                if not isinstance(items, list):
                    items = [items] if items else []
                if cache_file:
                    with open(cache_file, "w", encoding="utf-8") as f:
                        json.dump(items, f, ensure_ascii=False, indent=2)
                logger.info("Apify actor %s returned %d items.", actor_id, len(items))
                return items
            except PermissionError:
                raise
            except Exception as exc:
                last_err = exc
                if attempt <= max_retries:
                    backoff = 2 ** attempt
                    logger.warning("Apify call %s failed (%s); retrying in %ds...", actor_id, exc, backoff)
                    time.sleep(backoff)
        raise RuntimeError(f"Apify actor {actor_id} failed after {max_retries + 1} attempts: {last_err}") from last_err
