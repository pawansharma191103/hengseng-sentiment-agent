"""Configuration loader for assets, Apify actors, Exa settings, and environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import yaml
from dotenv import load_dotenv

from src.models_schema import AssetConfig

ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT_DIR / "config"

load_dotenv(ROOT_DIR / ".env")


@dataclass
class RuntimeConfig:
    apify_token: str
    exa_api_key: str
    tavily_api_key: str
    sentiment_backend: str
    cache_dir: Path
    exchanges: Dict[str, Dict[str, Any]]
    actors_cfg: Dict[str, Any]
    assets: List[AssetConfig]

    @property
    def has_apify(self) -> bool:
        return bool(self.apify_token.strip())

    @property
    def has_exa(self) -> bool:
        return bool(self.exa_api_key.strip())

    def assets_for(self, exchange: str) -> List[AssetConfig]:
        return [a for a in self.assets if a.exchange == exchange]


def load_config() -> RuntimeConfig:
    with open(CONFIG_DIR / "assets.yaml", "r", encoding="utf-8") as f:
        assets_yaml = yaml.safe_load(f)
    with open(CONFIG_DIR / "actors.yaml", "r", encoding="utf-8") as f:
        actors_cfg = yaml.safe_load(f)

    exchanges = assets_yaml["exchanges"]
    assets: List[AssetConfig] = []
    for ex_code, ex_meta in exchanges.items():
        for raw_asset in ex_meta["assets"]:
            assets.append(
                AssetConfig(
                    exchange=ex_code,
                    currency=ex_meta["currency"],
                    **raw_asset,
                )
            )

    apify_token = os.getenv("APIFY_TOKEN") or os.getenv("APIFY_API_TOKEN") or ""
    exa_api_key = os.getenv("EXA_API_KEY") or ""
    tavily_api_key = os.getenv("TAVILY_API_KEY") or ""
    sentiment_backend = os.getenv("SENTIMENT_BACKEND", "lexicon").lower()
    cache_dir = ROOT_DIR / os.getenv("DATA_CACHE_DIR", "data/cache")
    cache_dir.mkdir(parents=True, exist_ok=True)

    return RuntimeConfig(
        apify_token=apify_token,
        exa_api_key=exa_api_key,
        tavily_api_key=tavily_api_key,
        sentiment_backend=sentiment_backend,
        cache_dir=cache_dir,
        exchanges=exchanges,
        actors_cfg=actors_cfg,
        assets=assets,
    )
