"""Canonical data schemas used across ingestion, analytics, modeling, and reporting."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


ExchangeCode = Literal["HKEX", "KRX"]
DirectionLabel = Literal["BULLISH", "BEARISH", "NEUTRAL"]
PositionLabel = Literal["LONG", "SHORT", "HOLD"]
DataOrigin = Literal["apify_live", "exa_live", "exa_forum_live", "yahoo_live", "naver_live", "telegram_live", "synthetic_demo"]


class AssetConfig(BaseModel):
    ticker: str
    short_code: str
    name: str
    local_name: str
    exchange: ExchangeCode
    currency: str
    sector: str
    cashtags: List[str] = Field(default_factory=list)
    keywords: List[str] = Field(default_factory=list)
    reference_price: float
    annual_vol: float = 0.35


class SocialPost(BaseModel):
    post_id: str
    exchange: ExchangeCode
    ticker: str
    source: str
    timestamp_utc: datetime
    text: str
    language: str = "unknown"
    author: str = "anonymous"
    author_followers: int = 0
    likes: int = 0
    dislikes: int = 0
    reposts: int = 0
    views: int = 0
    replies: int = 0
    url: Optional[str] = None
    origin: DataOrigin = "apify_live"
    sentiment_score: float = 0.0
    sentiment_label: DirectionLabel = "NEUTRAL"
    engagement_weight: float = 1.0


class NewsArticle(BaseModel):
    article_id: str
    exchange: ExchangeCode
    ticker: str
    source: str = "exa_news"
    domain: str = ""
    published_at_utc: datetime
    title: str
    snippet: str
    url: str = ""
    origin: DataOrigin = "exa_live"
    sentiment_score: float = 0.0
    sentiment_label: DirectionLabel = "NEUTRAL"
    relevance_score: float = 1.0


class PriceBar(BaseModel):
    ticker: str
    exchange: ExchangeCode
    timestamp_utc: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    interval: str = "1h"
    origin: DataOrigin = "yahoo_live"


class SupportResistanceLevels(BaseModel):
    s2: float
    s1: float
    pivot: float
    r1: float
    r2: float
    swing_support: float
    swing_resistance: float
    poc_price: float  # Volume-profile Point of Control
    bb_lower: float
    bb_upper: float
    atr_14: float
    distance_to_support_pct: float
    distance_to_resistance_pct: float
    position_in_range_pct: float  # 0% = at S1, 100% = at R1


class SourceSentimentBreakdown(BaseModel):
    source: str
    display_name: str
    mention_count: int
    avg_sentiment: float
    weighted_sentiment: float
    total_engagement: int
    origin: str


class ModelForecast(BaseModel):
    model_name: str
    horizon: str
    current_price: float
    predicted_return_pct: float
    predicted_price: float
    interval_low: float
    interval_high: float
    confidence: float
    direction: DirectionLabel
    latest_oos_actual_price: Optional[float] = None
    latest_oos_predicted_price: Optional[float] = None
    latest_oos_error_pct: Optional[float] = None


class TickerReport(BaseModel):
    ticker: str
    short_code: str
    asset_name: str
    local_name: str
    exchange: ExchangeCode
    currency: str
    sector: str
    current_price: float
    price_change_1d_pct: float
    price_change_10d_pct: float
    # Sentiment & social metrics
    social_mentions: int
    news_mentions: int
    total_engagement: int
    avg_social_sentiment: float
    weighted_social_sentiment: float
    news_sentiment: float
    composite_sentiment: float
    retail_news_divergence: float
    sentiment_velocity_3d: float
    buzz_zscore: float
    contrarian_flag: Optional[str] = None
    direction: DirectionLabel
    # Position & risk
    position: PositionLabel
    position_size_pct: float
    stop_loss: float
    take_profit: float
    risk_reward_ratio: float
    thesis: str
    # Technicals & S/R
    rsi_14: float
    macd_hist: float
    realized_vol_ann_pct: float
    sr_levels: SupportResistanceLevels
    # Forecasts
    forecast_intraday_n1: ModelForecast
    forecast_daily_n1: ModelForecast
    # Breakdown & highlights
    source_breakdown: List[SourceSentimentBreakdown] = Field(default_factory=list)
    price_series: List[Dict[str, Any]] = Field(default_factory=list)
    top_news: List[Dict[str, Any]] = Field(default_factory=list)
    top_posts: List[Dict[str, Any]] = Field(default_factory=list)
    provenance: str = "synthetic_demo"
