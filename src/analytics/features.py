"""Strict UTC-aligned feature engineering (ZERO look-ahead leakage).

For every bar closing at `t`, ONLY social posts and news articles with
`bar_{t-1} < timestamp_utc <= bar_t` are aggregated into row `t`'s sentiment features,
which are then used to predict forward return `log(close_{t+1} / close_t)`.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from src.analytics.technicals import bars_to_df, compute_atr, compute_rsi
from src.models_schema import NewsArticle, PriceBar, SocialPost

FEATURE_COLUMNS: List[str] = [
    # Price & technical features
    "ret_lag1",
    "ret_lag2",
    "ret_lag3",
    "ret_ma6",
    "vol_6",
    "rsi_14",
    "atr_pct",
    "volume_z",
    "range_pct",
    "dist_sma12_pct",
    # Alternative data / sentiment features (strictly observed <= bar close t)
    "social_sent_w",
    "social_sent_ewm3",
    "social_sent_ewm12",
    "social_sent_vel",
    "social_mentions_log",
    "social_buzz_z",
    "social_engagement_log",
    "news_sent_ewm12",
    "retail_news_div",
    "bull_ratio",
    "exchange_is_hkex",
]


def _align_events_to_bar_index(
    event_ts: pd.Series,
    bar_ts: pd.Series,
) -> np.ndarray:
    """Assign each event to the first bar whose close >= event_ts (strict causality!).

    Events strictly after the latest closed bar return `len(bar_ts)` and are dropped.
    """
    bt = bar_ts.astype("int64").values
    et = event_ts.astype("int64").values
    return np.searchsorted(bt, et, side="left")


def build_aligned_panel(
    hourly_bars_by_ticker: Dict[str, List[PriceBar]],
    posts: List[SocialPost],
    news: List[NewsArticle],
) -> pd.DataFrame:
    """Construct pooled ticker-bar panel with causal sentiment + technical features."""
    posts_by_ticker: Dict[str, List[SocialPost]] = {}
    for p in posts:
        posts_by_ticker.setdefault(p.ticker, []).append(p)

    news_by_ticker: Dict[str, List[NewsArticle]] = {}
    for a in news:
        news_by_ticker.setdefault(a.ticker, []).append(a)

    frames: List[pd.DataFrame] = []
    for ticker, bars in hourly_bars_by_ticker.items():
        df = bars_to_df(bars)
        if len(df) < 15:
            continue
        exchange = bars[0].exchange
        df["ticker"] = ticker
        df["exchange"] = exchange
        df["exchange_is_hkex"] = 1.0 if exchange == "HKEX" else 0.0

        # --- Technicals (all backward-looking) ---
        df["log_ret"] = np.log(df["close"] / df["close"].shift(1))
        df["ret_lag1"] = df["log_ret"]
        df["ret_lag2"] = df["log_ret"].shift(1)
        df["ret_lag3"] = df["log_ret"].shift(2)
        df["ret_ma6"] = df["log_ret"].rolling(6, min_periods=2).mean()
        df["vol_6"] = df["log_ret"].rolling(6, min_periods=2).std().fillna(0.0)
        df["rsi_14"] = (compute_rsi(df["close"], 14) - 50.0) / 50.0
        atr = compute_atr(df, 14)
        df["atr_pct"] = (atr / df["close"]).fillna(0.0)
        v_mean = df["volume"].rolling(18, min_periods=5).mean()
        v_std = df["volume"].rolling(18, min_periods=5).std().replace(0, np.nan)
        df["volume_z"] = ((df["volume"] - v_mean) / v_std).fillna(0.0).clip(-4, 4)
        df["range_pct"] = (df["high"] - df["low"]) / df["close"]
        sma12 = df["close"].rolling(12, min_periods=3).mean()
        df["dist_sma12_pct"] = (df["close"] / sma12 - 1.0).fillna(0.0)

        # --- Causal social aggregation ---
        n = len(df)
        social_w_sum = np.zeros(n)
        social_w_tot = np.zeros(n)
        social_cnt = np.zeros(n)
        social_eng = np.zeros(n)
        social_bull = np.zeros(n)

        t_posts = posts_by_ticker.get(ticker, [])
        if t_posts:
            p_df = pd.DataFrame(
                [
                    {
                        "ts": p.timestamp_utc,
                        "sent": p.sentiment_score,
                        "w": max(0.1, p.engagement_weight),
                        "eng": p.likes + p.reposts + p.replies,
                        "is_bull": 1.0 if p.sentiment_label == "BULLISH" else 0.0,
                    }
                    for p in t_posts
                ]
            )
            p_df["ts"] = pd.to_datetime(p_df["ts"], utc=True)
            # Only keep posts within the bar window (after earliest bar - 1h)
            min_ts = df["timestamp_utc"].iloc[0] - pd.Timedelta(hours=2)
            p_df = p_df[p_df["ts"] >= min_ts]
            if not p_df.empty:
                b_idx = _align_events_to_bar_index(p_df["ts"], df["timestamp_utc"])
                for idx_val, sent, w, eng, is_bull in zip(
                    b_idx, p_df["sent"], p_df["w"], p_df["eng"], p_df["is_bull"]
                ):
                    if 0 <= idx_val < n:
                        social_w_sum[idx_val] += sent * w
                        social_w_tot[idx_val] += w
                        social_cnt[idx_val] += 1.0
                        social_eng[idx_val] += eng
                        social_bull[idx_val] += is_bull

        raw_sent = np.divide(
            social_w_sum,
            social_w_tot,
            out=np.zeros(n),
            where=social_w_tot > 0,
        )
        df["social_sent_w"] = raw_sent
        df["social_sent_ewm3"] = pd.Series(raw_sent).ewm(span=3, adjust=False).mean().values
        df["social_sent_ewm12"] = pd.Series(raw_sent).ewm(span=12, adjust=False).mean().values
        df["social_sent_vel"] = df["social_sent_ewm3"] - df["social_sent_ewm12"]
        df["social_mentions"] = social_cnt
        df["social_mentions_log"] = np.log1p(social_cnt)
        m_mean = pd.Series(social_cnt).rolling(18, min_periods=5).mean()
        m_std = pd.Series(social_cnt).rolling(18, min_periods=5).std().replace(0, np.nan)
        df["social_buzz_z"] = ((pd.Series(social_cnt) - m_mean) / m_std).fillna(0.0).clip(-4, 4).values
        df["social_engagement_log"] = np.log1p(social_eng)
        df["bull_ratio"] = np.divide(social_bull, social_cnt, out=np.full(n, 0.5), where=social_cnt > 0)

        # --- Causal Exa news aggregation ---
        news_w_sum = np.zeros(n)
        news_w_tot = np.zeros(n)
        t_news = news_by_ticker.get(ticker, [])
        if t_news:
            n_df = pd.DataFrame(
                [
                    {
                        "ts": a.published_at_utc,
                        "sent": a.sentiment_score,
                        "w": max(0.1, a.relevance_score),
                    }
                    for a in t_news
                ]
            )
            n_df["ts"] = pd.to_datetime(n_df["ts"], utc=True)
            min_ts = df["timestamp_utc"].iloc[0] - pd.Timedelta(hours=12)
            n_df = n_df[n_df["ts"] >= min_ts]
            if not n_df.empty:
                b_idx = _align_events_to_bar_index(n_df["ts"], df["timestamp_utc"])
                for idx_val, sent, w in zip(b_idx, n_df["sent"], n_df["w"]):
                    if 0 <= idx_val < n:
                        news_w_sum[idx_val] += sent * w
                        news_w_tot[idx_val] += w

        raw_news = np.divide(news_w_sum, news_w_tot, out=np.zeros(n), where=news_w_tot > 0)
        # Decay news smoothly over ~12 trading hours (~2 days)
        news_ewm = pd.Series(raw_news).ewm(span=12, adjust=False).mean().values
        # Rescale slightly since news arrives sparsely
        has_news = (pd.Series(news_w_tot).rolling(12, min_periods=1).sum() > 0).values
        df["news_sent_ewm12"] = np.where(has_news, np.clip(news_ewm * 2.5, -1.0, 1.0), 0.0)
        df["retail_news_div"] = df["social_sent_ewm12"] - df["news_sent_ewm12"]

        # Forward target: n+1 log return (strictly shifted -1; last row has NaN -> inference row!)
        df["target_ret_n1"] = np.log(df["close"].shift(-1) / df["close"])
        df["target_price_n1"] = df["close"].shift(-1)

        # Drop first 3 warmup rows so lags are defined
        frames.append(df.iloc[3:].reset_index(drop=True))

    if not frames:
        return pd.DataFrame()
    panel = pd.concat(frames, ignore_index=True)
    panel = panel.sort_values(["timestamp_utc", "ticker"]).reset_index(drop=True)
    return panel


def build_daily_panel(daily_bars_by_ticker: Dict[str, List[PriceBar]]) -> pd.DataFrame:
    """Build longer-horizon daily technical panel for daily n+1 price forecast."""
    frames: List[pd.DataFrame] = []
    for ticker, bars in daily_bars_by_ticker.items():
        df = bars_to_df(bars)
        if len(df) < 30:
            continue
        df["ticker"] = ticker
        df["exchange"] = bars[0].exchange
        df["exchange_is_hkex"] = 1.0 if bars[0].exchange == "HKEX" else 0.0
        df["log_ret"] = np.log(df["close"] / df["close"].shift(1))
        df["ret_lag1"] = df["log_ret"]
        df["ret_lag2"] = df["log_ret"].shift(1)
        df["ret_lag3"] = df["log_ret"].shift(2)
        df["ret_ma5"] = df["log_ret"].rolling(5, min_periods=2).mean()
        df["ret_ma10"] = df["log_ret"].rolling(10, min_periods=3).mean()
        df["vol_10"] = df["log_ret"].rolling(10, min_periods=3).std().fillna(0.0)
        df["rsi_14"] = (compute_rsi(df["close"], 14) - 50.0) / 50.0
        df["atr_pct"] = (compute_atr(df, 14) / df["close"]).fillna(0.0)
        v_m = df["volume"].rolling(20, min_periods=5).mean()
        v_s = df["volume"].rolling(20, min_periods=5).std().replace(0, np.nan)
        df["volume_z"] = ((df["volume"] - v_m) / v_s).fillna(0.0).clip(-4, 4)
        sma20 = df["close"].rolling(20, min_periods=5).mean()
        df["dist_sma20_pct"] = (df["close"] / sma20 - 1.0).fillna(0.0)
        df["target_ret_n1"] = np.log(df["close"].shift(-1) / df["close"])
        df["target_price_n1"] = df["close"].shift(-1)
        frames.append(df.iloc[20:].reset_index(drop=True))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).sort_values(["timestamp_utc", "ticker"]).reset_index(drop=True)
