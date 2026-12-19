"""Technical indicators and multi-method Support / Resistance levels."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.models_schema import PriceBar, SupportResistanceLevels


def bars_to_df(bars: List[PriceBar]) -> pd.DataFrame:
    df = pd.DataFrame(
        [
            {
                "timestamp_utc": b.timestamp_utc,
                "open": b.open,
                "high": b.high,
                "low": b.low,
                "close": b.close,
                "volume": b.volume,
            }
            for b in bars
        ]
    )
    if df.empty:
        return df
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    df = df.sort_values("timestamp_utc").drop_duplicates("timestamp_utc").reset_index(drop=True)
    return df


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def compute_macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd = ema_fast - ema_slow
    sig = macd.ewm(span=signal, adjust=False).mean()
    hist = macd - sig
    return pd.DataFrame({"macd": macd, "signal": sig, "hist": hist})


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / period, min_periods=min(period, len(df)), adjust=False).mean()


def compute_volume_profile_poc(df: pd.DataFrame, bins: int = 24) -> float:
    """Estimate Point of Control (price bin with heaviest traded volume)."""
    lo = float(df["low"].min())
    hi = float(df["high"].max())
    if hi <= lo:
        return float(df["close"].iloc[-1])
    edges = np.linspace(lo, hi, bins + 1)
    typical = (df["high"] + df["low"] + df["close"]) / 3.0
    hist, _ = np.histogram(typical.values, bins=edges, weights=df["volume"].values)
    poc_idx = int(np.argmax(hist))
    return float((edges[poc_idx] + edges[poc_idx + 1]) / 2.0)


def compute_support_resistance(daily_bars: List[PriceBar]) -> Tuple[SupportResistanceLevels, Dict[str, float]]:
    """Compute Classic Pivot Points, Swing High/Low, Volume Profile POC, Bollinger, and ATR."""
    df = bars_to_df(daily_bars)
    if df.empty:
        raise ValueError("Cannot compute technicals on empty bars.")

    cur = float(df["close"].iloc[-1])
    lookback = df.tail(30)
    prev = df.iloc[-1]

    # Classic Pivot Points anchored on latest completed session H/L/C
    # (or 5-day rolling composite for smoother S/R ladders)
    p_hi = float(df["high"].tail(5).max())
    p_lo = float(df["low"].tail(5).min())
    p_cl = float(prev["close"])
    pivot = (p_hi + p_lo + p_cl) / 3.0
    r1 = 2.0 * pivot - p_lo
    s1 = 2.0 * pivot - p_hi
    r2 = pivot + (p_hi - p_lo)
    s2 = pivot - (p_hi - p_lo)

    # Swing levels from 20-day percentiles/extrema
    w20 = df.tail(20)
    swing_sup = float(np.percentile(w20["low"].values, 15))
    swing_res = float(np.percentile(w20["high"].values, 85))

    # Volume profile POC over last 40 sessions
    poc = compute_volume_profile_poc(df.tail(40), bins=24)

    # Bollinger Bands (20, 2)
    ma20 = df["close"].rolling(20, min_periods=5).mean().iloc[-1]
    sd20 = df["close"].rolling(20, min_periods=5).std().fillna(0.0).iloc[-1]
    bb_lower = float(ma20 - 2.0 * sd20)
    bb_upper = float(ma20 + 2.0 * sd20)

    # ATR-14
    atr_14 = float(compute_atr(df, 14).iloc[-1])

    # RSI-14 & MACD
    rsi_14 = float(compute_rsi(df["close"], 14).iloc[-1])
    macd_hist = float(compute_macd(df["close"])["hist"].iloc[-1])

    # Realized annualized volatility (20d)
    rets = np.log(df["close"] / df["close"].shift(1)).dropna().tail(20)
    ann_vol_pct = float(rets.std() * np.sqrt(252.0) * 100.0) if len(rets) > 2 else 0.0

    # Ensure sensible ordering around current price
    eff_s1 = min(s1, cur * 0.995)
    eff_r1 = max(r1, cur * 1.005)
    dist_sup_pct = (cur - eff_s1) / cur * 100.0
    dist_res_pct = (eff_r1 - cur) / cur * 100.0
    span = max(1e-6, eff_r1 - eff_s1)
    pos_in_range = float(np.clip((cur - eff_s1) / span * 100.0, 0.0, 100.0))

    sr = SupportResistanceLevels(
        s2=round(min(s2, eff_s1 - 0.5 * atr_14), 2),
        s1=round(eff_s1, 2),
        pivot=round(pivot, 2),
        r1=round(eff_r1, 2),
        r2=round(max(r2, eff_r1 + 0.5 * atr_14), 2),
        swing_support=round(swing_sup, 2),
        swing_resistance=round(swing_res, 2),
        poc_price=round(poc, 2),
        bb_lower=round(bb_lower, 2),
        bb_upper=round(bb_upper, 2),
        atr_14=round(atr_14, 2),
        distance_to_support_pct=round(dist_sup_pct, 2),
        distance_to_resistance_pct=round(dist_res_pct, 2),
        position_in_range_pct=round(pos_in_range, 1),
    )

    summary = {
        "rsi_14": round(rsi_14, 2),
        "macd_hist": round(macd_hist, 4),
        "realized_vol_ann_pct": round(ann_vol_pct, 2),
        "price_change_1d_pct": round((cur / float(df["close"].iloc[-2]) - 1.0) * 100.0, 2) if len(df) >= 2 else 0.0,
        "price_change_10d_pct": round((cur / float(df["close"].iloc[-min(11, len(df))]) - 1.0) * 100.0, 2),
    }
    return sr, summary
