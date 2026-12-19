"""Position sizing, risk/reward levels, contrarian detection, and thesis generation."""

from __future__ import annotations

from typing import Optional, Tuple

from src.models_schema import DirectionLabel, ModelForecast, PositionLabel, SupportResistanceLevels


def detect_contrarian_flag(
    weighted_social_sentiment: float,
    news_sentiment: float,
    buzz_zscore: float,
    rsi_14: float,
) -> Optional[str]:
    """Flag crowd extremes or sharp retail-vs-institutional news divergence."""
    div = weighted_social_sentiment - news_sentiment
    if weighted_social_sentiment > 0.45 and news_sentiment < 0.05 and buzz_zscore > 0.8:
        return "CROWD_EUPHORIA_VS_NEWS"
    if weighted_social_sentiment < -0.35 and news_sentiment > 0.10:
        return "RETAIL_CAPITULATION_DIVERGENCE"
    if rsi_14 > 72 and weighted_social_sentiment > 0.40:
        return "OVERBOUGHT_HYPE_RISK"
    if rsi_14 < 28 and weighted_social_sentiment < -0.35:
        return "OVERSOLD_PANIC_WATCH"
    if abs(div) > 0.45:
        return "SOURCE_DIVERGENCE"
    return None


def recommend_position(
    composite_sentiment: float,
    forecast: ModelForecast,
    sr: SupportResistanceLevels,
    rsi_14: float,
    contrarian_flag: Optional[str],
) -> Tuple[PositionLabel, float, float, float, float, DirectionLabel, str]:
    """Return (position, size_pct, stop_loss, take_profit, rr_ratio, direction, thesis)."""
    cur = forecast.current_price
    atr = max(sr.atr_14, cur * 0.01)

    # Blend ML forecast return direction + composite sentiment for conviction score
    model_score = max(-1.0, min(1.0, forecast.predicted_return_pct / 1.5))
    conviction = 0.55 * composite_sentiment + 0.45 * model_score

    # Temper conviction when retail euphoria / panic opposes news or RSI
    if contrarian_flag == "CROWD_EUPHORIA_VS_NEWS":
        conviction *= 0.60
    elif contrarian_flag == "OVERBOUGHT_HYPE_RISK":
        conviction *= 0.55

    if conviction >= 0.16:
        direction: DirectionLabel = "BULLISH"
        position: PositionLabel = "LONG"
        stop_loss = round(max(sr.s1, cur - 1.5 * atr), 2)
        if stop_loss >= cur:
            stop_loss = round(cur - 1.2 * atr, 2)
        take_profit = round(max(sr.r1, cur + 1.8 * atr), 2)
        risk = max(1e-6, cur - stop_loss)
        reward = max(0.0, take_profit - cur)
        rr = round(reward / risk, 2)
        size = round(min(15.0, max(2.5, abs(conviction) * 18.0 * forecast.confidence)), 1)
        thesis = (
            f"Constructive alignment between multi-source sentiment ({composite_sentiment:+.2f}) "
            f"and n+1 forecast ({forecast.predicted_return_pct:+.2f}%). "
            f"Targeting resistance {take_profit:.2f} with stop anchored near {stop_loss:.2f}."
        )
    elif conviction <= -0.16:
        direction = "BEARISH"
        position = "SHORT"
        stop_loss = round(min(sr.r1, cur + 1.5 * atr), 2)
        if stop_loss <= cur:
            stop_loss = round(cur + 1.2 * atr, 2)
        take_profit = round(min(sr.s1, cur - 1.8 * atr), 2)
        risk = max(1e-6, stop_loss - cur)
        reward = max(0.0, cur - take_profit)
        rr = round(reward / risk, 2)
        size = round(min(12.0, max(2.0, abs(conviction) * 15.0 * forecast.confidence)), 1)
        thesis = (
            f"Negative sentiment skew ({composite_sentiment:+.2f}) reinforced by "
            f"model downside forecast ({forecast.predicted_return_pct:+.2f}%). "
            f"Monitoring support test at {take_profit:.2f}; invalidation above {stop_loss:.2f}."
        )
    else:
        direction = "NEUTRAL"
        position = "HOLD"
        stop_loss = round(sr.s1, 2)
        take_profit = round(sr.r1, 2)
        rr = 0.0
        size = 0.0
        thesis = (
            f"Mixed signals (sentiment {composite_sentiment:+.2f}, forecast {forecast.predicted_return_pct:+.2f}%, "
            f"RSI {rsi_14:.1f}). Stay sidelined inside S1/R1 band ({sr.s1:.2f}–{sr.r1:.2f})."
        )

    if contrarian_flag:
        thesis += f" [Alert: {contrarian_flag.replace('_', ' ').title()}]"
    return position, size, stop_loss, take_profit, rr, direction, thesis
