"""Standalone interactive dark-mode HTML visual report with zero external CDN dependencies.

Renders crisp inline SVG visualizations:
- Exchange-level diverging sentiment bar chart (social vs Exa news markers)
- Mentions vs engagement scatter/bubble chart
- Per-ticker Support / Resistance price ladder (S2, S1, Current, Pivot, Target n+1, R1, R2)
- Per-ticker 10-day Price vs Sentiment dual-axis sparkline
- Walk-forward cumulative equity curve vs Buy & Hold
- Actual vs Predicted OOS return scatter plot
- Feature importance chart (Sentiment/Alt-Data vs Price/Technical)
- Interactive JS sorting (mentions / sentiment / n+1 forecast / engagement), position filtering,
  search, and expandable ticker cards.
"""

from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from src.modeling.predictor import ValidationBundle
from src.models_schema import TickerReport


def _esc(val: Any) -> str:
    return html.escape(str(val or ""))


def _svg_sr_ladder(r: TickerReport) -> str:
    sr = r.sr_levels
    vals = [sr.s2, sr.s1, r.current_price, sr.pivot, sr.r1, sr.r2, r.forecast_intraday_n1.predicted_price]
    lo = min(vals)
    hi = max(vals)
    pad = (hi - lo) * 0.12 if hi > lo else max(1.0, r.current_price * 0.02)
    lo -= pad
    hi += pad

    def x_of(p: float) -> float:
        return 24.0 + (p - lo) / max(1e-9, hi - lo) * 352.0

    markers = [
        ("S2", sr.s2, "#64748b", 12, "bottom"),
        ("S1", sr.s1, "#22c55e", 18, "top"),
        ("PIV", sr.pivot, "#94a3b8", 12, "bottom"),
        ("R1", sr.r1, "#f43f5e", 18, "top"),
        ("R2", sr.r2, "#64748b", 12, "bottom"),
    ]
    x_cur = x_of(r.current_price)
    x_pred = x_of(r.forecast_intraday_n1.predicted_price)
    x_s1 = x_of(sr.s1)
    x_r1 = x_of(sr.r1)

    parts = [
        '<svg viewBox="0 0 400 74" class="svg-ladder" role="img" aria-label="Support and Resistance Ladder">',
        '<line x1="24" y1="38" x2="376" y2="38" stroke="#2a3548" stroke-width="6" stroke-linecap="round"/>',
        f'<line x1="{x_s1:.1f}" y1="38" x2="{x_r1:.1f}" y2="38" stroke="rgba(56,189,248,0.28)" stroke-width="6"/>',
    ]
    for lbl, val, color, _sz, pos in markers:
        xm = x_of(val)
        y_txt = 20 if pos == "top" else 64
        parts.append(f'<line x1="{xm:.1f}" y1="27" x2="{xm:.1f}" y2="49" stroke="{color}" stroke-width="2"/>')
        parts.append(f'<text x="{xm:.1f}" y="{y_txt}" fill="{color}" font-size="9" text-anchor="middle" font-family="ui-monospace,monospace">{lbl}</text>')
    # Predicted n+1 diamond
    parts.append(
        f'<polygon points="{x_pred:.1f},27 {x_pred+6:.1f},38 {x_pred:.1f},49 {x_pred-6:.1f},38" '
        f'fill="#a855f7" stroke="#f5f3ff" stroke-width="1"/>'
    )
    # Current price dot
    parts.append(f'<circle cx="{x_cur:.1f}" cy="38" r="6" fill="#38bdf8" stroke="#0b0f17" stroke-width="2"/>')
    parts.append('</svg>')
    return "".join(parts)


def _svg_sparkline(series: List[Dict[str, Any]]) -> str:
    if len(series) < 2:
        return '<div class="empty-chart">Insufficient bars</div>'
    w, h, pad_x, pad_y = 380, 108, 12, 12
    prices = [float(p["close"]) for p in series]
    sents = [float(p["sent"]) for p in series]
    p_lo, p_hi = min(prices), max(prices)
    p_span = max(1e-9, p_hi - p_lo)

    def px(i: int) -> float:
        return pad_x + i / (len(series) - 1) * (w - 2 * pad_x)

    def py(val: float) -> float:
        return pad_y + (1.0 - (val - p_lo) / p_span) * (h - 2 * pad_y - 10)

    def sy(val: float) -> float:
        # Sentiment in [-1, 1] mapped to lower/full chart band
        c = max(-1.0, min(1.0, val))
        return h / 2.0 - c * (h / 2.0 - 16.0)

    price_pts = " ".join(f"{px(i):.1f},{py(p):.1f}" for i, p in enumerate(prices))
    area_pts = f"{px(0):.1f},{h-8} " + price_pts + f" {px(len(prices)-1):.1f},{h-8}"
    color = "#10b981" if prices[-1] >= prices[0] else "#f43f5e"
    fill = "rgba(16,185,129,0.12)" if prices[-1] >= prices[0] else "rgba(244,63,94,0.12)"

    # Sentiment bars behind price line
    bar_w = max(2.0, (w - 2 * pad_x) / len(series) * 0.55)
    zero_y = h / 2.0
    bars_svg = []
    for i, s in enumerate(sents):
        if abs(s) < 0.02:
            continue
        bx = px(i) - bar_w / 2.0
        by = sy(s)
        bh = abs(by - zero_y)
        top = min(by, zero_y)
        bc = "rgba(56,189,248,0.32)" if s >= 0 else "rgba(245,158,11,0.32)"
        bars_svg.append(f'<rect x="{bx:.1f}" y="{top:.1f}" width="{bar_w:.1f}" height="{max(1.0, bh):.1f}" fill="{bc}" rx="1"/>')

    return (
        f'<svg viewBox="0 0 {w} {h}" class="svg-spark" role="img" aria-label="Price and Sentiment Overlay">'
        + f'<line x1="{pad_x}" y1="{zero_y:.1f}" x2="{w-pad_x}" y2="{zero_y:.1f}" stroke="#1e293b" stroke-dasharray="3,3"/>'
        + "".join(bars_svg)
        + f'<polygon points="{area_pts}" fill="{fill}"/>'
        + f'<polyline points="{price_pts}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round"/>'
        + f'<circle cx="{px(len(prices)-1):.1f}" cy="{py(prices[-1]):.1f}" r="3.5" fill="{color}"/>'
        + '</svg>'
    )


def _svg_sentiment_bars(reports: List[TickerReport], title: str) -> str:
    rows = sorted(reports, key=lambda r: r.composite_sentiment, reverse=True)
    row_h = 34
    h = 44 + len(rows) * row_h
    w = 520
    left = 128
    right = 64
    plot_w = w - left - right
    mid_x = left + plot_w / 2.0

    def sx(val: float) -> float:
        return mid_x + max(-1.0, min(1.0, val)) * (plot_w / 2.0)

    parts = [
        f'<svg viewBox="0 0 {w} {h}" class="svg-chart">',
        f'<text x="12" y="20" fill="#cbd5e1" font-size="12" font-weight="600">{_esc(title)}</text>',
        f'<line x1="{mid_x:.1f}" y1="30" x2="{mid_x:.1f}" y2="{h-12}" stroke="#475569" stroke-width="1"/>',
    ]
    for tick in (-1.0, -0.5, 0.5, 1.0):
        tx = sx(tick)
        parts.append(f'<line x1="{tx:.1f}" y1="30" x2="{tx:.1f}" y2="{h-12}" stroke="#1e293b" stroke-dasharray="2,3"/>')
        parts.append(f'<text x="{tx:.1f}" y="{h-2}" fill="#64748b" font-size="9" text-anchor="middle">{tick:+.1f}</text>')

    for idx, r in enumerate(rows):
        y = 38 + idx * row_h
        # Composite bar
        x0 = min(mid_x, sx(r.composite_sentiment))
        bw = abs(sx(r.composite_sentiment) - mid_x)
        bc = "#10b981" if r.composite_sentiment >= 0.12 else ("#f43f5e" if r.composite_sentiment <= -0.12 else "#f59e0b")
        parts.append(f'<text x="{left-8}" y="{y+15}" fill="#e2e8f0" font-size="11" text-anchor="end" font-family="ui-monospace,monospace">{_esc(r.ticker)}</text>')
        parts.append(f'<rect x="{x0:.1f}" y="{y+4}" width="{max(2.0, bw):.1f}" height="15" fill="{bc}" rx="3" opacity="0.88"/>')
        # News dot overlay (diamond)
        xn = sx(r.news_sentiment)
        parts.append(f'<polygon points="{xn:.1f},{y+3} {xn+4.5:.1f},{y+11.5} {xn:.1f},{y+20} {xn-4.5:.1f},{y+11.5}" fill="#38bdf8" stroke="#0b0f17" stroke-width="1"/>')
        parts.append(f'<text x="{w-10}" y="{y+15}" fill="{bc}" font-size="10.5" text-anchor="end" font-family="ui-monospace,monospace">{r.composite_sentiment:+.2f}</text>')
    parts.append('</svg>')
    return "".join(parts)


def _svg_bubble_chart(reports: List[TickerReport]) -> str:
    w, h = 520, 224
    pad_l, pad_r, pad_t, pad_b = 54, 24, 34, 34
    max_m = max([r.social_mentions for r in reports] + [1])
    max_e = max([r.total_engagement for r in reports] + [1])

    def px(m: float) -> float:
        return pad_l + (m / max_m) * (w - pad_l - pad_r) * 0.92 + 10

    def py(s: float) -> float:
        return pad_t + (1.0 - (max(-1.0, min(1.0, s)) + 1.0) / 2.0) * (h - pad_t - pad_b)

    parts = [
        f'<svg viewBox="0 0 {w} {h}" class="svg-chart">',
        '<text x="12" y="20" fill="#cbd5e1" font-size="12" font-weight="600">Social Mentions vs Sentiment (Bubble = Engagement)</text>',
        f'<line x1="{pad_l}" y1="{py(0):.1f}" x2="{w-pad_r}" y2="{py(0):.1f}" stroke="#334155" stroke-dasharray="4,3"/>',
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{h-pad_b}" stroke="#334155"/>',
        f'<text x="{w/2:.1f}" y="{h-8}" fill="#64748b" font-size="10" text-anchor="middle">10-Day Social Mentions</text>',
        f'<text x="14" y="{h/2:.1f}" fill="#64748b" font-size="10" text-anchor="middle" transform="rotate(-90, 14, {h/2:.1f})">Social Sent</text>',
    ]
    # Plot bubbles first, then place non-overlapping external labels cleanly
    placed_labels: List[tuple[float, float]] = []
    label_svg: List[str] = []
    for r in sorted(reports, key=lambda x: x.social_mentions):
        cx = px(r.social_mentions)
        cy = py(r.weighted_social_sentiment)
        rad = 6.5 + np.sqrt(r.total_engagement / max_e) * 12.5
        col = "#10b981" if r.position == "LONG" else ("#f43f5e" if r.position == "SHORT" else "#f59e0b")
        stroke = "#38bdf8" if r.exchange == "HKEX" else "#c084fc"
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{rad:.1f}" fill="{col}" fill-opacity="0.34" stroke="{stroke}" stroke-width="1.8"/>')
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="2.2" fill="#f8fafc"/>')
        lbl = r.ticker.replace(".HK", "").replace(".KS", "")
        # Try candidate offsets above/below/right/left to avoid overlap
        lx, ly = cx, cy - rad - 5.0
        for dx, dy in (
            (0.0, -(rad + 5.0)),
            (0.0, rad + 11.0),
            (rad + 14.0, 3.0),
            (-(rad + 14.0), 3.0),
            (0.0, -(rad + 17.0)),
            (0.0, rad + 22.0),
        ):
            tx = max(pad_l + 18.0, min(w - pad_r - 18.0, cx + dx))
            ty = max(pad_t + 8.0, min(h - pad_b - 4.0, cy + dy))
            if all(abs(tx - ox) > 36.0 or abs(ty - oy) > 12.0 for ox, oy in placed_labels):
                lx, ly = tx, ty
                break
        placed_labels.append((lx, ly))
        label_svg.append(
            f'<text x="{lx:.1f}" y="{ly:.1f}" fill="#f8fafc" font-size="9.5" font-weight="600" '
            f'text-anchor="middle" font-family="ui-monospace,monospace">{_esc(lbl)}</text>'
        )
    parts.extend(label_svg)
    parts.append('</svg>')
    return "".join(parts)


def _svg_equity_curve(eq: List[Dict[str, Any]]) -> str:
    if len(eq) < 2:
        return '<div class="empty-chart">Insufficient OOS history</div>'
    w, h = 560, 220
    pad_l, pad_r, pad_t, pad_b = 50, 18, 30, 30
    vals = [p["strategy"] for p in eq] + [p["buy_hold"] for p in eq]
    lo, hi = min(vals), max(vals)
    pad = max(0.3, (hi - lo) * 0.12)
    lo -= pad
    hi += pad

    def px(i: int) -> float:
        return pad_l + i / (len(eq) - 1) * (w - pad_l - pad_r)

    def py(v: float) -> float:
        return pad_t + (1.0 - (v - lo) / max(1e-9, hi - lo)) * (h - pad_t - pad_b)

    s_pts = " ".join(f"{px(i):.1f},{py(p['strategy']):.1f}" for i, p in enumerate(eq))
    b_pts = " ".join(f"{px(i):.1f},{py(p['buy_hold']):.1f}" for i, p in enumerate(eq))
    parts = [
        f'<svg viewBox="0 0 {w} {h}" class="svg-chart">',
        '<text x="12" y="18" fill="#cbd5e1" font-size="12" font-weight="600">Walk-Forward OOS Equity Curve (Indexed = 100, Net of 2 bps Cost)</text>',
        f'<line x1="{pad_l}" y1="{py(100):.1f}" x2="{w-pad_r}" y2="{py(100):.1f}" stroke="#334155" stroke-dasharray="3,3"/>',
        f'<text x="{pad_l-6}" y="{py(hi-pad):.1f}" fill="#64748b" font-size="9" text-anchor="end">{hi-pad:.1f}</text>',
        f'<text x="{pad_l-6}" y="{py(lo+pad):.1f}" fill="#64748b" font-size="9" text-anchor="end">{lo+pad:.1f}</text>',
        f'<polyline points="{b_pts}" fill="none" stroke="#64748b" stroke-width="1.8" stroke-dasharray="4,3"/>',
        f'<polyline points="{s_pts}" fill="none" stroke="#10b981" stroke-width="2.4" stroke-linejoin="round"/>',
        f'<text x="{w-pad_r}" y="18" fill="#10b981" font-size="10" text-anchor="end">● Strategy ({eq[-1]["strategy"]:.2f})</text>',
        f'<text x="{w-pad_r-115}" y="18" fill="#94a3b8" font-size="10" text-anchor="end">--- Buy &amp; Hold ({eq[-1]["buy_hold"]:.2f})</text>',
        f'<text x="{pad_l}" y="{h-10}" fill="#64748b" font-size="9">{_esc(eq[0]["timestamp_utc"])}</text>',
        f'<text x="{w-pad_r}" y="{h-10}" fill="#64748b" font-size="9" text-anchor="end">{_esc(eq[-1]["timestamp_utc"])}</text>',
        '</svg>',
    ]
    return "".join(parts)


def _svg_feature_importance(imps: List[Dict[str, Any]]) -> str:
    top = imps[:12]
    row_h = 22
    h = 40 + len(top) * row_h
    w = 560
    left = 158
    plot_w = w - left - 54
    max_v = max([x["importance"] for x in top] + [0.01])

    parts = [
        f'<svg viewBox="0 0 {w} {h}" class="svg-chart">',
        '<text x="12" y="18" fill="#cbd5e1" font-size="12" font-weight="600">Top Predictive Features (Cyan = Sentiment / Alt-Data, Slate = Price / Tech)</text>',
    ]
    for i, item in enumerate(top):
        y = 30 + i * row_h
        bw = (item["importance"] / max_v) * plot_w
        is_alt = "Sentiment" in item["category"]
        col = "#38bdf8" if is_alt else "#64748b"
        parts.append(f'<text x="{left-8}" y="{y+12}" fill="#e2e8f0" font-size="10" text-anchor="end" font-family="ui-monospace,monospace">{_esc(item["feature"])}</text>')
        parts.append(f'<rect x="{left}" y="{y+3}" width="{max(2.0, bw):.1f}" height="12" fill="{col}" rx="2"/>')
        parts.append(f'<text x="{left+bw+6:.1f}" y="{y+12}" fill="#94a3b8" font-size="9.5" font-family="ui-monospace,monospace">{item["importance"]*100:.1f}%</text>')
    parts.append('</svg>')
    return "".join(parts)


def _svg_oos_scatter(val: ValidationBundle) -> str:
    df = val.oos_predictions
    if df.empty:
        return ""
    sample = df.tail(260)
    w, h = 520, 220
    pad_l, pad_r, pad_t, pad_b = 50, 20, 30, 32
    xs = sample["pred_ret"].values * 100.0
    ys = sample["actual_ret"].values * 100.0
    x_lim = max(0.15, float(np.percentile(np.abs(xs), 98)))
    y_lim = max(0.4, float(np.percentile(np.abs(ys), 98)))

    def px(v: float) -> float:
        return pad_l + (max(-x_lim, min(x_lim, v)) + x_lim) / (2 * x_lim) * (w - pad_l - pad_r)

    def py(v: float) -> float:
        return pad_t + (1.0 - (max(-y_lim, min(y_lim, v)) + y_lim) / (2 * y_lim)) * (h - pad_t - pad_b)

    parts = [
        f'<svg viewBox="0 0 {w} {h}" class="svg-chart">',
        f'<text x="12" y="18" fill="#cbd5e1" font-size="12" font-weight="600">OOS Predicted vs Actual n+1 Return % ({_esc(val.best_model_name)})</text>',
        f'<line x1="{pad_l}" y1="{py(0):.1f}" x2="{w-pad_r}" y2="{py(0):.1f}" stroke="#334155" stroke-dasharray="3,3"/>',
        f'<line x1="{px(0):.1f}" y1="{pad_t}" x2="{px(0):.1f}" y2="{h-pad_b}" stroke="#334155" stroke-dasharray="3,3"/>',
        f'<text x="{w/2:.1f}" y="{h-8}" fill="#64748b" font-size="10" text-anchor="middle">Predicted Return (%)</text>',
        f'<text x="14" y="{h/2:.1f}" fill="#64748b" font-size="10" text-anchor="middle" transform="rotate(-90, 14, {h/2:.1f})">Actual (%)</text>',
    ]
    for xv, yv in zip(xs, ys):
        hit = (xv >= 0 and yv >= 0) or (xv < 0 and yv < 0)
        col = "#10b981" if hit else "#f43f5e"
        parts.append(f'<circle cx="{px(xv):.1f}" cy="{py(yv):.1f}" r="3" fill="{col}" fill-opacity="0.58"/>')
    parts.append('</svg>')
    return "".join(parts)


def _render_ticker_card(r: TickerReport) -> str:
    dir_cls = "bull" if r.direction == "BULLISH" else ("bear" if r.direction == "BEARISH" else "neu")
    pos_cls = "pos-long" if r.position == "LONG" else ("pos-short" if r.position == "SHORT" else "pos-hold")
    chg_cls = "txt-bull" if r.price_change_1d_pct >= 0 else "txt-bear"
    f_1h = r.forecast_intraday_n1
    f_1d = r.forecast_daily_n1
    alert_html = f'<span class="pill alert">{_esc(r.contrarian_flag.replace("_", " "))}</span>' if r.contrarian_flag else ""

    src_rows = []
    for sb in r.source_breakdown:
        pct = min(100.0, abs(sb.weighted_sentiment) * 100.0)
        scol = "#10b981" if sb.weighted_sentiment >= 0.12 else ("#f43f5e" if sb.weighted_sentiment <= -0.12 else "#f59e0b")
        src_rows.append(
            f'<div class="src-row">'
            f'<span class="src-name">{_esc(sb.display_name)}</span>'
            f'<span class="src-cnt">{sb.mention_count}</span>'
            f'<div class="bar-track"><div class="bar-fill" style="width:{pct:.0f}%;background:{scol}"></div></div>'
            f'<span class="src-val" style="color:{scol}">{sb.weighted_sentiment:+.2f}</span>'
            f'</div>'
        )

    news_items = []
    for n in r.top_news[:3]:
        nc = "bull" if n["sentiment"] >= 0.12 else ("bear" if n["sentiment"] <= -0.12 else "neu")
        news_items.append(
            f'<div class="feed-item">'
            f'<span class="mini-badge {nc}">{n["sentiment"]:+.2f}</span> '
            f'<a href="{_esc(n["url"])}" target="_blank" rel="noopener">{_esc(n["title"])}</a>'
            f'<span class="feed-meta">{_esc(n["domain"])} · {_esc(n["ts"])}</span>'
            f'</div>'
        )

    post_items = []
    for p in r.top_posts[:3]:
        pc = "bull" if p["sentiment"] >= 0.12 else ("bear" if p["sentiment"] <= -0.12 else "neu")
        post_items.append(
            f'<div class="feed-item">'
            f'<span class="mini-badge {pc}">{p["sentiment"]:+.2f}</span> '
            f'<span class="post-text">{_esc(p["text"])}</span>'
            f'<span class="feed-meta">{_esc(p["source"])} · ♥ {p["likes"]} · ↻ {p["reposts"]} · 👁 {p["views"]} · {_esc(p["ts"])}</span>'
            f'</div>'
        )

    oos_line = "—"
    if f_1h.latest_oos_actual_price is not None and f_1h.latest_oos_predicted_price is not None:
        oos_line = (
            f'Pred {f_1h.latest_oos_predicted_price:,.2f} vs Act {f_1h.latest_oos_actual_price:,.2f} '
            f'({f_1h.latest_oos_error_pct:+.2f}% err)'
        )

    return f"""
    <article class="ticker-card"
      data-exchange="{_esc(r.exchange)}"
      data-ticker="{_esc(r.ticker)}"
      data-name="{_esc(r.asset_name.lower())} {_esc(r.local_name.lower())}"
      data-position="{_esc(r.position)}"
      data-mentions="{r.social_mentions}"
      data-sentiment="{r.composite_sentiment:.4f}"
      data-forecast="{f_1h.predicted_return_pct:.4f}"
      data-engagement="{r.total_engagement}">
      <div class="card-head" onclick="toggleCard(this)">
        <div class="ch-left">
          <div class="ticker-row">
            <span class="tk-code">{_esc(r.ticker)}</span>
            <span class="tk-name">{_esc(r.asset_name)}</span>
            <span class="tk-local">{_esc(r.local_name)}</span>
            <span class="pill dir-{dir_cls}">{_esc(r.direction)}</span>
            <span class="pill {pos_cls}">{_esc(r.position)}{f' {r.position_size_pct:.1f}%' if r.position_size_pct > 0 else ''}</span>
            {alert_html}
          </div>
          <div class="tk-sub">{_esc(r.sector)} · Buzz Z: <b>{r.buzz_zscore:+.2f}</b> · RSI-14: <b>{r.rsi_14:.1f}</b> · Div (Retail-News): <b>{r.retail_news_divergence:+.2f}</b></div>
        </div>
        <div class="ch-metrics">
          <div class="metric"><span class="m-lbl">Price</span><span class="m-val">{r.current_price:,.2f} <small>{_esc(r.currency)}</small></span><span class="m-sub {chg_cls}">1D {r.price_change_1d_pct:+.2f}% · 10D {r.price_change_10d_pct:+.2f}%</span></div>
          <div class="metric"><span class="m-lbl">Mentions (10d)</span><span class="m-val">{r.social_mentions}</span><span class="m-sub">{r.news_mentions} news · {r.total_engagement:,} eng</span></div>
          <div class="metric"><span class="m-lbl">Composite Sent</span><span class="m-val txt-{dir_cls}">{r.composite_sentiment:+.2f}</span><span class="m-sub">Soc {r.weighted_social_sentiment:+.2f} · News {r.news_sentiment:+.2f}</span></div>
          <div class="metric"><span class="m-lbl">n+1 Target (1h)</span><span class="m-val txt-{'bull' if f_1h.predicted_return_pct>=0 else 'bear'}">{f_1h.predicted_price:,.2f}</span><span class="m-sub">{f_1h.predicted_return_pct:+.2f}% [{f_1h.interval_low:,.1f}–{f_1h.interval_high:,.1f}]</span></div>
        </div>
        <div class="caret">▾</div>
      </div>

      <div class="card-body">
        <div class="cb-grid">
          <div class="cb-box">
            <h4>Support / Resistance Ladder (Purple ◆ = n+1 Forecast)</h4>
            {_svg_sr_ladder(r)}
            <div class="kv-row">
              <span>S2: <b>{r.sr_levels.s2:,.2f}</b></span>
              <span>S1: <b class="txt-bull">{r.sr_levels.s1:,.2f}</b></span>
              <span>Pivot: <b>{r.sr_levels.pivot:,.2f}</b></span>
              <span>POC: <b>{r.sr_levels.poc_price:,.2f}</b></span>
              <span>R1: <b class="txt-bear">{r.sr_levels.r1:,.2f}</b></span>
              <span>R2: <b>{r.sr_levels.r2:,.2f}</b></span>
            </div>
            <div class="kv-row muted">
              <span>Stop Loss: <b>{r.stop_loss:,.2f}</b></span>
              <span>Take Profit: <b>{r.take_profit:,.2f}</b></span>
              <span>R:R: <b>{r.risk_reward_ratio:.2f}x</b></span>
              <span>ATR-14: <b>{r.sr_levels.atr_14:,.2f}</b></span>
            </div>
          </div>

          <div class="cb-box">
            <h4>10-Day Price vs Sentiment Overlay</h4>
            {_svg_sparkline(r.price_series)}
            <div class="kv-row muted">
              <span>n+1 Daily Close ({_esc(f_1d.model_name)}): <b>{f_1d.predicted_price:,.2f}</b> ({f_1d.predicted_return_pct:+.2f}%)</span>
              <span>Latest OOS Check: <b>{oos_line}</b></span>
            </div>
          </div>

          <div class="cb-box">
            <h4>Multi-Source Sentiment Breakdown</h4>
            {"".join(src_rows)}
            <p class="thesis">{_esc(r.thesis)}</p>
          </div>
        </div>

        <div class="cb-feeds">
          <div class="cb-box">
            <h4>Recent Exa.ai News</h4>
            {"".join(news_items) or '<div class="empty-chart">No news items</div>'}
          </div>
          <div class="cb-box">
            <h4>Top-Engaged Social Posts (UTC Aligned)</h4>
            {"".join(post_items) or '<div class="empty-chart">No social posts</div>'}
          </div>
        </div>
      </div>
    </article>
    """


def render_html_dashboard(
    reports: List[TickerReport],
    intraday_val: ValidationBundle,
    daily_val: ValidationBundle,
    provenance_summary: Dict[str, Any],
    output_path: Path,
) -> Path:
    hk_reports = sorted([r for r in reports if r.exchange == "HKEX"], key=lambda x: x.social_mentions, reverse=True)
    kr_reports = sorted([r for r in reports if r.exchange == "KRX"], key=lambda x: x.social_mentions, reverse=True)

    total_mentions = sum(r.social_mentions for r in reports)
    total_news = sum(r.news_mentions for r in reports)
    hk_avg = float(np.mean([r.composite_sentiment for r in hk_reports])) if hk_reports else 0.0
    kr_avg = float(np.mean([r.composite_sentiment for r in kr_reports])) if kr_reports else 0.0

    best_m = next((m for m in intraday_val.metrics_table if m["model"] == intraday_val.best_model_name), intraday_val.metrics_table[0])
    ab = intraday_val.ablation_summary

    prov_cls = "prov-demo" if provenance_summary.get("is_demo") else "prov-live"
    prov_text = (
        "SYNTHETIC DEMO MODE — Deterministic mock posts/news/prices for offline verification. "
        "Add APIFY_TOKEN & EXA_API_KEY in .env and run `--mode live` for live scraping."
        if provenance_summary.get("is_demo")
        else f"LIVE PIPELINE — Social: {provenance_summary.get('social_origin')} · News: {provenance_summary.get('news_origin')} · Market: {provenance_summary.get('market_origin')}"
    )

    val_rows_html = []
    for m in intraday_val.metrics_table:
        is_best = m["model"] == intraday_val.best_model_name
        val_rows_html.append(
            f'<tr class="{"best-row" if is_best else ""}">'
            f'<td><strong>{_esc(m["model"])}</strong>{" ★" if is_best else ""}</td>'
            f'<td>{m["rmse_pct"]:.4f}%</td>'
            f'<td>{m["mae_pct"]:.4f}%</td>'
            f'<td>{m["mape_price_pct"]:.4f}%</td>'
            f'<td class="{"txt-bull" if m["directional_acc_pct"]>50 else ""}">{m["directional_acc_pct"]:.2f}%</td>'
            f'<td class="{"txt-bull" if m["spearman_ic"]>0 else "txt-bear"}">{m["spearman_ic"]:+.4f}</td>'
            f'<td>{m["sharpe_ann"]:+.2f}</td>'
            f'<td>{m["cum_return_pct"]:+.2f}%</td>'
            f'<td>{m["max_drawdown_pct"]:.2f}%</td>'
            f'<td>{"✓" if m.get("beat_naive_rmse") else "—"}</td>'
            f'</tr>'
        )

    ab_html = ""
    if ab:
        ab_html = f"""
        <div class="ablation-card">
          <h4>Sentiment Alpha Ablation (Ridge, Identical Walk-Forward Splits)</h4>
          <div class="ab-grid">
            <div><span class="m-lbl">Price-Only IC</span><span class="m-val">{ab['price_only']['spearman_ic']:+.4f}</span></div>
            <div><span class="m-lbl">Price + Sentiment IC</span><span class="m-val txt-bull">{ab['price_plus_sentiment']['spearman_ic']:+.4f}</span></div>
            <div><span class="m-lbl">IC Lift</span><span class="m-val {'txt-bull' if ab['ic_delta']>=0 else 'txt-bear'}">{ab['ic_delta']:+.4f}</span></div>
            <div><span class="m-lbl">Dir Acc Lift</span><span class="m-val {'txt-bull' if ab['dir_acc_delta_pct']>=0 else 'txt-bear'}">{ab['dir_acc_delta_pct']:+.2f} pp</span></div>
            <div><span class="m-lbl">RMSE Delta</span><span class="m-val {'txt-bull' if ab['rmse_delta_pct']<=0 else 'txt-bear'}">{ab['rmse_delta_pct']:+.4f}%</span></div>
          </div>
        </div>
        """

    check_rows_html = []
    for r in sorted(reports, key=lambda x: (x.exchange, abs(x.forecast_intraday_n1.latest_oos_error_pct or 99.0))):
        f1 = r.forecast_intraday_n1
        fd = r.forecast_daily_n1
        if f1.latest_oos_actual_price is None or f1.latest_oos_predicted_price is None:
            continue
        err = f1.latest_oos_error_pct or 0.0
        err_cls = "txt-bull" if abs(err) <= 0.6 else ("txt-neu" if abs(err) <= 1.0 else "txt-bear")
        check_rows_html.append(
            f'<tr><td><code>{_esc(r.exchange)}</code></td>'
            f'<td><strong>{_esc(r.ticker)}</strong></td>'
            f'<td style="text-align:left">{_esc(r.asset_name)}</td>'
            f'<td>{f1.latest_oos_predicted_price:,.2f} {_esc(r.currency)}</td>'
            f'<td>{f1.latest_oos_actual_price:,.2f} {_esc(r.currency)}</td>'
            f'<td class="{err_cls}">{err:+.2f}%</td>'
            f'<td>{f1.predicted_price:,.2f} ({f1.predicted_return_pct:+.2f}%)</td>'
            f'<td>{fd.predicted_price:,.2f} ({fd.predicted_return_pct:+.2f}%)</td></tr>'
        )

    actor_rows = []
    for src_key, src_info in provenance_summary.get("actors", {}).items():
        actor_rows.append(
            f'<tr><td><code>{_esc(src_key)}</code></td><td>{_esc(src_info.get("exchange",""))}</td>'
            f'<td><code>{_esc(src_info.get("actor_id",""))}</code></td><td>{_esc(src_info.get("display_name",""))}</td></tr>'
        )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>HengSeng &amp; KRX Sentiment Price Prediction Dashboard</title>
<style>
  :root {{
    --bg: #080c14;
    --panel: #101724;
    --panel2: #151e30;
    --border: #233048;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --bull: #10b981;
    --bear: #f43f5e;
    --neu: #f59e0b;
    --cyan: #38bdf8;
    --purple: #a855f7;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: radial-gradient(circle at top right, #101d36 0%, var(--bg) 48%);
    color: var(--text); line-height: 1.45;
  }}
  .wrap {{ max-width: 1380px; margin: 0 auto; padding: 22px 24px 60px; }}
  header {{ display: flex; justify-content: space-between; align-items: flex-end; gap: 16px; flex-wrap: wrap; margin-bottom: 14px; }}
  h1 {{ margin: 0; font-size: 24px; letter-spacing: -0.02em; }}
  .subtitle {{ color: var(--muted); font-size: 13px; margin-top: 4px; }}
  .prov-banner {{
    padding: 10px 14px; border-radius: 10px; font-size: 12.5px; margin-bottom: 18px;
    border: 1px solid var(--border); display: flex; align-items: center; gap: 10px;
  }}
  .prov-demo {{ background: rgba(245,158,11,0.12); border-color: rgba(245,158,11,0.45); color: #fcd34d; }}
  .prov-live {{ background: rgba(16,185,129,0.12); border-color: rgba(16,185,129,0.45); color: #6ee7b7; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 12px; margin-bottom: 18px; }}
  .kpi {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 14px 16px;
  }}
  .kpi .lbl {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }}
  .kpi .val {{ font-size: 22px; font-weight: 700; margin-top: 4px; font-variant-numeric: tabular-nums; }}
  .kpi .sub {{ font-size: 11.5px; color: var(--muted); margin-top: 2px; }}
  .charts-row {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-bottom: 18px; }}
  .chart-card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 14px; }}
  .svg-chart, .svg-ladder, .svg-spark {{ width: 100%; height: auto; display: block; }}
  .controls {{
    display: flex; flex-wrap: wrap; gap: 10px; align-items: center; justify-content: space-between;
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 12px 14px; margin-bottom: 20px;
  }}
  .ctrl-group {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }}
  select, input[type=search], button.flt {{
    background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 7px 11px; font-size: 12.5px; cursor: pointer;
  }}
  button.flt.active {{ background: #1d4ed8; border-color: #3b82f6; color: #fff; }}
  h2.ex-title {{
    font-size: 17px; margin: 26px 0 10px; display: flex; align-items: center; justify-content: space-between;
    border-bottom: 1px solid var(--border); padding-bottom: 8px;
  }}
  .ex-sub {{ font-size: 12px; font-weight: 400; color: var(--muted); }}
  .ticker-list {{ display: flex; flex-direction: column; gap: 10px; }}
  .ticker-card {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px; overflow: hidden;
    transition: border-color 0.15s ease;
  }}
  .ticker-card:hover {{ border-color: #3b4f73; }}
  .card-head {{
    display: flex; justify-content: space-between; align-items: center; gap: 16px;
    padding: 14px 16px; cursor: pointer; flex-wrap: wrap;
  }}
  .ch-left {{ flex: 1 1 320px; min-width: 260px; }}
  .ticker-row {{ display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }}
  .tk-code {{ font-family: ui-monospace, monospace; font-weight: 700; font-size: 15px; color: var(--cyan); }}
  .tk-name {{ font-weight: 600; font-size: 14px; }}
  .tk-local {{ color: var(--muted); font-size: 12.5px; }}
  .tk-sub {{ color: var(--muted); font-size: 11.5px; margin-top: 4px; }}
  .pill {{ font-size: 10.5px; font-weight: 700; padding: 2px 7px; border-radius: 999px; letter-spacing: 0.03em; }}
  .dir-bull, .pos-long {{ background: rgba(16,185,129,0.16); color: #34d399; border: 1px solid rgba(16,185,129,0.35); }}
  .dir-bear, .pos-short {{ background: rgba(244,63,94,0.16); color: #fb7185; border: 1px solid rgba(244,63,94,0.35); }}
  .dir-neu, .pos-hold {{ background: rgba(245,158,11,0.14); color: #fbbf24; border: 1px solid rgba(245,158,11,0.3); }}
  .pill.alert {{ background: rgba(168,85,247,0.16); color: #d8b4fe; border: 1px solid rgba(168,85,247,0.4); }}
  .ch-metrics {{ display: grid; grid-template-columns: repeat(4, minmax(120px, 1fr)); gap: 12px; flex: 1 1 520px; }}
  .metric {{ display: flex; flex-direction: column; text-align: right; font-variant-numeric: tabular-nums; }}
  .m-lbl {{ font-size: 10.5px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
  .m-val {{ font-size: 14.5px; font-weight: 700; margin-top: 1px; }}
  .m-sub {{ font-size: 11px; color: var(--muted); }}
  .txt-bull {{ color: var(--bull); }}
  .txt-bear {{ color: var(--bear); }}
  .txt-neu {{ color: var(--neu); }}
  .caret {{ color: var(--muted); font-size: 16px; padding-left: 6px; transition: transform 0.2s; }}
  .ticker-card.open .caret {{ transform: rotate(180deg); }}
  .card-body {{ display: none; border-top: 1px solid var(--border); padding: 14px 16px 16px; background: #0c121e; }}
  .ticker-card.open .card-body {{ display: block; }}
  .cb-grid {{ display: grid; grid-template-columns: 1.1fr 1.1fr 1fr; gap: 12px; margin-bottom: 12px; }}
  .cb-feeds {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }}
  .cb-box {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 12px; }}
  .cb-box h4 {{ margin: 0 0 8px; font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }}
  .kv-row {{ display: flex; flex-wrap: wrap; gap: 10px; font-size: 11.5px; margin-top: 6px; font-variant-numeric: tabular-nums; }}
  .kv-row.muted {{ color: var(--muted); }}
  .src-row {{ display: grid; grid-template-columns: 130px 26px 1fr 44px; align-items: center; gap: 8px; font-size: 11.5px; margin: 6px 0; }}
  .bar-track {{ height: 7px; background: #1e293b; border-radius: 99px; overflow: hidden; }}
  .bar-fill {{ height: 100%; border-radius: 99px; }}
  .src-cnt {{ color: var(--muted); text-align: right; font-variant-numeric: tabular-nums; }}
  .src-val {{ text-align: right; font-family: ui-monospace, monospace; font-weight: 600; }}
  .thesis {{ font-size: 12px; color: #cbd5e1; margin: 10px 0 0; padding-top: 8px; border-top: 1px solid var(--border); }}
  .feed-item {{ font-size: 12px; padding: 6px 0; border-bottom: 1px solid rgba(35,48,72,0.6); }}
  .feed-item:last-child {{ border-bottom: none; }}
  .feed-item a {{ color: #93c5fd; text-decoration: none; }}
  .feed-item a:hover {{ text-decoration: underline; }}
  .feed-meta {{ display: block; font-size: 10.5px; color: var(--muted); margin-top: 2px; }}
  .mini-badge {{ font-family: ui-monospace, monospace; font-size: 10px; font-weight: 700; padding: 1px 5px; border-radius: 4px; }}
  .mini-badge.bull {{ background: rgba(16,185,129,0.2); color: #34d399; }}
  .mini-badge.bear {{ background: rgba(244,63,94,0.2); color: #fb7185; }}
  .mini-badge.neu {{ background: rgba(245,158,11,0.2); color: #fbbf24; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; font-variant-numeric: tabular-nums; }}
  th, td {{ padding: 9px 10px; text-align: right; border-bottom: 1px solid var(--border); }}
  th:first-child, td:first-child {{ text-align: left; }}
  th {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); background: var(--panel2); }}
  tr.best-row {{ background: rgba(16,185,129,0.09); }}
  .ablation-card {{
    background: var(--panel2); border: 1px solid rgba(56,189,248,0.35); border-radius: 10px;
    padding: 12px 14px; margin-top: 12px;
  }}
  .ablation-card h4 {{ margin: 0 0 8px; font-size: 12px; color: var(--cyan); }}
  .ab-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 10px; }}
  .audit-list {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 8px; font-size: 12px; margin-top: 10px; }}
  .audit-item {{ background: var(--panel2); border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; color: #cbd5e1; }}
  .empty-chart {{ color: var(--muted); font-size: 12px; padding: 14px 0; text-align: center; }}
  code {{ font-family: ui-monospace, monospace; font-size: 11.5px; color: var(--cyan); }}
  footer {{ margin-top: 32px; text-align: center; font-size: 11.5px; color: var(--muted); }}
  @media (max-width: 980px) {{
    .charts-row, .cb-grid, .cb-feeds {{ grid-template-columns: 1fr; }}
    .ch-metrics {{ grid-template-columns: repeat(2, 1fr); }}
    .metric {{ text-align: left; }}
  }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>HengSeng &amp; KRX Sentiment Price Prediction Agent</h1>
      <div class="subtitle">Multi-Source Alternative Data (Apify) + Exa.ai News Sentiment · Strict UTC Walk-Forward n+1 Validation</div>
    </div>
    <div class="subtitle">Generated: {datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")}</div>
  </header>

  <div class="prov-banner {prov_cls}">
    <strong>{'⚠ DEMO' if provenance_summary.get('is_demo') else '● LIVE'}</strong>
    <span>{_esc(prov_text)}</span>
  </div>

  <section class="kpi-grid">
    <div class="kpi"><div class="lbl">10D Social Mentions</div><div class="val">{total_mentions:,}</div><div class="sub">Across 10 tickers · 4 source feeds</div></div>
    <div class="kpi"><div class="lbl">Exa.ai News Articles</div><div class="val">{total_news:,}</div><div class="sub">UTC-aligned domain-filtered news</div></div>
    <div class="kpi"><div class="lbl">HKEX Avg Sentiment</div><div class="val txt-{'bull' if hk_avg>=0 else 'bear'}">{hk_avg:+.2f}</div><div class="sub">LIHKG + Telegram + Exa News</div></div>
    <div class="kpi"><div class="lbl">KRX Avg Sentiment</div><div class="val txt-{'bull' if kr_avg>=0 else 'bear'}">{kr_avg:+.2f}</div><div class="sub">Naver Board + Telegram + Exa News</div></div>
    <div class="kpi"><div class="lbl">Best OOS Model (1h)</div><div class="val" style="font-size:17px">{_esc(intraday_val.best_model_name)}</div><div class="sub">Hit Rate {best_m['directional_acc_pct']:.1f}% · IC {best_m['spearman_ic']:+.3f}</div></div>
    <div class="kpi"><div class="lbl">OOS Strategy Sharpe</div><div class="val txt-{'bull' if best_m['sharpe_ann']>=0 else 'bear'}">{best_m['sharpe_ann']:+.2f}</div><div class="sub">Net 2 bps · Max DD {best_m['max_drawdown_pct']:.2f}%</div></div>
  </section>

  <section class="charts-row">
    <div class="chart-card">{_svg_sentiment_bars(reports, "Composite Sentiment by Ticker (◆ Blue Diamond = Exa News Sentiment)")}</div>
    <div class="chart-card">{_svg_bubble_chart(reports)}</div>
  </section>

  <section class="controls">
    <div class="ctrl-group">
      <label style="font-size:12px;color:var(--muted)">Sort per exchange:</label>
      <select id="sortSelect" onchange="applyControls()">
        <option value="mentions">Social Mentions (High → Low)</option>
        <option value="sentiment">Composite Sentiment (Bull → Bear)</option>
        <option value="forecast">n+1 Predicted Return (%)</option>
        <option value="engagement">Total Engagement</option>
      </select>
      <input type="search" id="searchBox" placeholder="Filter ticker or name..." oninput="applyControls()"/>
    </div>
    <div class="ctrl-group">
      <button class="flt active" data-pos="ALL" onclick="setPosFilter(this)">ALL</button>
      <button class="flt" data-pos="LONG" onclick="setPosFilter(this)">LONG</button>
      <button class="flt" data-pos="SHORT" onclick="setPosFilter(this)">SHORT</button>
      <button class="flt" data-pos="HOLD" onclick="setPosFilter(this)">HOLD</button>
      <button class="flt" onclick="expandAll()">Expand / Collapse</button>
    </div>
  </section>

  <h2 class="ex-title">
    <span>HKEX · Hang Seng (Hong Kong)</span>
    <span class="ex-sub">Sources: LIHKG (連登) · Futu/Moomoo · HK Discuss · AAStocks · Telegram · Exa.ai News</span>
  </h2>
  <section class="ticker-list" id="list-HKEX">
    {"".join(_render_ticker_card(r) for r in hk_reports)}
  </section>

  <h2 class="ex-title">
    <span>KRX · KOSPI (South Korea)</span>
    <span class="ex-sub">Sources: Naver Finance (종목토론실) · Telegram · Exa.ai News</span>
  </h2>
  <section class="ticker-list" id="list-KRX">
    {"".join(_render_ticker_card(r) for r in kr_reports)}
  </section>

  <h2 class="ex-title">
    <span>Latest Out-of-Sample n+1 Prediction vs. Actual Check</span>
    <span class="ex-sub">Verified against the most recent completed bar per ticker</span>
  </h2>
  <section class="chart-card" style="margin-bottom:14px">
    <div style="overflow-x:auto">
      <table>
        <thead>
          <tr>
            <th>Exch</th><th>Ticker</th><th style="text-align:left">Asset</th>
            <th>OOS Predicted n+1</th><th>OOS Actual n+1</th><th>Error (%)</th>
            <th>Next Bar Target (1h)</th><th>Next Close Target (1d)</th>
          </tr>
        </thead>
        <tbody>{"".join(check_rows_html)}</tbody>
      </table>
    </div>
  </section>

  <h2 class="ex-title">
    <span>Out-of-Sample Walk-Forward Validation (n+1 Return Prediction)</span>
    <span class="ex-sub">{intraday_val.split_metadata.get('n_folds',6)} expanding folds · embargo = 1 bar · {best_m['n_oos']} OOS predictions</span>
  </h2>
  <section class="chart-card" style="margin-bottom:14px">
    <div style="overflow-x:auto">
      <table>
        <thead>
          <tr>
            <th>Model</th><th>RMSE (%)</th><th>MAE (%)</th><th>MAPE Price (%)</th>
            <th>Dir Acc (%)</th><th>Spearman IC</th><th>Sharpe (Ann)</th>
            <th>Cum Ret</th><th>Max DD</th><th>Beats Naive</th>
          </tr>
        </thead>
        <tbody>{"".join(val_rows_html)}</tbody>
      </table>
    </div>
    {ab_html}
  </section>

  <section class="charts-row">
    <div class="chart-card">{_svg_equity_curve(intraday_val.equity_curve)}</div>
    <div class="chart-card">{_svg_oos_scatter(intraday_val)}</div>
  </section>

  <section class="charts-row">
    <div class="chart-card">{_svg_feature_importance(intraday_val.feature_importances)}</div>
    <div class="chart-card">
      <div style="font-size:12px;font-weight:600;color:#cbd5e1;margin-bottom:8px">Leakage Prevention Audit &amp; Apify Actor Registry</div>
      <table>
        <thead><tr><th>Source Key</th><th>Exch</th><th>Apify Actor ID</th><th>Platform</th></tr></thead>
        <tbody>{"".join(actor_rows)}</tbody>
      </table>
      <div class="audit-list">
        <div class="audit-item">✓ Strict UTC alignment: events &le; bar close <code>t</code> predict <code>t+1</code></div>
        <div class="audit-item">✓ Chronological expanding splits grouped by unique UTC timestamp</div>
        <div class="audit-item">✓ 1-bar embargo gap between train end and test fold start</div>
        <div class="audit-item">✓ Scalers &amp; imputers fit strictly inside training folds</div>
      </div>
    </div>
  </section>

  <footer>
    CrowdWisdomTrading Internship Assessment · Reproducible Pipeline with Apify + Exa.ai + Walk-Forward ML · Built with Python
  </footer>
</div>

<script>
  let activePos = "ALL";
  let allOpen = false;
  function toggleCard(head) {{
    head.parentElement.classList.toggle("open");
  }}
  function expandAll() {{
    allOpen = !allOpen;
    document.querySelectorAll(".ticker-card").forEach(c => c.classList.toggle("open", allOpen));
  }}
  function setPosFilter(btn) {{
    document.querySelectorAll("button.flt[data-pos]").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    activePos = btn.dataset.pos;
    applyControls();
  }}
  function applyControls() {{
    const sortBy = document.getElementById("sortSelect").value;
    const q = document.getElementById("searchBox").value.trim().toLowerCase();
    ["list-HKEX", "list-KRX"].forEach(id => {{
      const box = document.getElementById(id);
      const cards = Array.from(box.querySelectorAll(".ticker-card"));
      cards.sort((a, b) => parseFloat(b.dataset[sortBy]) - parseFloat(a.dataset[sortBy]));
      cards.forEach(c => {{
        const matchPos = (activePos === "ALL" || c.dataset.position === activePos);
        const matchQ = (!q || c.dataset.ticker.toLowerCase().includes(q) || c.dataset.name.includes(q));
        c.style.display = (matchPos && matchQ) ? "" : "none";
        box.appendChild(c);
      }});
    }});
  }}
  // Open first card in HKEX by default to showcase analytics
  const firstCard = document.querySelector("#list-HKEX .ticker-card");
  if (firstCard) firstCard.classList.add("open");
</script>
</body>
</html>
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html_doc, encoding="utf-8")
    return output_path
