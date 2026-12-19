"""End-to-end pipeline orchestrator: Ingestion -> Sentiment -> Features -> Walk-Forward ML -> Reports."""

from __future__ import annotations

import argparse
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from src.analytics.features import FEATURE_COLUMNS, build_aligned_panel, build_daily_panel
from src.analytics.sentiment import SentimentScorer
from src.analytics.signals import detect_contrarian_flag, recommend_position
from src.analytics.technicals import compute_support_resistance
from src.config import ROOT_DIR, RuntimeConfig, load_config
from src.ingestion.apify_client import ApifyRunner
from src.ingestion.demo_data import generate_demo_bundle
from src.ingestion.exa_news import ExaNewsClient
from src.ingestion.market_data import fetch_yahoo_bars
from src.ingestion.social_sources import (
    scrape_hk_community_via_exa,
    scrape_lihkg,
    scrape_naver_boards,
    scrape_telegram_exchange,
)
from src.modeling.predictor import DAILY_FEATURES, run_walk_forward_pipeline
from src.models_schema import (
    AssetConfig,
    NewsArticle,
    PriceBar,
    SocialPost,
    SourceSentimentBreakdown,
    TickerReport,
)
from src.reporting.html_dashboard import render_html_dashboard
from src.reporting.report_builder import export_tabular_and_json

logger = logging.getLogger("hengseng_pipeline")


def _ingest_data(
    cfg: RuntimeConfig,
    mode: str,
    days: int,
    use_cache: bool = True,
) -> Tuple[
    Dict[str, List[PriceBar]],
    Dict[str, List[PriceBar]],
    List[SocialPost],
    List[NewsArticle],
    Dict[str, Any],
]:
    resolved_mode = mode
    if mode == "auto":
        resolved_mode = "live" if (cfg.has_apify and cfg.has_exa) else "demo"
        if resolved_mode == "demo":
            logger.warning(
                "APIFY_TOKEN / EXA_API_KEY not found in .env — running in clearly-labeled SYNTHETIC DEMO mode. "
                "Add keys to .env and pass `--mode live` for live ingestion."
            )

    actors_map = cfg.actors_cfg["apify"]["sources"]
    actor_registry = {
        k: {
            "exchange": v.get("exchange", ""),
            "actor_id": v.get("actor_id", ""),
            "display_name": v.get("display_name", k),
        }
        for k, v in actors_map.items()
        if v.get("enabled_by_default", True)
    }

    if resolved_mode == "demo":
        daily_bars, hourly_bars, posts, news = generate_demo_bundle(cfg.assets, days=days, seed=42)
        provenance = {
            "mode": "demo",
            "is_demo": True,
            "social_origin": "synthetic_demo",
            "news_origin": "synthetic_demo",
            "market_origin": "synthetic_demo",
            "actors": actor_registry,
        }
        return daily_bars, hourly_bars, posts, news, provenance

    # LIVE MODE
    if not cfg.has_apify or not cfg.has_exa:
        missing = []
        if not cfg.has_apify:
            missing.append("APIFY_TOKEN")
        if not cfg.has_exa:
            missing.append("EXA_API_KEY")
        raise RuntimeError(
            f"Live mode requires {', '.join(missing)} in .env. "
            "Copy .env.example to .env and populate tokens, or use `--mode demo`."
        )

    end_utc = datetime.now(timezone.utc)
    cutoff_utc = end_utc - timedelta(days=days)

    # 1) Market bars via Yahoo Finance
    daily_bars: Dict[str, List[PriceBar]] = {}
    hourly_bars: Dict[str, List[PriceBar]] = {}
    for asset in cfg.assets:
        daily_bars[asset.ticker] = fetch_yahoo_bars(
            asset, interval="1d", range_str="6mo", cache_dir=cfg.cache_dir, use_cache=use_cache
        )
        hourly_bars[asset.ticker] = fetch_yahoo_bars(
            asset, interval="1h", range_str="1mo", cache_dir=cfg.cache_dir, use_cache=use_cache
        )

    # 2) Social posts via Apify (2 sources per exchange)
    runner = ApifyRunner(
        token=cfg.apify_token,
        base_url=cfg.actors_cfg["apify"]["base_url"],
        timeout_seconds=int(cfg.actors_cfg["apify"].get("timeout_seconds", 180)),
        cache_dir=cfg.cache_dir,
        use_cache=use_cache,
    )
    hk_assets = cfg.assets_for("HKEX")
    kr_assets = cfg.assets_for("KRX")

    posts: List[SocialPost] = []
    posts.extend(scrape_lihkg(runner, actors_map["lihkg"], hk_assets, cutoff_utc))
    posts.extend(
        scrape_hk_community_via_exa(
            cfg.exa_api_key,
            hk_assets,
            cutoff_utc,
            end_utc,
            endpoint=cfg.actors_cfg["exa"]["endpoint"],
        )
    )
    posts.extend(scrape_telegram_exchange(runner, actors_map["telegram_hk"], "telegram_hk", "HKEX", hk_assets, cutoff_utc))
    posts.extend(scrape_naver_boards(runner, actors_map["naver_board"], kr_assets, cutoff_utc))
    posts.extend(scrape_telegram_exchange(runner, actors_map["telegram_kr"], "telegram_kr", "KRX", kr_assets, cutoff_utc))

    # 3) News via Exa.ai
    exa_cfg = cfg.actors_cfg["exa"]
    exa_client = ExaNewsClient(
        api_key=cfg.exa_api_key,
        endpoint=exa_cfg["endpoint"],
        search_type=exa_cfg.get("search_type", "auto"),
        num_results=int(exa_cfg.get("num_results_per_ticker", 12)),
        cache_dir=cfg.cache_dir,
        use_cache=use_cache,
    )
    news = exa_client.fetch_all_news(
        cfg.assets, cutoff_utc, end_utc, exa_cfg.get("preferred_domains", {})
    )

    social_origins = sorted({p.origin for p in posts}) if posts else ["none"]
    provenance = {
        "mode": "live",
        "is_demo": False,
        "social_origin": ", ".join(social_origins),
        "news_origin": "exa_live" if news else "none",
        "market_origin": "yahoo_live",
        "actors": actor_registry,
    }
    return daily_bars, hourly_bars, posts, news, provenance


def _build_ticker_reports(
    cfg: RuntimeConfig,
    daily_bars: Dict[str, List[PriceBar]],
    panel_1h,
    posts: List[SocialPost],
    news: List[NewsArticle],
    intraday_forecasts: Dict[str, Any],
    daily_forecasts: Dict[str, Any],
    provenance_label: str,
) -> List[TickerReport]:
    display_names = {
        "lihkg": "LIHKG (連登)",
        "futu_moomoo": "Futu / Moomoo",
        "hk_discuss": "HK Discuss",
        "aastocks": "AAStocks",
        "telegram_hk": "Telegram (HK)",
        "naver_board": "Naver (종목토론실)",
        "telegram_kr": "Telegram (KR)",
        "exa_news": "Exa.ai News",
    }

    # Global buzz baseline across assets for z-score comparison
    mention_counts = {a.ticker: sum(1 for p in posts if p.ticker == a.ticker) for a in cfg.assets}
    m_vals = np.array(list(mention_counts.values()), dtype=float)
    m_mean = float(np.mean(m_vals)) if len(m_vals) else 0.0
    m_std = float(np.std(m_vals)) if len(m_vals) > 1 and np.std(m_vals) > 1e-6 else 1.0

    reports: List[TickerReport] = []
    for asset in cfg.assets:
        tk = asset.ticker
        d_bars = daily_bars.get(tk, [])
        if not d_bars or tk not in intraday_forecasts or tk not in daily_forecasts:
            continue

        sr, tech_sum = compute_support_resistance(d_bars)
        t_posts = [p for p in posts if p.ticker == tk]
        t_news = [n for n in news if n.ticker == tk]

        social_mentions = len(t_posts)
        news_mentions = len(t_news)
        total_eng = sum(p.likes + p.reposts + p.replies for p in t_posts)

        if t_posts:
            avg_soc = float(np.mean([p.sentiment_score for p in t_posts]))
            weights = np.array([max(0.1, p.engagement_weight) for p in t_posts])
            sents = np.array([p.sentiment_score for p in t_posts])
            w_soc = float(np.sum(weights * sents) / np.sum(weights))
        else:
            avg_soc, w_soc = 0.0, 0.0

        news_sent = float(np.mean([n.sentiment_score for n in t_news])) if t_news else 0.0
        # Composite blends engagement-weighted social sentiment (60%) + Exa news sentiment (40%)
        composite = 0.60 * w_soc + 0.40 * news_sent if t_news else w_soc
        divergence = w_soc - news_sent
        buzz_z = (social_mentions - m_mean) / m_std

        # 3-day sentiment velocity from aligned hourly panel
        sub_p = panel_1h[panel_1h["ticker"] == tk].sort_values("timestamp_utc")
        if len(sub_p) >= 24:
            recent_s = float(sub_p["social_sent_ewm12"].tail(12).mean())
            prior_s = float(sub_p["social_sent_ewm12"].iloc[-24:-12].mean())
            sent_vel = recent_s - prior_s
        else:
            sent_vel = 0.0

        flag = detect_contrarian_flag(w_soc, news_sent, buzz_z, tech_sum["rsi_14"])
        f_1h = intraday_forecasts[tk]
        f_1d = daily_forecasts[tk]
        position, size_pct, sl, tp, rr, direction, thesis = recommend_position(
            composite, f_1h, sr, tech_sum["rsi_14"], flag
        )

        # Source breakdown (all active social sources + Exa news)
        expected_sources = (
            ("lihkg", "futu_moomoo", "aastocks", "hk_discuss", "telegram_hk")
            if asset.exchange == "HKEX"
            else ("naver_board", "telegram_kr")
        )
        sb_list: List[SourceSentimentBreakdown] = []
        for src in expected_sources:
            sp = [p for p in t_posts if p.source == src]
            if not sp and src in ("aastocks", "hk_discuss"):
                continue
            if sp:
                ws = np.array([max(0.1, p.engagement_weight) for p in sp])
                ss = np.array([p.sentiment_score for p in sp])
                w_avg = float(np.sum(ws * ss) / np.sum(ws))
                s_avg = float(np.mean(ss))
                eng = sum(p.likes + p.reposts + p.replies for p in sp)
                orig = sp[0].origin
            else:
                w_avg, s_avg, eng, orig = 0.0, 0.0, 0, "none"
            sb_list.append(
                SourceSentimentBreakdown(
                    source=src,
                    display_name=display_names.get(src, src),
                    mention_count=len(sp),
                    avg_sentiment=round(s_avg, 3),
                    weighted_sentiment=round(w_avg, 3),
                    total_engagement=eng,
                    origin=orig,
                )
            )
        sb_list.append(
            SourceSentimentBreakdown(
                source="exa_news",
                display_name=display_names["exa_news"],
                mention_count=len(t_news),
                avg_sentiment=round(news_sent, 3),
                weighted_sentiment=round(news_sent, 3),
                total_engagement=0,
                origin=t_news[0].origin if t_news else "none",
            )
        )

        # Sparkline series (last 60 hourly bars ~ 10 trading days)
        spark = [
            {
                "ts": row["timestamp_utc"].strftime("%m-%d %H:%M"),
                "close": round(float(row["close"]), 2),
                "sent": round(float(row["social_sent_ewm3"]), 3),
            }
            for _, row in sub_p.tail(60).iterrows()
        ]

        top_news_list = [
            {
                "title": n.title,
                "domain": n.domain,
                "url": n.url,
                "sentiment": round(n.sentiment_score, 2),
                "ts": n.published_at_utc.strftime("%Y-%m-%d %H:%M UTC"),
            }
            for n in sorted(t_news, key=lambda x: (x.published_at_utc, x.relevance_score), reverse=True)[:5]
        ]
        top_posts_list = [
            {
                "source": display_names.get(p.source, p.source),
                "text": p.text,
                "sentiment": round(p.sentiment_score, 2),
                "likes": p.likes,
                "reposts": p.reposts,
                "views": p.views,
                "ts": p.timestamp_utc.strftime("%Y-%m-%d %H:%M UTC"),
            }
            for p in sorted(t_posts, key=lambda x: x.engagement_weight, reverse=True)[:5]
        ]

        reports.append(
            TickerReport(
                ticker=tk,
                short_code=asset.short_code,
                asset_name=asset.name,
                local_name=asset.local_name,
                exchange=asset.exchange,
                currency=asset.currency,
                sector=asset.sector,
                current_price=round(float(d_bars[-1].close), 2),
                price_change_1d_pct=tech_sum["price_change_1d_pct"],
                price_change_10d_pct=tech_sum["price_change_10d_pct"],
                social_mentions=social_mentions,
                news_mentions=news_mentions,
                total_engagement=total_eng,
                avg_social_sentiment=round(avg_soc, 3),
                weighted_social_sentiment=round(w_soc, 3),
                news_sentiment=round(news_sent, 3),
                composite_sentiment=round(composite, 3),
                retail_news_divergence=round(divergence, 3),
                sentiment_velocity_3d=round(sent_vel, 3),
                buzz_zscore=round(buzz_z, 2),
                contrarian_flag=flag,
                direction=direction,
                position=position,
                position_size_pct=size_pct,
                stop_loss=sl,
                take_profit=tp,
                risk_reward_ratio=rr,
                thesis=thesis,
                rsi_14=tech_sum["rsi_14"],
                macd_hist=tech_sum["macd_hist"],
                realized_vol_ann_pct=tech_sum["realized_vol_ann_pct"],
                sr_levels=sr,
                forecast_intraday_n1=f_1h,
                forecast_daily_n1=f_1d,
                source_breakdown=sb_list,
                price_series=spark,
                top_news=top_news_list,
                top_posts=top_posts_list,
                provenance=provenance_label,
            )
        )
    return reports


def run_pipeline(
    mode: str = "auto",
    days: int = 10,
    sentiment_backend: str | None = None,
    output_dir: Path | None = None,
    use_cache: bool = True,
) -> Dict[str, Any]:
    cfg = load_config()
    out_dir = output_dir or (ROOT_DIR / "outputs")
    backend = sentiment_backend or cfg.sentiment_backend

    logger.info("Starting HengSeng/KRX sentiment pipeline (mode=%s, days=%d, backend=%s)", mode, days, backend)
    daily_bars, hourly_bars, posts, news, provenance = _ingest_data(cfg, mode=mode, days=days, use_cache=use_cache)
    logger.info("Ingested %d social posts and %d Exa news articles across %d tickers.", len(posts), len(news), len(daily_bars))

    scorer = SentimentScorer(backend=backend)
    scorer.annotate_posts(posts)
    scorer.annotate_news(news)

    panel_1h = build_aligned_panel(hourly_bars, posts, news)
    panel_1d = build_daily_panel(daily_bars)
    if panel_1h.empty or panel_1d.empty:
        raise RuntimeError("Aligned feature panel is empty — check ingested bars.")

    logger.info("Running expanding-window walk-forward validation (1h sentiment panel: %d rows)...", len(panel_1h))
    intraday_val = run_walk_forward_pipeline(
        panel_1h,
        feature_cols=FEATURE_COLUMNS,
        horizon="1h (next bar)",
        bars_per_year=252.0 * 6.0,
        n_splits=6,
        tx_cost_bps=2.0,
        run_ablation=True,
    )

    logger.info("Running expanding-window walk-forward validation (1d technical panel: %d rows)...", len(panel_1d))
    daily_val = run_walk_forward_pipeline(
        panel_1d,
        feature_cols=DAILY_FEATURES,
        horizon="1d (next close)",
        bars_per_year=252.0,
        n_splits=6,
        tx_cost_bps=5.0,
        run_ablation=False,
    )

    reports = _build_ticker_reports(
        cfg,
        daily_bars,
        panel_1h,
        posts,
        news,
        intraday_val.forecasts_by_ticker,
        daily_val.forecasts_by_ticker,
        provenance_label=provenance["mode"],
    )

    paths = export_tabular_and_json(reports, intraday_val, daily_val, provenance, out_dir)
    html_path = render_html_dashboard(reports, intraday_val, daily_val, provenance, out_dir / "report.html")
    paths["html"] = html_path

    logger.info("Pipeline complete! Visual dashboard saved to %s", html_path)
    return {
        "provenance": provenance,
        "reports": reports,
        "intraday_val": intraday_val,
        "daily_val": daily_val,
        "paths": paths,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description="HengSeng & KRX Sentiment Price Prediction Agent")
    parser.add_argument("--mode", choices=["auto", "live", "demo"], default="auto", help="Ingestion mode")
    parser.add_argument("--days", type=int, default=10, help="Lookback days for social/news sentiment")
    parser.add_argument("--sentiment-backend", choices=["lexicon", "hf"], default=None)
    parser.add_argument("--output-dir", type=str, default=str(ROOT_DIR / "outputs"))
    parser.add_argument("--no-cache", action="store_true", help="Disable local API response caching")
    args = parser.parse_args()

    result = run_pipeline(
        mode=args.mode,
        days=args.days,
        sentiment_backend=args.sentiment_backend,
        output_dir=Path(args.output_dir),
        use_cache=not args.no_cache,
    )
    print("\n=== Generated Deliverables ===")
    for k, p in result["paths"].items():
        print(f"  {k:16s}: {p}")


if __name__ == "__main__":
    main()
