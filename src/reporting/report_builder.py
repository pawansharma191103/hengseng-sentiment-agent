"""Generates Markdown, JSON, and CSV deliverables from ranked ticker reports & validation bundles."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from src.modeling.predictor import ValidationBundle
from src.models_schema import TickerReport


def sort_reports_for_exchange(
    reports: List[TickerReport],
    exchange: str,
    sort_by: str = "social_mentions",
) -> List[TickerReport]:
    subset = [r for r in reports if r.exchange == exchange]
    if sort_by == "composite_sentiment":
        subset.sort(key=lambda r: (r.composite_sentiment, r.social_mentions), reverse=True)
    elif sort_by == "forecast_return":
        subset.sort(key=lambda r: r.forecast_intraday_n1.predicted_return_pct, reverse=True)
    else:
        subset.sort(key=lambda r: (r.social_mentions, abs(r.composite_sentiment)), reverse=True)
    return subset


def export_tabular_and_json(
    reports: List[TickerReport],
    intraday_val: ValidationBundle,
    daily_val: ValidationBundle,
    provenance_summary: Dict[str, Any],
    output_dir: Path,
) -> Dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}

    # 1) Full JSON payload
    json_path = output_dir / "ticker_reports.json"
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "provenance": provenance_summary,
        "intraday_validation": {
            "best_model": intraday_val.best_model_name,
            "split_metadata": intraday_val.split_metadata,
            "metrics_table": intraday_val.metrics_table,
            "ablation": intraday_val.ablation_summary,
            "feature_importances": intraday_val.feature_importances,
        },
        "daily_validation": {
            "best_model": daily_val.best_model_name,
            "split_metadata": daily_val.split_metadata,
            "metrics_table": daily_val.metrics_table,
        },
        "tickers": [r.model_dump(mode="json") for r in reports],
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    paths["json"] = json_path

    # 2) Predictions CSV (sorted per exchange by social mentions)
    rows = []
    for ex in ("HKEX", "KRX"):
        for r in sort_reports_for_exchange(reports, ex, "social_mentions"):
            rows.append(
                {
                    "exchange": r.exchange,
                    "ticker": r.ticker,
                    "asset_name": r.asset_name,
                    "currency": r.currency,
                    "current_price": r.current_price,
                    "change_1d_pct": r.price_change_1d_pct,
                    "change_10d_pct": r.price_change_10d_pct,
                    "social_mentions_10d": r.social_mentions,
                    "news_mentions_10d": r.news_mentions,
                    "total_engagement": r.total_engagement,
                    "weighted_social_sentiment": r.weighted_social_sentiment,
                    "news_sentiment": r.news_sentiment,
                    "composite_sentiment": r.composite_sentiment,
                    "retail_news_divergence": r.retail_news_divergence,
                    "buzz_zscore": r.buzz_zscore,
                    "direction": r.direction,
                    "position": r.position,
                    "position_size_pct": r.position_size_pct,
                    "s2": r.sr_levels.s2,
                    "s1": r.sr_levels.s1,
                    "pivot": r.sr_levels.pivot,
                    "r1": r.sr_levels.r1,
                    "r2": r.sr_levels.r2,
                    "poc_price": r.sr_levels.poc_price,
                    "rsi_14": r.rsi_14,
                    "stop_loss": r.stop_loss,
                    "take_profit": r.take_profit,
                    "rr_ratio": r.risk_reward_ratio,
                    "n1_intraday_pred_price": r.forecast_intraday_n1.predicted_price,
                    "n1_intraday_pred_ret_pct": r.forecast_intraday_n1.predicted_return_pct,
                    "n1_daily_pred_price": r.forecast_daily_n1.predicted_price,
                    "n1_daily_pred_ret_pct": r.forecast_daily_n1.predicted_return_pct,
                    "latest_oos_actual_price": r.forecast_intraday_n1.latest_oos_actual_price,
                    "latest_oos_pred_price": r.forecast_intraday_n1.latest_oos_predicted_price,
                    "latest_oos_error_pct": r.forecast_intraday_n1.latest_oos_error_pct,
                    "contrarian_flag": r.contrarian_flag or "",
                    "provenance": r.provenance,
                }
            )
    pred_csv = output_dir / "predictions.csv"
    pd.DataFrame(rows).to_csv(pred_csv, index=False, encoding="utf-8-sig")
    paths["predictions_csv"] = pred_csv

    # 3) Validation Metrics CSV
    val_rows = []
    for m in intraday_val.metrics_table:
        row = {"horizon": "1h_sentiment", **m}
        val_rows.append(row)
    for m in daily_val.metrics_table:
        row = {"horizon": "1d_price_tech", **m}
        val_rows.append(row)
    val_csv = output_dir / "validation_metrics.csv"
    pd.DataFrame(val_rows).to_csv(val_csv, index=False)
    paths["validation_csv"] = val_csv

    # 4) Raw OOS predictions CSV
    oos_csv = output_dir / "oos_predictions.csv"
    intraday_val.oos_predictions.to_csv(oos_csv, index=False)
    paths["oos_csv"] = oos_csv

    # 5) Markdown executive summary
    md_lines: List[str] = [
        "# HengSeng & KRX Sentiment Price Prediction Report",
        "",
        f"- **Generated (UTC):** `{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}`",
        f"- **Mode / Provenance:** `{provenance_summary.get('mode', 'demo').upper()}` "
        f"(Social: `{provenance_summary.get('social_origin')}`, News: `{provenance_summary.get('news_origin')}`, Market: `{provenance_summary.get('market_origin')}`)",
        f"- **Best Intraday Walk-Forward Model (Sentiment + Technicals):** `{intraday_val.best_model_name}`",
        f"- **Best Daily Walk-Forward Model (Technicals Baseline):** `{daily_val.best_model_name}`",
        "",
    ]
    if provenance_summary.get("is_demo"):
        md_lines.extend([
            "> **Note on Data Provenance:** This run used clearly labeled `synthetic_demo` data because ",
            "> `APIFY_TOKEN` / `EXA_API_KEY` were not set or `--mode demo` was selected. ",
            "> Populate `.env` and run `python run_pipeline.py --mode live` to ingest live Apify + Exa + Yahoo Finance data.",
            "",
        ])

    for ex, label in (("HKEX", "HKEX (Hang Seng) — Sources: LIHKG + Futu/Moomoo + HK Discuss + AAStocks + Telegram + Exa News"),
                      ("KRX", "KRX (KOSPI) — Sources: Naver Finance (종목토론실) + Telegram + Exa News")):
        sorted_r = sort_reports_for_exchange(reports, ex, "social_mentions")
        md_lines.extend([
            f"## {label}",
            "",
            "| Rank | Ticker | Asset | Price | Mentions (10d) | Social Sent | News Sent | Composite | Dir | Position | S1 / R1 | n+1 (1h) | n+1 (1d) | Alert |",
            "|---:|---|---|---:|---:|---:|---:|---:|---|---|---|---|---|---|",
        ])
        for rank, r in enumerate(sorted_r, 1):
            md_lines.append(
                f"| {rank} | `{r.ticker}` | {r.asset_name} | {r.current_price:,.2f} {r.currency} | "
                f"{r.social_mentions} | {r.weighted_social_sentiment:+.2f} | {r.news_sentiment:+.2f} | "
                f"**{r.composite_sentiment:+.2f}** | {r.direction} | **{r.position}** ({r.position_size_pct:.1f}%) | "
                f"{r.sr_levels.s1:,.2f} / {r.sr_levels.r1:,.2f} | "
                f"{r.forecast_intraday_n1.predicted_price:,.2f} ({r.forecast_intraday_n1.predicted_return_pct:+.2f}%) | "
                f"{r.forecast_daily_n1.predicted_price:,.2f} ({r.forecast_daily_n1.predicted_return_pct:+.2f}%) | "
                f"{r.contrarian_flag or '—'} |"
            )
        md_lines.append("")

    md_lines.extend([
        "## Latest Out-of-Sample n+1 Prediction vs. Actual Check",
        "",
        "| Exchange | Ticker | Asset | Latest OOS Pred | Latest OOS Actual | Error (%) | Next Bar Forecast (1h) | Daily Forecast (1d) |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ])
    for r in sorted(reports, key=lambda x: (x.exchange, abs(x.forecast_intraday_n1.latest_oos_error_pct or 99.0))):
        f1 = r.forecast_intraday_n1
        fd = r.forecast_daily_n1
        if f1.latest_oos_actual_price is not None and f1.latest_oos_predicted_price is not None:
            md_lines.append(
                f"| {r.exchange} | `{r.ticker}` | {r.asset_name} | "
                f"{f1.latest_oos_predicted_price:,.2f} {r.currency} | {f1.latest_oos_actual_price:,.2f} {r.currency} | "
                f"{f1.latest_oos_error_pct:+.2f}% | {f1.predicted_price:,.2f} ({f1.predicted_return_pct:+.2f}%) | "
                f"{fd.predicted_price:,.2f} ({fd.predicted_return_pct:+.2f}%) |"
            )
    md_lines.append("")

    md_lines.extend([
        "## Rigorous Out-of-Sample Walk-Forward Validation (1h Sentiment-Aligned Panel)",
        "",
        "| Model | RMSE (%) | MAE (%) | MAPE Price (%) | Dir Acc (%) | Spearman IC | Sharpe (Ann) | Max DD (%) | Beats Naive RMSE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for m in intraday_val.metrics_table:
        md_lines.append(
            f"| {m['model']} | {m['rmse_pct']:.4f} | {m['mae_pct']:.4f} | {m['mape_price_pct']:.4f} | "
            f"{m['directional_acc_pct']:.2f}% | {m['spearman_ic']:+.4f} | {m['sharpe_ann']:+.2f} | "
            f"{m['max_drawdown_pct']:.2f}% | {'YES' if m.get('beat_naive_rmse') else '—'} |"
        )
    md_lines.append("")

    if intraday_val.ablation_summary:
        ab = intraday_val.ablation_summary
        md_lines.extend([
            "### Sentiment Feature Ablation (Identical Walk-Forward Splits, Ridge)",
            "",
            f"- **Price-Only Ridge:** RMSE `{ab['price_only']['rmse_pct']:.4f}%`, Dir Acc `{ab['price_only']['directional_acc_pct']:.2f}%`, Spearman IC `{ab['price_only']['spearman_ic']:+.4f}`",
            f"- **Price + Sentiment Ridge:** RMSE `{ab['price_plus_sentiment']['rmse_pct']:.4f}%`, Dir Acc `{ab['price_plus_sentiment']['directional_acc_pct']:.2f}%`, Spearman IC `{ab['price_plus_sentiment']['spearman_ic']:+.4f}`",
            f"- **Delta (Sentiment Added):** IC `{ab['ic_delta']:+.4f}`, Dir Acc `{ab['dir_acc_delta_pct']:+.2f} pp`, RMSE `{ab['rmse_delta_pct']:+.4f}%`",
            "",
        ])

    md_lines.extend([
        "## Visual Dashboard",
        "",
        "Open `outputs/report.html` in any browser for the interactive dashboard with inline SVG charts, ",
        "Support/Resistance ladders, price-vs-sentiment sparklines, sortable leaderboards, source breakdown, ",
        "and walk-forward equity curves.",
        "",
    ])

    md_path = output_dir / "summary.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    paths["summary_md"] = md_path
    return paths
