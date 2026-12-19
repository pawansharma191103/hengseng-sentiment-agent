"""Unit & integration tests verifying causality (no look-ahead), multilingual sentiment, S/R, and reporting."""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from src.analytics.features import FEATURE_COLUMNS, _align_events_to_bar_index, build_aligned_panel
from src.analytics.sentiment import SentimentScorer, score_text_lexicon
from src.analytics.technicals import compute_support_resistance
from src.config import load_config
from src.ingestion.demo_data import generate_demo_bundle
from src.ingestion.social_sources import match_assets, parse_timestamp_utc
from src.pipeline import run_pipeline

import pandas as pd


class TestHengSengPipeline(unittest.TestCase):
    def test_timestamp_utc_normalization(self) -> None:
        # KST (UTC+9) 2026-12-18 15:30 -> 06:30 UTC
        dt_kst = parse_timestamp_utc("2026.12.18 15:30", assumed_offset_hours=9)
        self.assertIsNotNone(dt_kst)
        self.assertEqual(dt_kst, datetime(2026, 12, 18, 6, 30, tzinfo=timezone.utc))

        # HKT (UTC+8) 2026-12-18 16:00 -> 08:00 UTC
        dt_hkt = parse_timestamp_utc("2026-12-18 16:00:00", assumed_offset_hours=8)
        self.assertEqual(dt_hkt, datetime(2026, 12, 18, 8, 0, tzinfo=timezone.utc))

        # Epoch ms
        dt_ms = parse_timestamp_utc(1700000000000)
        self.assertIsNotNone(dt_ms)
        self.assertEqual(dt_ms.tzinfo, timezone.utc)

    def test_multilingual_sentiment_scorer(self) -> None:
        # English bull vs bear + negation
        self.assertGreater(score_text_lexicon("Strong earnings beat and analyst upgrade, bullish breakout!"), 0.4)
        self.assertLess(score_text_lexicon("Guidance missed expectations, downgrade and heavy selling pressure."), -0.4)
        self.assertLess(score_text_lexicon("Stock is not bullish at all"), 0.0)

        # HK Cantonese / Traditional Chinese (LIHKG)
        self.assertGreater(score_text_lexicon("騰訊 突破阻力位，大行睇升，加倉！🚀"), 0.4)
        self.assertLess(score_text_lexicon("美團 跌穿支持位，蟹貨一堆，要止蝕"), -0.4)

        # Korean KRX (Naver 종목토론실)
        self.assertGreater(score_text_lexicon("SK하이닉스 실적 서프라이즈 호재! 가즈아 떡상"), 0.4)
        self.assertLess(score_text_lexicon("카카오 또 떡락이네 악재 터지고 손절 고민"), -0.4)

    def test_asset_matching_boundaries(self) -> None:
        cfg = load_config()
        hk_assets = cfg.assets_for("HKEX")
        matched = match_assets("Big breakout on $0700.HK and Tencent buybacks!", hk_assets)
        self.assertEqual([a.ticker for a in matched], ["0700.HK"])
        # Numeric substring guard: 17000 should NOT match 0700
        matched_false = match_assets("Index reached 17000 today", hk_assets)
        self.assertEqual(matched_false, [])

    def test_live_lihkg_snake_case_parser(self) -> None:
        from src.ingestion.social_sources import scrape_lihkg

        class FakeRunner:
            def run_actor(self, actor_id, run_input):
                if run_input.get("mode") == "search":
                    return [
                        {
                            "thread_id": "9999",
                            "title": "騰訊 0700.HK 突破阻力位，睇升！",
                            "own_text": "回購加碼",
                            "author": "hk_trader",
                            "reply_count": 12,
                            "like_count": 30,
                            "dislike_count": 2,
                            "created_at": "2026-12-18T05:00:00.000Z",
                            "thread_url": "https://lihkg.com/thread/9999/page/1",
                        },
                        {
                            "thread_id": "8888",
                            "title": "物業顧問涉賄賂奪7000萬維修合約",
                            "own_text": "",
                            "author": "news_bot",
                            "reply_count": 1,
                            "like_count": 0,
                            "dislike_count": 1,
                            "created_at": "2026-12-18T05:00:00.000Z",
                            "thread_url": "https://lihkg.com/thread/8888/page/1",
                        },
                    ]
                return []

        cfg = load_config()
        cutoff = datetime(2026, 12, 10, 0, 0, tzinfo=timezone.utc)
        posts = scrape_lihkg(
            FakeRunner(),  # type: ignore[arg-type]
            {"actor_id": "claude_code_reviewer/lihkg-scraper", "mode": "search"},
            cfg.assets_for("HKEX"),
            cutoff,
        )
        self.assertEqual(len(posts), 1)
        self.assertEqual(posts[0].ticker, "0700.HK")
        self.assertEqual(posts[0].likes, 30)
        self.assertEqual(posts[0].replies, 12)
        self.assertEqual(posts[0].origin, "apify_live")

    def test_strict_no_lookahead_event_alignment(self) -> None:
        bar_ts = pd.Series(pd.to_datetime([
            "2026-12-18 02:00:00Z",
            "2026-12-18 03:00:00Z",
            "2026-12-18 04:00:00Z",
        ], utc=True))
        event_ts = pd.Series(pd.to_datetime([
            "2026-12-18 01:45:00Z",  # belongs to bar 0 (02:00)
            "2026-12-18 02:00:00Z",  # exact close -> bar 0 (02:00)
            "2026-12-18 02:01:00Z",  # strictly after bar 0 -> bar 1 (03:00)
            "2026-12-18 05:00:00Z",  # after last bar -> index 3 (dropped!)
        ], utc=True))
        idxs = _align_events_to_bar_index(event_ts, bar_ts)
        self.assertEqual(list(idxs), [0, 0, 1, 3])

    def test_support_resistance_and_end_to_end_demo(self) -> None:
        cfg = load_config()
        daily, hourly, posts, news = generate_demo_bundle(cfg.assets, days=10, seed=7)
        self.assertEqual(len(daily), 10)
        self.assertGreater(len(posts), 200)
        self.assertGreater(len(news), 80)

        sr, summary = compute_support_resistance(daily["0700.HK"])
        self.assertLessEqual(sr.s2, sr.s1)
        self.assertLessEqual(sr.s1, sr.r1)
        self.assertLessEqual(sr.r1, sr.r2)
        self.assertGreaterEqual(summary["rsi_14"], 0.0)
        self.assertLessEqual(summary["rsi_14"], 100.0)

        scorer = SentimentScorer(backend="lexicon")
        scorer.annotate_posts(posts)
        scorer.annotate_news(news)
        panel = build_aligned_panel(hourly, posts, news)
        for col in FEATURE_COLUMNS:
            self.assertIn(col, panel.columns)

        with tempfile.TemporaryDirectory() as tmpdir:
            out = run_pipeline(mode="demo", days=10, output_dir=Path(tmpdir))
            self.assertEqual(len(out["reports"]), 10)
            self.assertTrue((Path(tmpdir) / "report.html").exists())
            self.assertTrue((Path(tmpdir) / "summary.md").exists())
            self.assertTrue((Path(tmpdir) / "predictions.csv").exists())
            self.assertTrue((Path(tmpdir) / "validation_metrics.csv").exists())
            html_content = (Path(tmpdir) / "report.html").read_text(encoding="utf-8")
            self.assertIn("0700.HK", html_content)
            self.assertIn("005930.KS", html_content)
            self.assertIn("SYNTHETIC DEMO MODE", html_content)


if __name__ == "__main__":
    unittest.main()
