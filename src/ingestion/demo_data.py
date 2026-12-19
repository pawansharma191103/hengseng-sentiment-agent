"""Deterministic, clearly-labeled SYNTHETIC demo data generator.

Used strictly when `--mode demo` is requested (or offline testing without APIFY_TOKEN /
EXA_API_KEY). Every generated record carries `origin="synthetic_demo"` so live vs demo
provenance is never ambiguous.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Tuple

import numpy as np

from src.models_schema import AssetConfig, NewsArticle, PriceBar, SocialPost

# Per-ticker underlying sentiment regime & buzz profile (realistic diversity)
_REGIMES: Dict[str, Dict[str, float]] = {
    # HKEX
    "0700.HK": {"bias": 0.42, "buzz": 1.45, "news_gap": 0.12},    # Strong bull + high buzz
    "9988.HK": {"bias": 0.18, "buzz": 1.25, "news_gap": 0.25},    # Retail cautious, news better
    "3690.HK": {"bias": -0.32, "buzz": 1.15, "news_gap": -0.10},  # Bearish pressure
    "1810.HK": {"bias": 0.56, "buzz": 1.60, "news_gap": -0.22},   # Overheated retail vs cooler news (contrarian flag!)
    "1211.HK": {"bias": 0.24, "buzz": 0.95, "news_gap": 0.18},    # Steady EV strength
    # KRX
    "005930.KS": {"bias": -0.24, "buzz": 1.70, "news_gap": 0.35}, # Retail pessimism, institutional news stabilizing
    "000660.KS": {"bias": 0.52, "buzz": 1.55, "news_gap": 0.14},  # HBM bull leader
    "035420.KS": {"bias": 0.14, "buzz": 0.85, "news_gap": 0.10},  # Mild AI recovery
    "005380.KS": {"bias": 0.28, "buzz": 0.90, "news_gap": 0.08},  # Auto/hybrid strength
    "035720.KS": {"bias": -0.45, "buzz": 1.10, "news_gap": -0.08},# Persistent bearish retail
}

_HK_BULL_LIHKG = [
    "{name} ({code}) 業績好勁，大行睇升，繼續揸實！",
    "{local} 突破阻力位，成交放量，牛軍返嚟喇 🚀",
    "回調就係買入機會，{local} 基本面穩陣，長揸唔驚",
    "{local} 現金流強勁，回購加碼，睇好下星期再爆升",
    "外資開始掃貨 {code}，目標價上調，今日加倉",
    "睇好 {local} AI 變現能力，盈利預測上修，利好！",
]
_HK_BEAR_LIHKG = [
    "{local} 又跌，蟹貨一堆，真係要止蝕走人 😭",
    "{code} 成交縮水，反彈乏力，似派貨多啲，看淡",
    "估值偏高加上競爭激烈，{local} 短線回調壓力大",
    "{local} 跳水唔見底，仲溝貨？小心越溝越深",
    "外圍氣氛差，{code} 跌穿支持位，空軍勝",
]
_HK_NEU_LIHKG = [
    "{local} ({code}) 今日橫行整固，等業績公布先決定",
    "大家點睇 {local} 現價？觀望為主，唔急追高",
    "{code} 成交一般，上下兩難，留意阻力同支持位",
]

_TG_HK_BULL = [
    "${code} ({name}) breakout alert: strong institutional buying and upbeat guidance. Bullish momentum building.",
    "Flow update on {name} ({ticker}): buybacks accelerating, margin expansion confirmed. Accumulate on dips.",
    "HK desk note: {name} analyst upgrades lift target prices. Support holding firmly, upside breakout favored.",
]
_TG_HK_BEAR = [
    "${code} ({name}) caution: weakening order momentum and margin compression risk. Bearish near resistance.",
    "HK flow alert: net southbound selling in {name} ({ticker}). Downside risk if support breaks.",
    "{name} technical breakdown below key moving average. Reducing long exposure, defensive stance.",
]
_TG_HK_NEU = [
    "{name} ({ticker}) range-bound ahead of macro release. Watching volume profile near pivot.",
    "Monitoring {name} ({code}): mixed option skew, awaiting clearer directional catalyst.",
]

_KR_BULL_NAVER = [
    "{local} ({code}) 수급 살아나고 외인 매수세 강하네요. 가즈아! 떡상 기대",
    "실적 서프라이즈 호재 떴다. {local} 저평가 구간이라 분할 매수 추천",
    "{local} 목표가 상향 리포트 나왔습니다. 신고가 돌파 기대감 큽니다 상승!",
    "기관 쌍끌이 매수 유입! {local} 반등 시작, 지금 안 타면 후회할 듯",
    "차트 완벽하게 지지선 지켰네. {local} 강세 전환, 장투 존버 승리",
]
_KR_BEAR_NAVER = [
    "{local} ({code}) 또 떡락이네… 개미들만 물렸다 손절 고민 중",
    "악재 계속 터지는데 {local} 물타기 하지 마세요. 추가 하락 우려",
    "외국인 연일 매도 폭탄, {local} 지지선 붕괴 직전. 약세 지속",
    "{local} 실적 부진 전망에 공매도 급증. 반등은 아직 멀었다",
    "고점 대비 너무 빠졌다 {local}, 당분간 관망하거나 비중 축소",
]
_KR_NEU_NAVER = [
    "{local} ({code}) 오늘 거래량 줄고 횡보 중. 방향성 나올 때까지 관망",
    "{local} 적정 주가 얼마로 보시나요? 실적 발표 확인 후 진입 예정",
    "시장 눈치보기 장세. {local} 지지/저항 구간 체크하면서 대응하세요",
]

_TG_KR_BULL = [
    "[KRX Flow] {name} ({ticker}): foreign net buying turns positive, earnings outlook upgraded. Bullish bias.",
    "{name} ({code}) sector catalyst strengthening; institutional accumulation supports upside continuation.",
    "Desk note: {name} beating consensus shipment estimates. Maintain constructive long view.",
]
_TG_KR_BEAR = [
    "[KRX Flow] {name} ({ticker}): continued institutional outflows and cautious guidance. Bearish skew.",
    "{name} ({code}) faces near-term margin headwinds and FX volatility. Downgrade risk persists.",
    "Technical check: {name} rejected at resistance; risk-off positioning advised.",
]
_TG_KR_NEU = [
    "{name} ({ticker}) trading sideways near key pivot; awaiting export data release.",
    "Balanced positioning in {name} ({code}) with implied volatility compressing.",
]

_NEWS_BULL = [
    ("{name} beats quarterly margin estimates as core demand accelerates", "Analysts lifted price targets on {name} following resilient operating profit, upgraded full-year guidance, and expanding buyback authorization.", 0.65),
    ("Institutional inflows surge into {name} on upbeat AI and export catalyst", "Foreign investors increased exposure to {name} amid strong order momentum, solid free cash flow, and improving industry pricing power.", 0.55),
    ("{name} expands strategic partnership, signaling stronger FY growth", "Management highlighted robust customer adoption and efficiency gains, reinforcing a constructive outlook among sell-side desks.", 0.45),
]
_NEWS_BEAR = [
    ("{name} faces margin pressure amid intensifying price competition", "Brokerages trimmed near-term earnings forecasts citing softer consumer demand, rising input costs, and cautious management commentary.", -0.58),
    ("Foreign funds pare holdings in {name} ahead of macro uncertainty", "Shares retreated on concerns over regulatory scrutiny, slower shipment growth, and elevated inventory levels across the sector.", -0.48),
    ("{name} guides conservatively as currency headwinds weigh on revenue", "Updated quarterly guidance missed consensus expectations, prompting short-term target reductions from major investment banks.", -0.52),
]
_NEWS_NEU = [
    ("{name} holds investor briefing outlining multi-year capital plan", "Executives reiterated balanced capital allocation targets and steady R&D investment while noting mixed regional macro trends.", 0.04),
    ("Market participants await upcoming earnings release from {name}", "Options pricing signals moderate post-announcement volatility as investors assess order trends and forward demand commentary.", 0.02),
]

_HK_DOMAINS = ["scmp.com", "reuters.com", "bloomberg.com", "aastocks.com", "etnet.com.hk", "caixinglobal.com"]
_KR_DOMAINS = ["reuters.com", "kedglobal.com", "koreaherald.com", "koreatimes.co.kr", "pulsenews.co.kr", "mk.co.kr"]


def _last_weekday_utc(end_date: datetime) -> datetime:
    d = end_date.astimezone(timezone.utc)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d.replace(hour=8, minute=0, second=0, microsecond=0)


def _generate_trading_days(end_utc: datetime, n_days: int) -> List[datetime]:
    days: List[datetime] = []
    cur = _last_weekday_utc(end_utc)
    while len(days) < n_days:
        if cur.weekday() < 5:
            days.append(cur)
        cur -= timedelta(days=1)
    days.reverse()
    return days


def generate_demo_bundle(
    assets: List[AssetConfig],
    days: int = 10,
    seed: int = 42,
    end_utc: datetime | None = None,
) -> Tuple[Dict[str, List[PriceBar]], Dict[str, List[PriceBar]], List[SocialPost], List[NewsArticle]]:
    """Generate realistic daily bars (120d), hourly bars (15d), social posts (10d), and news (10d)."""
    rng = np.random.default_rng(seed)
    ref_end = end_utc or datetime(2026, 12, 18, 8, 0, tzinfo=timezone.utc)

    daily_days = _generate_trading_days(ref_end, 120)
    intraday_days = daily_days[-15:]  # 15 trading days * 6 hourly bars = 90 bars per ticker

    daily_bars: Dict[str, List[PriceBar]] = {}
    hourly_bars: Dict[str, List[PriceBar]] = {}
    all_posts: List[SocialPost] = []
    all_news: List[NewsArticle] = []

    for idx, asset in enumerate(assets):
        reg = _REGIMES.get(asset.ticker, {"bias": 0.05, "buzz": 1.0, "news_gap": 0.0})
        sigma_daily = asset.annual_vol / np.sqrt(252.0)
        sigma_hr = sigma_daily / np.sqrt(6.0)
        close_hr_utc = 8 if asset.exchange == "HKEX" else 6
        start_hr_utc = 2 if asset.exchange == "HKEX" else 1

        # 1) Create latent hourly sentiment signal across the last 15 trading days
        #    so sentiment genuinely precedes next-bar returns with realistic low SNR (IC ~ 0.12 - 0.25)
        n_hr = len(intraday_days) * 6
        latent_sent = np.zeros(n_hr)
        val = reg["bias"] * 0.45
        for t in range(n_hr):
            shock = rng.normal(0.0, 0.26)
            val = 0.78 * val + 0.22 * reg["bias"] + shock
            latent_sent[t] = float(np.clip(val, -0.95, 0.95))

        # 2) Build hourly bars ending near reference_price
        hr_returns = np.zeros(n_hr)
        for t in range(n_hr):
            # Subtle predictive relationship: lagged latent sentiment nudges next bar return
            alpha = 0.0014 * latent_sent[t - 1] if t > 0 else 0.0
            hr_returns[t] = alpha + rng.normal(0.0, sigma_hr)

        # Back-calculate starting price so final close lands cleanly around reference_price
        cum_factor = float(np.exp(np.sum(hr_returns)))
        p = asset.reference_price / cum_factor
        t_ptr = 0
        hr_list: List[PriceBar] = []
        hr_by_day: Dict[str, List[PriceBar]] = {}

        for day in intraday_days:
            day_bars: List[PriceBar] = []
            for h_offset in range(6):
                bar_ts = day.replace(hour=start_hr_utc + h_offset, minute=0 if asset.exchange == "HKEX" else 30)
                o = p
                ret = hr_returns[t_ptr]
                c = max(0.5, o * float(np.exp(ret)))
                wick = abs(rng.normal(0.0, sigma_hr * 0.55)) * o
                hi = max(o, c) + wick
                lo = max(0.1, min(o, c) - wick * float(rng.uniform(0.6, 1.3)))
                u_shape = 1.45 if h_offset in (0, 5) else 0.90
                vol_mult = 1.0 + 0.55 * abs(latent_sent[t_ptr])
                base_vol = 2_400_000 if asset.exchange == "HKEX" else 1_100_000
                volume = float(max(50_000, rng.lognormal(np.log(base_vol / 6.0 * u_shape * vol_mult), 0.35)))
                bar = PriceBar(
                    ticker=asset.ticker,
                    exchange=asset.exchange,
                    timestamp_utc=bar_ts,
                    open=round(o, 2),
                    high=round(hi, 2),
                    low=round(lo, 2),
                    close=round(c, 2),
                    volume=round(volume, 0),
                    interval="1h",
                    origin="synthetic_demo",
                )
                hr_list.append(bar)
                day_bars.append(bar)
                p = c
                t_ptr += 1
            hr_by_day[day.strftime("%Y-%m-%d")] = day_bars
        hourly_bars[asset.ticker] = hr_list

        # 3) Build 120 daily bars anchored to exact same prices on the last 15 trading days
        pre_days = daily_days[:-15]
        pre_returns = rng.normal(reg["bias"] * 0.0005, sigma_daily, size=len(pre_days))
        first_hr_open = hr_list[0].open
        pre_price = first_hr_open / float(np.exp(np.sum(pre_returns)))
        d_list: List[PriceBar] = []
        for d_i, day in enumerate(pre_days):
            o = pre_price
            c = max(0.5, o * float(np.exp(pre_returns[d_i])))
            wick = abs(rng.normal(0.0, sigma_daily * 0.55)) * o
            hi = max(o, c) + wick
            lo = max(0.1, min(o, c) - wick)
            base_vol = 12_000_000 if asset.exchange == "HKEX" else 5_500_000
            v = float(max(200_000, rng.lognormal(np.log(base_vol), 0.35)))
            d_list.append(
                PriceBar(
                    ticker=asset.ticker,
                    exchange=asset.exchange,
                    timestamp_utc=day.replace(hour=close_hr_utc, minute=0 if asset.exchange == "HKEX" else 30),
                    open=round(o, 2),
                    high=round(hi, 2),
                    low=round(lo, 2),
                    close=round(c, 2),
                    volume=round(v, 0),
                    interval="1d",
                    origin="synthetic_demo",
                )
            )
            pre_price = c

        for day in intraday_days:
            day_bars = hr_by_day[day.strftime("%Y-%m-%d")]
            d_list.append(
                PriceBar(
                    ticker=asset.ticker,
                    exchange=asset.exchange,
                    timestamp_utc=day_bars[-1].timestamp_utc,
                    open=day_bars[0].open,
                    high=max(b.high for b in day_bars),
                    low=min(b.low for b in day_bars),
                    close=day_bars[-1].close,
                    volume=sum(b.volume for b in day_bars),
                    interval="1d",
                    origin="synthetic_demo",
                )
            )
        daily_bars[asset.ticker] = d_list

        # 4) Generate last `days` trading days of Social Posts across 2 sources per exchange
        social_window_bars = hr_list[-min(len(hr_list), days * 6):]
        social_offset = len(hr_list) - len(social_window_bars)
        sources = ("lihkg", "telegram_hk") if asset.exchange == "HKEX" else ("naver_board", "telegram_kr")

        for local_t, bar in enumerate(social_window_bars):
            global_t = social_offset + local_t
            s_level = latent_sent[global_t]
            buzz_lam = 1.45 * reg["buzz"] * (1.0 + 0.9 * abs(s_level))
            n_posts = int(rng.poisson(buzz_lam))

            for k in range(n_posts):
                src = sources[0] if rng.random() < 0.62 else sources[1]
                # Timestamp strictly within (bar - 55m, bar] so alignment matches closed bar
                post_ts = bar.timestamp_utc - timedelta(minutes=int(rng.integers(1, 56)))
                polarity_draw = s_level + rng.normal(0.0, 0.48)
                fmt = {
                    "name": asset.name,
                    "local": asset.local_name,
                    "code": asset.short_code,
                    "ticker": asset.ticker,
                }
                if asset.exchange == "HKEX":
                    if src == "lihkg":
                        pool = _HK_BULL_LIHKG if polarity_draw > 0.16 else (_HK_BEAR_LIHKG if polarity_draw < -0.16 else _HK_NEU_LIHKG)
                        lang = "zh-HK"
                        author = f"連登巴打_{int(rng.integers(100, 9999))}"
                        followers = int(rng.integers(20, 1200))
                    else:
                        pool = _TG_HK_BULL if polarity_draw > 0.16 else (_TG_HK_BEAR if polarity_draw < -0.16 else _TG_HK_NEU)
                        lang = "en"
                        author = str(rng.choice(["@hkstocknews", "@hangsengalerts", "@hkex_signals"]))
                        followers = int(rng.integers(4_500, 48_000))
                else:
                    if src == "naver_board":
                        pool = _KR_BULL_NAVER if polarity_draw > 0.16 else (_KR_BEAR_NAVER if polarity_draw < -0.16 else _KR_NEU_NAVER)
                        lang = "ko"
                        author = f"개미투자_{int(rng.integers(100, 9999))}"
                        followers = int(rng.integers(10, 800))
                    else:
                        pool = _TG_KR_BULL if polarity_draw > 0.16 else (_TG_KR_BEAR if polarity_draw < -0.16 else _TG_KR_NEU)
                        lang = "en"
                        author = str(rng.choice(["@kospi_research", "@krstock_alerts", "@semiconductor_kr"]))
                        followers = int(rng.integers(6_000, 62_000))

                text = pool[int(rng.integers(0, len(pool)))].format(**fmt)
                likes = int(max(0, rng.lognormal(2.2 + 0.7 * abs(polarity_draw), 0.9)))
                dislikes = int(max(0, rng.poisson(3.2)))
                reposts = int(max(0, rng.poisson(likes * (0.28 if "telegram" in src else 0.08))))
                views = int(max(likes * 8, rng.lognormal(5.8 if "telegram" in src else 5.2, 0.85)))
                replies = int(max(0, rng.poisson(likes * 0.22)))
                pid = hashlib.sha1(f"{src}|{asset.ticker}|{post_ts.isoformat()}|{k}|{idx}".encode()).hexdigest()[:12]

                all_posts.append(
                    SocialPost(
                        post_id=f"demo_{pid}",
                        exchange=asset.exchange,
                        ticker=asset.ticker,
                        source=src,
                        timestamp_utc=post_ts,
                        text=text,
                        language=lang,
                        author=author,
                        author_followers=followers,
                        likes=likes,
                        dislikes=dislikes,
                        reposts=reposts,
                        views=views,
                        replies=replies,
                        url=None,
                        origin="synthetic_demo",
                    )
                )

        # 5) Generate ~12-16 Exa-style news articles per ticker over the last 10 days
        n_news = int(rng.integers(11, 16))
        domains = _HK_DOMAINS if asset.exchange == "HKEX" else _KR_DOMAINS
        for n_i in range(n_news):
            bar = social_window_bars[int(rng.integers(0, len(social_window_bars)))]
            pub_ts = bar.timestamp_utc - timedelta(minutes=int(rng.integers(5, 180)))
            target_sent = reg["bias"] + reg["news_gap"] + rng.normal(0.0, 0.32)
            if target_sent > 0.16:
                title_t, snip_t, _ = _NEWS_BULL[int(rng.integers(0, len(_NEWS_BULL)))]
            elif target_sent < -0.16:
                title_t, snip_t, _ = _NEWS_BEAR[int(rng.integers(0, len(_NEWS_BEAR)))]
            else:
                title_t, snip_t, _ = _NEWS_NEU[int(rng.integers(0, len(_NEWS_NEU)))]

            dom = str(rng.choice(domains))
            aid = hashlib.sha1(f"news|{asset.ticker}|{n_i}|{pub_ts.isoformat()}".encode()).hexdigest()[:12]
            all_news.append(
                NewsArticle(
                    article_id=f"demo_news_{aid}",
                    exchange=asset.exchange,
                    ticker=asset.ticker,
                    source="exa_news",
                    domain=dom,
                    published_at_utc=pub_ts,
                    title=title_t.format(name=asset.name),
                    snippet=snip_t.format(name=asset.name),
                    url=f"https://{dom}/demo/{asset.short_code}/{aid}",
                    origin="synthetic_demo",
                    relevance_score=round(float(rng.uniform(0.76, 0.98)), 3),
                )
            )

    all_posts.sort(key=lambda p: p.timestamp_utc)
    all_news.sort(key=lambda a: a.published_at_utc)
    return daily_bars, hourly_bars, all_posts, all_news
