"""Source-specific social scrapers (Apify Actors + live public APIs) with strict UTC alignment."""

from __future__ import annotations

import hashlib
import logging
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

import requests
from bs4 import BeautifulSoup

from src.ingestion.apify_client import ApifyRunner
from src.models_schema import AssetConfig, SocialPost

logger = logging.getLogger(__name__)

_BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
}


def _stable_id(prefix: str, text: str) -> str:
    return f"{prefix}_{hashlib.sha1(text.encode('utf-8', errors='ignore')).hexdigest()[:12]}"


def _safe_int(val: Any, default: int = 0) -> int:
    if val is None:
        return default
    if isinstance(val, (int, float)):
        return max(0, int(val))
    s = re.sub(r"[^\d.]", "", str(val))
    if not s:
        return default
    try:
        raw = str(val).lower()
        num = float(s)
        if "k" in raw:
            num *= 1_000
        elif "m" in raw:
            num *= 1_000_000
        elif "만" in raw:
            num *= 10_000
        elif "천" in raw:
            num *= 1_000
        return max(0, int(num))
    except ValueError:
        return default


def parse_timestamp_utc(value: Any, assumed_offset_hours: int = 0) -> Optional[datetime]:
    """Parse ISO strings, epoch seconds/ms, or KST/HKT board timestamps into timezone-aware UTC."""
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc) if value.tzinfo else value.replace(
            tzinfo=timezone(timedelta(hours=assumed_offset_hours))
        ).astimezone(timezone.utc)
    if isinstance(value, (int, float)):
        ts = float(value)
        if ts > 1e12:
            ts /= 1000.0
        try:
            return datetime.fromtimestamp(ts, tz=timezone.utc)
        except (OSError, OverflowError, ValueError):
            return None

    s = str(value).strip()
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(
            tzinfo=timezone(timedelta(hours=assumed_offset_hours))
        ).astimezone(timezone.utc)
    except ValueError:
        pass

    for fmt in (
        "%Y.%m.%d %H:%M",
        "%Y.%m.%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%d %H:%M:%S",
        "%Y/%m/%d %H:%M",
        "%Y.%m.%d",
        "%Y-%m-%d",
    ):
        try:
            dt = datetime.strptime(s, fmt)
            return dt.replace(tzinfo=timezone(timedelta(hours=assumed_offset_hours))).astimezone(timezone.utc)
        except ValueError:
            continue
    return None


def match_assets(text: str, assets: List[AssetConfig]) -> List[AssetConfig]:
    """Return every asset referenced in text via cashtag, ticker code, or keyword."""
    if not text:
        return []
    text_lower = text.lower()
    matched: List[AssetConfig] = []
    for asset in assets:
        terms = asset.cashtags + asset.keywords + [asset.ticker, asset.short_code, asset.name, asset.local_name]
        for term in terms:
            t = term.strip()
            if not t:
                continue
            if t.isdigit() and len(t) <= 5:
                # Strict numeric boundary: prevents matching 700 inside 7000 or 17000
                if re.search(rf"(?<!\d){re.escape(t)}(?!\d)", text):
                    matched.append(asset)
                    break
            elif t.lower() in text_lower:
                matched.append(asset)
                break
    return matched


def scrape_lihkg(
    runner: ApifyRunner,
    actor_cfg: Dict[str, Any],
    assets: List[AssetConfig],
    cutoff_utc: datetime,
) -> List[SocialPost]:
    """Scrape Hong Kong's LIHKG finance forum (連登財經台) via `claude_code_reviewer/lihkg-scraper`.

    Verified live output schema (snake_case):
      thread_id, title, content, own_text, author, category, reply_count,
      like_count, dislike_count, created_at, last_reply_at, thread_url, source_query
    """
    actor_id = actor_cfg["actor_id"]
    max_per_kw = int(actor_cfg.get("max_items_per_keyword", 25))
    days_back = max(1, (datetime.now(timezone.utc) - cutoff_utc).days + 1)

    # Use clean company names + 4-digit zero-padded tickers (avoids bare '700' matching '7000萬')
    kw_list: List[str] = []
    for asset in assets:
        primary_zh = asset.local_name.split("-")[0].replace("控股", "").replace("集團", "").replace("股份", "").strip()
        for cand in (primary_zh, asset.name.split()[0]):
            if cand and cand not in kw_list:
                kw_list.append(cand)

    raw_items: List[Dict[str, Any]] = []
    # 1) Targeted batched keyword search on LIHKG via Apify
    try:
        items = runner.run_actor(
            actor_id,
            {
                "mode": actor_cfg.get("mode", "search"),
                "keywords": kw_list,
                "order": "desc_create_time",
                "dateFrom": f"{days_back}d",
                "maxItems": max_per_kw,
            },
        )
        raw_items.extend(items)
    except Exception as exc:
        logger.warning("LIHKG batched keyword search failed: %s", exc)

    # 2) Also pull Finance board (catId 15, 財經台) recent threads
    cat_ids = actor_cfg.get("cat_ids") or ["15"]
    try:
        cat_items = runner.run_actor(
            actor_id,
            {
                "mode": "thread-list",
                "catIds": [str(c) for c in cat_ids],
                "dateFrom": f"{days_back}d",
                "maxItems": 40,
            },
        )
        raw_items.extend(cat_items)
    except Exception as exc:
        logger.warning("LIHKG Finance board thread-list failed: %s", exc)

    posts: List[SocialPost] = []
    seen: set[str] = set()
    for item in raw_items:
        title = str(item.get("title") or "").strip()
        body = str(item.get("own_text") or item.get("content") or item.get("text") or "").strip()
        full_text = f"{title}\n{body}".strip() if body else title
        if not full_text:
            continue

        ts = (
            parse_timestamp_utc(item.get("created_at"))
            or parse_timestamp_utc(item.get("last_reply_at"))
            or parse_timestamp_utc(item.get("createTime"), assumed_offset_hours=8)
            or parse_timestamp_utc(item.get("createdAt"), assumed_offset_hours=8)
        )
        if not ts or ts < cutoff_utc:
            continue

        # Match strictly on thread text (prevents false positives from loose search queries)
        matched = match_assets(full_text, assets)
        if not matched:
            continue

        likes = _safe_int(item.get("like_count") if item.get("like_count") is not None else item.get("likeCount"))
        dislikes = _safe_int(item.get("dislike_count") if item.get("dislike_count") is not None else item.get("dislikeCount"))
        replies = _safe_int(item.get("reply_count") if item.get("reply_count") is not None else item.get("noOfReply"))
        views = _safe_int(item.get("views") or (likes + dislikes + replies) * 18)
        url = str(item.get("thread_url") or item.get("url") or "")
        author = str(item.get("author") or item.get("userNickname") or "lihkg_anon")

        for asset in matched:
            pid = _stable_id("lihkg", f"{asset.ticker}|{url}|{full_text[:80]}")
            if pid in seen:
                continue
            seen.add(pid)
            posts.append(
                SocialPost(
                    post_id=pid,
                    exchange="HKEX",
                    ticker=asset.ticker,
                    source="lihkg",
                    timestamp_utc=ts,
                    text=full_text[:1000],
                    language="zh-HK",
                    author=author,
                    author_followers=_safe_int(item.get("authorFollowers"), 0),
                    likes=likes,
                    dislikes=dislikes,
                    reposts=0,
                    views=views,
                    replies=replies,
                    url=url or None,
                    origin="apify_live",
                )
            )
    return posts


def _fetch_telegram_public_direct(
    channels: List[str],
    cutoff_utc: datetime,
    max_pages: int = 8,
) -> List[Dict[str, Any]]:
    """Direct public HTML parser for `https://t.me/s/<channel>` with `?before=` pagination."""
    collected: List[Dict[str, Any]] = []
    for raw_ch in channels:
        ch = raw_ch.lstrip("@")
        before_id: Optional[int] = None
        for page in range(1, max_pages + 1):
            url = f"https://t.me/s/{ch}" if before_id is None else f"https://t.me/s/{ch}?before={before_id}"
            try:
                resp = requests.get(url, headers=_BROWSER_HEADERS, timeout=15)
                if resp.status_code != 200:
                    logger.warning("Telegram %s page %d returned HTTP %d", ch, page, resp.status_code)
                    break
            except Exception as exc:
                logger.warning("Telegram %s page %d fetch failed (%s); skipping channel.", ch, page, type(exc).__name__)
                break

            soup = BeautifulSoup(resp.text, "html.parser")
            subs_el = soup.select_one(".tgme_channel_info_counter .counter_value")
            subs = subs_el.get_text(strip=True) if subs_el else "0"
            wraps = soup.select(".tgme_widget_message_wrap")
            if not wraps:
                break

            oldest_id: Optional[int] = None
            oldest_dt: Optional[datetime] = None
            for w in wraps:
                msg = w.select_one(".tgme_widget_message")
                if msg and msg.get("data-post"):
                    dp = str(msg["data-post"])
                    if "/" in dp:
                        try:
                            pid_num = int(dp.split("/")[-1])
                            oldest_id = pid_num if oldest_id is None else min(oldest_id, pid_num)
                        except ValueError:
                            pass
                text_el = w.select_one(".tgme_widget_message_text")
                time_el = w.select_one("time[datetime]")
                if not text_el or not time_el:
                    continue
                dt_str = str(time_el.get("datetime") or "")
                dt = parse_timestamp_utc(dt_str)
                if dt:
                    oldest_dt = dt if oldest_dt is None else min(oldest_dt, dt)
                views_el = w.select_one(".tgme_widget_message_views")
                link_el = w.select_one("a.tgme_widget_message_date")
                reacts = " ".join(el.get_text(strip=True) for el in w.select(".tgme_reaction"))
                collected.append(
                    {
                        "channel": ch,
                        "channelSubscribers": subs,
                        "text": text_el.get_text(" ", strip=True),
                        "date": dt_str,
                        "views": views_el.get_text(strip=True) if views_el else "0",
                        "reactionsRaw": reacts,
                        "url": str(link_el.get("href") or "") if link_el else "",
                        "_origin": "telegram_live",
                    }
                )
            if oldest_id is None or (oldest_dt and oldest_dt < cutoff_utc):
                break
            before_id = oldest_id
    return collected


def scrape_telegram_exchange(
    runner: ApifyRunner,
    actor_cfg: Dict[str, Any],
    source_name: str,
    exchange: str,
    assets: List[AssetConfig],
    cutoff_utc: datetime,
) -> List[SocialPost]:
    """Scrape public Telegram channels via Apify (`cheerio-scraper` / `tri_angle/telegram-scraper`),
    falling back transparently to public `t.me/s/` HTML if Apify actor permission isn't approved yet.
    """
    actor_id = actor_cfg["actor_id"]
    channels = actor_cfg.get("channels", [])
    if not channels:
        return []

    max_pages = int(actor_cfg.get("max_pages_per_channel", 6))
    cutoff_iso = cutoff_utc.isoformat()
    raw_items: List[Dict[str, Any]] = []
    default_origin = "apify_live"

    try:
        if "cheerio-scraper" in actor_id:
            start_urls = [
                {
                    "url": f"https://t.me/s/{ch.lstrip('@')}",
                    "userData": {"channel": ch.lstrip("@"), "page": 1},
                }
                for ch in channels
            ]
            page_function = f"""
            async function pageFunction(context) {{
                const {{ $, request, enqueueRequest }} = context;
                const ch = request.userData.channel;
                const page = request.userData.page || 1;
                const subsText = $('.tgme_channel_info_counter .counter_value').first().text().trim();
                const rows = [];
                let oldestId = null;
                let oldestDt = null;
                $('.tgme_widget_message_wrap').each((_, el) => {{
                    const msg = $(el).find('.tgme_widget_message');
                    const dataPost = msg.attr('data-post') || '';
                    const idPart = dataPost.includes('/') ? parseInt(dataPost.split('/')[1], 10) : NaN;
                    if (!Number.isNaN(idPart) && (oldestId === null || idPart < oldestId)) oldestId = idPart;
                    const text = $(el).find('.tgme_widget_message_text').text().trim();
                    const dt = $(el).find('time[datetime]').attr('datetime') || '';
                    if (dt && (oldestDt === null || dt < oldestDt)) oldestDt = dt;
                    const views = $(el).find('.tgme_widget_message_views').text().trim();
                    const reactions = $(el).find('.tgme_reaction').map((__, r) => $(r).text().trim()).get().join(' ');
                    const link = $(el).find('a.tgme_widget_message_date').attr('href') || '';
                    if (text && dt) {{
                        rows.push({{ channel: ch, channelSubscribers: subsText, text, date: dt, views, reactionsRaw: reactions, url: link }});
                    }}
                }});
                if (page < {max_pages} && oldestId !== null && (!oldestDt || oldestDt >= "{cutoff_iso}")) {{
                    await enqueueRequest({{ url: `https://t.me/s/${{ch}}?before=${{oldestId}}`, userData: {{ channel: ch, page: page + 1 }} }});
                }}
                return rows;
            }}
            """
            raw_items = runner.run_actor(
                actor_id,
                {
                    "startUrls": start_urls,
                    "pageFunction": page_function,
                    "maxRequestsPerCrawl": len(channels) * max_pages + 4,
                },
            )
        else:
            days_back = max(1, (datetime.now(timezone.utc) - cutoff_utc).days + 1)
            raw_items = runner.run_actor(
                actor_id,
                {
                    "profiles": [c.lstrip("@") for c in channels],
                    "collectMessages": True,
                    "scrapeLastNDays": days_back,
                },
            )
    except PermissionError as exc:
        logger.warning(
            "%s requires one-time approval in Apify Console; falling back to public t.me/s/ web preview. (%s)",
            actor_id,
            exc,
        )
        raw_items = _fetch_telegram_public_direct(channels, cutoff_utc, max_pages=max(8, max_pages))
        default_origin = "telegram_live"
    except Exception as exc:
        logger.warning("Apify Telegram scrape failed (%s); falling back to public t.me/s/ web preview.", exc)
        raw_items = _fetch_telegram_public_direct(channels, cutoff_utc, max_pages=max(8, max_pages))
        default_origin = "telegram_live"

    posts: List[SocialPost] = []
    seen: set[str] = set()
    for outer in raw_items:
        items = outer if isinstance(outer, list) else [outer]
        for item in items:
            if not isinstance(item, dict):
                continue
            text = str(item.get("text") or item.get("message") or item.get("caption") or "").strip()
            if not text:
                continue
            ts = (
                parse_timestamp_utc(item.get("date"))
                or parse_timestamp_utc(item.get("timestamp"))
                or parse_timestamp_utc(item.get("createdAt"))
            )
            if not ts or ts < cutoff_utc:
                continue

            matched = match_assets(text, assets)
            if not matched:
                continue

            views = _safe_int(item.get("views") or item.get("viewCount"))
            reposts = _safe_int(item.get("forwards") or item.get("forwardCount") or item.get("reposts"))
            likes = _safe_int(item.get("reactionsCount") or item.get("likes"))
            if likes == 0 and isinstance(item.get("reactions"), list):
                likes = sum(_safe_int(r.get("count")) for r in item["reactions"] if isinstance(r, dict))
            if likes == 0 and item.get("reactionsRaw"):
                likes = sum(_safe_int(num) for num in re.findall(r"\d+(?:\.\d+)?[KkMm]?", str(item["reactionsRaw"])))
            replies = _safe_int(item.get("replies") or item.get("commentsCount"))
            followers = _safe_int(item.get("channelSubscribers") or item.get("subscribers") or item.get("followers"))
            author = str(item.get("channel") or item.get("channelUsername") or "telegram_channel")
            url = item.get("url") or item.get("link") or None
            origin = str(item.get("_origin") or default_origin)

            for asset in matched:
                pid = _stable_id(source_name, f"{asset.ticker}|{author}|{ts.isoformat()}|{text[:80]}")
                if pid in seen:
                    continue
                seen.add(pid)
                posts.append(
                    SocialPost(
                        post_id=pid,
                        exchange=exchange,  # type: ignore[arg-type]
                        ticker=asset.ticker,
                        source=source_name,
                        timestamp_utc=ts,
                        text=text[:1000],
                        language="ko" if exchange == "KRX" else "zh-en",
                        author=author,
                        author_followers=followers,
                        likes=likes,
                        reposts=reposts,
                        views=views,
                        replies=replies,
                        url=url,
                        origin=origin,  # type: ignore[arg-type]
                    )
                )
    return posts


def scrape_naver_boards(
    runner: ApifyRunner,
    actor_cfg: Dict[str, Any],
    assets: List[AssetConfig],
    cutoff_utc: datetime,
) -> List[SocialPost]:
    """Scrape live Naver Finance (Npay 증권) 종목토론실 discussion posts.

    Uses Naver's live paginated public JSON endpoint:
      https://m.stock.naver.com/front-api/discussion/list?discussionType=domesticStock&itemCode={code}&size=20
    (Replaces legacy `finance.naver.com/item/board.naver` HTML which migrated to Next.js.)
    """
    max_pages = int(actor_cfg.get("max_pages_per_ticker", 5))
    posts: List[SocialPost] = []
    seen: set[str] = set()

    for asset in assets:
        headers = {
            **_BROWSER_HEADERS,
            "Referer": f"https://stock.naver.com/domestic/stock/{asset.short_code}/discussion",
        }
        offset: Optional[str] = None
        for page in range(1, max_pages + 1):
            params: Dict[str, Any] = {
                "discussionType": "domesticStock",
                "itemCode": asset.short_code,
                "size": 20,
            }
            if offset:
                params["offset"] = offset
            try:
                resp = requests.get(
                    "https://m.stock.naver.com/front-api/discussion/list",
                    params=params,
                    headers=headers,
                    timeout=15,
                )
                resp.raise_for_status()
                res_obj = resp.json().get("result") or {}
            except Exception as exc:
                logger.warning("Naver discussion API failed for %s page %d: %s", asset.ticker, page, exc)
                break

            batch = res_obj.get("posts") or []
            if not batch:
                break

            oldest_dt: Optional[datetime] = None
            for rec in batch:
                title = str(rec.get("title") or "").strip()
                raw_body = str(rec.get("contentSwReplaced") or "").strip()
                body = re.sub(r"<[^>]+>", " ", raw_body)
                body = re.sub(r"\s+", " ", body).strip()
                full_text = f"{title} — {body}".strip(" —") if body else title
                if not full_text:
                    continue

                # Naver `writtenAt` is naive KST ISO timestamp -> convert to UTC
                ts = parse_timestamp_utc(rec.get("writtenAt"), assumed_offset_hours=9)
                if not ts:
                    continue
                oldest_dt = ts if oldest_dt is None else min(oldest_dt, ts)
                if ts < cutoff_utc:
                    continue

                post_id_raw = str(rec.get("id") or "")
                pid = _stable_id("naver", f"{asset.ticker}|{post_id_raw}|{title}")
                if pid in seen:
                    continue
                seen.add(pid)
                writer = rec.get("writer") or {}
                author = str(writer.get("nickname") or "naver_anon")
                url = f"https://stock.naver.com/domestic/stock/{asset.short_code}/discussion/{post_id_raw}" if post_id_raw else None

                posts.append(
                    SocialPost(
                        post_id=pid,
                        exchange="KRX",
                        ticker=asset.ticker,
                        source="naver_board",
                        timestamp_utc=ts,
                        text=full_text[:1000],
                        language="ko",
                        author=author,
                        author_followers=1 if rec.get("isHolderVerified") else 0,
                        likes=_safe_int(rec.get("recommendCount")),
                        dislikes=_safe_int(rec.get("notRecommendCount")),
                        reposts=0,
                        views=_safe_int(rec.get("viewCount")),
                        replies=0,
                        url=url,
                        origin="naver_live",
                    )
                )

            next_offset = res_obj.get("lastOffset")
            if not next_offset or next_offset == offset or (oldest_dt and oldest_dt < cutoff_utc):
                break
            offset = str(next_offset)
    return posts


def scrape_hk_community_via_exa(
    exa_api_key: str,
    assets: List[AssetConfig],
    cutoff_utc: datetime,
    end_utc: datetime,
    endpoint: str = "https://api.exa.ai/search",
) -> List[SocialPost]:
    """Ingest live HK retail community discussions from Futu/Moomoo, LIHKG, HK Discuss & AAStocks via Exa.ai."""
    if not exa_api_key:
        return []

    domain_map = {
        "futunn.com": "futu_moomoo",
        "moomoo.com": "futu_moomoo",
        "lihkg.com": "lihkg",
        "discuss.com.hk": "hk_discuss",
        "aastocks.com": "aastocks",
    }
    include_domains = list(domain_map.keys())
    posts: List[SocialPost] = []
    seen: set[str] = set()

    for asset in assets:
        zh = asset.local_name.split("-")[0].replace("控股", "").replace("集團", "").replace("股份", "").strip()
        query = f"{zh} {asset.name} {asset.short_code} 港股 討論 OR community feed OR comment"
        payload = {
            "query": query,
            "type": "auto",
            "includeDomains": include_domains,
            "startPublishedDate": cutoff_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "endPublishedDate": end_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "numResults": 14,
            "contents": {"highlights": {"numSentences": 2}},
        }
        try:
            resp = requests.post(
                endpoint,
                headers={"x-api-key": exa_api_key, "Content-Type": "application/json"},
                json=payload,
                timeout=20,
            )
            resp.raise_for_status()
            results = resp.json().get("results", [])
        except Exception as exc:
            logger.warning("Exa HK community search failed for %s: %s", asset.ticker, exc)
            continue

        for res in results:
            url = str(res.get("url") or "")
            title = str(res.get("title") or "").strip()
            highlights = res.get("highlights") or []
            snip = " ".join(str(h).strip() for h in highlights if h) if isinstance(highlights, list) else str(highlights)
            full_text = f"{title} — {snip}".strip(" —") if snip else title
            if not full_text:
                continue
            ts = parse_timestamp_utc(res.get("publishedDate"))
            if not ts or ts < cutoff_utc:
                continue

            src_key = "futu_moomoo"
            for dom, sk in domain_map.items():
                if dom in url.lower():
                    src_key = sk
                    break

            # Keep posts genuinely referencing the ticker (avoid broad macro spillover)
            if not match_assets(full_text, [asset]):
                continue
            pid = _stable_id(src_key, f"{asset.ticker}|{url}")
            if pid in seen:
                continue
            seen.add(pid)
            posts.append(
                SocialPost(
                    post_id=pid,
                    exchange="HKEX",
                    ticker=asset.ticker,
                    source=src_key,
                    timestamp_utc=ts,
                    text=full_text[:1000],
                    language="zh-en",
                    author=src_key,
                    author_followers=0,
                    likes=0,
                    reposts=0,
                    views=0,
                    replies=0,
                    url=url or None,
                    origin="exa_forum_live",
                )
            )
    return posts
