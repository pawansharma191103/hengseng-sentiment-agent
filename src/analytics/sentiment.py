"""Multilingual Financial Sentiment Scorer (English, Traditional Chinese / Cantonese, Korean).

Supports two backends:
- `lexicon` (default): Fast, deterministic, zero-download domain lexicon covering EN financial
  terms, HK/LIHKG Cantonese stock slang, and KRX/Naver retail stock slang with negation handling.
- `hf` (optional): Uses a HuggingFace multilingual sentiment pipeline when installed and requested.
"""

from __future__ import annotations

import logging
import math
import re
from typing import Dict, List, Tuple

from src.models_schema import DirectionLabel, NewsArticle, SocialPost

logger = logging.getLogger(__name__)

# --- English Financial Lexicon ---
_EN_LEXICON: Dict[str, float] = {
    "bullish": 1.0, "breakout": 0.9, "beats": 0.9, "beat": 0.8, "upgrade": 0.85,
    "upgrades": 0.85, "upgraded": 0.85, "surge": 0.85, "surges": 0.85, "rally": 0.85,
    "accumulate": 0.75, "buying": 0.65, "buyback": 0.7, "buybacks": 0.7, "upside": 0.7,
    "strong": 0.6, "resilient": 0.6, "robust": 0.65, "expansion": 0.65, "expanding": 0.65,
    "constructive": 0.55, "positive": 0.6, "outperform": 0.8, "upbeat": 0.75,
    "accelerates": 0.7, "accelerating": 0.7, "catalyst": 0.45, "favored": 0.55,
    "growth": 0.45, "inflows": 0.65, "inflow": 0.6, "long": 0.45, "solid": 0.55,
    "improving": 0.55, "lifted": 0.6, "gain": 0.55, "gains": 0.55, "recovery": 0.6,
    "bearish": -1.0, "breakdown": -0.95, "missed": -0.9, "miss": -0.8, "downgrade": -0.9,
    "downgrades": -0.9, "trimmed": -0.65, "retreated": -0.6, "selloff": -0.9, "selling": -0.6,
    "outflows": -0.7, "outflow": -0.65, "caution": -0.5, "cautious": -0.45, "weak": -0.65,
    "weakening": -0.7, "pressure": -0.5, "compression": -0.55, "headwinds": -0.65,
    "headwind": -0.65, "downside": -0.7, "risk": -0.35, "reducing": -0.45, "defensive": -0.4,
    "scrutiny": -0.5, "slower": -0.5, "softer": -0.5, "concern": -0.55, "concerns": -0.55,
    "declining": -0.6, "drop": -0.65, "plunge": -0.95, "short": -0.4, "cut": -0.5,
    "cuts": -0.5, "conservative": -0.35, "conservatively": -0.35, "rejected": -0.55,
    "reductions": -0.65, "elevated": -0.25, "volatile": -0.25, "volatility": -0.2,
    # Neutral anchors (small weight to prevent noise)
    "range-bound": 0.0, "sideways": 0.0, "awaiting": 0.0, "mixed": 0.0, "balanced": 0.0,
}
_EN_NEGATORS = {"not", "no", "never", "hardly", "barely", "without", "unlikely", "fails", "failed"}
_EN_INTENSIFIERS = {"very": 1.35, "strongly": 1.35, "sharp": 1.25, "sharply": 1.25, "major": 1.2}

# --- Traditional Chinese / Cantonese HKEX (LIHKG / AAStocks) Lexicon ---
_ZH_BULL: Dict[str, float] = {
    "爆升": 1.0, "大升": 0.9, "睇升": 0.85, "睇好": 0.8, "利好": 0.8, "牛軍": 0.85,
    "突破": 0.8, "好勁": 0.85, "買入機會": 0.85, "加倉": 0.75, "掃貨": 0.8, "上調": 0.8,
    "上修": 0.75, "強勁": 0.7, "加碼": 0.7, "揸實": 0.65, "長揸": 0.6, "穩陣": 0.55,
    "放量": 0.5, "升": 0.45, "牛": 0.45, "🚀": 0.8, "💎": 0.5,
    # Simplified Chinese variants common on HK/China Telegram feeds
    "上涨": 0.7, "大涨": 0.9, "暴涨": 1.0, "飙升": 0.95, "看好": 0.8, "增持": 0.75,
    "买入": 0.75, "回购": 0.7, "回購": 0.7, "强劲": 0.7, "上调": 0.8, "超预期": 0.85,
    "反弹": 0.6, "新高": 0.85, "领先": 0.55, "增长": 0.55, "盈利": 0.5, "涨": 0.45,
}
_ZH_BEAR: Dict[str, float] = {
    "跳水": -1.0, "崩盤": -1.0, "暴跌": -1.0, "大跌": -0.9, "睇淡": -0.85, "看淡": -0.85,
    "空軍": -0.85, "止蝕": -0.85, "蟹貨": -0.8, "派貨": -0.8, "跌穿": -0.85, "利淡": -0.8,
    "唔見底": -0.85, "越溝越深": -0.85, "乏力": -0.7, "偏高": -0.5, "壓力大": -0.65,
    "縮水": -0.6, "氣氛差": -0.65, "回調": -0.4, "又跌": -0.75, "跌": -0.45, "熊": -0.45,
    "😭": -0.4,
    # Simplified Chinese variants
    "下跌": -0.7, "下调": -0.8, "利空": -0.85, "减持": -0.75, "卖出": -0.7, "抛售": -0.85,
    "亏损": -0.8, "下滑": -0.7, "跌破": -0.85, "承压": -0.65, "不及预期": -0.85,
    "回调": -0.4, "跌": -0.45, "低迷": -0.65, "萎缩": -0.65, "风险": -0.35, "走弱": -0.65,
}
_ZH_NEGATORS = ("唔", "冇", "未", "不", "難")

# --- Korean KRX / Naver 종목토론실 Lexicon ---
_KO_BULL: Dict[str, float] = {
    "떡상": 1.0, "가즈아": 0.9, "서프라이즈": 0.9, "호재": 0.85, "상향": 0.8, "돌파": 0.8,
    "신고가": 0.9, "강세": 0.8, "급등": 0.95, "상승": 0.75, "반등": 0.7, "쌍끌이": 0.8,
    "매수세": 0.75, "매수": 0.55, "저평가": 0.65, "지켰네": 0.55, "살아나": 0.65, "승리": 0.7,
    "기대": 0.5, "존버": 0.35, "추천": 0.5,
}
_KO_BEAR: Dict[str, float] = {
    "떡락": -1.0, "폭락": -1.0, "급락": -0.95, "손절": -0.9, "악재": -0.9, "붕괴": -0.95,
    "약세": -0.8, "하락": -0.75, "부진": -0.75, "매도 폭탄": -0.9, "매도": -0.55,
    "물렸다": -0.75, "물타기": -0.45, "공매도": -0.7, "우려": -0.6, "빠졌다": -0.7,
    "비중 축소": -0.7, "멀었다": -0.6, "추가 하락": -0.85, "하향": -0.75,
}
_KO_NEGATORS = ("안 ", "못 ", "아니", "하지 마")


def label_from_score(score: float, threshold: float = 0.12) -> DirectionLabel:
    if score >= threshold:
        return "BULLISH"
    if score <= -threshold:
        return "BEARISH"
    return "NEUTRAL"


def compute_engagement_weight(post: SocialPost) -> float:
    """Log-compressed engagement + author influence weight to prevent whale outliers."""
    raw = (
        1.0
        + 1.5 * post.likes
        + 2.5 * post.reposts
        + 1.0 * post.replies
        + 0.04 * post.views
        + 0.015 * post.author_followers
    )
    return round(math.log1p(max(0.0, raw)), 4)


def _score_english(text: str) -> List[float]:
    tokens = re.findall(r"[a-zA-Z]+(?:-[a-zA-Z]+)?", text.lower())
    scores: List[float] = []
    for i, tok in enumerate(tokens):
        base = _EN_LEXICON.get(tok)
        if base is None:
            continue
        window = tokens[max(0, i - 3):i]
        mult = 1.0
        if any(w in _EN_NEGATORS for w in window):
            mult *= -0.75
        if any(w in _EN_INTENSIFIERS for w in window):
            mult *= 1.25
        scores.append(base * mult)
    return scores


def _score_phrases(text: str, lex: Dict[str, float], negators: Tuple[str, ...]) -> List[float]:
    hits: List[float] = []
    for phrase, weight in lex.items():
        idx = text.find(phrase)
        if idx == -1:
            continue
        # Special guard: skip single-char "升"/"跌" if already matched inside compound word handled below
        prefix = text[max(0, idx - 3):idx]
        mult = -0.65 if any(neg in prefix for neg in negators) else 1.0
        hits.append(weight * mult)
    return hits


def score_text_lexicon(text: str) -> float:
    """Compute bounded [-1, 1] financial sentiment score for EN / ZH-HK / KO text."""
    if not text or not text.strip():
        return 0.0
    hits: List[float] = []
    hits.extend(_score_english(text))
    hits.extend(_score_phrases(text, _ZH_BULL, _ZH_NEGATORS))
    hits.extend(_score_phrases(text, _ZH_BEAR, _ZH_NEGATORS))
    hits.extend(_score_phrases(text, _KO_BULL, _KO_NEGATORS))
    hits.extend(_score_phrases(text, _KO_BEAR, _KO_NEGATORS))
    if not hits:
        return 0.0
    # Smooth saturation via tanh keeps multi-hit posts crisp yet bounded in [-1, 1]
    raw_sum = sum(hits) / math.sqrt(len(hits))
    return round(float(math.tanh(raw_sum * 0.85)), 4)


class SentimentScorer:
    """Pluggable scorer supporting fast multilingual lexicon or HuggingFace transformer."""

    def __init__(self, backend: str = "lexicon") -> None:
        self.backend = backend
        self._hf_pipe = None
        if backend == "hf":
            self._init_hf()

    def _init_hf(self) -> None:
        try:
            from transformers import pipeline  # type: ignore

            model_name = "lxyuan/distilbert-base-multilingual-cased-sentiments-student"
            logger.info("Loading HuggingFace sentiment pipeline: %s", model_name)
            self._hf_pipe = pipeline("sentiment-analysis", model=model_name, truncation=True, max_length=256)
        except Exception as exc:
            logger.warning("HF sentiment backend unavailable (%s); falling back to multilingual lexicon.", exc)
            self.backend = "lexicon"

    def score(self, text: str) -> Tuple[float, DirectionLabel]:
        if self._hf_pipe is not None and self.backend == "hf":
            try:
                out = self._hf_pipe(text[:512])[0]
                lbl = str(out["label"]).lower()
                conf = float(out["score"])
                if "pos" in lbl:
                    sc = conf
                elif "neg" in lbl:
                    sc = -conf
                else:
                    sc = 0.0
                sc = round(max(-1.0, min(1.0, sc)), 4)
                return sc, label_from_score(sc)
            except Exception:
                pass
        sc = score_text_lexicon(text)
        return sc, label_from_score(sc)

    def annotate_posts(self, posts: List[SocialPost]) -> List[SocialPost]:
        for post in posts:
            sc, lbl = self.score(post.text)
            post.sentiment_score = sc
            post.sentiment_label = lbl
            post.engagement_weight = compute_engagement_weight(post)
        return posts

    def annotate_news(self, articles: List[NewsArticle]) -> List[NewsArticle]:
        for art in articles:
            # Title carries stronger signal than body snippet
            t_sc, _ = self.score(art.title)
            s_sc, _ = self.score(art.snippet)
            combined = round(0.6 * t_sc + 0.4 * s_sc, 4) if art.snippet else t_sc
            art.sentiment_score = combined
            art.sentiment_label = label_from_score(combined)
        return articles
