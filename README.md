# HengSeng & KRX Sentiment Price Prediction Agent

A Python-based multi-source financial sentiment and `n+1` price prediction pipeline built for the **CrowdWisdomTrading AI Agents Developer Internship Assessment**.

Covers **5 Hong Kong (HKEX / Hang Seng)** equities and **5 South Korean (KRX / KOSPI)** equities using **multiple social/community sources per exchange** plus **Exa.ai recent news sentiment**, strict UTC timestamp alignment, creative alternative-data features, multi-method Support/Resistance levels, rigorous expanding-window walk-forward validation (with an explicit sentiment ablation test), and a standalone interactive HTML visual dashboard.

---

## Live Run Snapshot (`2026-12-19`, Last 10 Days)

| Metric | Live Result |
|---|---|
| Social / Community Posts (10d) | **`457`** (`apify_live`, `exa_forum_live`, `naver_live`, `telegram_live`) |
| Exa.ai News Articles (10d) | **`120`** (`12` per ticker across HKEX & KRX) |
| Market Data (Yahoo Finance v8) | **`1,400`** `1h` bars + **`1,070`** `1d` bars |
| Walk-Forward CV | 6 expanding folds, grouped by UTC timestamp, 1-bar embargo |
| Best Intraday Model (`1h`) | **`ElasticNet`** (`51.36%` dir acc, `+0.0344` Spearman IC, `1.1635%` RMSE) |
| Sentiment Ablation (`Ridge`) | Price-Only IC **`-0.0063`** → Price + Sentiment IC **`+0.0425`** (**`+0.0488` lift**) |
| Latest `n+1` Check (10 tickers) | **`0.65%`** mean absolute error (`1810.HK` `-0.17%`, `005380.KS` `+0.18%`, `0700.HK` `-0.42%`) |

> **Honest Quantitative Note:** Although live sentiment produces positive out-of-sample rank IC (`+0.034` to `+0.043`), net annualized Sharpe after 2 bps round-trip fees is slightly negative on `1h` bars (`-0.92` / `-0.99`). This reflects genuine short-horizon execution-cost friction rather than overfitted metrics.

---

## Architecture

```mermaid
flowchart LR
  subgraph Social["Social & Community Sentiment"]
    HK1["LIHKG (Apify Actor)"]
    HK2["Futu / Moomoo / HK Discuss / AAStocks (Exa) & Telegram"]
    KR1["Naver Finance (종목토론실 Live JSON API)"]
    KR2["Telegram (KR Equity Channels)"]
  end

  subgraph News["News Sentiment"]
    EXA["Exa.ai /search (10d)"]
  end

  subgraph Market["OHLCV Market Data"]
    YF["Yahoo Finance Chart API (1h & 1d)"]
  end

  Social --> UTC["UTC Alignment & Multilingual Scorer (EN / ZH / KO)"]
  News --> UTC
  Market --> TECH["Technicals & S/R (Pivots, Swing, POC, BB, ATR, RSI)"]
  UTC --> FEAT["Strict Causal Feature Panel (Zero Look-Ahead)"]
  TECH --> FEAT
  FEAT --> WF["Expanding-Window Walk-Forward ML (Embargo = 1 bar)"]
  WF --> SIG["Position Sizing, R:R & Contrarian Flags"]
  SIG --> REP["Interactive HTML Dashboard + Markdown + CSV + JSON"]
```

---

## Engineering Notes Discovered During Live Testing

1. **LIHKG Actor Schema & Precision:** Verified `claude_code_reviewer/lihkg-scraper` expects `keywords` (array) and emits snake_case fields (`created_at`, `like_count`, `dislike_count`, `reply_count`, `thread_url`). Removed bare numeric keyword `"700"` after observing a false match (`"7000萬維修合約"`), and enforced strict word-boundary ticker matching.
2. **Naver Finance Migration:** Legacy `finance.naver.com/item/board.naver` HTML now redirects to a Next.js SPA (`stock.naver.com/domestic/stock/{code}/discussion`). Switched directly to Naver's live cursor-paginated public JSON endpoint (`m.stock.naver.com/front-api/discussion/list`) with KST→UTC conversion and verified holder flags.
3. **Apify Permission & Auth Hardening:** Switched from `?token=` URL params to **`Authorization: Bearer`** headers so API tokens never leak into error tracebacks. `apify/cheerio-scraper` triggers a one-time approval prompt on free accounts (`full-permission-actor-not-approved`), so Telegram falls back cleanly to public `t.me/s/` HTML previews until approved.

---

## Quickstart

### 1. Install Dependencies
```bash
python -m venv .venv
.venv\Scripts\activate      # Windows (or `source .venv/bin/activate` on macOS/Linux)
pip install -r requirements.txt
```

### 2. Run Offline Demo (No Keys Needed)
```bash
python run_pipeline.py --mode demo
```

### 3. Run Live Mode (Real Apify + Exa + Yahoo Finance + Naver)
```bash
cp .env.example .env
# Add APIFY_TOKEN and EXA_API_KEY in .env
python run_pipeline.py --mode live --days 10
```

### 4. View Visual Dashboard & Outputs
Open [`outputs/report.html`](outputs/report.html) in any browser (zero external CDN deps). Also generated:
- `outputs/summary.md` — Executive summary + latest `n+1` prediction-vs-actual check
- `outputs/predictions.csv` — Ranked ticker table sorted per exchange
- `outputs/validation_metrics.csv` — Out-of-sample model comparison table
- `outputs/oos_predictions.csv` — Row-level walk-forward predictions vs. actuals
- `outputs/ticker_reports.json` — Full structured JSON payload

### 5. Run Unit & Causality Tests
```bash
python -m unittest discover -s tests -v
```

---

## Reproducible Apify Actor IDs

See [`config/actors.yaml`](config/actors.yaml) for full schemas and channel lists:

| Source Key | Exchange | Apify Actor ID | Alternate / Notes |
|---|---|---|---|
| `lihkg` | HKEX | `claude_code_reviewer/lihkg-scraper` | `claude_code_reviewer/lihkg-scraper-en` |
| `telegram_hk` | HKEX | `apify/cheerio-scraper` | `tri_angle/telegram-scraper` / public `t.me/s/` |
| `naver_board` | KRX | `apify/cheerio-scraper` | Live JSON API + `parseforge/naver-finance-scraper` |
| `telegram_kr` | KRX | `apify/cheerio-scraper` | `tri_angle/telegram-scraper` / public `t.me/s/` |
| `aastocks` *(bonus)* | HKEX | `apify/cheerio-scraper` | Exa forum domain enrichment |
| `daum_finance` *(bonus)* | KRX | `apify/cheerio-scraper` | — |

---

## Security Note

Never commit your real `.env` file or API keys to GitHub/GitLab. Share tokens privately via email as drafted in [`SUBMISSION_EMAIL.md`](SUBMISSION_EMAIL.md).
