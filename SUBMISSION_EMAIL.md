**To:** gilad@crowdwisdomtrading.com  
**Subject:** Internship Assessment Submission — HengSeng & KRX Sentiment Price Prediction Agent

Hi Gilad,

Thank you for the opportunity to complete the AI Agents Developer internship assessment. Please find my submission below:

### 1. Repository
- **GitHub / GitLab Link:** `<PASTE YOUR REPO URL HERE>`

### 2. API Tokens & Apify Actor IDs (for Reproduction)
*(Keep `.env` out of Git — paste your real tokens privately here before sending.)*
- **APIFY_TOKEN:** `<YOUR_APIFY_TOKEN>`
- **EXA_API_KEY:** `<YOUR_EXA_API_KEY>`
- **TAVILY_API_KEY (optional):** `<OPTIONAL_OR_N/A>`

**Apify Actor IDs & Live Sources Used:**
- **HKEX — LIHKG (連登財經台):** `claude_code_reviewer/lihkg-scraper` *(alt: `claude_code_reviewer/lihkg-scraper-en`)* — live snake_case schema verified (`created_at`, `like_count`, `dislike_count`, `reply_count`, `thread_url`).
- **HKEX — Futu / Moomoo, HK Discuss, AAStocks & LIHKG Community:** Exa.ai domain-filtered search (`futunn.com`, `moomoo.com`, `lihkg.com`, `discuss.com.hk`, `aastocks.com`) + Telegram (`apify/cheerio-scraper` / alt `tri_angle/telegram-scraper`, public `t.me/s/` fallback).
- **KRX — Naver Finance (종목토론실):** Live paginated public JSON API (`m.stock.naver.com/front-api/discussion/list`, used after legacy `finance.naver.com/item/board.naver` migrated to Next.js; optional Apify enrichment via `parseforge/naver-finance-scraper`).
- **KRX — Telegram Equity Channels:** `apify/cheerio-scraper` *(alt: `tri_angle/telegram-scraper`, public `t.me/s/` fallback)*.
- **News Sentiment (Both Exchanges):** Exa.ai Search API (`https://api.exa.ai/search`).
- **OHLCV Market Data:** Yahoo Finance v8 Chart API (`1h` + `1d` bars, UTC aligned).

### 3. Live Run Summary (`2026-12-19`, Last 10 Days)
- **Live Data Ingested:** `457` real social/community posts + `120` real Exa.ai news articles (`12`/ticker) + `1,400` live `1h` bars + `1,070` live `1d` bars across all 10 equities (`0700.HK`, `9988.HK`, `3690.HK`, `1810.HK`, `1211.HK` and `005930.KS`, `000660.KS`, `035420.KS`, `005380.KS`, `035720.KS`).
- **Out-of-Sample Walk-Forward Validation (`1h`, 6 expanding folds, 1-bar embargo):**
  - **`ElasticNet` (selected):** `51.36%` directional accuracy, `+0.0344` Spearman IC, `1.1635%` RMSE (`0.65%` MAE on latest `n+1` bar check across the 10 tickers).
  - **`Ridge` Sentiment Ablation:** Adding live sentiment lifted Spearman IC from **`-0.0063` → `+0.0425` (`+0.0488`)** and directional accuracy from **`50.78%` → `51.07%`**.
  - *Honest note:* After 2 bps round-trip costs, 1h net Sharpe is slightly negative (`-0.92` / `-0.99`), illustrating realistic transaction-cost friction on short-horizon bars even when rank IC is positive.
- **Visual Dashboard:** Open `outputs/report.html` in any browser (standalone inline SVG charts, sortable exchange leaderboards, S/R ladders, sparklines, `n+1` OOS actual-vs-predicted check, equity curve, ablation panel, and actor registry).

### 4. Verification
- All unit & causality tests pass (`python -m unittest discover -s tests -v` — `6/6` tests covering UTC conversion, EN/ZH-HK/KO slang sentiment, numeric ticker boundary guards, strict zero-look-ahead alignment, live LIHKG schema parsing, and S/R math).

Best regards,  
`<YOUR NAME>`
