# HengSeng & KRX Sentiment Price Prediction Report

- **Generated (UTC):** `2026-12-19 13:58 UTC`
- **Mode / Provenance:** `LIVE` (Social: `apify_live, exa_forum_live, naver_live, telegram_live`, News: `exa_live`, Market: `yahoo_live`)
- **Best Intraday Walk-Forward Model (Sentiment + Technicals):** `ElasticNet`
- **Best Daily Walk-Forward Model (Technicals Baseline):** `RandomForest`

## HKEX (Hang Seng) — Sources: LIHKG + Futu/Moomoo + HK Discuss + AAStocks + Telegram + Exa News

| Rank | Ticker | Asset | Price | Mentions (10d) | Social Sent | News Sent | Composite | Dir | Position | S1 / R1 | n+1 (1h) | n+1 (1d) | Alert |
|---:|---|---|---:|---:|---:|---:|---:|---|---|---|---|---|---|
| 1 | `1211.HK` | BYD Company | 54.95 HKD | 12 | +0.26 | -0.14 | **+0.10** | NEUTRAL | **HOLD** (0.0%) | 53.03 / 58.33 | 54.94 (-0.02%) | 54.71 (-0.43%) | — |
| 2 | `9988.HK` | Alibaba Group | 81.45 HKD | 11 | +0.30 | +0.08 | **+0.21** | NEUTRAL | **HOLD** (0.0%) | 79.00 / 85.20 | 81.31 (-0.17%) | 81.20 (-0.31%) | — |
| 3 | `3690.HK` | Meituan | 67.35 HKD | 11 | +0.15 | +0.19 | **+0.17** | NEUTRAL | **HOLD** (0.0%) | 64.77 / 71.67 | 67.31 (-0.06%) | 67.15 (-0.29%) | — |
| 4 | `0700.HK` | Tencent Holdings | 341.00 HKD | 11 | +0.02 | +0.00 | **+0.01** | NEUTRAL | **HOLD** (0.0%) | 333.53 / 352.53 | 340.46 (-0.16%) | 339.84 (-0.34%) | — |
| 5 | `1810.HK` | Xiaomi Corp | 24.22 HKD | 8 | +0.31 | +0.17 | **+0.25** | NEUTRAL | **HOLD** (0.0%) | 23.73 / 25.13 | 24.21 (-0.03%) | 24.14 (-0.35%) | — |

## KRX (KOSPI) — Sources: Naver Finance (종목토론실) + Telegram + Exa News

| Rank | Ticker | Asset | Price | Mentions (10d) | Social Sent | News Sent | Composite | Dir | Position | S1 / R1 | n+1 (1h) | n+1 (1d) | Alert |
|---:|---|---|---:|---:|---:|---:|---:|---|---|---|---|---|---|
| 1 | `005930.KS` | Samsung Electronics | 178,100.00 KRW | 82 | -0.04 | +0.11 | **+0.02** | NEUTRAL | **HOLD** (0.0%) | 169,533.33 / 183,833.33 | 178,009.72 (-0.05%) | 177,678.64 (-0.24%) | — |
| 2 | `000660.KS` | SK Hynix | 1,225,000.00 KRW | 81 | -0.02 | +0.27 | **+0.10** | NEUTRAL | **HOLD** (0.0%) | 1,128,333.33 / 1,294,333.33 | 1,225,968.65 (+0.08%) | 1,222,637.46 (-0.19%) | — |
| 3 | `035420.KS` | NAVER Corp | 150,900.00 KRW | 81 | +0.02 | +0.04 | **+0.03** | NEUTRAL | **HOLD** (0.0%) | 143,800.00 / 160,000.00 | 150,822.74 (-0.05%) | 150,021.70 (-0.58%) | — |
| 4 | `005380.KS` | Hyundai Motor | 272,500.00 KRW | 80 | +0.09 | +0.02 | **+0.06** | NEUTRAL | **HOLD** (0.0%) | 261,500.00 / 281,000.00 | 272,362.09 (-0.05%) | 270,993.16 (-0.55%) | — |
| 5 | `035720.KS` | Kakao Corp | 29,250.00 KRW | 80 | +0.01 | -0.02 | **-0.00** | NEUTRAL | **HOLD** (0.0%) | 27,800.00 / 31,500.00 | 29,209.81 (-0.14%) | 29,046.27 (-0.70%) | — |

## Latest Out-of-Sample n+1 Prediction vs. Actual Check

| Exchange | Ticker | Asset | Latest OOS Pred | Latest OOS Actual | Error (%) | Next Bar Forecast (1h) | Daily Forecast (1d) |
|---|---|---|---:|---:|---:|---:|---:|
| HKEX | `1810.HK` | Xiaomi Corp | 24.18 HKD | 24.22 HKD | -0.17% | 24.21 (-0.03%) | 24.14 (-0.35%) |
| HKEX | `0700.HK` | Tencent Holdings | 339.56 HKD | 341.00 HKD | -0.42% | 340.46 (-0.16%) | 339.84 (-0.34%) |
| HKEX | `1211.HK` | BYD Company | 54.63 HKD | 54.95 HKD | -0.58% | 54.94 (-0.02%) | 54.71 (-0.43%) |
| HKEX | `9988.HK` | Alibaba Group | 80.90 HKD | 81.45 HKD | -0.68% | 81.31 (-0.17%) | 81.20 (-0.31%) |
| HKEX | `3690.HK` | Meituan | 66.81 HKD | 67.35 HKD | -0.80% | 67.31 (-0.06%) | 67.15 (-0.29%) |
| KRX | `005380.KS` | Hyundai Motor | 272,994.39 KRW | 272,500.00 KRW | +0.18% | 272,362.09 (-0.05%) | 270,993.16 (-0.55%) |
| KRX | `035720.KS` | Kakao Corp | 29,083.25 KRW | 29,250.00 KRW | -0.57% | 29,209.81 (-0.14%) | 29,046.27 (-0.70%) |
| KRX | `035420.KS` | NAVER Corp | 149,486.97 KRW | 150,900.00 KRW | -0.94% | 150,822.74 (-0.05%) | 150,021.70 (-0.58%) |
| KRX | `005930.KS` | Samsung Electronics | 176,306.28 KRW | 178,100.00 KRW | -1.01% | 178,009.72 (-0.05%) | 177,678.64 (-0.24%) |
| KRX | `000660.KS` | SK Hynix | 1,211,400.34 KRW | 1,225,000.00 KRW | -1.11% | 1,225,968.65 (+0.08%) | 1,222,637.46 (-0.19%) |

## Rigorous Out-of-Sample Walk-Forward Validation (1h Sentiment-Aligned Panel)

| Model | RMSE (%) | MAE (%) | MAPE Price (%) | Dir Acc (%) | Spearman IC | Sharpe (Ann) | Max DD (%) | Beats Naive RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Naive Persistence | 1.1301 | 0.6898 | 0.6904 | 50.00% | +0.0000 | +0.00 | 0.00% | — |
| Ridge | 1.2207 | 0.7889 | 0.7892 | 51.07% | +0.0425 | -0.99 | -6.11% | — |
| ElasticNet | 1.1635 | 0.7288 | 0.7294 | 51.36% | +0.0344 | -0.92 | -6.95% | — |
| RandomForest | 1.1608 | 0.7269 | 0.7276 | 51.64% | -0.0006 | -0.34 | -8.21% | — |
| GradientBoosting | 1.1831 | 0.7466 | 0.7473 | 51.64% | -0.0110 | -1.82 | -12.68% | — |

### Sentiment Feature Ablation (Identical Walk-Forward Splits, Ridge)

- **Price-Only Ridge:** RMSE `1.1520%`, Dir Acc `50.78%`, Spearman IC `-0.0063`
- **Price + Sentiment Ridge:** RMSE `1.2207%`, Dir Acc `51.07%`, Spearman IC `+0.0425`
- **Delta (Sentiment Added):** IC `+0.0488`, Dir Acc `+0.29 pp`, RMSE `+0.0687%`

## Visual Dashboard

Open `outputs/report.html` in any browser for the interactive dashboard with inline SVG charts, 
Support/Resistance ladders, price-vs-sentiment sparklines, sortable leaderboards, source breakdown, 
and walk-forward equity curves.
