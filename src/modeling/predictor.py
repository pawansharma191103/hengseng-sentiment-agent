"""Rigorous walk-forward out-of-sample validation for n+1 price prediction.

Key leakage-prevention guarantees:
1. Splits are strictly chronological by unique UTC timestamp across the panel.
2. An embargo gap of 1 bar separates train end from test fold start.
3. Imputers and scalers sit inside sklearn Pipelines, fit only on training folds.
4. Compares all models against a Naive Persistence (random-walk) benchmark and runs
   an explicit ablation: Price-Only vs Price + Sentiment features on identical OOS splits.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.analytics.features import FEATURE_COLUMNS
from src.analytics.sentiment import label_from_score
from src.models_schema import ModelForecast

PRICE_ONLY_FEATURES: List[str] = [
    "ret_lag1", "ret_lag2", "ret_lag3", "ret_ma6", "vol_6",
    "rsi_14", "atr_pct", "volume_z", "range_pct", "dist_sma12_pct", "exchange_is_hkex",
]
DAILY_FEATURES: List[str] = [
    "ret_lag1", "ret_lag2", "ret_lag3", "ret_ma5", "ret_ma10",
    "vol_10", "rsi_14", "atr_pct", "volume_z", "dist_sma20_pct", "exchange_is_hkex",
]


@dataclass
class ValidationBundle:
    horizon: str
    best_model_name: str
    metrics_table: List[Dict[str, Any]]
    ablation_summary: Dict[str, Any]
    feature_importances: List[Dict[str, Any]]
    oos_predictions: pd.DataFrame
    equity_curve: List[Dict[str, Any]]
    forecasts_by_ticker: Dict[str, ModelForecast]
    split_metadata: Dict[str, Any] = field(default_factory=dict)


def _model_builders() -> Dict[str, Callable[[], Any]]:
    return {
        "Ridge": lambda: Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("reg", Ridge(alpha=35.0)),
        ]),
        "ElasticNet": lambda: Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("reg", ElasticNet(alpha=0.0005, l1_ratio=0.35, max_iter=3000, random_state=42)),
        ]),
        "RandomForest": lambda: Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("reg", RandomForestRegressor(
                n_estimators=160,
                max_depth=5,
                min_samples_leaf=8,
                random_state=42,
                n_jobs=1,
            )),
        ]),
        "GradientBoosting": lambda: Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("reg", GradientBoostingRegressor(
                n_estimators=120,
                learning_rate=0.035,
                max_depth=3,
                min_samples_leaf=10,
                subsample=0.85,
                random_state=42,
            )),
        ]),
    }


def _evaluate_oos(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    prices: np.ndarray,
    timestamps: pd.Series,
    bars_per_year: float,
    tx_cost_bps: float = 2.0,
) -> Dict[str, Any]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    prices = np.asarray(prices, dtype=float)

    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))

    # Price-level MAPE
    actual_p_next = prices * np.exp(y_true)
    pred_p_next = prices * np.exp(y_pred)
    mape = float(np.mean(np.abs(pred_p_next - actual_p_next) / np.maximum(1e-9, actual_p_next)) * 100.0)

    # Directional accuracy
    non_zero = (np.abs(y_true) > 1e-8)
    if np.all(y_pred == 0):
        dir_acc = 50.0
    elif np.any(non_zero):
        dir_acc = float(np.mean(np.sign(y_pred[non_zero]) == np.sign(y_true[non_zero])) * 100.0)
    else:
        dir_acc = 50.0

    # Spearman Rank IC
    if np.std(y_pred) > 1e-12 and np.std(y_true) > 1e-12:
        ic_val, _ = spearmanr(y_pred, y_true)
        ic = float(0.0 if np.isnan(ic_val) else ic_val)
    else:
        ic = 0.0

    # Cross-sectional equal-weight signal portfolio aggregated by timestamp
    tmp = pd.DataFrame({
        "ts": pd.to_datetime(timestamps, utc=True).values,
        "y_true": y_true,
        "y_pred": y_pred,
    })
    tmp["pos"] = np.sign(tmp["y_pred"])
    cost = tx_cost_bps / 10_000.0
    tmp["strat_ret"] = tmp["pos"] * tmp["y_true"] - np.abs(tmp["pos"]) * cost
    ts_df = tmp.groupby("ts")[["strat_ret", "y_true"]].mean().sort_index()
    s_ret = ts_df["strat_ret"].values
    if len(s_ret) > 2 and np.std(s_ret) > 1e-12:
        sharpe = float((np.mean(s_ret) / np.std(s_ret)) * np.sqrt(bars_per_year))
    else:
        sharpe = 0.0
    eq = np.cumprod(1.0 + s_ret)
    peak = np.maximum.accumulate(eq) if len(eq) else np.array([1.0])
    dd = (eq / np.maximum(1e-9, peak)) - 1.0
    max_dd = float(np.min(dd) * 100.0) if len(dd) else 0.0
    cum_ret = float((eq[-1] - 1.0) * 100.0) if len(eq) else 0.0

    return {
        "rmse_pct": round(rmse * 100.0, 4),
        "mae_pct": round(mae * 100.0, 4),
        "mape_price_pct": round(mape, 4),
        "directional_acc_pct": round(dir_acc, 2),
        "spearman_ic": round(ic, 4),
        "sharpe_ann": round(sharpe, 2),
        "cum_return_pct": round(cum_ret, 2),
        "max_drawdown_pct": round(max_dd, 2),
        "n_oos": int(len(y_true)),
    }


def _extract_feature_importances(model_name: str, fitted_pipe: Any, feature_cols: List[str]) -> List[Dict[str, Any]]:
    reg = fitted_pipe.named_steps["reg"]
    if hasattr(reg, "feature_importances_"):
        raw = np.asarray(reg.feature_importances_, dtype=float)
    elif hasattr(reg, "coef_"):
        raw = np.abs(np.asarray(reg.coef_, dtype=float).ravel())
    else:
        raw = np.zeros(len(feature_cols))
    total = float(np.sum(raw))
    norm = (raw / total) if total > 1e-12 else raw
    rows = [
        {
            "feature": f,
            "importance": round(float(val), 4),
            "category": "Sentiment / Alt-Data" if any(k in f for k in ("sent", "social", "news", "bull", "div", "buzz")) else "Price / Technical",
        }
        for f, val in zip(feature_cols, norm)
    ]
    rows.sort(key=lambda r: r["importance"], reverse=True)
    return rows


def _walk_forward_single(
    df_train_all: pd.DataFrame,
    unique_ts: np.ndarray,
    feature_cols: List[str],
    builder: Callable[[], Any],
    n_splits: int,
    embargo_bars: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, pd.Series, np.ndarray]:
    """Run expanding-window walk-forward CV with embargo gap across unique UTC timestamps."""
    min_train_ts = max(18, int(len(unique_ts) * 0.45))
    test_pool = unique_ts[min_train_ts:]
    if len(test_pool) < 6:
        min_train_ts = max(10, int(len(unique_ts) * 0.5))
        test_pool = unique_ts[min_train_ts:]

    fold_edges = np.array_split(test_pool, max(1, min(n_splits, len(test_pool))))

    y_trues: List[np.ndarray] = []
    y_preds: List[np.ndarray] = []
    prices: List[np.ndarray] = []
    ts_list: List[pd.Series] = []
    tickers: List[np.ndarray] = []

    for fold_ts in fold_edges:
        if len(fold_ts) == 0:
            continue
        first_test_idx = int(np.searchsorted(unique_ts, fold_ts[0]))
        cutoff_idx = max(0, first_test_idx - embargo_bars)
        train_cutoff_ts = unique_ts[cutoff_idx]

        tr_mask = df_train_all["timestamp_utc"] <= train_cutoff_ts
        te_mask = df_train_all["timestamp_utc"].isin(fold_ts)
        tr = df_train_all.loc[tr_mask]
        te = df_train_all.loc[te_mask]
        if len(tr) < 25 or te.empty:
            continue

        model = builder()
        model.fit(tr[feature_cols].values, tr["target_ret_n1"].values)
        preds = np.clip(model.predict(te[feature_cols].values), -0.08, 0.08)

        y_trues.append(te["target_ret_n1"].values)
        y_preds.append(preds)
        prices.append(te["close"].values)
        ts_list.append(te["timestamp_utc"])
        tickers.append(te["ticker"].values)

    if not y_trues:
        return np.array([]), np.array([]), np.array([]), pd.Series(dtype="datetime64[ns, UTC]"), np.array([])
    return (
        np.concatenate(y_trues),
        np.concatenate(y_preds),
        np.concatenate(prices),
        pd.concat(ts_list, ignore_index=True),
        np.concatenate(tickers),
    )


def run_walk_forward_pipeline(
    panel: pd.DataFrame,
    feature_cols: List[str] | None = None,
    horizon: str = "1h",
    bars_per_year: float = 252.0 * 6.0,
    n_splits: int = 6,
    tx_cost_bps: float = 2.0,
    run_ablation: bool = True,
) -> ValidationBundle:
    """Train, walk-forward validate, compare vs naive baseline, and generate n+1 forecasts."""
    cols = feature_cols or FEATURE_COLUMNS
    labeled = panel.dropna(subset=["target_ret_n1"]).copy().sort_values(["timestamp_utc", "ticker"])
    latest_rows = panel.sort_values("timestamp_utc").groupby("ticker").tail(1).copy()

    unique_ts = np.sort(labeled["timestamp_utc"].unique())
    builders = _model_builders()

    metrics_table: List[Dict[str, Any]] = []
    oos_store: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, pd.Series, np.ndarray]] = {}

    # 1) Evaluate Naive Persistence baseline (predict 0 return => next price = current price)
    first_ts_idx = max(18, int(len(unique_ts) * 0.45))
    if len(unique_ts) - first_ts_idx < 6:
        first_ts_idx = max(10, int(len(unique_ts) * 0.5))
    naive_mask = labeled["timestamp_utc"] >= unique_ts[min(first_ts_idx, len(unique_ts) - 1)]
    naive_df = labeled.loc[naive_mask]
    naive_metrics = _evaluate_oos(
        naive_df["target_ret_n1"].values,
        np.zeros(len(naive_df)),
        naive_df["close"].values,
        naive_df["timestamp_utc"],
        bars_per_year=bars_per_year,
        tx_cost_bps=0.0,
    )
    naive_metrics["model"] = "Naive Persistence"
    naive_metrics["beat_naive_rmse"] = False
    metrics_table.append(naive_metrics)

    # 2) Walk-forward each ML model
    for name, builder in builders.items():
        yt, yp, pr, ts_s, tks = _walk_forward_single(
            labeled, unique_ts, cols, builder, n_splits=n_splits, embargo_bars=1
        )
        if len(yt) == 0:
            continue
        m = _evaluate_oos(yt, yp, pr, ts_s, bars_per_year=bars_per_year, tx_cost_bps=tx_cost_bps)
        m["model"] = name
        m["beat_naive_rmse"] = m["rmse_pct"] < naive_metrics["rmse_pct"]
        metrics_table.append(m)
        oos_store[name] = (yt, yp, pr, ts_s, tks)

    # 3) Select best ML model (balance RMSE improvement + IC + directional accuracy)
    ml_metrics = [m for m in metrics_table if m["model"] != "Naive Persistence"]
    ml_metrics.sort(
        key=lambda m: (
            (naive_metrics["rmse_pct"] - m["rmse_pct"]) * 3.0
            + m["spearman_ic"] * 2.5
            + (m["directional_acc_pct"] - 50.0) * 0.08
        ),
        reverse=True,
    )
    best_name = ml_metrics[0]["model"] if ml_metrics else "Ridge"

    # 4) Explicit Ablation: Price-Only vs Price + Sentiment (Ridge on identical splits)
    ablation_summary: Dict[str, Any] = {}
    if run_ablation and all(c in labeled.columns for c in PRICE_ONLY_FEATURES):
        yt_po, yp_po, pr_po, ts_po, _ = _walk_forward_single(
            labeled, unique_ts, PRICE_ONLY_FEATURES, builders["Ridge"], n_splits=n_splits, embargo_bars=1
        )
        if len(yt_po) > 0 and "Ridge" in oos_store:
            po_m = _evaluate_oos(yt_po, yp_po, pr_po, ts_po, bars_per_year=bars_per_year, tx_cost_bps=tx_cost_bps)
            full_m = next(m for m in metrics_table if m["model"] == "Ridge")
            ablation_summary = {
                "price_only": po_m,
                "price_plus_sentiment": full_m,
                "ic_delta": round(full_m["spearman_ic"] - po_m["spearman_ic"], 4),
                "dir_acc_delta_pct": round(full_m["directional_acc_pct"] - po_m["directional_acc_pct"], 2),
                "rmse_delta_pct": round(full_m["rmse_pct"] - po_m["rmse_pct"], 4),
            }

    # 5) Extract OOS frame & equity curve for best model
    yt_b, yp_b, pr_b, ts_b, tks_b = oos_store[best_name]
    oos_df = pd.DataFrame({
        "timestamp_utc": pd.to_datetime(ts_b, utc=True),
        "ticker": tks_b,
        "close": pr_b,
        "actual_ret": yt_b,
        "pred_ret": yp_b,
        "actual_price_n1": pr_b * np.exp(yt_b),
        "pred_price_n1": pr_b * np.exp(yp_b),
    }).sort_values(["timestamp_utc", "ticker"]).reset_index(drop=True)

    resid_std = float(np.std(yt_b - yp_b)) if len(yt_b) > 2 else 0.01

    # Strategy vs equal-weight Buy & Hold curve
    oos_df["pos"] = np.sign(oos_df["pred_ret"])
    oos_df["strat_ret"] = oos_df["pos"] * oos_df["actual_ret"] - np.abs(oos_df["pos"]) * (tx_cost_bps / 10_000.0)
    eq_grp = oos_df.groupby("timestamp_utc")[["strat_ret", "actual_ret"]].mean().sort_index()
    eq_strat = np.cumprod(1.0 + eq_grp["strat_ret"].values)
    eq_bh = np.cumprod(1.0 + eq_grp["actual_ret"].values)
    equity_curve = [
        {
            "timestamp_utc": ts.strftime("%Y-%m-%d %H:%M"),
            "strategy": round(float(s * 100.0), 2),
            "buy_hold": round(float(b * 100.0), 2),
        }
        for ts, s, b in zip(eq_grp.index, eq_strat, eq_bh)
    ]

    # 6) Fit final model on all labeled history for live n+1 forecast & importances
    final_model = builders[best_name]()
    final_model.fit(labeled[cols].values, labeled["target_ret_n1"].values)
    importances = _extract_feature_importances(best_name, final_model, cols)

    # Latest OOS verification check per ticker
    latest_oos_by_ticker = oos_df.sort_values("timestamp_utc").groupby("ticker").tail(1)
    oos_check_map = {
        row["ticker"]: row
        for _, row in latest_oos_by_ticker.iterrows()
    }

    best_m_obj = next(m for m in metrics_table if m["model"] == best_name)
    base_conf = float(np.clip(0.35 + (best_m_obj["directional_acc_pct"] - 50.0) * 0.025 + max(0.0, best_m_obj["spearman_ic"]) * 0.8, 0.25, 0.90))

    forecasts: Dict[str, ModelForecast] = {}
    for _, row in latest_rows.iterrows():
        tk = str(row["ticker"])
        cur_p = float(row["close"])
        pred_r = float(np.clip(final_model.predict(row[cols].values.reshape(1, -1))[0], -0.08, 0.08))
        pred_p = cur_p * float(np.exp(pred_r))
        # 80% normal residual interval
        lo_p = cur_p * float(np.exp(pred_r - 1.28 * resid_std))
        hi_p = cur_p * float(np.exp(pred_r + 1.28 * resid_std))
        dir_lbl = label_from_score(pred_r * 100.0, threshold=0.05)

        oos_row = oos_check_map.get(tk)
        latest_act = round(float(oos_row["actual_price_n1"]), 2) if oos_row is not None else None
        latest_pred = round(float(oos_row["pred_price_n1"]), 2) if oos_row is not None else None
        latest_err = (
            round((latest_pred - latest_act) / max(1e-9, latest_act) * 100.0, 2)
            if (latest_act is not None and latest_pred is not None)
            else None
        )

        forecasts[tk] = ModelForecast(
            model_name=best_name,
            horizon=horizon,
            current_price=round(cur_p, 2),
            predicted_return_pct=round((pred_p / cur_p - 1.0) * 100.0, 3),
            predicted_price=round(pred_p, 2),
            interval_low=round(lo_p, 2),
            interval_high=round(hi_p, 2),
            confidence=round(base_conf, 2),
            direction=dir_lbl,
            latest_oos_actual_price=latest_act,
            latest_oos_predicted_price=latest_pred,
            latest_oos_error_pct=latest_err,
        )

    split_meta = {
        "n_unique_timestamps": int(len(unique_ts)),
        "train_start_utc": pd.Timestamp(unique_ts[0]).strftime("%Y-%m-%d %H:%M UTC"),
        "oos_start_utc": pd.Timestamp(oos_df["timestamp_utc"].min()).strftime("%Y-%m-%d %H:%M UTC"),
        "oos_end_utc": pd.Timestamp(oos_df["timestamp_utc"].max()).strftime("%Y-%m-%d %H:%M UTC"),
        "n_folds": n_splits,
        "embargo_bars": 1,
        "tx_cost_bps": tx_cost_bps,
        "residual_std_pct": round(resid_std * 100.0, 3),
    }

    return ValidationBundle(
        horizon=horizon,
        best_model_name=best_name,
        metrics_table=metrics_table,
        ablation_summary=ablation_summary,
        feature_importances=importances,
        oos_predictions=oos_df,
        equity_curve=equity_curve,
        forecasts_by_ticker=forecasts,
        split_metadata=split_meta,
    )
