from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import FinanceDataReader as fdr
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBClassifier

from pipeline_utils import utc_now_iso, write_json


DEFAULT_START_DATE = "2020-01-01"
DEFAULT_TRADE_LOG_OUTPUT = Path("trade_log.csv")
DEFAULT_SUMMARY_OUTPUT = Path("backtest_summary.csv")
DEFAULT_FEATURE_GROUP = "base"


def load_detail_engine():
    engine_path = Path(__file__).with_name("후보 종목 상세검증.py")
    spec = importlib.util.spec_from_file_location("detail_validation_engine", engine_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_feature_module():
    module_path = Path(__file__).with_name("피처추가실험.py")
    spec = importlib.util.spec_from_file_location("feature_experiment_engine", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def choose_ticker(scan_result_path, validation_result_path, explicit_ticker=None):
    if explicit_ticker:
        return str(explicit_ticker).zfill(6)
    if validation_result_path and Path(validation_result_path).exists():
        validation_df = pd.read_csv(validation_result_path)
        if "Code" in validation_df.columns and not validation_df.empty:
            return str(validation_df.iloc[0]["Code"]).zfill(6)
    if scan_result_path and Path(scan_result_path).exists():
        scan_df = pd.read_csv(scan_result_path)
        if "Code" in scan_df.columns and not scan_df.empty:
            return str(scan_df.iloc[0]["Code"]).zfill(6)
    raise ValueError("could not determine ticker for backtesting")


def choose_best_config(validation_result_path):
    result_df = pd.read_csv(validation_result_path)
    if result_df.empty:
        raise ValueError("validation result is empty")
    best_row = result_df.sort_values(
        by=["final_score", "mean_precision", "mean_f1", "latest_probability"],
        ascending=False,
    ).iloc[0]
    return {
        "window": int(best_row["window"]),
        "period": int(best_row["period"]),
        "target": float(best_row["target"]),
    }


def build_model():
    return XGBClassifier(
        random_state=42,
        n_estimators=100,
        max_depth=4,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
    )


def compute_max_drawdown(equity_curve):
    if not equity_curve:
        return 0.0
    series = pd.Series(equity_curve, dtype=float)
    running_max = series.cummax()
    drawdown = (series / running_max) - 1.0
    return float(drawdown.min())


def build_feature_context(raw_df, feature_group="base"):
    if feature_group in (None, "", "base"):
        return load_detail_engine().build_base_features(raw_df)

    feature_module = load_feature_module()
    try:
        benchmark_close = fdr.DataReader(feature_module.BENCHMARK_CODE, start=raw_df.index.min())["Close"]
    except Exception:
        benchmark_close = None

    feature_pool, feature_groups = feature_module.build_feature_pool(raw_df, benchmark_close=benchmark_close)
    if feature_group not in feature_groups:
        raise ValueError(f"unknown feature group: {feature_group}")

    feature_cols = feature_module.BASE_FEATURES + feature_groups[feature_group]
    feature_df = feature_pool[feature_cols].dropna().copy()
    return feature_df, feature_cols


def run_backtest(
    ticker,
    start_date,
    validation_result_path,
    trade_log_output,
    summary_output,
    feature_group="base",
    target_return=None,
    stop_loss=None,
    max_holding_days=None,
    n_splits=5,
    meta_output=None,
):
    engine = load_detail_engine()
    config = choose_best_config(validation_result_path)
    period = config["period"]
    target = config["target"] if target_return is None else float(target_return)
    max_holding = period if max_holding_days is None else int(max_holding_days)
    stop = -(target / 2.0) if stop_loss is None else float(stop_loss)

    raw_df = fdr.DataReader(ticker, start=start_date)
    if raw_df.empty:
        raise ValueError("backtest price data is empty")

    feature_df, feature_cols = build_feature_context(raw_df, feature_group=feature_group)
    if feature_df.empty:
        raise ValueError("feature set is empty")

    tscv = TimeSeriesSplit(n_splits=n_splits)
    trade_rows = []

    for train_idx, test_idx in tscv.split(feature_df):
        train_df = feature_df.iloc[train_idx]
        test_df = feature_df.iloc[test_idx]
        train_x, train_y = engine.make_xy_with_window(train_df.values, config["window"], period, config["target"])
        test_x, test_y = engine.make_xy_with_window(test_df.values, config["window"], period, config["target"])

        if len(train_x) == 0 or len(test_x) == 0:
            continue
        if len(np.unique(train_y)) < 2 or len(np.unique(test_y)) < 2:
            continue

        model = build_model()
        model.fit(train_x, train_y)
        pred = model.predict(test_x)

        for local_idx, signal in enumerate(pred):
            if int(signal) != 1:
                continue

            i = config["window"] + local_idx
            signal_date = test_df.index[i]
            entry_price = float(test_df.iloc[i]["Close"])
            future_slice = test_df.iloc[i + 1:i + 1 + max_holding]
            if future_slice.empty:
                continue

            exit_date = future_slice.index[-1]
            exit_price = float(future_slice.iloc[-1]["Close"])
            exit_reason = "max_holding"

            for future_row in future_slice.itertuples():
                future_return = ((future_row.Close - entry_price) / entry_price) * 100
                if future_return >= target:
                    exit_date = future_row.Index
                    exit_price = float(future_row.Close)
                    exit_reason = "target"
                    break
                if future_return <= stop:
                    exit_date = future_row.Index
                    exit_price = float(future_row.Close)
                    exit_reason = "stop_loss"
                    break

            trade_return = ((exit_price - entry_price) / entry_price) * 100
            holding_days = int(raw_df.index.get_loc(exit_date) - raw_df.index.get_loc(signal_date))
            trade_rows.append(
                {
                    "Code": ticker,
                    "SignalDate": signal_date,
                    "EntryDate": signal_date,
                    "EntryPrice": entry_price,
                    "ExitDate": exit_date,
                    "ExitPrice": exit_price,
                    "HoldingDays": holding_days,
                    "TradeReturn": trade_return,
                    "ExitReason": exit_reason,
                    "WinFlag": int(trade_return > 0),
                }
            )

    trade_df = pd.DataFrame(trade_rows)
    trade_df.to_csv(trade_log_output, index=False, encoding="utf-8-sig")

    if trade_df.empty:
        summary_df = pd.DataFrame(
            [
                {
                    "Code": ticker,
                    "TradeCount": 0,
                    "WinRate": 0.0,
                    "AvgTradeReturn": 0.0,
                    "CumulativeReturn": 0.0,
                    "MaxDrawdown": 0.0,
                    "Sharpe": 0.0,
                    "Status": "failed",
                }
            ]
        )
    else:
        returns = trade_df["TradeReturn"] / 100.0
        cumulative = float((1.0 + returns).prod() - 1.0)
        equity_curve = list((1.0 + returns).cumprod())
        max_drawdown = compute_max_drawdown(equity_curve)
        sharpe = 0.0
        if len(returns) > 1 and float(returns.std(ddof=0)) > 0:
            sharpe = float((returns.mean() / returns.std(ddof=0)) * np.sqrt(len(returns)))

        summary_df = pd.DataFrame(
            [
                {
                    "Code": ticker,
                    "TradeCount": int(len(trade_df)),
                    "WinRate": float(trade_df["WinFlag"].mean()),
                    "AvgTradeReturn": float(trade_df["TradeReturn"].mean()),
                    "CumulativeReturn": cumulative,
                    "MaxDrawdown": max_drawdown,
                    "Sharpe": sharpe,
                    "Status": "ok",
                }
            ]
        )

    summary_df.to_csv(summary_output, index=False, encoding="utf-8-sig")
    write_json(
        meta_output,
        {
            "stage": "backtesting",
            "created_at": utc_now_iso(),
            "status": "ok",
            "ticker": ticker,
            "start_date": start_date,
            "feature_group": feature_group,
            "feature_columns": feature_cols,
            "validation_result_path": str(Path(validation_result_path).resolve()),
            "trade_log_output": str(Path(trade_log_output).resolve()),
            "summary_output": str(Path(summary_output).resolve()),
            "config": {
                "window": config["window"],
                "period": period,
                "target_return": target,
                "stop_loss": stop,
                "max_holding_days": max_holding,
                "n_splits": n_splits,
            },
            "summary": {} if summary_df.empty else summary_df.iloc[0].to_dict(),
        },
    )
    return trade_df, summary_df


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticker", default=None, help="ticker code override")
    parser.add_argument("--scan-result", default=None, help="scan result CSV path")
    parser.add_argument("--validation-result", required=True, help="validation result CSV path")
    parser.add_argument("--start-date", default=DEFAULT_START_DATE, help="YYYY-MM-DD")
    parser.add_argument("--feature-group", default=DEFAULT_FEATURE_GROUP, help="feature group name")
    parser.add_argument("--target-return", type=float, default=None, help="target exit return percent")
    parser.add_argument("--stop-loss", type=float, default=None, help="stop loss percent")
    parser.add_argument("--max-holding-days", type=int, default=None, help="maximum holding days")
    parser.add_argument("--n-splits", type=int, default=5, help="time-series split count")
    parser.add_argument("--trade-log-output", default=str(DEFAULT_TRADE_LOG_OUTPUT), help="trade log CSV path")
    parser.add_argument("--summary-output", default=str(DEFAULT_SUMMARY_OUTPUT), help="summary CSV path")
    parser.add_argument("--meta-output", default=None, help="meta JSON path")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    ticker = choose_ticker(args.scan_result, args.validation_result, args.ticker)
    run_backtest(
        ticker=ticker,
        start_date=args.start_date,
        validation_result_path=args.validation_result,
        trade_log_output=Path(args.trade_log_output),
        summary_output=Path(args.summary_output),
        feature_group=args.feature_group,
        target_return=args.target_return,
        stop_loss=args.stop_loss,
        max_holding_days=args.max_holding_days,
        n_splits=args.n_splits,
        meta_output=args.meta_output,
    )
