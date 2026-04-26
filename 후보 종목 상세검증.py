from __future__ import annotations

import argparse
import importlib.util
from itertools import product
from pathlib import Path

import FinanceDataReader as fdr
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBClassifier

from pipeline_utils import utc_now_iso, write_json


DEFAULT_TICKER = "402340"
DEFAULT_START_DATE = "2020-01-01"
DEFAULT_WINDOWS = [5, 10, 20, 30]
DEFAULT_PERIODS = [5, 10, 15]
DEFAULT_TARGETS = [2.0, 3.0, 5.0]
DEFAULT_TOP_N = 10
DEFAULT_OUTPUT = Path("validation_results.csv")
DEFAULT_FEATURE_GROUP = "base"


def parse_int_list(raw_text):
    return [int(value.strip()) for value in raw_text.split(",") if value.strip()]


def parse_float_list(raw_text):
    return [float(value.strip()) for value in raw_text.split(",") if value.strip()]


def load_feature_module():
    module_path = Path(__file__).with_name("피처추가실험.py")
    spec = importlib.util.spec_from_file_location("feature_experiment_engine", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_rsi(df, period=14):
    delta = df["Close"].diff(1)
    up = delta.where(delta > 0, 0)
    down = -delta.where(delta < 0, 0)
    au = up.ewm(com=period - 1, min_periods=period, adjust=False).mean()
    ad = down.ewm(com=period - 1, min_periods=period, adjust=False).mean()
    rs = au / ad
    return 100 - (100 / (1 + rs))


def make_bollinger_bands(df, period=20, std_dev_factor=2):
    df = df.copy()
    df["MA20"] = df["Close"].rolling(window=period).mean()
    std_dev = df["Close"].rolling(window=period).std()
    df["Upper"] = df["MA20"] + (std_dev * std_dev_factor)
    df["Lower"] = df["MA20"] - (std_dev * std_dev_factor)
    return df


def make_disparity_ema(df, period=20):
    ema = df["Close"].ewm(span=period, adjust=False, min_periods=period).mean()
    return (df["Close"] / ema) * 100


def build_base_features(raw_df):
    df = raw_df.copy()
    df["RSI"] = make_rsi(df, period=14)
    df = make_bollinger_bands(df, period=20, std_dev_factor=2)
    df["Disparity"] = make_disparity_ema(df, period=20)
    df = df.dropna().copy()
    feature_cols = [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
        "RSI",
        "MA20",
        "Upper",
        "Lower",
        "Disparity",
    ]
    return df[feature_cols].copy(), feature_cols


def build_feature_context(raw_df, feature_group="base"):
    if feature_group in (None, "", "base"):
        return build_base_features(raw_df)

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


def make_xy_with_window(data_array, window, period, target):
    x_values = []
    y_values = []
    for i in range(window, len(data_array) - period):
        x_values.append(data_array[i - window:i].flatten())
        before = data_array[i, 3]
        future_closes = data_array[i + 1:i + 1 + period, 3]
        y_values.append(int(any((future_closes - before) / before * 100 >= target)))
    return np.array(x_values), np.array(y_values)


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


def evaluate_config(feature_df, window, period, target, n_splits):
    data_array = feature_df.values
    x_all, y_all = make_xy_with_window(data_array, window, period, target)

    if len(x_all) < 50:
        raise ValueError("sample count is too small")
    if len(np.unique(y_all)) < 2:
        raise ValueError("label has a single class")

    tscv = TimeSeriesSplit(n_splits=n_splits)
    precision_box = []
    recall_box = []
    f1_box = []
    pred_positive_box = []
    actual_positive_box = []

    for train_idx, test_idx in tscv.split(feature_df):
        train_df = feature_df.iloc[train_idx]
        test_df = feature_df.iloc[test_idx]

        train_x, train_y = make_xy_with_window(train_df.values, window, period, target)
        test_x, test_y = make_xy_with_window(test_df.values, window, period, target)

        if len(train_x) == 0 or len(test_x) == 0:
            precision_box.append(np.nan)
            recall_box.append(np.nan)
            f1_box.append(np.nan)
            pred_positive_box.append(np.nan)
            actual_positive_box.append(np.nan)
            continue
        if len(np.unique(train_y)) < 2 or len(np.unique(test_y)) < 2:
            precision_box.append(np.nan)
            recall_box.append(np.nan)
            f1_box.append(np.nan)
            pred_positive_box.append(np.nan)
            actual_positive_box.append(np.nan)
            continue

        model = build_model()
        model.fit(train_x, train_y)
        pred = model.predict(test_x)

        precision_box.append(precision_score(test_y, pred, zero_division=0))
        recall_box.append(recall_score(test_y, pred, zero_division=0))
        f1_box.append(f1_score(test_y, pred, zero_division=0))
        pred_positive_box.append(float(np.mean(pred)))
        actual_positive_box.append(float(np.mean(test_y)))

    mean_precision = float(np.nanmean(precision_box))
    mean_recall = float(np.nanmean(recall_box))
    mean_f1 = float(np.nanmean(f1_box))
    mean_pred_positive = float(np.nanmean(pred_positive_box))
    mean_actual_positive = float(np.nanmean(actual_positive_box))

    if np.isnan(mean_precision):
        raise ValueError("metric calculation failed")

    final_model = build_model()
    final_model.fit(x_all, y_all)
    latest_x = data_array[-window:].flatten().reshape(1, -1)
    latest_probability = float(final_model.predict_proba(latest_x)[0, 1])

    return {
        "window": window,
        "period": period,
        "target": target,
        "mean_precision": mean_precision,
        "mean_recall": mean_recall,
        "mean_f1": mean_f1,
        "mean_pred_positive_rate": mean_pred_positive,
        "mean_actual_positive_rate": mean_actual_positive,
        "latest_probability": latest_probability,
        "final_score": mean_precision * latest_probability,
        "sample_count": len(x_all),
    }


def run_validation(
    ticker,
    start_date,
    windows,
    periods,
    targets,
    n_splits,
    top_n,
    output_path,
    feature_group="base",
    meta_output=None,
):
    raw_df = fdr.DataReader(ticker, start=start_date)
    if raw_df.empty:
        raise ValueError(f"{ticker} data is empty")

    feature_df, feature_cols = build_feature_context(raw_df, feature_group=feature_group)
    if feature_df.empty:
        raise ValueError(f"{ticker} feature set is empty")

    results = []
    configs = list(product(windows, periods, targets))
    print(f"validation config count: {len(configs)}")

    for idx, (window, period, target) in enumerate(configs, start=1):
        try:
            result = evaluate_config(
                feature_df=feature_df,
                window=window,
                period=period,
                target=target,
                n_splits=n_splits,
            )
            results.append(result)
            print(
                f"[{idx}/{len(configs)}] ok | "
                f"window={window}, period={period}, target={target} | "
                f"precision={result['mean_precision']:.4f}, prob={result['latest_probability']:.4f}"
            )
        except Exception as exc:
            print(
                f"[{idx}/{len(configs)}] failed | "
                f"window={window}, period={period}, target={target} | {exc}"
            )

    result_df = pd.DataFrame(results)
    if result_df.empty:
        raise ValueError("validation result is empty")

    result_df = result_df.sort_values(
        by=["final_score", "mean_precision", "mean_f1", "latest_probability"],
        ascending=False,
    ).reset_index(drop=True)
    result_df.to_csv(output_path, index=False, encoding="utf-8-sig")

    top_df = result_df.head(top_n).copy()
    print("\n===== top configs =====")
    print(top_df.to_string(index=False))

    best_row = result_df.iloc[0]
    write_json(
        meta_output,
        {
            "stage": "hyperparameter_tuning",
            "created_at": utc_now_iso(),
            "status": "ok",
            "ticker": ticker,
            "start_date": start_date,
            "feature_group": feature_group,
            "feature_columns": feature_cols,
            "windows": windows,
            "periods": periods,
            "targets": targets,
            "n_splits": n_splits,
            "top_n": top_n,
            "output_path": str(output_path.resolve()),
            "best_row": best_row.to_dict(),
        },
    )
    return result_df


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticker", default=DEFAULT_TICKER, help="ticker code")
    parser.add_argument("--start-date", default=DEFAULT_START_DATE, help="YYYY-MM-DD")
    parser.add_argument("--windows", default=",".join(str(v) for v in DEFAULT_WINDOWS), help="5,10,20,30")
    parser.add_argument("--periods", default=",".join(str(v) for v in DEFAULT_PERIODS), help="5,10,15")
    parser.add_argument("--targets", default=",".join(str(v) for v in DEFAULT_TARGETS), help="2,3,5")
    parser.add_argument("--n-splits", type=int, default=5, help="time-series split count")
    parser.add_argument("--top-n", type=int, default=DEFAULT_TOP_N, help="output top count")
    parser.add_argument("--feature-group", default=DEFAULT_FEATURE_GROUP, help="feature group name")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="output CSV path")
    parser.add_argument("--meta-output", default=None, help="output JSON path")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_validation(
        ticker=args.ticker,
        start_date=args.start_date,
        windows=parse_int_list(args.windows),
        periods=parse_int_list(args.periods),
        targets=parse_float_list(args.targets),
        n_splits=args.n_splits,
        top_n=args.top_n,
        feature_group=args.feature_group,
        output_path=Path(args.output),
        meta_output=args.meta_output,
    )
