from pathlib import Path
import argparse

import FinanceDataReader as fdr
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBClassifier

from pipeline_utils import utc_now_iso, write_json


START_DATE = "2020-01-01"
WINDOW_LIST = [5, 10, 20, 30]
PERIOD = 10
TARGET = 2.0
N_SPLITS = 5
MIN_SAMPLE_COUNT = 50
OUTPUT_PATH = Path("피처추가실험결과.csv")
BENCHMARK_CODE = "069500"

BASE_FEATURES = ["Open", "High", "Low", "Close", "Volume"]


def make_xy_with_window(data_array, window, period, target, close_index):
    x_values = []
    y_values = []
    for i in range(window, len(data_array) - period):
        x_values.append(data_array[i - window:i].flatten())
        before = data_array[i, close_index]
        future_closes = data_array[i + 1:i + 1 + period, close_index]
        # Label 1 if any future closing price breaks the target return threshold.
        y_values.append(int(any((future_closes - before) / before * 100 >= target)))
    return np.array(x_values), np.array(y_values)


def make_rsi(close_series, period=14):
    delta = close_series.diff(1)
    up = delta.where(delta > 0, 0.0)
    down = -delta.where(delta < 0, 0.0)
    au = up.ewm(com=period - 1, min_periods=period, adjust=False).mean()
    ad = down.ewm(com=period - 1, min_periods=period, adjust=False).mean()
    rs = au / ad
    return 100 - (100 / (1 + rs))


def add_gap_feature(df):
    prev_close = df["Close"].shift(1)
    df["Gap"] = ((df["Open"] / prev_close) - 1.0) * 100


def add_log_return_feature(df):
    df["LogReturn"] = np.log(df["Close"] / df["Close"].shift(1))


def add_ema_feature(df, period=20):
    df[f"EMA{period}"] = df["Close"].ewm(span=period, adjust=False, min_periods=period).mean()


def add_rsi_feature(df, period=14):
    df[f"RSI{period}"] = make_rsi(df["Close"], period=period)


def add_macd_feature(df, short_period=12, long_period=26, signal_period=9):
    ema_short = df["Close"].ewm(span=short_period, adjust=False).mean()
    ema_long = df["Close"].ewm(span=long_period, adjust=False).mean()
    macd = ema_short - ema_long
    signal = macd.ewm(span=signal_period, adjust=False).mean()
    df["MACD"] = macd
    df["MACDSignal"] = signal
    df["MACDHist"] = macd - signal


def add_sma_feature(df):
    for period in [5, 20, 60]:
        df[f"SMA{period}"] = df["Close"].rolling(window=period).mean()


def add_bollinger_feature(df, period=20, std_factor=2):
    mid = df["Close"].rolling(window=period).mean()
    std = df["Close"].rolling(window=period).std()
    upper = mid + std * std_factor
    lower = mid - std * std_factor
    df["BBMid"] = mid
    df["BBUpper"] = upper
    df["BBLower"] = lower
    df["BBWidth"] = (upper - lower) / mid.replace(0, np.nan)


def add_atr_feature(df, period=14):
    high_low = df["High"] - df["Low"]
    high_close = (df["High"] - df["Close"].shift(1)).abs()
    low_close = (df["Low"] - df["Close"].shift(1)).abs()
    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df[f"ATR{period}"] = true_range.rolling(window=period).mean()


def add_cci_feature(df, period=20):
    typical_price = (df["High"] + df["Low"] + df["Close"]) / 3.0
    sma_tp = typical_price.rolling(window=period).mean()
    mad = typical_price.rolling(window=period).apply(
        lambda values: np.mean(np.abs(values - values.mean())),
        raw=True,
    )
    df[f"CCI{period}"] = (typical_price - sma_tp) / (0.015 * mad.replace(0, np.nan))


def add_adx_feature(df, period=14):
    up_move = df["High"].diff()
    down_move = -df["Low"].diff()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)

    high_low = df["High"] - df["Low"]
    high_close = (df["High"] - df["Close"].shift(1)).abs()
    low_close = (df["Low"] - df["Close"].shift(1)).abs()
    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    atr = true_range.rolling(window=period).mean()

    plus_di = 100 * (plus_dm.rolling(window=period).mean() / atr.replace(0, np.nan))
    minus_di = 100 * (minus_dm.rolling(window=period).mean() / atr.replace(0, np.nan))
    dx = ((plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)) * 100

    df[f"PlusDI{period}"] = plus_di
    df[f"MinusDI{period}"] = minus_di
    df[f"ADX{period}"] = dx.rolling(window=period).mean()


def add_stochastic_feature(df, period=14, signal_period=3):
    lowest_low = df["Low"].rolling(window=period).min()
    highest_high = df["High"].rolling(window=period).max()
    stoch_k = ((df["Close"] - lowest_low) / (highest_high - lowest_low).replace(0, np.nan)) * 100
    df[f"StochK{period}"] = stoch_k
    df[f"StochD{signal_period}"] = stoch_k.rolling(window=signal_period).mean()


def add_momentum_feature(df, period=10):
    df[f"Momentum{period}"] = ((df["Close"] / df["Close"].shift(period)) - 1.0) * 100


def add_rolling_correlation_feature(df, benchmark_close, period=20):
    stock_return = df["Close"].pct_change()
    benchmark_return = benchmark_close.pct_change().reindex(df.index)
    df[f"RollingCorr{period}"] = stock_return.rolling(window=period).corr(benchmark_return)


def build_feature_pool(raw_df, benchmark_close=None):
    df = raw_df.copy()
    add_gap_feature(df)
    add_log_return_feature(df)
    add_ema_feature(df, period=20)
    add_rsi_feature(df, period=14)
    add_macd_feature(df)
    add_sma_feature(df)
    add_bollinger_feature(df)
    add_atr_feature(df, period=14)
    add_cci_feature(df, period=20)
    add_adx_feature(df, period=14)
    add_stochastic_feature(df, period=14, signal_period=3)
    add_momentum_feature(df, period=10)

    if benchmark_close is not None:
        add_rolling_correlation_feature(df, benchmark_close, period=20)
    else:
        df["RollingCorr20"] = np.nan

    feature_groups = {
        "base": [],
        "gap": ["Gap"],
        "log_return": ["LogReturn"],
        "ema": ["EMA20"],
        "rsi": ["RSI14"],
        "macd": ["MACD", "MACDSignal", "MACDHist"],
        "sma": ["SMA5", "SMA20", "SMA60"],
        "bollinger": ["BBMid", "BBUpper", "BBLower", "BBWidth"],
        "atr": ["ATR14"],
        "cci": ["CCI20"],
        "adx": ["PlusDI14", "MinusDI14", "ADX14"],
        "stochastic": ["StochK14", "StochD3"],
        "momentum": ["Momentum10"],
        "rolling_correlation": ["RollingCorr20"],
    }
    return df, feature_groups


def build_model():
    return XGBClassifier(
        random_state=42,
        n_estimators=50,
        max_depth=4,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
    )


def evaluate_feature_set(feature_df, feature_cols, windows, period, target, n_splits):
    prepared = feature_df[feature_cols].dropna().copy()
    if len(prepared) < MIN_SAMPLE_COUNT:
        return None

    data_array = prepared.values
    close_index = feature_cols.index("Close")
    best_result = None

    for window in windows:
        x_all, y_all = make_xy_with_window(data_array, window, period, target, close_index)
        if len(x_all) < MIN_SAMPLE_COUNT or len(np.unique(y_all)) < 2:
            continue

        tscv = TimeSeriesSplit(n_splits=n_splits)
        accuracy_box = []
        precision_box = []
        recall_box = []
        f1_box = []

        for train_idx, test_idx in tscv.split(prepared):
            train_values = prepared.iloc[train_idx].values
            test_values = prepared.iloc[test_idx].values

            train_x, train_y = make_xy_with_window(train_values, window, period, target, close_index)
            test_x, test_y = make_xy_with_window(test_values, window, period, target, close_index)

            if len(train_x) == 0 or len(test_x) == 0:
                continue
            if len(np.unique(train_y)) < 2 or len(np.unique(test_y)) < 2:
                continue

            model = build_model()
            model.fit(train_x, train_y)
            pred = model.predict(test_x)

            accuracy_box.append(accuracy_score(test_y, pred))
            precision_box.append(precision_score(test_y, pred, zero_division=0))
            recall_box.append(recall_score(test_y, pred, zero_division=0))
            f1_box.append(f1_score(test_y, pred, zero_division=0))

        if not precision_box:
            continue

        mean_accuracy = float(np.mean(accuracy_box))
        mean_precision = float(np.mean(precision_box))
        mean_recall = float(np.mean(recall_box))
        mean_f1 = float(np.mean(f1_box))

        final_model = build_model()
        final_model.fit(x_all, y_all)
        latest_x = data_array[-window:].flatten().reshape(1, -1)
        latest_probability = float(final_model.predict_proba(latest_x)[0, 1])
        final_score = mean_precision * latest_probability

        candidate_result = {
            "BestWindow": window,
            "MeanAccuracy": mean_accuracy,
            "MeanPrecision": mean_precision,
            "MeanRecall": mean_recall,
            "MeanF1": mean_f1,
            "LatestProbability": latest_probability,
            "FinalScore": final_score,
            "Rows": len(prepared),
        }
        if best_result is None or candidate_result["FinalScore"] > best_result["FinalScore"]:
            best_result = candidate_result

    return best_result


def run_experiment(ticker, start_date, windows, period, target, n_splits, output_path, meta_output=None):
    raw_df = fdr.DataReader(ticker, start=start_date)
    if raw_df.empty:
        raise ValueError("ticker data is empty")

    try:
        benchmark_close = fdr.DataReader(BENCHMARK_CODE, start=start_date)["Close"]
    except Exception:
        benchmark_close = None

    feature_df, feature_groups = build_feature_pool(raw_df, benchmark_close=benchmark_close)
    results = []

    for feature_group, added_cols in feature_groups.items():
        feature_cols = BASE_FEATURES + added_cols
        result = evaluate_feature_set(feature_df, feature_cols, windows, period, target, n_splits)

        if result is None:
            results.append(
                {
                    "Ticker": ticker,
                    "FeatureGroup": feature_group,
                    "AddedColumns": ", ".join(added_cols),
                    "FeatureCount": len(feature_cols),
                    "BestWindow": np.nan,
                    "MeanAccuracy": np.nan,
                    "MeanPrecision": np.nan,
                    "MeanRecall": np.nan,
                    "MeanF1": np.nan,
                    "LatestProbability": np.nan,
                    "FinalScore": np.nan,
                    "Rows": 0,
                    "Status": "failed",
                }
            )
            continue

        results.append(
            {
                "Ticker": ticker,
                "FeatureGroup": feature_group,
                "AddedColumns": ", ".join(added_cols),
                "FeatureCount": len(feature_cols),
                "BestWindow": result["BestWindow"],
                "MeanAccuracy": result["MeanAccuracy"],
                "MeanPrecision": result["MeanPrecision"],
                "MeanRecall": result["MeanRecall"],
                "MeanF1": result["MeanF1"],
                "LatestProbability": result["LatestProbability"],
                "FinalScore": result["FinalScore"],
                "Rows": result["Rows"],
                "Status": "ok",
            }
        )

    result_df = pd.DataFrame(results).sort_values(
        by=["FinalScore", "MeanPrecision", "LatestProbability"],
        ascending=False,
        na_position="last",
    ).reset_index(drop=True)
    result_df.to_csv(output_path, index=False, encoding="utf-8-sig")

    print("===== feature benchmark results =====")
    print(result_df.to_string(index=False))
    print(f"\noutput file: {output_path.resolve()}")

    write_json(
        meta_output,
        {
            "stage": "feature_group_benchmark",
            "created_at": utc_now_iso(),
            "status": "ok",
            "ticker": ticker,
            "start_date": start_date,
            "windows": windows,
            "period": period,
            "target": target,
            "n_splits": n_splits,
            "output_path": str(output_path.resolve()),
            "best_row": {} if result_df.empty else result_df.iloc[0].to_dict(),
        },
    )
    return result_df


def parse_int_list(text):
    return [int(item.strip()) for item in text.split(",") if item.strip()]


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark one feature group at a time.")
    parser.add_argument("--ticker", default="062040", help="ticker code")
    parser.add_argument("--start-date", default=START_DATE, help="YYYY-MM-DD")
    parser.add_argument("--windows", default="5,10,20,30", help="window list")
    parser.add_argument("--period", type=int, default=PERIOD, help="future evaluation period")
    parser.add_argument("--target", type=float, default=TARGET, help="target return percent")
    parser.add_argument("--n-splits", type=int, default=N_SPLITS, help="time-series split count")
    parser.add_argument("--output", default=str(OUTPUT_PATH), help="output CSV path")
    parser.add_argument("--meta-output", default=None, help="output JSON path")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_experiment(
        ticker=args.ticker,
        start_date=args.start_date,
        windows=parse_int_list(args.windows),
        period=args.period,
        target=args.target,
        n_splits=args.n_splits,
        output_path=Path(args.output),
        meta_output=args.meta_output,
    )
