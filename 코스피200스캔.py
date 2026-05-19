from pathlib import Path
import argparse
import re
import time

import FinanceDataReader as fdr
import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup
from sklearn.metrics import precision_score
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBClassifier

from pipeline_utils import utc_now_iso, write_json


START_DATE = "2020-01-01"
OUTPUT_PATH = Path("코스피200스캔결과.csv")
TOP_N = 20
UNIVERSE_SIZE = 200
WINDOW_LIST = [5, 10, 20, 30]
PERIOD = 10
TARGET = 2.0
N_SPLITS = 5
REQUEST_DELAY = 0.1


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


def make_xy_with_window(data_array, window, period, target):
    x_values = []
    y_values = []

    for i in range(window, len(data_array) - period):
        x_values.append(data_array[i - window:i].flatten())
        before = data_array[i, 3]
        future_closes = data_array[i + 1:i + 1 + period, 3]
        # Label 1 if any future closing price breaks the target return threshold.
        y_values.append(int(any((future_closes - before) / before * 100 >= target)))

    return np.array(x_values), np.array(y_values)


def build_features(raw_df):
    df = raw_df.copy()
    df["RSI"] = make_rsi(df, period=14)
    df = make_bollinger_bands(df, period=20, std_dev_factor=2)
    df["Disparity"] = make_disparity_ema(df, period=20)
    df = df.dropna().copy()

    feature_cols = [
        "Open", "High", "Low", "Close", "Volume",
        "RSI", "MA20", "Upper", "Lower", "Disparity",
    ]
    return df[feature_cols].copy()


def get_kospi_top200_proxy(limit):
    headers = {"User-Agent": "Mozilla/5.0"}
    rows = []
    pages = max(1, (limit + 49) // 50)

    for page in range(1, pages + 1):
        url = f"https://finance.naver.com/sise/sise_market_sum.naver?sosok=0&page={page}"
        response = requests.get(url, headers=headers, timeout=30)
        response.raise_for_status()

        soup = BeautifulSoup(response.text, "html.parser")
        for anchor in soup.select("a.tltle"):
            name = anchor.get_text(strip=True)
            href = anchor.get("href", "")
            match = re.search(r"code=(\d+)", href)
            if not match:
                continue

            rows.append({"Code": match.group(1), "Name": name})
            if len(rows) >= limit:
                break

        if len(rows) >= limit:
            break

    universe = pd.DataFrame(rows).drop_duplicates(subset="Code").reset_index(drop=True)
    if universe.empty:
        raise ValueError("failed to load KOSPI universe")
    return universe.head(limit)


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


def evaluate_single_stock(code, name, start_date):
    raw_df = fdr.DataReader(code, start=start_date)
    if raw_df.empty:
        raise ValueError("stock data is empty")

    feature_df = build_features(raw_df)
    data_array = feature_df.values
    best_result = None

    for window in WINDOW_LIST:
        x_all, y_all = make_xy_with_window(
            data_array=data_array,
            window=window,
            period=PERIOD,
            target=TARGET,
        )

        if len(x_all) < 50 or len(np.unique(y_all)) < 2:
            continue

        tscv = TimeSeriesSplit(n_splits=N_SPLITS)
        precision_box = []

        for train_idx, test_idx in tscv.split(feature_df):
            train_df = feature_df.iloc[train_idx]
            test_df = feature_df.iloc[test_idx]

            train_x, train_y = make_xy_with_window(train_df.values, window, PERIOD, TARGET)
            test_x, test_y = make_xy_with_window(test_df.values, window, PERIOD, TARGET)

            if len(train_x) == 0 or len(test_x) == 0:
                precision_box.append(np.nan)
                continue
            if len(np.unique(train_y)) < 2 or len(np.unique(test_y)) < 2:
                precision_box.append(np.nan)
                continue

            model = build_model()
            model.fit(train_x, train_y)
            pred = model.predict(test_x)
            precision_box.append(precision_score(test_y, pred, zero_division=0))

        if not precision_box:
            continue

        mean_precision = float(np.nanmean(precision_box))
        if np.isnan(mean_precision):
            continue

        final_model = build_model()
        final_model.fit(x_all, y_all)

        latest_x = data_array[-window:].flatten().reshape(1, -1)
        latest_probability = float(final_model.predict_proba(latest_x)[0, 1])
        final_score = mean_precision * latest_probability

        candidate_result = {
            "BestWindow": window,
            "MeanPrecision": mean_precision,
            "LatestProbability": latest_probability,
            "FinalScore": final_score,
        }
        if best_result is None or candidate_result["FinalScore"] > best_result["FinalScore"]:
            best_result = candidate_result

    if best_result is None:
        raise ValueError("no valid window result")

    latest_close = float(raw_df["Close"].iloc[-1])
    return {
        "Code": code,
        "Name": name,
        "BestWindow": best_result["BestWindow"],
        "MeanPrecision": best_result["MeanPrecision"],
        "LatestProbability": best_result["LatestProbability"],
        "FinalScore": best_result["FinalScore"],
        "LatestClose": latest_close,
        "Rows": len(raw_df),
    }


def run_scan(start_date, limit, top_n, output_path, meta_output=None, collect_only=False):
    universe = get_kospi_top200_proxy(limit)
    print(f"scan universe count: {len(universe)}")

    if collect_only:
        universe.to_csv(output_path, index=False, encoding="utf-8-sig")
        print("\n===== collected universe =====")
        print(universe.head(top_n).to_string(index=False))
        print(f"\noutput file: {output_path.resolve()}")

        write_json(
            meta_output,
            {
                "stage": "scan",
                "created_at": utc_now_iso(),
                "status": "ok",
                "mode": "collect_only",
                "start_date": start_date,
                "limit": limit,
                "top_n": top_n,
                "success_count": len(universe),
                "failure_count": 0,
                "output_path": str(output_path.resolve()),
                "top_code": None if universe.empty else str(universe.iloc[0]["Code"]).zfill(6),
                "top_name": None if universe.empty else universe.iloc[0]["Name"],
            },
        )
        return universe

    results = []
    failures = 0

    for idx, row in enumerate(universe.itertuples(index=False), start=1):
        try:
            result = evaluate_single_stock(row.Code, row.Name, start_date)
            results.append(result)
            print(
                f"[{idx}/{len(universe)}] ok: {row.Code} {row.Name} | "
                f"window={result['BestWindow']} score={result['FinalScore']:.4f} "
                f"prob={result['LatestProbability']:.4f}"
            )
        except Exception as exc:
            failures += 1
            print(f"[{idx}/{len(universe)}] failed: {row.Code} {row.Name} | {exc}")

        time.sleep(REQUEST_DELAY)

    result_df = pd.DataFrame(results)
    if result_df.empty:
        raise ValueError("scan result is empty")

    result_df = result_df.sort_values(
        by=["FinalScore", "LatestProbability", "MeanPrecision"],
        ascending=False,
    ).reset_index(drop=True)
    result_df.to_csv(output_path, index=False, encoding="utf-8-sig")

    top_df = result_df.head(top_n).copy()
    print("\n===== top candidates =====")
    print(top_df.to_string(index=False))
    print(f"\nsuccess count: {len(result_df)}")
    print(f"output file: {output_path.resolve()}")

    write_json(
        meta_output,
        {
            "stage": "scan",
            "created_at": utc_now_iso(),
            "status": "ok",
            "start_date": start_date,
            "limit": limit,
            "top_n": top_n,
            "success_count": len(result_df),
            "failure_count": failures,
            "output_path": str(output_path.resolve()),
            "top_code": None if top_df.empty else str(top_df.iloc[0]["Code"]).zfill(6),
            "top_name": None if top_df.empty else top_df.iloc[0]["Name"],
        },
    )
    return result_df


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-date", default=START_DATE, help="YYYY-MM-DD")
    parser.add_argument("--limit", type=int, default=UNIVERSE_SIZE, help="scan universe size")
    parser.add_argument("--top-n", type=int, default=TOP_N, help="output top candidate count")
    parser.add_argument("--output", default=str(OUTPUT_PATH), help="result CSV path")
    parser.add_argument("--meta-output", default=None, help="result JSON path")
    parser.add_argument("--collect-only", action="store_true", help="only collect universe list without scan scoring")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_scan(
        start_date=args.start_date,
        limit=args.limit,
        top_n=args.top_n,
        output_path=Path(args.output),
        meta_output=args.meta_output,
        collect_only=args.collect_only,
    )
