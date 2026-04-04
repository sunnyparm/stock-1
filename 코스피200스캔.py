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


START_DATE = "2020-01-01"
OUTPUT_PATH = Path("코스피200스캔결과.csv")
TOP_N = 20
UNIVERSE_SIZE = 200
WINDOW = 20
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
        after = data_array[i + 1:i + 1 + period, 3]
        y_values.append(int(any((after - before) / before * 100 >= target)))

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
        raise ValueError("코스피 상위 종목 목록을 불러오지 못했습니다.")
    return universe.head(limit)


def evaluate_single_stock(code, name, start_date):
    raw_df = fdr.DataReader(code, start=start_date)
    if raw_df.empty:
        raise ValueError("주가 데이터가 비어 있습니다.")

    feature_df = build_features(raw_df)
    data_array = feature_df.values

    x_all, y_all = make_xy_with_window(
        data_array=data_array,
        window=WINDOW,
        period=PERIOD,
        target=TARGET,
    )

    if len(x_all) < 50:
        raise ValueError("학습 샘플 수가 너무 적습니다.")

    if len(np.unique(y_all)) < 2:
        raise ValueError("라벨이 한쪽으로만 존재합니다.")

    tscv = TimeSeriesSplit(n_splits=N_SPLITS)
    precision_box = []

    for train_idx, test_idx in tscv.split(feature_df):
        train_df = feature_df.iloc[train_idx]
        test_df = feature_df.iloc[test_idx]

        train_x, train_y = make_xy_with_window(
            data_array=train_df.values,
            window=WINDOW,
            period=PERIOD,
            target=TARGET,
        )
        test_x, test_y = make_xy_with_window(
            data_array=test_df.values,
            window=WINDOW,
            period=PERIOD,
            target=TARGET,
        )

        if len(train_x) == 0 or len(test_x) == 0:
            precision_box.append(np.nan)
            continue

        if len(np.unique(train_y)) < 2 or len(np.unique(test_y)) < 2:
            precision_box.append(np.nan)
            continue

        model = XGBClassifier(
            random_state=42,
            n_estimators=50,
            max_depth=4,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
        )
        model.fit(train_x, train_y)
        pred = model.predict(test_x)
        precision_box.append(precision_score(test_y, pred, zero_division=0))

    mean_precision = float(np.nanmean(precision_box))
    if np.isnan(mean_precision):
        raise ValueError("검증 precision 계산에 실패했습니다.")

    final_model = XGBClassifier(
        random_state=42,
        n_estimators=50,
        max_depth=4,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
    )
    final_model.fit(x_all, y_all)

    latest_x = data_array[-WINDOW:].flatten().reshape(1, -1)
    latest_probability = float(final_model.predict_proba(latest_x)[0, 1])
    latest_close = float(raw_df["Close"].iloc[-1])
    final_score = mean_precision * latest_probability

    return {
        "Code": code,
        "Name": name,
        "MeanPrecision": mean_precision,
        "LatestProbability": latest_probability,
        "FinalScore": final_score,
        "LatestClose": latest_close,
        "Rows": len(raw_df),
    }


def run_scan(start_date, limit, top_n, output_path):
    universe = get_kospi_top200_proxy(limit)
    print(f"스캔 대상 종목 수: {len(universe)}")

    results = []

    for idx, row in enumerate(universe.itertuples(index=False), start=1):
        try:
            result = evaluate_single_stock(row.Code, row.Name, start_date)
            results.append(result)
            print(
                f"[{idx}/{len(universe)}] 완료: {row.Code} {row.Name} | "
                f"score={result['FinalScore']:.4f} prob={result['LatestProbability']:.4f}"
            )
        except Exception as exc:
            print(f"[{idx}/{len(universe)}] 실패: {row.Code} {row.Name} | {exc}")

        time.sleep(REQUEST_DELAY)

    result_df = pd.DataFrame(results)
    if result_df.empty:
        raise ValueError("스캔 결과가 비어 있습니다.")

    result_df = result_df.sort_values(
        by=["FinalScore", "LatestProbability", "MeanPrecision"],
        ascending=False,
    ).reset_index(drop=True)
    result_df.to_csv(output_path, index=False, encoding="utf-8-sig")

    top_df = result_df.head(top_n).copy()
    print("\n===== 오늘 기준 상위 후보 =====")
    print(top_df.to_string(index=False))
    print(f"\n전체 성공 종목 수: {len(result_df)}")
    print(f"저장 파일: {output_path.resolve()}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-date", default=START_DATE, help="YYYY-MM-DD")
    parser.add_argument("--limit", type=int, default=UNIVERSE_SIZE, help="스캔 종목 수")
    parser.add_argument("--top-n", type=int, default=TOP_N, help="출력 상위 개수")
    parser.add_argument("--output", default=str(OUTPUT_PATH), help="결과 CSV 경로")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_scan(
        start_date=args.start_date,
        limit=args.limit,
        top_n=args.top_n,
        output_path=Path(args.output),
    )
