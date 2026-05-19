from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup


DEFAULT_START_DATE = "2020-01-01"
DEFAULT_OUTPUT_DIR = Path("investor_flow_data")
DEFAULT_REQUEST_DELAY = 0.2
DEFAULT_NAVER_MAX_PAGES = 300
NAVER_REQUEST_DELAY = 0.05

OHLCV_RENAME_MAP = {
    "시가": "Open",
    "고가": "High",
    "저가": "Low",
    "종가": "Close",
    "거래량": "Volume",
    "거래대금": "TradingValue",
    "등락률": "ChangeRate",
}

REQUIRED_OUTPUT_COLUMNS = [
    "Date",
    "Code",
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
    "ForeignNetBuyValue",
    "InstitutionNetBuyValue",
    "ForeignNetBuyValueRatio",
    "InstitutionNetBuyValueRatio",
    "SmartMoneyScore",
]

FLOW_COLUMNS = [
    "ForeignNetBuyValue",
    "InstitutionNetBuyValue",
    "ForeignNetBuyVolume",
    "InstitutionNetBuyVolume",
]

RATIO_COLUMNS = [
    "ForeignNetBuyValueRatio",
    "InstitutionNetBuyValueRatio",
    "ForeignNetBuyVolumeRatio",
    "InstitutionNetBuyVolumeRatio",
]

ZSCORE_COLUMNS = [
    "ForeignNetBuyValueZ20",
    "InstitutionNetBuyValueZ20",
]


def normalize_date(value: str) -> str:
    return value.replace("-", "")


def parse_tickers(raw_text: str) -> list[str]:
    return [item.strip().zfill(6) for item in raw_text.split(",") if item.strip()]


def load_pykrx_stock():
    try:
        from pykrx import stock
    except ImportError as exc:
        raise ImportError("pykrx is required. Install with: pip install pykrx") from exc
    return stock


def make_buy_streak(series: pd.Series) -> pd.Series:
    streak = []
    current = 0
    for value in series.fillna(0):
        if value > 0:
            current += 1
        else:
            current = 0
        streak.append(current)
    return pd.Series(streak, index=series.index)


def rolling_zscore(series: pd.Series, window: int) -> pd.Series:
    mean = series.rolling(window).mean()
    std = series.rolling(window).std()
    return (series - mean) / std.replace(0, np.nan)


def parse_numeric(value: object) -> float:
    if value is None:
        return np.nan
    text = str(value).strip().replace(",", "").replace("%", "").replace("+", "")
    if text in ("", "-", "nan", "None"):
        return np.nan
    try:
        return float(text)
    except ValueError:
        return np.nan


def get_required_column(df: pd.DataFrame, column: str, source_name: str) -> pd.Series:
    if column not in df.columns:
        raise ValueError(f"{source_name} is missing required column: {column}")
    return df[column]


def fetch_naver_investor_volume(
    ticker: str,
    start_date: str,
    end_date: str,
    max_pages: int = DEFAULT_NAVER_MAX_PAGES,
) -> pd.DataFrame:
    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date)
    rows = []
    headers = {"User-Agent": "Mozilla/5.0"}

    for page in range(1, max_pages + 1):
        url = f"https://finance.naver.com/item/frgn.naver?code={ticker}&page={page}"
        response = requests.get(url, headers=headers, timeout=20)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")

        tables = soup.find_all("table", class_="type2")
        flow_table = None
        for table in tables:
            table_text = table.get_text(" ", strip=True)
            if "기관" in table_text and "외국인" in table_text and "순매매량" in table_text:
                flow_table = table
                break
        if flow_table is None:
            raise ValueError(f"{ticker} Naver investor flow table was not found")

        page_dates = []
        for tr in flow_table.find_all("tr"):
            cells = [cell.get_text(" ", strip=True) for cell in tr.find_all("td")]
            if len(cells) != 9:
                continue

            date = pd.to_datetime(cells[0].replace(".", "-"), errors="coerce")
            if pd.isna(date):
                continue
            page_dates.append(date)

            if date < start_ts or date > end_ts:
                continue

            rows.append(
                {
                    "Date": date,
                    "CloseFromNaver": parse_numeric(cells[1]),
                    "VolumeFromNaver": parse_numeric(cells[4]),
                    "InstitutionNetBuyVolume": parse_numeric(cells[5]),
                    "ForeignNetBuyVolume": parse_numeric(cells[6]),
                    "ForeignHoldingShares": parse_numeric(cells[7]),
                    "ForeignHoldingRatio": parse_numeric(cells[8]),
                }
            )

        if page_dates and min(page_dates) < start_ts:
            break
        time.sleep(NAVER_REQUEST_DELAY)

    if not rows:
        raise ValueError(f"{ticker} Naver investor flow data is empty")

    result = pd.DataFrame(rows).drop_duplicates(subset="Date").sort_values("Date")
    result = result.set_index("Date")
    result.index.name = "Date"
    return result


def fetch_investor_flow(
    ticker: str,
    start_date: str,
    end_date: str | None = None,
    naver_max_pages: int = DEFAULT_NAVER_MAX_PAGES,
) -> pd.DataFrame:
    stock = load_pykrx_stock()
    start = normalize_date(start_date)
    end_text = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
    end = normalize_date(end_text)

    ohlcv = stock.get_market_ohlcv_by_date(start, end, ticker)
    value_flow = stock.get_market_trading_value_by_date(start, end, ticker)
    volume_flow = stock.get_market_trading_volume_by_date(start, end, ticker)

    if ohlcv.empty:
        raise ValueError(f"{ticker} ohlcv data is empty")

    df = ohlcv.rename(columns=OHLCV_RENAME_MAP).copy()
    df.index.name = "Date"

    if not value_flow.empty:
        df["ForeignNetBuyValue"] = get_required_column(value_flow, "외국인합계", "trading value")
        df["InstitutionNetBuyValue"] = get_required_column(value_flow, "기관합계", "trading value")
    else:
        df["ForeignNetBuyValue"] = np.nan
        df["InstitutionNetBuyValue"] = np.nan

    if not volume_flow.empty:
        df["ForeignNetBuyVolume"] = get_required_column(volume_flow, "외국인합계", "trading volume")
        df["InstitutionNetBuyVolume"] = get_required_column(volume_flow, "기관합계", "trading volume")
    else:
        df["ForeignNetBuyVolume"] = np.nan
        df["InstitutionNetBuyVolume"] = np.nan

    if value_flow.empty or volume_flow.empty:
        naver_flow = fetch_naver_investor_volume(
            ticker=ticker,
            start_date=start_date,
            end_date=end_text,
            max_pages=naver_max_pages,
        )
        df = df.join(naver_flow, how="left", rsuffix="Naver")
        if volume_flow.empty:
            df["ForeignNetBuyVolume"] = df["ForeignNetBuyVolumeNaver"].combine_first(df["ForeignNetBuyVolume"])
            df["InstitutionNetBuyVolume"] = df["InstitutionNetBuyVolumeNaver"].combine_first(
                df["InstitutionNetBuyVolume"]
            )
        if value_flow.empty:
            df["ForeignNetBuyValue"] = df["ForeignNetBuyVolume"] * df["Close"]
            df["InstitutionNetBuyValue"] = df["InstitutionNetBuyVolume"] * df["Close"]

    trading_value = df.get("TradingValue")
    if trading_value is None:
        trading_value = df["Close"] * df["Volume"]
    trading_value = trading_value.replace(0, np.nan)
    trading_volume = df["Volume"].replace(0, np.nan)

    df["ForeignNetBuyValueRatio"] = df["ForeignNetBuyValue"] / trading_value
    df["InstitutionNetBuyValueRatio"] = df["InstitutionNetBuyValue"] / trading_value
    df["ForeignNetBuyVolumeRatio"] = df["ForeignNetBuyVolume"] / trading_volume
    df["InstitutionNetBuyVolumeRatio"] = df["InstitutionNetBuyVolume"] / trading_volume

    df["ForeignNetBuyValueMA5"] = df["ForeignNetBuyValue"].rolling(5).mean()
    df["InstitutionNetBuyValueMA5"] = df["InstitutionNetBuyValue"].rolling(5).mean()
    df["ForeignNetBuyVolumeMA5"] = df["ForeignNetBuyVolume"].rolling(5).mean()
    df["InstitutionNetBuyVolumeMA5"] = df["InstitutionNetBuyVolume"].rolling(5).mean()

    df["ForeignNetBuyValueZ20"] = rolling_zscore(df["ForeignNetBuyValue"], 20)
    df["InstitutionNetBuyValueZ20"] = rolling_zscore(df["InstitutionNetBuyValue"], 20)

    df["ForeignBuyStreak"] = make_buy_streak(df["ForeignNetBuyValue"])
    df["InstitutionBuyStreak"] = make_buy_streak(df["InstitutionNetBuyValue"])

    df["ForeignTurnaround"] = ((df["ForeignNetBuyValue"] > 0) & (df["ForeignNetBuyValue"].shift(1) <= 0)).astype(int)
    df["InstitutionTurnaround"] = (
        (df["InstitutionNetBuyValue"] > 0) & (df["InstitutionNetBuyValue"].shift(1) <= 0)
    ).astype(int)
    df["SmartMoneyScore"] = (
        df["ForeignNetBuyValueRatio"].fillna(0)
        + df["InstitutionNetBuyValueRatio"].fillna(0)
        + (df["ForeignBuyStreak"].clip(upper=5) / 5.0)
        + (df["InstitutionBuyStreak"].clip(upper=5) / 5.0)
    )

    df = df.reset_index()
    df["Date"] = pd.to_datetime(df["Date"]).dt.strftime("%Y-%m-%d")
    df["Code"] = ticker
    df = df.drop(
        columns=[
            "CloseFromNaver",
            "VolumeFromNaver",
            "ForeignNetBuyVolumeNaver",
            "InstitutionNetBuyVolumeNaver",
        ],
        errors="ignore",
    )
    return df


def validate_investor_flow_df(df: pd.DataFrame, ticker: str) -> dict:
    if df.empty:
        raise ValueError(f"{ticker} output data is empty")

    missing_columns = [column for column in REQUIRED_OUTPUT_COLUMNS if column not in df.columns]
    if missing_columns:
        raise ValueError(f"{ticker} output is missing columns: {', '.join(missing_columns)}")

    if not df["Code"].astype(str).str.fullmatch(r"\d{6}").all():
        raise ValueError(f"{ticker} Code must be a 6-digit string")

    dates = pd.to_datetime(df["Date"], errors="coerce")
    if dates.isna().any():
        raise ValueError(f"{ticker} Date contains invalid values")
    if not dates.is_monotonic_increasing:
        raise ValueError(f"{ticker} Date must be sorted ascending")

    price_columns = ["Open", "High", "Low", "Close", "Volume"]
    if df[price_columns].isna().all().any():
        raise ValueError(f"{ticker} OHLCV contains an all-null column")
    if df[FLOW_COLUMNS].isna().all().any():
        raise ValueError(f"{ticker} investor flow contains an all-null column")

    ratio_values = df[RATIO_COLUMNS].to_numpy(dtype=float)
    if np.isinf(ratio_values).any():
        raise ValueError(f"{ticker} ratio columns contain inf values")

    if len(df) >= 25:
        mature_zscore = df.loc[19:, ZSCORE_COLUMNS]
        if mature_zscore.isna().all().any():
            raise ValueError(f"{ticker} z-score columns are all null after the initial rolling window")

    return {
        "ticker": ticker,
        "rows": int(len(df)),
        "start_date": str(df["Date"].iloc[0]),
        "end_date": str(df["Date"].iloc[-1]),
        "flow_null_count": int(df[FLOW_COLUMNS].isna().sum().sum()),
        "ratio_null_count": int(df[RATIO_COLUMNS].isna().sum().sum()),
    }


def save_investor_flow(
    ticker: str,
    start_date: str,
    end_date: str | None,
    output_dir: Path,
    naver_max_pages: int = DEFAULT_NAVER_MAX_PAGES,
) -> tuple[Path, dict]:
    output_dir.mkdir(parents=True, exist_ok=True)
    df = fetch_investor_flow(
        ticker=ticker,
        start_date=start_date,
        end_date=end_date,
        naver_max_pages=naver_max_pages,
    )
    validation = validate_investor_flow_df(df, ticker=ticker)
    output_path = output_dir / f"{ticker}_foreign_institution_flow.csv"
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    reloaded = pd.read_csv(output_path, dtype={"Code": str})
    validate_investor_flow_df(reloaded, ticker=ticker)
    return output_path, validation


def parse_args():
    parser = argparse.ArgumentParser(description="Fetch foreign and institution investor flow features.")
    parser.add_argument("--tickers", required=True, help="comma-separated ticker codes, for example: 005930,000660")
    parser.add_argument("--start-date", default=DEFAULT_START_DATE, help="YYYY-MM-DD")
    parser.add_argument("--end-date", default=None, help="YYYY-MM-DD; defaults to today")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="output directory")
    parser.add_argument("--request-delay", type=float, default=DEFAULT_REQUEST_DELAY, help="sleep seconds between tickers")
    parser.add_argument("--naver-max-pages", type=int, default=DEFAULT_NAVER_MAX_PAGES, help=argparse.SUPPRESS)
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    failed_count = 0

    for ticker in parse_tickers(args.tickers):
        try:
            output_path, validation = save_investor_flow(
                ticker=ticker,
                start_date=args.start_date,
                end_date=args.end_date,
                output_dir=output_dir,
                naver_max_pages=args.naver_max_pages,
            )
            print(
                f"ok: {ticker} rows={validation['rows']} "
                f"range={validation['start_date']}..{validation['end_date']} -> {output_path.resolve()}"
            )
        except Exception as exc:
            failed_count += 1
            print(f"failed: {ticker} | {exc}")
        time.sleep(max(0.0, args.request_delay))

    if failed_count:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
