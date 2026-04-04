from pathlib import Path
import argparse
import io
import re
import time

import FinanceDataReader as fdr
import pandas as pd
import requests


START_DATE = "2020-01-01"
OUTPUT_DIR = Path("kospi_data")
SLEEP_SECONDS = 0.2


def sanitize_filename(text):
    return re.sub(r'[\\/:*?"<>|]+', "_", text)


def load_kospi_listing():
    headers = {
        "User-Agent": "Mozilla/5.0",
        "Referer": "http://data.krx.co.kr/",
    }

    corp_list_url = "http://kind.krx.co.kr/corpgeneral/corpList.do?method=download&searchType=13"
    finder_url = "http://data.krx.co.kr/comm/bldAttendant/getJsonData.cmd"

    corp_response = requests.get(corp_list_url, headers=headers, timeout=30)
    corp_response.raise_for_status()
    corp_df = pd.read_html(io.StringIO(corp_response.text), header=0)[0]
    corp_df = corp_df.rename(
        columns={
            "회사명": "Name",
            "시장구분": "Market",
            "종목코드": "Code",
        }
    )
    corp_df["Code"] = corp_df["Code"].astype(str).str.zfill(6)

    finder_response = requests.post(
        finder_url,
        {"bld": "dbms/comm/finder/finder_stkisu"},
        headers=headers,
        timeout=30,
    )
    finder_response.raise_for_status()
    finder_json = finder_response.json()
    finder_df = pd.DataFrame(finder_json["block1"]).rename(
        columns={
            "short_code": "Code",
            "codeName": "Name",
            "marketEngName": "Market",
        }
    )
    finder_df = finder_df[["Code", "Name", "Market"]].copy()

    merged = pd.merge(
        finder_df,
        corp_df[["Code", "Name", "Market"]],
        on="Code",
        how="left",
        suffixes=("_finder", "_corp"),
    )

    merged["Name"] = merged["Name_corp"].fillna(merged["Name_finder"])
    merged["Market"] = merged["Market_finder"].fillna(merged["Market_corp"])

    merged = merged[merged["Market"] == "KOSPI"][["Code", "Name"]]
    merged = merged.dropna(subset=["Code", "Name"]).drop_duplicates().reset_index(drop=True)

    if merged.empty:
        raise ValueError("KOSPI 종목 목록을 불러오지 못했습니다.")

    return merged


def fetch_and_save_all_kospi_data(start_date, output_dir, max_tickers=None):
    output_dir.mkdir(parents=True, exist_ok=True)

    kospi_listing = load_kospi_listing()

    if max_tickers is not None:
        kospi_listing = kospi_listing.head(max_tickers).copy()

    kospi_listing.to_csv(output_dir / "kospi_listing.csv", index=False, encoding="utf-8-sig")

    result_rows = []
    total_count = len(kospi_listing)

    for idx, row in enumerate(kospi_listing.itertuples(index=False), start=1):
        code = row.Code
        name = row.Name

        try:
            df = fdr.DataReader(code, start=start_date)

            if df.empty:
                raise ValueError("수집된 데이터가 비어 있습니다.")

            df = df.reset_index()
            df["Code"] = code
            df["Name"] = name

            filename = f"{code}_{sanitize_filename(name)}.csv"
            save_path = output_dir / filename
            df.to_csv(save_path, index=False, encoding="utf-8-sig")

            result_rows.append(
                {
                    "Code": code,
                    "Name": name,
                    "Status": "success",
                    "Rows": len(df),
                    "FilePath": str(save_path),
                    "Error": "",
                }
            )
            print(f"[{idx}/{total_count}] 저장 완료: {code} {name}")

        except Exception as exc:
            result_rows.append(
                {
                    "Code": code,
                    "Name": name,
                    "Status": "failed",
                    "Rows": 0,
                    "FilePath": "",
                    "Error": str(exc),
                }
            )
            print(f"[{idx}/{total_count}] 실패: {code} {name} | {exc}")

        time.sleep(SLEEP_SECONDS)

    result_df = pd.DataFrame(result_rows)
    result_df.to_csv(output_dir / "download_summary.csv", index=False, encoding="utf-8-sig")

    success_count = (result_df["Status"] == "success").sum()
    fail_count = (result_df["Status"] == "failed").sum()

    print("\n===== 수집 결과 =====")
    print(f"전체 종목 수: {total_count}")
    print(f"성공: {success_count}")
    print(f"실패: {fail_count}")
    print(f"저장 폴더: {output_dir.resolve()}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-date", default=START_DATE, help="YYYY-MM-DD")
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR), help="저장 폴더")
    parser.add_argument("--limit", type=int, default=None, help="테스트용 종목 수 제한")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    fetch_and_save_all_kospi_data(
        start_date=args.start_date,
        output_dir=Path(args.output_dir),
        max_tickers=args.limit,
    )
