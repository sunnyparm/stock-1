from pathlib import Path
import argparse
import importlib.util
from itertools import product

import FinanceDataReader as fdr
import pandas as pd


DEFAULT_SCAN_RESULT = Path("코스피200스캔결과.csv")
DEFAULT_START_DATE = "2020-01-01"
DEFAULT_CANDIDATE_COUNT = 60
DEFAULT_WINDOWS = [5, 10, 20, 30]
DEFAULT_PERIODS = [5, 10, 15]
DEFAULT_TARGETS = [2.0, 3.0, 5.0]
DEFAULT_TOP_N = 20
DEFAULT_SUMMARY_OUTPUT = Path("상위60개자동상세검증_요약.csv")
DEFAULT_DETAIL_OUTPUT = Path("상위60개자동상세검증_전체.csv")


def parse_int_list(raw_text):
    return [int(value.strip()) for value in raw_text.split(",") if value.strip()]


def parse_float_list(raw_text):
    return [float(value.strip()) for value in raw_text.split(",") if value.strip()]


def load_detail_engine():
    engine_path = Path(__file__).with_name("후보 종목 상세검증.py")
    spec = importlib.util.spec_from_file_location("detail_validation_engine", engine_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_candidates(scan_result_path, candidate_count):
    scan_df = pd.read_csv(scan_result_path)
    required_cols = {"Code", "Name", "FinalScore"}
    if not required_cols.issubset(scan_df.columns):
        raise ValueError("스캔 결과 CSV에 Code, Name, FinalScore 컬럼이 필요합니다.")

    scan_df["Code"] = scan_df["Code"].astype(str).str.zfill(6)
    scan_df = scan_df.sort_values("FinalScore", ascending=False).reset_index(drop=True)
    return scan_df.head(candidate_count).copy()


def evaluate_single_candidate(detail_engine, ticker, name, start_date, windows, periods, targets, n_splits):
    raw_df = fdr.DataReader(ticker, start=start_date)
    if raw_df.empty:
        raise ValueError(f"{ticker} 데이터가 비어 있습니다.")

    feature_df = detail_engine.build_features(raw_df)
    if feature_df.empty:
        raise ValueError(f"{ticker} 피처 생성 결과가 비어 있습니다.")

    rows = []
    configs = list(product(windows, periods, targets))

    for window, period, target in configs:
        try:
            result = detail_engine.evaluate_config(
                feature_df=feature_df,
                window=window,
                period=period,
                target=target,
                n_splits=n_splits,
            )
            result["Code"] = ticker
            result["Name"] = name
            rows.append(result)
        except Exception:
            continue

    if not rows:
        raise ValueError("유효한 설정 결과가 없습니다.")

    detail_df = pd.DataFrame(rows).sort_values(
        by=["final_score", "mean_precision", "mean_f1", "latest_probability"],
        ascending=False,
    ).reset_index(drop=True)

    best_row = detail_df.iloc[0].to_dict()
    summary = {
        "Code": ticker,
        "Name": name,
        "BestWindow": int(best_row["window"]),
        "BestPeriod": int(best_row["period"]),
        "BestTarget": float(best_row["target"]),
        "MeanPrecision": float(best_row["mean_precision"]),
        "MeanRecall": float(best_row["mean_recall"]),
        "MeanF1": float(best_row["mean_f1"]),
        "LatestProbability": float(best_row["latest_probability"]),
        "FinalScore": float(best_row["final_score"]),
        "SampleCount": int(best_row["sample_count"]),
        "Rows": len(raw_df),
    }
    return summary, detail_df


def run_batch_validation(
    scan_result_path,
    start_date,
    candidate_count,
    windows,
    periods,
    targets,
    n_splits,
    top_n,
    summary_output,
    detail_output,
):
    detail_engine = load_detail_engine()
    candidates = load_candidates(scan_result_path, candidate_count)
    print(f"상세검증 대상 종목 수: {len(candidates)}")

    summary_rows = []
    detail_frames = []

    for idx, row in enumerate(candidates.itertuples(index=False), start=1):
        try:
            summary, detail_df = evaluate_single_candidate(
                detail_engine=detail_engine,
                ticker=row.Code,
                name=row.Name,
                start_date=start_date,
                windows=windows,
                periods=periods,
                targets=targets,
                n_splits=n_splits,
            )
            summary_rows.append(summary)
            detail_frames.append(detail_df)
            print(
                f"[{idx}/{len(candidates)}] 완료: {row.Code} {row.Name} | "
                f"best score={summary['FinalScore']:.4f} "
                f"(w={summary['BestWindow']}, p={summary['BestPeriod']}, t={summary['BestTarget']})"
            )
        except Exception as exc:
            print(f"[{idx}/{len(candidates)}] 실패: {row.Code} {row.Name} | {exc}")

    if not summary_rows:
        raise ValueError("상세검증 성공 종목이 없습니다.")

    summary_df = pd.DataFrame(summary_rows).sort_values(
        by=["FinalScore", "LatestProbability", "MeanPrecision"],
        ascending=False,
    ).reset_index(drop=True)
    summary_df.to_csv(summary_output, index=False, encoding="utf-8-sig")

    detail_df = pd.concat(detail_frames, ignore_index=True)
    detail_df = detail_df.sort_values(
        by=["Code", "final_score", "mean_precision"],
        ascending=[True, False, False],
    ).reset_index(drop=True)
    detail_df.to_csv(detail_output, index=False, encoding="utf-8-sig")

    print("\n===== 최종 후보 상위 결과 =====")
    print(summary_df.head(top_n).to_string(index=False))
    print(f"\n요약 파일: {summary_output.resolve()}")
    print(f"상세 파일: {detail_output.resolve()}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scan-result", default=str(DEFAULT_SCAN_RESULT), help="1차 스캔 결과 CSV")
    parser.add_argument("--start-date", default=DEFAULT_START_DATE, help="YYYY-MM-DD")
    parser.add_argument("--candidate-count", type=int, default=DEFAULT_CANDIDATE_COUNT, help="상세검증 후보 수")
    parser.add_argument(
        "--windows",
        default=",".join(str(v) for v in DEFAULT_WINDOWS),
        help="예: 5,10,20,30",
    )
    parser.add_argument(
        "--periods",
        default=",".join(str(v) for v in DEFAULT_PERIODS),
        help="예: 5,10,15",
    )
    parser.add_argument(
        "--targets",
        default=",".join(str(v) for v in DEFAULT_TARGETS),
        help="예: 2,3,5",
    )
    parser.add_argument("--n-splits", type=int, default=5, help="TimeSeriesSplit 분할 수")
    parser.add_argument("--top-n", type=int, default=DEFAULT_TOP_N, help="최종 출력 상위 개수")
    parser.add_argument("--summary-output", default=str(DEFAULT_SUMMARY_OUTPUT), help="요약 CSV")
    parser.add_argument("--detail-output", default=str(DEFAULT_DETAIL_OUTPUT), help="전체 상세 CSV")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_batch_validation(
        scan_result_path=Path(args.scan_result),
        start_date=args.start_date,
        candidate_count=args.candidate_count,
        windows=parse_int_list(args.windows),
        periods=parse_int_list(args.periods),
        targets=parse_float_list(args.targets),
        n_splits=args.n_splits,
        top_n=args.top_n,
        summary_output=Path(args.summary_output),
        detail_output=Path(args.detail_output),
    )
