from __future__ import annotations

import argparse
import importlib.util
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import FinanceDataReader as fdr
import pandas as pd

from pipeline_utils import utc_now_iso, write_json


DEFAULT_SCAN_RESULT = Path("코스피200스캔결과.csv")
DEFAULT_START_DATE = "2020-01-01"
DEFAULT_CANDIDATE_COUNT = 200
DEFAULT_WINDOWS = [5, 10, 20, 30]
DEFAULT_PERIODS = [5, 10, 15]
DEFAULT_TARGETS = [2.0, 3.0, 5.0]
DEFAULT_TOP_N = 20
DEFAULT_FEATURE_GROUP = "base"
DEFAULT_MAX_WORKERS = 4
DEFAULT_PER_STOCK_OUTPUT_DIR = Path("batch_detail_validation_runs")
DEFAULT_SUMMARY_OUTPUT = Path("batch_detail_validation_summary.csv")
DEFAULT_DETAIL_OUTPUT = Path("batch_detail_validation_detail.csv")
DEFAULT_META_OUTPUT = Path("batch_detail_validation_meta.json")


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
    scan_result_path = Path(scan_result_path).resolve()
    scan_df = pd.read_csv(scan_result_path)
    required_cols = {"Code", "Name"}
    if not required_cols.issubset(scan_df.columns):
        raise ValueError("scan result must contain Code and Name columns")

    scan_df["Code"] = scan_df["Code"].astype(str).str.zfill(6)
    return scan_df.head(candidate_count).reset_index(drop=True)


def build_failure_summary(ticker, name, error_message):
    return {
        "Code": ticker,
        "Name": name,
        "BestWindow": None,
        "BestPeriod": None,
        "BestTarget": None,
        "MeanPrecision": None,
        "MeanRecall": None,
        "MeanF1": None,
        "LatestProbability": None,
        "FinalScore": None,
        "SampleCount": 0,
        "Rows": 0,
        "Status": "failed",
        "Error": error_message,
    }


def evaluate_single_candidate(task):
    ticker = task["ticker"]
    name = task["name"]
    start_date = task["start_date"]
    windows = task["windows"]
    periods = task["periods"]
    targets = task["targets"]
    n_splits = task["n_splits"]
    feature_group = task["feature_group"]
    per_stock_output_dir = Path(task["per_stock_output_dir"])
    resume = task["resume"]

    per_stock_output_dir.mkdir(parents=True, exist_ok=True)
    detail_path = per_stock_output_dir / f"detail_{ticker}.csv"
    summary_path = per_stock_output_dir / f"summary_{ticker}.json"

    if resume and detail_path.exists() and summary_path.exists():
        with summary_path.open("r", encoding="utf-8") as handle:
            cached = json.load(handle)
        cached["cached"] = True
        cached["detail_path"] = str(detail_path.resolve())
        return cached

    detail_engine = load_detail_engine()

    try:
        raw_df = fdr.DataReader(ticker, start=start_date)
        if raw_df.empty:
            raise ValueError("stock data is empty")

        feature_df, _ = detail_engine.build_feature_context(raw_df, feature_group=feature_group)
        if feature_df.empty:
            raise ValueError("feature set is empty")

        rows = []
        for window in windows:
            for period in periods:
                for target in targets:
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
                        result["Status"] = "ok"
                        result["Error"] = None
                        rows.append(result)
                    except Exception as exc:
                        rows.append(
                            {
                                "Code": ticker,
                                "Name": name,
                                "window": window,
                                "period": period,
                                "target": target,
                                "mean_precision": None,
                                "mean_recall": None,
                                "mean_f1": None,
                                "mean_pred_positive_rate": None,
                                "mean_actual_positive_rate": None,
                                "latest_probability": None,
                                "final_score": None,
                                "sample_count": 0,
                                "Status": "failed",
                                "Error": str(exc),
                            }
                        )

        detail_df = pd.DataFrame(rows)
        success_df = detail_df[detail_df["Status"] == "ok"].copy()
        if success_df.empty:
            summary = build_failure_summary(ticker, name, "no valid configuration results")
            detail_df.to_csv(detail_path, index=False, encoding="utf-8-sig")
            with summary_path.open("w", encoding="utf-8") as handle:
                json.dump(summary, handle, ensure_ascii=False, indent=2)
            summary["cached"] = False
            summary["detail_path"] = str(detail_path.resolve())
            return summary

        success_df = success_df.sort_values(
            by=["final_score", "mean_precision", "mean_f1", "latest_probability"],
            ascending=False,
            na_position="last",
        ).reset_index(drop=True)
        best_row = success_df.iloc[0].to_dict()

        detail_df = detail_df.sort_values(
            by=["Status", "final_score", "mean_precision"],
            ascending=[True, False, False],
            na_position="last",
        ).reset_index(drop=True)
        detail_df.to_csv(detail_path, index=False, encoding="utf-8-sig")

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
            "Rows": int(len(raw_df)),
            "Status": "ok",
            "Error": None,
        }
        with summary_path.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, ensure_ascii=False, indent=2)
        summary["cached"] = False
        summary["detail_path"] = str(detail_path.resolve())
        return summary
    except Exception as exc:
        summary = build_failure_summary(ticker, name, str(exc))
        detail_df = pd.DataFrame(
            [
                {
                    "Code": ticker,
                    "Name": name,
                    "window": None,
                    "period": None,
                    "target": None,
                    "mean_precision": None,
                    "mean_recall": None,
                    "mean_f1": None,
                    "mean_pred_positive_rate": None,
                    "mean_actual_positive_rate": None,
                    "latest_probability": None,
                    "final_score": None,
                    "sample_count": 0,
                    "Status": "failed",
                    "Error": str(exc),
                }
            ]
        )
        detail_df.to_csv(detail_path, index=False, encoding="utf-8-sig")
        with summary_path.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, ensure_ascii=False, indent=2)
        summary["cached"] = False
        summary["detail_path"] = str(detail_path.resolve())
        return summary


def run_batch_validation(
    scan_result_path,
    start_date,
    candidate_count,
    windows,
    periods,
    targets,
    n_splits,
    top_n,
    feature_group,
    max_workers,
    resume,
    per_stock_output_dir,
    summary_output,
    detail_output,
    meta_output,
):
    started_at = time.perf_counter()
    candidates = load_candidates(scan_result_path, candidate_count)
    print(f"batch detail validation candidate count: {len(candidates)}")

    tasks = [
        {
            "ticker": row.Code,
            "name": row.Name,
            "start_date": start_date,
            "windows": windows,
            "periods": periods,
            "targets": targets,
            "n_splits": n_splits,
            "feature_group": feature_group,
            "per_stock_output_dir": str(Path(per_stock_output_dir).resolve()),
            "resume": resume,
        }
        for row in candidates.itertuples(index=False)
    ]

    summary_rows = []
    detail_frames = []
    completed_count = 0
    failed_count = 0
    skipped_count = 0

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(evaluate_single_candidate, task): task for task in tasks}
        for idx, future in enumerate(as_completed(futures), start=1):
            task = futures[future]
            ticker = task["ticker"]
            name = task["name"]
            try:
                result = future.result()
            except Exception as exc:
                result = build_failure_summary(ticker, name, str(exc))
                result["cached"] = False
                result["detail_path"] = None

            summary_rows.append(result)
            if result["Status"] == "ok":
                completed_count += 1
            else:
                failed_count += 1
            if result.get("cached"):
                skipped_count += 1

            detail_path = result.get("detail_path")
            if detail_path and Path(detail_path).exists():
                detail_frames.append(pd.read_csv(detail_path))

            print(
                f"[{idx}/{len(tasks)}] {result['Status']}: {ticker} {name} | "
                f"score={result.get('FinalScore')}"
            )

    summary_df = pd.DataFrame(summary_rows)
    if summary_df.empty:
        raise ValueError("batch detail validation produced no rows")

    summary_df = summary_df.sort_values(
        by=["Status", "FinalScore", "LatestProbability", "MeanPrecision"],
        ascending=[True, False, False, False],
        na_position="last",
    ).reset_index(drop=True)
    summary_df.to_csv(summary_output, index=False, encoding="utf-8-sig")

    if detail_frames:
        detail_df = pd.concat(detail_frames, ignore_index=True)
        detail_df = detail_df.sort_values(
            by=["Code", "Status", "final_score", "mean_precision"],
            ascending=[True, True, False, False],
            na_position="last",
        ).reset_index(drop=True)
    else:
        detail_df = pd.DataFrame()
    detail_df.to_csv(detail_output, index=False, encoding="utf-8-sig")

    duration_seconds = round(time.perf_counter() - started_at, 2)
    write_json(
        meta_output,
        {
            "stage": "batch_detail_validation",
            "created_at": utc_now_iso(),
            "status": "ok" if completed_count > 0 else "failed",
            "scan_result_path": str(Path(scan_result_path).resolve()),
            "candidate_count": int(candidate_count),
            "requested_workers": int(max_workers),
            "completed_count": int(completed_count),
            "failed_count": int(failed_count),
            "skipped_count": int(skipped_count),
            "duration_seconds": duration_seconds,
            "resume_used": bool(resume),
            "feature_group": feature_group,
            "output_paths": {
                "summary_output": str(Path(summary_output).resolve()),
                "detail_output": str(Path(detail_output).resolve()),
                "per_stock_output_dir": str(Path(per_stock_output_dir).resolve()),
            },
        },
    )

    print("\n===== top validated candidates =====")
    print(summary_df.head(top_n).to_string(index=False))
    print(f"\nsummary output: {Path(summary_output).resolve()}")
    print(f"detail output: {Path(detail_output).resolve()}")
    print(f"duration seconds: {duration_seconds}")

    if completed_count == 0:
        raise ValueError("no successful candidates in batch detail validation")

    return summary_df, detail_df


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scan-result", default=str(DEFAULT_SCAN_RESULT), help="scan result CSV path")
    parser.add_argument("--start-date", default=DEFAULT_START_DATE, help="YYYY-MM-DD")
    parser.add_argument("--candidate-count", type=int, default=DEFAULT_CANDIDATE_COUNT, help="detail validation candidate count")
    parser.add_argument("--windows", default=",".join(str(v) for v in DEFAULT_WINDOWS), help="window list")
    parser.add_argument("--periods", default=",".join(str(v) for v in DEFAULT_PERIODS), help="period list")
    parser.add_argument("--targets", default=",".join(str(v) for v in DEFAULT_TARGETS), help="target list")
    parser.add_argument("--n-splits", type=int, default=5, help="time-series split count")
    parser.add_argument("--top-n", type=int, default=DEFAULT_TOP_N, help="top summary print count")
    parser.add_argument("--feature-group", default=DEFAULT_FEATURE_GROUP, help="feature group name")
    parser.add_argument("--max-workers", type=int, default=DEFAULT_MAX_WORKERS, help="process worker count")
    parser.add_argument("--resume", action="store_true", help="resume from per-stock outputs when available")
    parser.add_argument("--per-stock-output-dir", default=str(DEFAULT_PER_STOCK_OUTPUT_DIR), help="per-stock intermediate output directory")
    parser.add_argument("--summary-output", default=str(DEFAULT_SUMMARY_OUTPUT), help="summary CSV path")
    parser.add_argument("--detail-output", default=str(DEFAULT_DETAIL_OUTPUT), help="detail CSV path")
    parser.add_argument("--meta-output", default=str(DEFAULT_META_OUTPUT), help="meta JSON path")
    return parser.parse_args()


def main():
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
        feature_group=args.feature_group,
        max_workers=args.max_workers,
        resume=args.resume,
        per_stock_output_dir=Path(args.per_stock_output_dir),
        summary_output=Path(args.summary_output),
        detail_output=Path(args.detail_output),
        meta_output=Path(args.meta_output),
    )


if __name__ == "__main__":
    main()
