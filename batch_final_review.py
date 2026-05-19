from __future__ import annotations

import argparse
import importlib.util
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from pipeline_utils import utc_now_iso, write_json


DEFAULT_VALIDATED_SUMMARY = Path("batch_detail_validation_summary.csv")
DEFAULT_START_DATE = "2020-01-01"
DEFAULT_CANDIDATE_COUNT = 50
DEFAULT_MAX_WORKERS = 4
DEFAULT_OUTPUT_DIR = Path("batch_final_review_runs")
DEFAULT_SUMMARY_OUTPUT = Path("batch_final_review_summary.csv")
DEFAULT_META_OUTPUT = Path("batch_final_review_meta.json")


def load_module(filename: str, module_name: str):
    module_path = Path(__file__).with_name(filename)
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_validated_candidates(validated_summary_path: Path, candidate_count: int) -> pd.DataFrame:
    summary_df = pd.read_csv(validated_summary_path)
    if summary_df.empty:
        raise ValueError("validated summary is empty")
    summary_df["Code"] = summary_df["Code"].astype(str).str.zfill(6)
    ok_df = summary_df[summary_df["Status"] == "ok"].copy()
    if ok_df.empty:
        raise ValueError("validated summary has no successful candidates")
    ok_df = ok_df.sort_values(
        by=["FinalScore", "LatestProbability", "MeanPrecision"],
        ascending=False,
        na_position="last",
    ).reset_index(drop=True)
    return ok_df.head(candidate_count).copy()


def choose_best_feature_group(feature_benchmark_csv: Path) -> dict:
    feature_df = pd.read_csv(feature_benchmark_csv)
    if feature_df.empty:
        raise ValueError("feature benchmark result is empty")
    feature_df = feature_df.sort_values(
        by=["FinalScore", "MeanPrecision", "LatestProbability"],
        ascending=False,
        na_position="last",
    ).reset_index(drop=True)
    return feature_df.iloc[0].to_dict()


def choose_best_tuning_row(tuning_csv: Path) -> dict:
    tuning_df = pd.read_csv(tuning_csv)
    if tuning_df.empty:
        raise ValueError("tuning result is empty")
    tuning_df = tuning_df.sort_values(
        by=["final_score", "mean_precision", "mean_f1", "latest_probability"],
        ascending=False,
        na_position="last",
    ).reset_index(drop=True)
    return tuning_df.iloc[0].to_dict()


def build_failure_row(code: str, name: str, error_message: str) -> dict:
    return {
        "Code": code,
        "Name": name,
        "SelectedFeatureGroup": None,
        "FeatureMeanPrecision": None,
        "FeatureFinalScore": None,
        "BestWindow": None,
        "BestPeriod": None,
        "BestTarget": None,
        "MeanPrecision": None,
        "MeanRecall": None,
        "MeanF1": None,
        "LatestProbability": None,
        "FinalScore": None,
        "TradeCount": 0,
        "WinRate": None,
        "AvgTradeReturn": None,
        "CumulativeReturn": None,
        "MaxDrawdown": None,
        "Sharpe": None,
        "Decision": "failed",
        "Reason": error_message,
        "Status": "failed",
        "Error": error_message,
    }


def review_single_candidate(task: dict) -> dict:
    code = task["code"]
    name = task["name"]
    start_date = task["start_date"]
    output_dir = Path(task["output_dir"])
    resume = task["resume"]

    output_dir.mkdir(parents=True, exist_ok=True)
    review_json = output_dir / f"review_{code}.json"

    if resume and review_json.exists():
        with review_json.open("r", encoding="utf-8") as handle:
            cached = json.load(handle)
        cached["cached"] = True
        return cached

    feature_module = load_module("피처추가실험.py", f"feature_experiment_{code}")
    detail_module = load_module("후보 종목 상세검증.py", f"detail_validation_{code}")
    backtest_module = load_module("backtesting.py", f"backtest_{code}")
    evaluation_module = load_module("performance_evaluation.py", f"evaluation_{code}")

    feature_csv = output_dir / "feature_benchmark.csv"
    feature_meta = output_dir / "feature_benchmark_meta.json"
    tuning_csv = output_dir / "tuning_results.csv"
    tuning_meta = output_dir / "tuning_meta.json"
    trade_log_csv = output_dir / "trade_log.csv"
    backtest_summary_csv = output_dir / "backtest_summary.csv"
    backtest_meta = output_dir / "backtest_meta.json"
    evaluation_csv = output_dir / "evaluation_report.csv"
    evaluation_meta = output_dir / "evaluation_meta.json"

    try:
        feature_df = feature_module.run_experiment(
            ticker=code,
            start_date=start_date,
            windows=[5, 10, 20, 30],
            period=feature_module.PERIOD,
            target=feature_module.TARGET,
            n_splits=feature_module.N_SPLITS,
            output_path=feature_csv,
            meta_output=feature_meta,
        )
        if feature_df.empty:
            raise ValueError("feature benchmark returned no rows")
        best_feature = choose_best_feature_group(feature_csv)
        feature_group = str(best_feature["FeatureGroup"])

        tuning_df = detail_module.run_validation(
            ticker=code,
            start_date=start_date,
            windows=detail_module.DEFAULT_WINDOWS,
            periods=detail_module.DEFAULT_PERIODS,
            targets=detail_module.DEFAULT_TARGETS,
            n_splits=5,
            top_n=10,
            output_path=tuning_csv,
            feature_group=feature_group,
            meta_output=tuning_meta,
        )
        if tuning_df.empty:
            raise ValueError("tuning returned no rows")
        best_tuning = choose_best_tuning_row(tuning_csv)

        _, backtest_summary_df = backtest_module.run_backtest(
            ticker=code,
            start_date=start_date,
            validation_result_path=tuning_csv,
            trade_log_output=trade_log_csv,
            summary_output=backtest_summary_csv,
            feature_group=feature_group,
            n_splits=5,
            meta_output=backtest_meta,
        )
        if backtest_summary_df.empty:
            raise ValueError("backtest summary is empty")

        evaluation_df = evaluation_module.run_evaluation(
            ticker=code,
            validation_result_path=tuning_csv,
            backtest_summary_path=backtest_summary_csv,
            output_path=evaluation_csv,
            feature_group=feature_group,
            meta_output=evaluation_meta,
        )
        if evaluation_df.empty:
            raise ValueError("evaluation result is empty")

        evaluation_row = evaluation_df.iloc[0].to_dict()
        result = {
            "Code": code,
            "Name": name,
            "SelectedFeatureGroup": feature_group,
            "FeatureMeanPrecision": float(best_feature["MeanPrecision"]),
            "FeatureFinalScore": float(best_feature["FinalScore"]),
            "BestWindow": int(best_tuning["window"]),
            "BestPeriod": int(best_tuning["period"]),
            "BestTarget": float(best_tuning["target"]),
            "MeanPrecision": float(evaluation_row["MeanPrecision"]),
            "MeanRecall": float(evaluation_row["MeanRecall"]),
            "MeanF1": float(evaluation_row["MeanF1"]),
            "LatestProbability": float(evaluation_row["LatestProbability"]),
            "FinalScore": float(evaluation_row["FinalScore"]),
            "TradeCount": int(evaluation_row["TradeCount"]),
            "WinRate": float(evaluation_row["WinRate"]),
            "AvgTradeReturn": float(evaluation_row["AvgTradeReturn"]),
            "CumulativeReturn": float(evaluation_row["CumulativeReturn"]),
            "MaxDrawdown": float(evaluation_row["MaxDrawdown"]),
            "Sharpe": float(evaluation_row["Sharpe"]),
            "Decision": evaluation_row["Decision"],
            "Reason": evaluation_row["Reason"],
            "Status": "ok",
            "Error": None,
        }
    except Exception as exc:
        result = build_failure_row(code, name, str(exc))

    with review_json.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    result["cached"] = False
    return result


def run_batch_final_review(
    validated_summary_path: Path,
    start_date: str,
    candidate_count: int,
    max_workers: int,
    resume: bool,
    output_dir: Path,
    summary_output: Path,
    meta_output: Path,
):
    started_at = time.perf_counter()
    candidates = load_validated_candidates(validated_summary_path, candidate_count)
    print(f"batch final review candidate count: {len(candidates)}")

    per_stock_root = output_dir / "per_stock"
    per_stock_root.mkdir(parents=True, exist_ok=True)

    tasks = [
        {
            "code": row.Code,
            "name": row.Name,
            "start_date": start_date,
            "resume": resume,
            "output_dir": str((per_stock_root / str(row.Code).zfill(6)).resolve()),
        }
        for row in candidates.itertuples(index=False)
    ]

    results = []
    completed_count = 0
    failed_count = 0
    cached_count = 0

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(review_single_candidate, task): task for task in tasks}
        for idx, future in enumerate(as_completed(futures), start=1):
            task = futures[future]
            code = task["code"]
            name = task["name"]
            try:
                row = future.result()
            except Exception as exc:
                row = build_failure_row(code, name, str(exc))
                row["cached"] = False

            results.append(row)
            if row["Status"] == "ok":
                completed_count += 1
            else:
                failed_count += 1
            if row.get("cached"):
                cached_count += 1

            print(f"[{idx}/{len(tasks)}] {row['Status']}: {code} {name} | decision={row['Decision']}")

    result_df = pd.DataFrame(results)
    if result_df.empty:
        raise ValueError("batch final review produced no rows")

    result_df = result_df.sort_values(
        by=["Status", "FinalScore", "MeanPrecision", "CumulativeReturn"],
        ascending=[True, False, False, False],
        na_position="last",
    ).reset_index(drop=True)
    result_df.to_csv(summary_output, index=False, encoding="utf-8-sig")

    duration_seconds = round(time.perf_counter() - started_at, 2)
    write_json(
        meta_output,
        {
            "stage": "batch_final_review",
            "created_at": utc_now_iso(),
            "status": "ok" if completed_count > 0 else "failed",
            "validated_summary_path": str(validated_summary_path.resolve()),
            "candidate_count": int(candidate_count),
            "requested_workers": int(max_workers),
            "completed_count": int(completed_count),
            "failed_count": int(failed_count),
            "cached_count": int(cached_count),
            "duration_seconds": duration_seconds,
            "resume_used": bool(resume),
            "output_paths": {
                "output_dir": str(output_dir.resolve()),
                "summary_output": str(summary_output.resolve()),
            },
        },
    )

    print("\n===== batch final review results =====")
    print(result_df.head(20).to_string(index=False))
    print(f"\nsummary output: {summary_output.resolve()}")
    print(f"duration seconds: {duration_seconds}")

    if completed_count == 0:
        raise ValueError("no successful candidates in batch final review")

    return result_df


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--validated-summary", default=str(DEFAULT_VALIDATED_SUMMARY), help="validated summary CSV path")
    parser.add_argument("--start-date", default=DEFAULT_START_DATE, help="YYYY-MM-DD")
    parser.add_argument("--candidate-count", type=int, default=DEFAULT_CANDIDATE_COUNT, help="final review candidate count")
    parser.add_argument("--max-workers", type=int, default=DEFAULT_MAX_WORKERS, help="process worker count")
    parser.add_argument("--resume", action="store_true", help="reuse per-stock review JSON when available")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="per-stock final review root directory")
    parser.add_argument("--summary-output", default=str(DEFAULT_SUMMARY_OUTPUT), help="final review summary CSV path")
    parser.add_argument("--meta-output", default=str(DEFAULT_META_OUTPUT), help="final review meta JSON path")
    return parser.parse_args()


def main():
    args = parse_args()
    run_batch_final_review(
        validated_summary_path=Path(args.validated_summary),
        start_date=args.start_date,
        candidate_count=args.candidate_count,
        max_workers=args.max_workers,
        resume=args.resume,
        output_dir=Path(args.output_dir),
        summary_output=Path(args.summary_output),
        meta_output=Path(args.meta_output),
    )


if __name__ == "__main__":
    main()
