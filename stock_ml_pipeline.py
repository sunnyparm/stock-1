from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import FinanceDataReader as fdr
import pandas as pd

from pipeline_utils import utc_now_iso, write_json


DEFAULT_OUTPUT_DIR = Path("pipeline_output")
DEFAULT_START_DATE = "2020-01-01"
DEFAULT_SCAN_CANDIDATE_COUNT = 3
DEFAULT_DETAIL_TOP_N = 5


def run_subprocess(command):
    completed = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return {
        "command": command,
        "returncode": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
    }


def load_module_from_filename(filename, module_name):
    module_path = Path(__file__).with_name(filename)
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_scan_candidates(scan_csv, limit):
    scan_df = pd.read_csv(scan_csv)
    if scan_df.empty:
        raise ValueError("scan csv is empty")
    sort_cols = [col for col in ["FinalScore", "LatestProbability", "MeanPrecision"] if col in scan_df.columns]
    if sort_cols:
        scan_df = scan_df.sort_values(by=sort_cols, ascending=False, na_position="last")
    return scan_df.head(limit).to_dict(orient="records")


def write_feature_meta(ticker, start_date, output_csv, output_json):
    feature_module = load_module_from_filename("피처추가실험.py", "feature_experiment_engine")
    raw_df = fdr.DataReader(ticker, start=start_date)
    if raw_df.empty:
        raise ValueError("feature engineering source data is empty")

    try:
        benchmark_close = fdr.DataReader(feature_module.BENCHMARK_CODE, start=start_date)["Close"]
    except Exception:
        benchmark_close = None

    _, feature_groups = feature_module.build_feature_pool(raw_df, benchmark_close=benchmark_close)
    rows = []
    for group_name, added_cols in feature_groups.items():
        rows.append(
            {
                "Ticker": ticker,
                "FeatureGroup": group_name,
                "AddedColumns": ", ".join(added_cols),
                "FeatureCount": len(feature_module.BASE_FEATURES) + len(added_cols),
            }
        )

    result_df = pd.DataFrame(rows)
    result_df.to_csv(output_csv, index=False, encoding="utf-8-sig")
    write_json(
        output_json,
        {
            "stage": "feature_engineering",
            "created_at": utc_now_iso(),
            "status": "ok",
            "ticker": ticker,
            "start_date": start_date,
            "output_path": str(Path(output_csv).resolve()),
            "feature_group_count": len(feature_groups),
        },
    )
    return result_df


def run_detail_validation_candidate(ticker, start_date, output_dir, feature_group="base", top_n=DEFAULT_DETAIL_TOP_N):
    detail_csv = output_dir / f"detail_validation_{ticker}.csv"
    detail_meta = output_dir / f"detail_validation_{ticker}_meta.json"
    result = run_subprocess(
        [
            sys.executable,
            str(Path(__file__).with_name("후보 종목 상세검증.py")),
            "--ticker",
            ticker,
            "--start-date",
            start_date,
            "--top-n",
            str(top_n),
            "--feature-group",
            feature_group,
            "--output",
            str(detail_csv),
            "--meta-output",
            str(detail_meta),
        ]
    )
    result["ticker"] = ticker
    result["output_csv"] = str(detail_csv.resolve())
    result["output_meta"] = str(detail_meta.resolve())
    if result["returncode"] == 0 and detail_csv.exists():
        detail_df = pd.read_csv(detail_csv)
        if not detail_df.empty:
            best_row = detail_df.iloc[0].to_dict()
            result["best_row"] = best_row
            result["best_score"] = float(best_row.get("final_score", 0.0))
            result["best_precision"] = float(best_row.get("mean_precision", 0.0))
    return result


def choose_best_validated_candidate(detail_runs):
    candidates = []
    for run in detail_runs:
        if run.get("returncode") != 0 or "best_row" not in run:
            continue
        row = dict(run["best_row"])
        row["Ticker"] = run["ticker"]
        row["output_csv"] = run["output_csv"]
        row["output_meta"] = run["output_meta"]
        candidates.append(row)
    if not candidates:
        raise ValueError("no validated candidates")
    candidate_df = pd.DataFrame(candidates)
    candidate_df = candidate_df.sort_values(
        by=["final_score", "mean_precision", "mean_f1", "latest_probability"],
        ascending=False,
        na_position="last",
    ).reset_index(drop=True)
    best_row = candidate_df.iloc[0].to_dict()
    return best_row, candidate_df


def choose_best_feature_group(feature_benchmark_csv):
    feature_df = pd.read_csv(feature_benchmark_csv) if Path(feature_benchmark_csv).exists() else pd.DataFrame()
    if feature_df.empty:
        raise ValueError("feature benchmark result is empty")
    feature_df = feature_df.sort_values(
        by=["FinalScore", "MeanPrecision", "LatestProbability"],
        ascending=False,
        na_position="last",
    ).reset_index(drop=True)
    best_row = feature_df.iloc[0].to_dict()
    if "FeatureGroup" not in best_row:
        best_row["FeatureGroup"] = "base"
    return best_row, feature_df


def choose_intermediate_decision(candidate_choice, feature_choice, tuning_csv, output_json):
    tuning_df = pd.read_csv(tuning_csv) if Path(tuning_csv).exists() else pd.DataFrame()
    decision = {
        "stage": "intermediate_orchestrator",
        "created_at": utc_now_iso(),
        "status": "ok",
        "selected_ticker": str(candidate_choice.get("Ticker")).zfill(6),
        "selected_feature_group": feature_choice.get("FeatureGroup"),
        "selected_added_columns": feature_choice.get("AddedColumns"),
        "selected_window": None,
        "selected_period": None,
        "selected_target": None,
    }

    if not tuning_df.empty:
        tuning_df = tuning_df.sort_values(
            by=["final_score", "mean_precision", "mean_f1", "latest_probability"],
            ascending=False,
            na_position="last",
        )
        top_tuning = tuning_df.iloc[0]
        decision["selected_window"] = int(top_tuning["window"])
        decision["selected_period"] = int(top_tuning["period"])
        decision["selected_target"] = float(top_tuning["target"])

    if decision["selected_window"] is None:
        decision["status"] = "failed"
        decision["reason"] = "tuning result is unavailable"

    write_json(output_json, decision)
    return decision


def write_agent_runtime_manifest(output_path, payload):
    manifest = {
        "stage": "codex_agent_runtime",
        "created_at": utc_now_iso(),
        "status": "ready",
        "mode": "pending_codex_spawn",
        **payload,
    }
    write_json(output_path, manifest)
    return manifest


def write_pending_decision(output_path, runtime_manifest_path, selected_ticker, selected_feature_group):
    payload = {
        "stage": "final_orchestrator",
        "created_at": utc_now_iso(),
        "status": "pending_agent_review",
        "decision": None,
        "reason": "awaiting Codex spawn-agent review",
        "selected_ticker": selected_ticker,
        "selected_feature_group": selected_feature_group,
        "runtime_manifest_path": str(Path(runtime_manifest_path).resolve()),
    }
    write_json(output_path, payload)
    return payload


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticker", default=None, help="ticker override")
    parser.add_argument("--start-date", default=DEFAULT_START_DATE, help="YYYY-MM-DD")
    parser.add_argument("--limit", type=int, default=50, help="scan universe size")
    parser.add_argument("--top-n", type=int, default=10, help="scan top-n output")
    parser.add_argument("--scan-candidate-count", type=int, default=DEFAULT_SCAN_CANDIDATE_COUNT, help="detail validation candidate count")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="pipeline output directory")
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    scan_csv = output_dir / "scan_results.csv"
    scan_meta = output_dir / "scan_meta.json"
    feature_candidates_csv = output_dir / "feature_candidates.csv"
    feature_meta_json = output_dir / "feature_meta.json"
    feature_benchmark_csv = output_dir / "feature_benchmark.csv"
    feature_benchmark_meta = output_dir / "feature_benchmark_meta.json"
    tuning_csv = output_dir / "tuning_results.csv"
    tuning_meta = output_dir / "tuning_meta.json"
    intermediate_json = output_dir / "intermediate_decision.json"
    trade_log_csv = output_dir / "trade_log.csv"
    backtest_summary_csv = output_dir / "backtest_summary.csv"
    backtest_meta = output_dir / "backtest_meta.json"
    evaluation_csv = output_dir / "evaluation_report.csv"
    evaluation_meta = output_dir / "evaluation_meta.json"
    candidate_selection_json = output_dir / "candidate_selection.json"
    runtime_manifest_json = output_dir / "agent_runtime_manifest.json"
    final_json = output_dir / "pipeline_decision.json"

    scan_result = run_subprocess(
        [
            sys.executable,
            str(Path(__file__).with_name("코스피200스캔.py")),
            "--start-date",
            args.start_date,
            "--limit",
            str(args.limit),
            "--top-n",
            str(args.top_n),
            "--output",
            str(scan_csv),
            "--meta-output",
            str(scan_meta),
        ]
    )
    if scan_result["returncode"] != 0:
        write_json(final_json, {"stage": "pipeline", "status": "failed", "reason": scan_result["stderr"]})
        raise RuntimeError("scan stage failed")

    if args.ticker:
        candidate_tickers = [str(args.ticker).zfill(6)]
    else:
        candidate_rows = read_scan_candidates(scan_csv, args.scan_candidate_count)
        candidate_tickers = [str(row["Code"]).zfill(6) for row in candidate_rows]

    if not candidate_tickers:
        write_json(final_json, {"stage": "pipeline", "status": "failed", "reason": "no scan candidates"})
        raise RuntimeError("no scan candidates")

    detail_runs = []
    with ThreadPoolExecutor(max_workers=min(len(candidate_tickers), 4)) as executor:
        futures = {
            executor.submit(run_detail_validation_candidate, ticker, args.start_date, output_dir, "base", DEFAULT_DETAIL_TOP_N): ticker
            for ticker in candidate_tickers
        }
        for future in as_completed(futures):
            detail_runs.append(future.result())

    best_candidate, candidate_table = choose_best_validated_candidate(detail_runs)
    selected_ticker = str(best_candidate["Ticker"]).zfill(6)
    write_json(
        candidate_selection_json,
        {
            "stage": "candidate_selection",
            "created_at": utc_now_iso(),
            "status": "ok",
            "selected_ticker": selected_ticker,
            "selected_row": best_candidate,
            "candidate_table": candidate_table.to_dict(orient="records"),
        },
    )

    write_feature_meta(selected_ticker, args.start_date, feature_candidates_csv, feature_meta_json)

    feature_benchmark_result = run_subprocess(
        [
            sys.executable,
            str(Path(__file__).with_name("피처추가실험.py")),
            "--ticker",
            selected_ticker,
            "--start-date",
            args.start_date,
            "--output",
            str(feature_benchmark_csv),
            "--meta-output",
            str(feature_benchmark_meta),
        ]
    )
    if feature_benchmark_result["returncode"] != 0:
        write_json(final_json, {"stage": "pipeline", "status": "failed", "reason": feature_benchmark_result["stderr"]})
        raise RuntimeError("feature benchmark stage failed")

    feature_choice, _ = choose_best_feature_group(feature_benchmark_csv)
    selected_feature_group = str(feature_choice.get("FeatureGroup", "base"))

    tuning_result = run_subprocess(
        [
            sys.executable,
            str(Path(__file__).with_name("후보 종목 상세검증.py")),
            "--ticker",
            selected_ticker,
            "--start-date",
            args.start_date,
            "--feature-group",
            selected_feature_group,
            "--output",
            str(tuning_csv),
            "--meta-output",
            str(tuning_meta),
        ]
    )
    if tuning_result["returncode"] != 0 or not tuning_csv.exists():
        write_json(final_json, {"stage": "pipeline", "status": "failed", "reason": tuning_result["stderr"]})
        raise RuntimeError("tuning stage failed")

    intermediate = choose_intermediate_decision(best_candidate, feature_choice, tuning_csv, intermediate_json)

    backtest_result = run_subprocess(
        [
            sys.executable,
            str(Path(__file__).with_name("backtesting.py")),
            "--ticker",
            selected_ticker,
            "--start-date",
            args.start_date,
            "--validation-result",
            str(tuning_csv),
            "--feature-group",
            selected_feature_group,
            "--trade-log-output",
            str(trade_log_csv),
            "--summary-output",
            str(backtest_summary_csv),
            "--meta-output",
            str(backtest_meta),
        ]
    )
    if backtest_result["returncode"] != 0:
        write_json(final_json, {"stage": "pipeline", "status": "failed", "reason": backtest_result["stderr"]})
        raise RuntimeError("backtest stage failed")

    evaluation_result = run_subprocess(
        [
            sys.executable,
            str(Path(__file__).with_name("performance_evaluation.py")),
            "--ticker",
            selected_ticker,
            "--validation-result",
            str(tuning_csv),
            "--backtest-summary",
            str(backtest_summary_csv),
            "--feature-group",
            selected_feature_group,
            "--output",
            str(evaluation_csv),
            "--meta-output",
            str(evaluation_meta),
        ]
    )
    if evaluation_result["returncode"] != 0:
        write_json(final_json, {"stage": "pipeline", "status": "failed", "reason": evaluation_result["stderr"]})
        raise RuntimeError("evaluation stage failed")

    write_agent_runtime_manifest(
        runtime_manifest_json,
        {
            "selected_ticker": selected_ticker,
            "selected_feature_group": selected_feature_group,
            "intermediate_decision": intermediate,
            "paths": {
                "scan_results_csv": str(scan_csv.resolve()),
                "scan_meta_json": str(scan_meta.resolve()),
                "candidate_selection_json": str(candidate_selection_json.resolve()),
                "feature_candidates_csv": str(feature_candidates_csv.resolve()),
                "feature_meta_json": str(feature_meta_json.resolve()),
                "feature_benchmark_csv": str(feature_benchmark_csv.resolve()),
                "feature_benchmark_meta_json": str(feature_benchmark_meta.resolve()),
                "tuning_results_csv": str(tuning_csv.resolve()),
                "tuning_meta_json": str(tuning_meta.resolve()),
                "backtest_summary_csv": str(backtest_summary_csv.resolve()),
                "backtest_meta_json": str(backtest_meta.resolve()),
                "trade_log_csv": str(trade_log_csv.resolve()),
                "evaluation_report_csv": str(evaluation_csv.resolve()),
                "evaluation_meta_json": str(evaluation_meta.resolve()),
            },
            "spawn_order": [
                "feature-group-benchmark-agent",
                "hyperparameter-tuning-agent",
                "performance-evaluation-agent",
                "stock-ml-orchestrator",
            ],
            "primary_metric": "MeanPrecision",
        },
    )
    write_pending_decision(final_json, runtime_manifest_json, selected_ticker, selected_feature_group)


if __name__ == "__main__":
    main()
