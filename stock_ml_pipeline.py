from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

from pipeline_utils import utc_now_iso, write_json


DEFAULT_OUTPUT_DIR = Path("pipeline_output")
DEFAULT_START_DATE = "2020-01-01"
DEFAULT_SCAN_LIMIT = 200
DEFAULT_FINAL_CANDIDATE_COUNT = 20
DEFAULT_DEFAULT_WORKERS = 4
DEFAULT_DETAIL_TOP_N = 20


def run_subprocess(command: list[str]) -> dict:
    completed = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return {
        "command": command,
        "returncode": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
    }


def choose_top_final_candidate(final_summary_csv: Path) -> tuple[dict, pd.DataFrame]:
    final_df = pd.read_csv(final_summary_csv)
    if final_df.empty:
        raise ValueError("final review summary is empty")

    final_df["Code"] = final_df["Code"].astype(str).str.zfill(6)
    ok_df = final_df[final_df["Status"] == "ok"].copy()
    if ok_df.empty:
        raise ValueError("final review summary has no successful rows")

    ok_df = ok_df.sort_values(
        by=["FinalScore", "MeanPrecision", "CumulativeReturn"],
        ascending=False,
        na_position="last",
    ).reset_index(drop=True)
    return ok_df.iloc[0].to_dict(), final_df


def build_final_decision_payload(
    top_candidate: dict,
    final_summary_df: pd.DataFrame,
    output_dir: Path,
    detail_candidate_count: int,
    final_candidate_count: int,
) -> dict:
    decision_counts = final_summary_df["Decision"].fillna("unknown").value_counts().to_dict()
    status_counts = final_summary_df["Status"].fillna("unknown").value_counts().to_dict()

    return {
        "stage": "pipeline_final_review",
        "created_at": utc_now_iso(),
        "status": "ok",
        "mode": "batch_final_review",
        "detail_candidate_count": int(detail_candidate_count),
        "final_candidate_count": int(final_candidate_count),
        "top_candidate": {
            "Code": str(top_candidate["Code"]).zfill(6),
            "Name": top_candidate["Name"],
            "SelectedFeatureGroup": top_candidate.get("SelectedFeatureGroup"),
            "BestWindow": None if pd.isna(top_candidate.get("BestWindow")) else int(top_candidate["BestWindow"]),
            "BestPeriod": None if pd.isna(top_candidate.get("BestPeriod")) else int(top_candidate["BestPeriod"]),
            "BestTarget": None if pd.isna(top_candidate.get("BestTarget")) else float(top_candidate["BestTarget"]),
            "MeanPrecision": None if pd.isna(top_candidate.get("MeanPrecision")) else float(top_candidate["MeanPrecision"]),
            "LatestProbability": None if pd.isna(top_candidate.get("LatestProbability")) else float(top_candidate["LatestProbability"]),
            "FinalScore": None if pd.isna(top_candidate.get("FinalScore")) else float(top_candidate["FinalScore"]),
            "TradeCount": None if pd.isna(top_candidate.get("TradeCount")) else int(top_candidate["TradeCount"]),
            "WinRate": None if pd.isna(top_candidate.get("WinRate")) else float(top_candidate["WinRate"]),
            "CumulativeReturn": None if pd.isna(top_candidate.get("CumulativeReturn")) else float(top_candidate["CumulativeReturn"]),
            "MaxDrawdown": None if pd.isna(top_candidate.get("MaxDrawdown")) else float(top_candidate["MaxDrawdown"]),
            "Sharpe": None if pd.isna(top_candidate.get("Sharpe")) else float(top_candidate["Sharpe"]),
            "Decision": top_candidate.get("Decision"),
            "Reason": top_candidate.get("Reason"),
        },
        "decision_counts": decision_counts,
        "status_counts": status_counts,
        "paths": {
            "scan_results_csv": str((output_dir / "scan_results.csv").resolve()),
            "batch_detail_validation_summary_csv": str((output_dir / "batch_detail_validation_summary.csv").resolve()),
            "batch_final_review_summary_csv": str((output_dir / "batch_final_review_summary.csv").resolve()),
            "batch_final_review_meta_json": str((output_dir / "batch_final_review_meta.json").resolve()),
        },
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-date", default=DEFAULT_START_DATE, help="YYYY-MM-DD")
    parser.add_argument("--limit", type=int, default=DEFAULT_SCAN_LIMIT, help="candidate collection size")
    parser.add_argument("--top-n", type=int, default=20, help="scan top-n print count")
    parser.add_argument("--detail-candidate-count", type=int, default=None, help="detail validation candidate count; defaults to --limit")
    parser.add_argument("--final-candidate-count", type=int, default=DEFAULT_FINAL_CANDIDATE_COUNT, help="final review candidate count")
    parser.add_argument("--detail-workers", type=int, default=DEFAULT_DEFAULT_WORKERS, help="detail validation process count")
    parser.add_argument("--final-workers", type=int, default=DEFAULT_DEFAULT_WORKERS, help="final review process count")
    parser.add_argument("--detail-top-n", type=int, default=DEFAULT_DETAIL_TOP_N, help="detail validation print count")
    parser.add_argument("--detail-resume", action="store_true", help="resume per-stock detail validation results")
    parser.add_argument("--final-resume", action="store_true", help="resume per-stock final review results")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="pipeline output directory")
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    scan_csv = output_dir / "scan_results.csv"
    scan_meta = output_dir / "scan_meta.json"
    batch_summary_csv = output_dir / "batch_detail_validation_summary.csv"
    batch_detail_csv = output_dir / "batch_detail_validation_detail.csv"
    batch_meta_json = output_dir / "batch_detail_validation_meta.json"
    batch_per_stock_dir = output_dir / "batch_detail_runs"
    final_review_dir = output_dir / "batch_final_review_runs"
    final_review_summary_csv = output_dir / "batch_final_review_summary.csv"
    final_review_meta_json = output_dir / "batch_final_review_meta.json"
    final_json = output_dir / "pipeline_decision.json"

    detail_candidate_count = args.limit if args.detail_candidate_count is None else args.detail_candidate_count
    final_candidate_count = args.final_candidate_count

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
            "--collect-only",
            "--output",
            str(scan_csv),
            "--meta-output",
            str(scan_meta),
        ]
    )
    if scan_result["returncode"] != 0:
        write_json(final_json, {"stage": "pipeline", "status": "failed", "reason": scan_result["stderr"]})
        raise RuntimeError("scan stage failed")

    batch_result = run_subprocess(
        [
            sys.executable,
            str(Path(__file__).with_name("batch_detail_validation.py")),
            "--scan-result",
            str(scan_csv.resolve()),
            "--start-date",
            args.start_date,
            "--candidate-count",
            str(detail_candidate_count),
            "--max-workers",
            str(args.detail_workers),
            "--top-n",
            str(args.detail_top_n),
            "--per-stock-output-dir",
            str(batch_per_stock_dir),
            "--summary-output",
            str(batch_summary_csv),
            "--detail-output",
            str(batch_detail_csv),
            "--meta-output",
            str(batch_meta_json),
        ]
        + (["--resume"] if args.detail_resume else [])
    )
    if batch_result["returncode"] != 0 or not batch_summary_csv.exists():
        write_json(final_json, {"stage": "pipeline", "status": "failed", "reason": batch_result["stderr"]})
        raise RuntimeError("batch detail validation stage failed")

    final_result = run_subprocess(
        [
            sys.executable,
            str(Path(__file__).with_name("batch_final_review.py")),
            "--validated-summary",
            str(batch_summary_csv.resolve()),
            "--start-date",
            args.start_date,
            "--candidate-count",
            str(final_candidate_count),
            "--max-workers",
            str(args.final_workers),
            "--output-dir",
            str(final_review_dir),
            "--summary-output",
            str(final_review_summary_csv),
            "--meta-output",
            str(final_review_meta_json),
        ]
        + (["--resume"] if args.final_resume else [])
    )
    if final_result["returncode"] != 0 or not final_review_summary_csv.exists():
        write_json(final_json, {"stage": "pipeline", "status": "failed", "reason": final_result["stderr"]})
        raise RuntimeError("batch final review stage failed")

    top_candidate, final_summary_df = choose_top_final_candidate(final_review_summary_csv)
    write_json(
        final_json,
        build_final_decision_payload(
            top_candidate=top_candidate,
            final_summary_df=final_summary_df,
            output_dir=output_dir,
            detail_candidate_count=detail_candidate_count,
            final_candidate_count=final_candidate_count,
        ),
    )


if __name__ == "__main__":
    main()
