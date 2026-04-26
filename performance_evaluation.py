from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from pipeline_utils import utc_now_iso, write_json


DEFAULT_OUTPUT = Path("evaluation_report.csv")


def choose_decision(row):
    if row["TradeCount"] < 3:
        return "추가 검증", "trade count is too small"
    if row["MeanPrecision"] >= 0.6 and row["CumulativeReturn"] > 0 and row["Sharpe"] > 0 and row["MaxDrawdown"] > -0.2:
        return "반영", "model and trading metrics are both stable"
    if row["MeanPrecision"] >= 0.6 and (row["CumulativeReturn"] <= 0 or row["Sharpe"] <= 0):
        return "보류", "model metrics are acceptable but trading performance is weak"
    if row["CumulativeReturn"] > 0 and row["MeanPrecision"] < 0.6:
        return "추가 검증", "trading result is positive but model precision is weak"
    return "보류", "both model and trading metrics need improvement"


def choose_ticker(validation_result_path, explicit_ticker=None):
    if explicit_ticker:
        return str(explicit_ticker).zfill(6)
    validation_df = pd.read_csv(validation_result_path)
    if "Code" in validation_df.columns and not validation_df.empty:
        return str(validation_df.iloc[0]["Code"]).zfill(6)
    raise ValueError("could not determine ticker for evaluation")


def run_evaluation(
    ticker,
    validation_result_path,
    backtest_summary_path,
    output_path,
    feature_group="base",
    meta_output=None,
):
    validation_df = pd.read_csv(validation_result_path)
    backtest_df = pd.read_csv(backtest_summary_path)

    if validation_df.empty:
        raise ValueError("validation result is empty")
    if backtest_df.empty:
        raise ValueError("backtest summary is empty")

    best_validation = validation_df.sort_values(
        by=["final_score", "mean_precision", "mean_f1", "latest_probability"],
        ascending=False,
    ).iloc[0]
    backtest_row = backtest_df.iloc[0]

    report_row = {
        "Code": ticker,
        "FeatureGroup": feature_group,
        "MeanPrecision": float(best_validation["mean_precision"]),
        "MeanRecall": float(best_validation["mean_recall"]),
        "MeanF1": float(best_validation["mean_f1"]),
        "LatestProbability": float(best_validation["latest_probability"]),
        "FinalScore": float(best_validation["final_score"]),
        "TradeCount": int(backtest_row["TradeCount"]),
        "WinRate": float(backtest_row["WinRate"]),
        "AvgTradeReturn": float(backtest_row["AvgTradeReturn"]),
        "CumulativeReturn": float(backtest_row["CumulativeReturn"]),
        "MaxDrawdown": float(backtest_row["MaxDrawdown"]),
        "Sharpe": float(backtest_row["Sharpe"]),
    }
    decision, reason = choose_decision(report_row)
    report_row["Decision"] = decision
    report_row["Reason"] = reason

    report_df = pd.DataFrame([report_row])
    report_df.to_csv(output_path, index=False, encoding="utf-8-sig")

    write_json(
        meta_output,
        {
            "stage": "performance_evaluation",
            "created_at": utc_now_iso(),
            "status": "ok",
            "ticker": ticker,
            "feature_group": feature_group,
            "validation_result_path": str(Path(validation_result_path).resolve()),
            "backtest_summary_path": str(Path(backtest_summary_path).resolve()),
            "output_path": str(Path(output_path).resolve()),
            "report": report_row,
        },
    )
    return report_df


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticker", default=None, help="ticker code override")
    parser.add_argument("--validation-result", required=True, help="validation result CSV path")
    parser.add_argument("--backtest-summary", required=True, help="backtest summary CSV path")
    parser.add_argument("--feature-group", default="base", help="selected feature group")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="evaluation report CSV path")
    parser.add_argument("--meta-output", default=None, help="meta JSON path")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    ticker = choose_ticker(args.validation_result, args.ticker)
    run_evaluation(
        ticker=ticker,
        validation_result_path=args.validation_result,
        backtest_summary_path=args.backtest_summary,
        output_path=Path(args.output),
        feature_group=args.feature_group,
        meta_output=args.meta_output,
    )
