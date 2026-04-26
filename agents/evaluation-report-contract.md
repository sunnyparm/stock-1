# Evaluation Report Contract

This document defines the shared contract for `backtesting-agent`,
`performance-evaluation-agent`, and the final orchestrator review.

## Backtest Trade Log

The trade log should contain at least:

- `Code`
- `SignalDate`
- `EntryDate`
- `EntryPrice`
- `ExitDate`
- `ExitPrice`
- `HoldingDays`
- `TradeReturn`
- `ExitReason`
- `WinFlag`

## Backtest Summary

The summary should contain at least:

- `Code`
- `TradeCount`
- `WinRate`
- `AvgTradeReturn`
- `CumulativeReturn`
- `MaxDrawdown`
- `Sharpe`
- `Status`

## Integrated Evaluation

The integrated evaluation report should contain at least:

- `Code`
- `FeatureGroup`
- `MeanPrecision`
- `MeanRecall`
- `MeanF1`
- `LatestProbability`
- `FinalScore`
- `TradeCount`
- `WinRate`
- `AvgTradeReturn`
- `CumulativeReturn`
- `MaxDrawdown`
- `Sharpe`
- `Decision`
- `Reason`

## Decision Rules

- Use `반영` only when both model quality and trading quality are stable.
- Use `보류` when model metrics are acceptable but drawdown or trading stability is weak.
- Use `추가 검증` when trading is promising but the evidence is too small or inconsistent.
