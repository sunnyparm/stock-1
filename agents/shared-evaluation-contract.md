# Shared Evaluation Contract

This document defines the shared contract for the `feature-group-benchmark-agent`,
`hyperparameter-tuning-agent`, and `stock-ml-orchestrator`.

## Objective

The primary goal is not to maximize a single score in isolation. The goal is to
promote candidates that remain strong under the same validation rules and can be
explained consistently across feature comparison, tuning, and trading evaluation.

## Shared Inputs

- Same date range
- Same label definition
- Same chronological ordering
- Same `TimeSeriesSplit`
- Same baseline feature set

## Shared Metrics

- `MeanPrecision`
- `MeanRecall`
- `MeanF1`
- `LatestProbability`
- `FinalScore`
- `SampleCount`

## Shared Result Schema

Every agent-facing result should include these common fields when available:

- `Code`
- `FeatureGroup`
- `BestWindow`
- `BestPeriod`
- `BestTarget`
- `MeanPrecision`
- `MeanRecall`
- `MeanF1`
- `LatestProbability`
- `FinalScore`
- `SampleCount`
- `Status`

Optional extension fields:

- `AddedColumns`
- `FeatureCount`
- `TradeCount`
- `WinRate`
- `CumulativeReturn`
- `MaxDrawdown`
- `Sharpe`

## Promotion Rules

- `MeanPrecision` is the primary ranking metric.
- A high `FinalScore` does not override weak `MeanPrecision`.
- If fold stability is weak or sample size is too small, the candidate should be held.
- If feature comparison and tuning point to conflicting choices, the orchestrator should
  prefer `hold` or `needs_more_validation` over forced promotion.
