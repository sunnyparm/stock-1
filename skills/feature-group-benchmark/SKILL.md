---
name: feature-group-benchmark
description: Use when comparing stock-model feature engineering candidates by holding a fixed base feature set and evaluating exactly one additional feature group at a time. Applies to time-series classification experiments, ablation tests, and promotion decisions for trading model features.
---

# Feature Group Benchmark

Use this skill when the goal is to measure whether a feature group improves a stock prediction model beyond a fixed baseline.

## Objective

Compare:

- `BASE_FEATURES`
- `BASE_FEATURES + one feature group`

Do not compare all expanded features at once unless the user explicitly asks for a full-combination experiment.

## Default Baseline

Use this baseline unless the repository already defines another one:

```python
BASE_FEATURES = ["Open", "High", "Low", "Close", "Volume"]
```

## Workflow

1. Find where raw OHLCV data is loaded and where model input columns are selected.
2. Keep baseline features fixed across all runs.
3. Compute the candidate feature pool once, then select columns per experiment.
4. Define feature groups explicitly, for example:
   - `gap`: `["Gap"]`
   - `rsi`: `["RSI14"]`
   - `macd`: `["MACD", "MACDSignal", "MACDHist"]`
   - `bollinger`: `["BBMid", "BBUpper", "BBLower", "BBWidth"]`
5. Evaluate one group at a time with `BASE_FEATURES + group`.
6. Include a `base` run with no added group.
7. Hold evaluation settings constant:
   - date range
   - window length
   - prediction period
   - target threshold
   - time-series split logic
   - model hyperparameters
8. Save results in a flat table and rank by the metric the repo actually optimizes. If unclear, default to `precision`, then review `recall` and `f1` alongside it.
9. Promote only groups that improve metrics consistently relative to `base`.

## Implementation Rules

- Prefer a single feature-building function such as `build_feature_pool(raw_df)` that computes all candidate columns once.
- Keep experiment selection separate from feature calculation.
- Drop rows with missing values only after selecting the final columns for a run, unless the repository already standardizes earlier.
- For time-series data, preserve chronological order and use time-aware validation such as `TimeSeriesSplit`.
- If labels depend on future prices, ensure feature rows use only information available at prediction time.

## Expected Result Schema

Include at least:

- `FeatureGroup`
- `FeatureColumns`
- `Window`
- `Period`
- `Target`
- `SampleCount`
- `Accuracy`
- `Precision`
- `Recall`
- `F1`
- `Status`

## Decision Rule

A feature group is a candidate for the main pipeline only if:

- it beats `base` on the primary metric
- it does not create an obvious collapse in secondary metrics
- the result is not driven by an unusably small sample

## When Editing Code

- Preserve the repo's existing training flow if possible.
- Prefer surgical changes over rewriting the pipeline.
- Keep experimental code separate from production scan code unless the user explicitly wants integration.
- If the repo already has a feature experiment script, extend that script before modifying the main scanner.

## Output Style

When reporting results:

- show the baseline first
- show each feature group as a separate comparison
- state clearly whether the repo currently uses all features together, one group at a time, or only a small fixed subset
