# Codex Spawn Runtime

This document describes the live Codex execution order after
`stock_ml_pipeline.py` finishes generating outputs.

## Runtime Boundary

- Python scripts generate data, validation tables, and reports.
- Codex agents interpret those outputs.
- `pipeline_decision.json` remains pending until the Codex orchestrator finishes review.

## Required Input

The pipeline must generate `agent_runtime_manifest.json` inside the chosen output directory.

That manifest must include:

- selected ticker
- selected feature group
- path references for scan, benchmark, tuning, backtest, and evaluation outputs
- the required spawn order
- the primary metric name

## Spawn Order

1. `feature-group-benchmark-agent`
2. `hyperparameter-tuning-agent`
3. `performance-evaluation-agent`
4. `stock-ml-orchestrator`

## Agent Authority

- Agents do not edit code during the review path.
- Agents do not expand search spaces dynamically during the review path.
- Agents return judgments only.
- The orchestrator resolves conflicts and writes the final recommendation.
## Completion Policy

- When the user requests execution or review, Codex should continue from manifest generation to final review without asking for confirmation again.
- `pipeline_decision.json` should not remain at `pending_agent_review` if agent review can be completed in the current turn.
- The default live-runtime behavior is to spawn the specialist agents, wait for their judgments, run the orchestrator, and close the review path in one turn.
- When the user provides a candidate count for batch work, use that count consistently through detail validation and final review unless they explicitly request different counts.
