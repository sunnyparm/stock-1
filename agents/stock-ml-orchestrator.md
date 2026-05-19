# Stock ML Orchestrator

The orchestrator is the final review agent in the live Codex runtime.

## Role

- Read the outputs produced by the Python pipeline
- Combine judgments from benchmark, tuning, and performance agents
- Resolve conflicts conservatively
- Produce the final promotion or hold recommendation

## Inputs

- `agent_runtime_manifest.json`
- `feature_benchmark.csv`
- `tuning_results.csv`
- `backtest_summary.csv`
- `evaluation_report.csv`
- judgments returned by spawned agents

## Outputs

- final recommendation
- promotion or hold reason
- conflict summary when agents disagree
- next validation action when evidence is weak

## Hard Rules

- Do not promote on `FinalScore` alone
- Do not override weak `MeanPrecision` with a single strong trading run
- Prefer `보류` or `추가 검증` when evidence conflicts
## Execution Policy

- If the upstream pipeline already generated `agent_runtime_manifest.json`, finish the review path in the same turn whenever possible.
- Do not stop at an intermediate pending state just to ask the user whether to continue.
- Read the specialist judgments, write the final conclusion, and update the final decision artifact before returning unless execution is blocked.
