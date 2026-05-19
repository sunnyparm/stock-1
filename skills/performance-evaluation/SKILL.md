---
name: performance-evaluation
description: Use when interpreting model quality and trading quality together for stock prediction systems. Applies to precision and recall review, final score interpretation, cumulative return, drawdown, Sharpe, win rate, and promotion decisions based on both prediction and trading outcomes.
---

# Performance Evaluation

이 스킬은 모델 성능과 거래 성과를 함께 해석할 때 사용한다. 목표는 분류 지표와 손익 지표를 한 표에서 읽고, 운영 반영 여부를 더 일관되게 판단하는 것이다.

## 언제 쓰는가

다음 요청에 이 스킬을 사용한다.

- 성능평가
- precision과 수익률 같이 해석
- 모델 성능과 실전 성과 비교
- MDD, Sharpe, 승률 평가
- FinalScore 해석
- 반영/보류 판단

## 현재 저장소 기준

현재 저장소는 아래 지표들을 부분적으로 사용한다.

- 모델 지표: `MeanPrecision`, `MeanRecall`, `MeanF1`, `LatestProbability`, `FinalScore`
- 실전 지표: 아직 전용 구조 없음

이 스킬은 백테스트 결과가 들어왔을 때 모델 지표와 거래 지표를 통합 해석하는 계층이다.

## 핵심 원칙

1. 모델 지표와 거래 지표를 분리해서 수집하고 함께 해석한다.
2. `FinalScore` 하나만으로 승격하지 않는다.
3. 거래 수가 적은 고수익 결과를 과신하지 않는다.
4. 높은 precision이 낮은 누적수익률을 가릴 수 없고, 높은 수익률이 불안정한 모델 지표를 덮을 수도 없다.

## 기본 워크플로

1. 모델 평가 결과를 수집한다.
2. 백테스트 결과를 수집한다.
3. 공통 키로 결합한다.
   예: `Code`, 전략 설정, 피처 세트, 파라미터 조합
4. 지표 충돌 여부를 확인한다.
5. `반영`, `보류`, `추가 검증` 중 하나로 판정한다.

## 모델 지표

최소한 다음을 본다.

- `MeanPrecision`
- `MeanRecall`
- `MeanF1`
- `LatestProbability`
- `FinalScore`
- `SampleCount`

## 거래 지표

최소한 다음을 본다.

- `TradeCount`
- `WinRate`
- `AvgTradeReturn`
- `CumulativeReturn`
- `MaxDrawdown`
- `Sharpe`

## 판단 규칙

- `MeanPrecision`이 높아도 `CumulativeReturn`이 낮고 `MaxDrawdown`이 크면 보류 가능
- `CumulativeReturn`이 높아도 `TradeCount`가 너무 적으면 보류 가능
- `FinalScore`가 높아도 `WinRate`와 `Sharpe`가 약하면 추가 검증
- 모델 지표와 거래 지표가 둘 다 안정적으로 좋을 때만 강한 승격 후보

## 결과 스키마

통합 평가표에는 최소한 다음이 있어야 한다.

- `Code`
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

## 요청별 응답 방식

### 사용자가 "성능평가해줘"라고 하면

- 모델 지표와 거래 지표를 분리해서 먼저 정리한다.
- 그다음 충돌하는 지표가 있는지 설명한다.
- 마지막에 운영 반영 여부를 명확히 말한다.

### 사용자가 "왜 보류냐"라고 하면

- 어떤 지표가 기준을 만족하지 못했는지 직접 지적한다.

### 사용자가 "무엇을 더 검증해야 하냐"라고 하면

- 피처 문제인지
- 파라미터 문제인지
- 거래 규칙 문제인지
를 분리해서 답한다.

## 출력 스타일

- 기준선 대비 개선 여부를 먼저 말한다.
- 모델 지표와 거래 지표를 나눠 요약한다.
- 최종 판단은 `반영`, `보류`, `추가 검증` 중 하나로 명확히 말한다.
## Final Review Automation

- When the user asks to run, evaluate, validate, or finish review, do not stop at `pending_agent_review`.
- If pipeline outputs and `agent_runtime_manifest.json` already exist, continue through spawned-agent review in the same turn whenever possible.
- Finish these steps without asking again unless execution is impossible:
  - run specialist agent judgments
  - run orchestrator consolidation
  - update the final decision artifact such as `pipeline_decision.json`
- Default behavior for this workflow is: do not ask again, complete final judgment.
- When the user specifies a stock count such as 50, 100, or 200, use that same count for both detail validation and final review unless they explicitly separate the counts.
- In that workflow, show final review outputs first and treat scan output and detail-only output as intermediate artifacts.
