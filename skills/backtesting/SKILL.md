---
name: backtesting
description: Use when converting stock-model prediction signals into trading-rule simulations. Applies to entry and exit logic, holding-period tests, target and stop rules, trade logs, and signal-level backtests for single-stock predictions.
---

# Backtesting

이 스킬은 예측 모델이 만든 종목별 신호를 실제 매매 규칙으로 바꿔 검증할 때 사용한다. 목표는 분류 점수만 보는 것이 아니라, 신호가 실제로 어떤 손익 구조를 만드는지 확인하는 것이다.

## 언제 쓰는가

다음 요청에 이 스킬을 사용한다.

- 백테스트
- 매수/청산 시뮬레이션
- 예측 신호를 수익률로 검증
- 목표수익률/손절 규칙 테스트
- 보유기간별 성과 비교
- 종목별 거래 로그 생성

## 현재 저장소 기준

현재 저장소에는 분류 지표 평가 코드는 있지만, 예측 신호를 거래 규칙으로 연결하는 전용 백테스트 구조는 없다.

- `코스피200스캔.py`는 후보 점수 산출
- `후보 종목 상세검증.py`는 `precision/recall/f1` 중심 검증
- `포트폴리오-1.py`는 ETF 포트폴리오 시뮬레이션 예제이며, 현재 급등주 예측 파이프라인의 백테스트는 아니다

따라서 이 스킬은 “예측 결과를 실제 종목별 매매 규칙으로 바꾸는 계층”을 담당한다.

## 기본 단위

1차 기본 단위는 종목별 신호 백테스트다.

- 한 종목
- 한 진입 신호
- 한 보유 규칙
- 한 청산 규칙

포트폴리오 리밸런싱 백테스트는 기본 범위에 포함하지 않는다.

## 핵심 원칙

1. 백테스트는 예측 지표와 분리된 거래 검증 단계다.
2. 진입과 청산 규칙을 먼저 명시한다.
3. 미래 정보를 신호 생성 단계에 섞지 않는다.
4. 거래 성과는 개별 거래 로그까지 추적 가능해야 한다.
5. 높은 분류 점수가 곧 좋은 거래 성과라는 가정을 두지 않는다.

## 기본 워크플로

1. 신호 소스를 확인한다.
   예: `Code`, `SignalDate`, `LatestProbability`, `FinalScore`
2. 가격 시계열을 정렬한다.
3. 진입 규칙을 고정한다.
   예: 신호 발생 다음 거래일 시가 진입
4. 청산 규칙을 고정한다.
   예: 목표수익률 도달, 손절 도달, 최대 보유일 만료
5. 거래 로그를 생성한다.
6. 종목별 요약 성과를 계산한다.
7. 결과를 성능평가 스킬이 해석할 수 있는 형식으로 저장한다.

## 거래 규칙 설계

최소한 다음 항목을 명시한다.

- `EntryRule`
- `ExitRule`
- `MaxHoldingDays`
- `TargetReturn`
- `StopLoss`
- `AllowReentry`
- `OverlapPositionPolicy`

기본값을 정하지 못하면 임의로 거래 성과를 비교하지 않는다.

## 결과 스키마

거래 로그에는 최소한 다음이 있어야 한다.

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

요약 결과에는 최소한 다음이 있어야 한다.

- `Code`
- `TradeCount`
- `WinRate`
- `AvgTradeReturn`
- `CumulativeReturn`
- `MaxDrawdown`
- `Sharpe`
- `Status`

## 요청별 응답 방식

### 사용자가 "백테스트해줘"라고 하면

- 신호가 어디서 나오는지 먼저 확인한다.
- 진입/청산 규칙이 없으면 규칙부터 정의한다.
- 결과는 거래 로그와 요약 성과를 함께 제시한다.

### 사용자가 "수익률이 좋은지 봐줘"라고 하면

- 단순 누적수익률만 보지 않는다.
- `WinRate`, `MaxDrawdown`, `Sharpe`, 거래 수를 함께 본다.

### 사용자가 "정확도는 높은데 왜 돈을 못 버냐"라고 하면

- 성능평가 스킬과 연결해서 모델 지표와 거래 성과를 분리 해석한다.

## 출력 스타일

- 먼저 어떤 신호를 어떤 규칙으로 백테스트했는지 말한다.
- 그다음 거래 로그 요약을 보여준다.
- 마지막에 거래 성과가 해석 가능한 수준인지 판단한다.
