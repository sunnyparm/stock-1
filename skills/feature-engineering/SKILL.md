---
name: feature-engineering
description: Use when designing, adding, reviewing, or validating time-series features for stock prediction models. Applies to technical indicators, derived OHLCV features, leakage checks, feature-group experiments, and promotion decisions from experiment code into the main trading pipeline.
---

# Feature Engineering

이 스킬은 시계열 예측에서 특징 생성과 검증을 함께 다룰 때 사용한다. 목표는 피처를 많이 넣는 것이 아니라, 누수 없이 계산하고, 비교 가능하게 평가하고, 메인 파이프라인 반영 여부를 명확히 판단하는 것이다.

## 언제 쓰는가

다음 요청에 이 스킬을 사용한다.

- 특징 생성
- 피처 엔지니어링
- 기술지표 추가
- 파생변수 추가
- 어떤 피처를 메인 코드에 반영할지 비교
- `build_features()` 또는 `build_feature_pool()` 수정
- 전체 피처를 다 넣어도 되는지 검토

이 저장소에서는 특히 다음 상황에 맞는다.

- 운영 스캔 코드의 기본 피처 구성을 바꿀 때
- 실험 스크립트에서 추가 피처 그룹을 비교할 때
- `BASE_FEATURES + 추가 그룹 1개` 방식으로 ablation 실험을 수행할 때

## 현재 저장소 기준

현재 코드베이스는 두 경로로 나뉜다.

- 운영 경로: `코스피200스캔.py`, `후보 종목 상세검증.py`
- 실험 경로: `피처추가실험.py`

운영 경로는 전체 확장 피처를 쓰지 않고, 기본 OHLCV와 일부 기술지표만 사용한다.

```python
["Open", "High", "Low", "Close", "Volume", "RSI", "MA20", "Upper", "Lower", "Disparity"]
```

실험 경로는 다음 기준 피처를 고정하고:

```python
BASE_FEATURES = ["Open", "High", "Low", "Close", "Volume"]
```

추가 피처 그룹을 한 번에 하나씩 붙여 비교한다. 비교 전용 상세 규칙이 더 필요하면 `skills/feature-group-benchmark/SKILL.md`를 함께 본다.

## 핵심 원칙

1. 피처 생성과 피처 선택을 분리한다.
2. 같은 원본 데이터에서 후보 피처를 한 번 계산하고, 실험마다 필요한 컬럼만 선택한다.
3. 미래 데이터는 어떤 형태로도 피처 계산에 섞지 않는다.
4. 시계열 검증은 순서를 보존한다.
5. 운영 코드 반영 전에는 반드시 `base` 대비 비교 결과가 있어야 한다.

## 기본 워크플로

1. 원본 입력을 확인한다.
   일반적으로 OHLCV 컬럼과 날짜 인덱스를 사용한다.
2. 기준 피처를 고정한다.
   이 저장소에서는 기본적으로 `Open, High, Low, Close, Volume`을 사용한다.
3. 후보 피처를 계산한다.
   `build_feature_pool(raw_df)` 같은 함수에 모은다.
4. 피처 그룹을 정의한다.
   예: `rsi`, `macd`, `bollinger`, `adx`
5. 실험 단위 입력을 만든다.
   `BASE_FEATURES`
   `BASE_FEATURES + one feature group`
6. 라벨 생성 로직과 피처 시점을 검토한다.
7. `TimeSeriesSplit` 같은 시계열 검증으로 비교한다.
8. 결과를 표로 저장하고 `base` 대비 개선 여부를 판정한다.
9. 반복적으로 개선되는 그룹만 운영 경로로 승격한다.

## 특징 생성 규칙

### 기본 규칙

- 파생 피처는 원본 컬럼만으로 현재 시점까지 계산 가능해야 한다.
- `rolling`, `ewm`, `pct_change`, `shift`는 시점 의미를 먼저 확인하고 쓴다.
- 피처 함수는 가능하면 계산만 담당하고, 선택/평가는 별도 단계로 분리한다.

### 현재 저장소에서 이미 쓰는 후보들

- `RSI14`
- `EMA20`
- `SMA5`, `SMA20`, `SMA60`
- `BBMid`, `BBUpper`, `BBLower`, `BBWidth`
- `ATR14`
- `CCI20`
- `PlusDI14`, `MinusDI14`, `ADX14`
- `StochK14`, `StochD3`
- `Momentum10`
- `Gap`
- `LogReturn`
- `RollingCorr20`

### 구현 패턴

권장 구조는 다음과 같다.

```python
def build_feature_pool(raw_df, benchmark_close=None):
    df = raw_df.copy()
    # feature calculation only
    return df, feature_groups
```

여기서 `feature_groups`는 피처 생성 함수가 아니라 실험 단위 정의다.

```python
feature_groups = {
    "base": [],
    "rsi": ["RSI14"],
    "macd": ["MACD", "MACDSignal", "MACDHist"],
}
```

## 누수 방지 규칙

- 피처 계산에 미래 종가, 미래 고가, 미래 저가를 직접 쓰지 않는다.
- 라벨이 미래 수익률을 보더라도, 피처는 현재 시점까지의 값만 써야 한다.
- `shift(-1)` 같은 미래 참조는 라벨 생성 외에는 피한다.
- `dropna()`는 가능하면 최종 선택 컬럼 이후에 적용한다.
  너무 이르게 적용하면 그룹별 표본 수 비교가 왜곡될 수 있다.
- 벤치마크 상관계수 같은 외부 시계열 피처는 날짜 정렬과 인덱스 정합을 먼저 확인한다.

## 비교 실험 규칙

전체 확장 피처를 한 번에 넣는 것은 기본값이 아니다. 기본 비교 방식은:

- `base`
- `base + group1`
- `base + group2`
- `base + group3`

실험 조건은 고정한다.

- 시작일
- `window`
- `period`
- `target`
- `n_splits`
- 모델 하이퍼파라미터

결과표에는 최소한 다음이 있어야 한다.

- `FeatureGroup`
- `AddedColumns`
- `FeatureCount`
- `BestWindow`
- `MeanAccuracy`
- `MeanPrecision`
- `MeanRecall`
- `MeanF1`
- `LatestProbability`
- `FinalScore`
- `Rows`
- `Status`

주요 판단 기준은 저장소가 실제로 최적화하는 메트릭을 따른다. 현재 저장소에서는 기본적으로 `precision`과 `FinalScore`를 함께 본다.

## 운영 코드 반영 규칙

- 실험 코드에서 효과가 확인된 그룹만 운영 코드에 반영한다.
- 운영 코드와 실험 코드는 바로 섞지 않는다.
- 먼저 `피처추가실험.py` 같은 실험 스크립트에서 검증하고, 그 다음 `코스피200스캔.py` 또는 `후보 종목 상세검증.py`로 옮긴다.
- 운영 경로에서는 지나치게 많은 피처를 한 번에 넣지 않는다. 해석 불가와 과적합 가능성을 먼저 점검한다.

## 요청별 응답 방식

### 사용자가 "새 피처 추가"를 요청하면

- 어디에 넣을지 먼저 식별한다.
  운영 경로인지, 실험 경로인지 구분한다.
- 계산 함수, 그룹 정의, 실험 반영 위치를 함께 제안한다.
- 누수 가능성과 결측 처리 시점을 함께 점검한다.

### 사용자가 "전체 피처 다 넣자"를 요청하면

- 기본적으로 바로 동의하지 않는다.
- 먼저 `base` 대비 그룹별 비교 실험을 제안한다.
- 사용자가 명시적으로 원할 때만 전체 동시투입 실험을 별도 경로로 설계한다.

### 사용자가 "현재 코드가 뭘 쓰는지"를 묻는다면

- 운영 경로와 실험 경로를 분리해서 설명한다.
- 현재 운영 코드가 전체 확장 피처를 쓰는지 여부를 먼저 명확히 답한다.

## 출력 스타일

- 어떤 피처가 실제 사용 중인지 먼저 말한다.
- 새 피처가 어디에 추가되는지 경로를 분명히 말한다.
- 실험 결과는 `base`를 첫 줄에 두고 그룹별 비교로 보여준다.
- 메인 반영 여부는 `반영`, `보류`, `제외`처럼 명확히 판단한다.
