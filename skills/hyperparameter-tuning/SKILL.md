---
name: hyperparameter-tuning
description: Use when designing, running, reviewing, or refining hyperparameter searches for time-series stock prediction models. Applies to XGBoost parameter tuning, window and target search, time-series validation design, model selection, and promotion decisions from experiment results into the main pipeline.
---

# Hyperparameter Tuning

이 스킬은 시계열 주가 예측 모델의 하이퍼파라미터를 조정할 때 사용한다. 목표는 점수 하나를 우연히 높이는 것이 아니라, 시계열 순서를 보존한 상태에서 재현 가능하게 탐색하고, 실제 운영 코드에 반영할 조합만 선별하는 것이다.

## 언제 쓰는가

다음 요청에 이 스킬을 사용한다.

- 하이퍼파라미터 튜닝
- XGBoost 파라미터 조정
- `window`, `period`, `target` 최적화
- 탐색 공간을 줄이거나 재설계
- 최적 조합을 메인 코드에 반영할지 판단
- 현재 결과가 과적합인지 검토
- 튜닝 결과표를 해석

이 저장소에서는 특히 다음 상황에 맞는다.

- `코스피200스캔.py`의 기본 모델 파라미터를 바꿀 때
- `후보 종목 상세검증.py`에서 `window x period x target` 탐색 범위를 조정할 때
- `피처추가실험.py`에서 피처 비교와 모델 튜닝 순서를 분리할 때

## 현재 저장소 기준

현재 코드베이스의 튜닝 대상은 두 층으로 나뉜다.

### 모델 파라미터

- `n_estimators`
- `max_depth`
- `learning_rate`
- `subsample`
- `colsample_bytree`
- `random_state`
- `eval_metric`

### 실험 파라미터

- `window`
- `period`
- `target`
- `n_splits`

현재 저장소는 실험 파라미터 탐색을 더 적극적으로 하고, 모델 파라미터는 거의 고정값에 가깝게 사용한다. 따라서 튜닝 요청이 들어오면 먼저 “실험 파라미터를 다루는지”, “모델 파라미터를 다루는지”, “둘 다 다루는지”를 구분한다.

## 핵심 원칙

1. 모델 파라미터와 실험 파라미터를 구분해서 다룬다.
2. 한 번에 모든 축을 넓게 탐색하지 않는다.
3. 기준선 없이 최적화하지 않는다.
4. 시계열 검증 규칙은 튜닝 전후에 동일하게 유지한다.
5. 최고 점수 1개만 보고 운영 코드에 반영하지 않는다.

## 기본 워크플로

1. 기준선 조합을 확인한다.
2. 평가 지표를 고정한다.
3. 실험 파라미터를 먼저 튜닝한다.
4. 실험 파라미터가 안정되면 모델 파라미터를 튜닝한다.
5. 상위 조합을 같은 검증 규칙으로 다시 비교한다.
6. 결과를 표로 저장한다.
7. 운영 코드 반영 여부를 판단한다.

## 기준선 설정

튜닝은 반드시 기준선에서 시작한다. 기준선은 현재 저장소의 실제 기본값을 따른다.

예시:

```python
WINDOW_LIST = [5, 10, 20, 30]
PERIOD = 10
TARGET = 2.0
N_SPLITS = 5
```

```python
XGBClassifier(
    random_state=42,
    n_estimators=50,
    max_depth=4,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="logloss",
)
```

기준선이 없으면 어떤 조합이 실제 개선인지 판단할 수 없다.

## 탐색 순서

기본 탐색 순서는 다음으로 고정한다.

1. `window`
2. `period`
3. `target`
4. `n_splits`
5. `n_estimators`
6. `max_depth`
7. `learning_rate`
8. `subsample`
9. `colsample_bytree`

이유는 현재 저장소에서 전략 성격이 강한 `window`, `period`, `target`이 결과 구조를 크게 바꾸고, 그 이후에 모델 파라미터를 조정하는 편이 해석이 쉽기 때문이다.

## 탐색 방식

### 실험 파라미터

- 먼저 좁고 해석 가능한 후보군으로 탐색한다.
- 예:
  - `window`: `[5, 10, 20, 30]`
  - `period`: `[5, 10, 15]`
  - `target`: `[2.0, 3.0, 5.0]`
- 지나치게 큰 격자를 한 번에 늘리지 않는다.
- 결과가 애매하면 상위 조합 주변에서만 국소 탐색한다.

### 모델 파라미터

- 기본값 주변의 작은 탐색부터 시작한다.
- 한 번에 많은 차원을 넓히지 않는다.
- 권장 순서:
  - `max_depth`
  - `n_estimators`
  - `learning_rate`
  - `subsample`
  - `colsample_bytree`

### 피처 실험과 병행할 때

- 피처 그룹 비교와 튜닝을 동시에 크게 벌이지 않는다.
- 먼저 피처를 고정하고 튜닝하거나, 먼저 튜닝 기준선을 잡고 피처를 비교한다.
- 현재 저장소에서는 보통 피처 비교를 먼저 끝내고, 상위 피처 세트에만 튜닝을 적용하는 편이 안전하다.

## 검증 규칙

- `TimeSeriesSplit` 같은 시계열 검증을 유지한다.
- 학습/평가 데이터 순서를 절대 섞지 않는다.
- 튜닝 중에는 같은 시작일, 같은 피처 세트, 같은 라벨 생성 규칙을 유지한다.
- 한 조합의 점수가 높더라도 유효 샘플 수가 너무 적으면 신뢰하지 않는다.
- fold 간 변동이 심하면 최고 점수여도 승격을 보류한다.

## 평가 지표 해석

현재 저장소에서는 기본적으로 다음을 함께 본다.

- `MeanPrecision`
- `MeanRecall`
- `MeanF1`
- `LatestProbability`
- `FinalScore`
- `SampleCount` 또는 `Rows`

판단 원칙은 다음과 같다.

- 1차 판단: `MeanPrecision`
- 2차 판단: `FinalScore`
- 보조 판단: `MeanRecall`, `MeanF1`, 표본 수, fold 안정성

`FinalScore`만 높고 `MeanPrecision`이 낮으면 운영 반영을 보류한다.  
`MeanPrecision`만 높고 `LatestProbability`가 지나치게 낮으면 실전 활용성을 다시 본다.  
양성 예측 비율이 지나치게 낮거나 높으면 모델이 한쪽으로 무너졌는지 점검한다.

## 결과표 기대 형식

튜닝 결과에는 최소한 다음이 있어야 한다.

- `BestWindow`
- `BestPeriod`
- `BestTarget`
- `MeanAccuracy`
- `MeanPrecision`
- `MeanRecall`
- `MeanF1`
- `LatestProbability`
- `FinalScore`
- `SampleCount`
- `Status`

모델 파라미터 탐색이 포함되면 다음도 추가한다.

- `NEstimators`
- `MaxDepth`
- `LearningRate`
- `Subsample`
- `ColsampleBytree`

## 운영 코드 반영 규칙

- 실험에서 1회 최고 점수를 낸 조합을 바로 운영 코드에 넣지 않는다.
- 같은 검증 규칙으로 재실행했을 때 상위권이 유지되는지 먼저 본다.
- 피처 구성이 바뀌면 이전 튜닝 결과는 그대로 재사용하지 않는다.
- 운영 경로 반영은 실험 경로에서 검증이 끝난 뒤에만 한다.

현재 저장소에서는 다음 순서를 따른다.

1. `후보 종목 상세검증.py` 또는 별도 실험 스크립트에서 검증
2. 결과표 해석
3. 상위 조합 재확인
4. `코스피200스캔.py` 등 운영 스크립트에 승격

## 요청별 응답 방식

### 사용자가 "튜닝해줘"라고 하면

- 지금 바꾸려는 대상이 모델 파라미터인지 실험 파라미터인지 먼저 분류한다.
- 기준선, 탐색 공간, 평가 지표, 승격 기준을 함께 제시한다.

### 사용자가 "최적값 뭐야"라고 하면

- 최고 점수 하나만 답하지 않는다.
- 기준선 대비 얼마나 개선됐는지와 재현 가능성을 함께 설명한다.

### 사용자가 "메인 코드에 넣자"라고 하면

- 검증 경로에서 충분히 비교됐는지 먼저 확인한다.
- 필요하면 보류 사유를 명확히 말한다.

### 사용자가 "탐색 공간 넓혀"라고 하면

- 무작정 넓히지 않는다.
- 현재 상위 조합 주변을 우선적으로 확장하는 방식을 제안한다.

## 출력 스타일

- 먼저 현재 기준선이 무엇인지 말한다.
- 어떤 축을 튜닝하는지 분리해서 말한다.
- 결과는 상위 조합만 요약하되, 기준선 대비 개선 여부를 꼭 넣는다.
- 최종 판단은 `반영`, `보류`, `추가 검증` 중 하나로 명확히 말한다.
