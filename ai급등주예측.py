import FinanceDataReader as fdr
import numpy as np
import pandas as pd

from xgboost import XGBClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import precision_score


########################################
# 1. 데이터 불러오기
########################################
df = fdr.DataReader("005930")   # 삼성전자


########################################
# 2. RSI 계산 함수
########################################
def Make_RSI(df, period=14):
    delta = df['Close'].diff(1)

    up = delta.where(delta > 0, 0)
    down = -delta.where(delta < 0, 0)

    au = up.ewm(com=period-1, min_periods=period, adjust=False).mean()
    ad = down.ewm(com=period-1, min_periods=period, adjust=False).mean()

    rs = au / ad
    rsi = 100 - (100 / (1 + rs))

    return rsi


########################################
# 3. Bollinger Bands 계산 함수
########################################
def Make_Bollinger_Bands(df, period=20, std_dev_factor=2):
    df = df.copy()

    df['MA20'] = df['Close'].rolling(window=period).mean()
    std_dev = df['Close'].rolling(window=period).std()

    df['Upper'] = df['MA20'] + (std_dev * std_dev_factor)
    df['Lower'] = df['MA20'] - (std_dev * std_dev_factor)

    return df


########################################
# 4. Disparity(EMA) 계산 함수
########################################
def Make_Disparity_EMA(df, period=20):
    ema = df['Close'].ewm(span=period, adjust=False, min_periods=period).mean()
    disparity = (df['Close'] / ema) * 100
    return disparity


########################################
# 5. 지표 추가
########################################
df['RSI'] = Make_RSI(df, period=14)
df = Make_Bollinger_Bands(df, period=20, std_dev_factor=2)
df['Disparity'] = Make_Disparity_EMA(df, period=20)

# NaN 제거
df = df.dropna().copy()


########################################
# 6. 사용할 feature 선택
########################################
feature_cols = [
    'Open', 'High', 'Low', 'Close', 'Volume',
    'RSI', 'MA20', 'Upper', 'Lower', 'Disparity'
]

df = df[feature_cols].copy()


########################################
# 7. 라벨 생성 함수
########################################
def make_xy_with_window(data_array, window, period, target):
    """
    data_array : numpy array
    window     : 과거 며칠을 입력으로 쓸지
    period     : 미래 며칠 안에 target 도달 여부를 볼지
    target     : 목표 수익률(%)
    """
    X, y = [], []

    for i in range(window, len(data_array) - period):
        # 과거 window일치 데이터를 하나의 벡터로 펼침
        A = data_array[i-window:i].flatten()

        # 현재 종가
        before = data_array[i, 3]   # Close 컬럼 인덱스

        # 미래 period일 동안의 종가
        after = data_array[i+1:i+1+period, 3]

        # 미래 period일 안에 target% 이상 오른 적이 있으면 1
        B = int(any((after - before) / before * 100 >= target))

        X.append(A)
        y.append(B)

    return np.array(X), np.array(y)


########################################
# 8. 설정값
########################################
target = 2      # 목표 수익률 (%)
period = 10     # 미래 평가 기간(일)
window_list = [5, 10, 20, 30]

tscv = TimeSeriesSplit(n_splits=5)

all_results = {}


########################################
# 9. window별 시계열 교차검증
########################################
for window in window_list:
    precision_box = []

    for fold, (train_idx, test_idx) in enumerate(tscv.split(df), start=1):
        train_df = df.iloc[train_idx]
        test_df = df.iloc[test_idx]

        train_array = train_df.values
        test_array = test_df.values

        train_x, train_y = make_xy_with_window(
            data_array=train_array,
            window=window,
            period=period,
            target=target
        )

        test_x, test_y = make_xy_with_window(
            data_array=test_array,
            window=window,
            period=period,
            target=target
        )

        # 예외 처리: 데이터가 너무 적은 경우
        if len(train_x) == 0 or len(test_x) == 0:
            precision_box.append(np.nan)
            continue

        model = XGBClassifier(
            random_state=42,
            n_estimators=100,
            max_depth=4,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric='logloss'
        )

        model.fit(train_x, train_y)
        pred = model.predict(test_x)

        precision = precision_score(test_y, pred, zero_division=0)
        precision_box.append(precision)

    avg_precision = np.nanmean(precision_box)
    all_results[window] = {
        "fold_precision": precision_box,
        "mean_precision": avg_precision
    }


########################################
# 10. 결과 출력
########################################
print("===== Window별 Precision 결과 =====")
for window, info in all_results.items():
    print(f"\n[window = {window}]")
    print("각 fold precision:", info["fold_precision"])
    print("평균 precision:", info["mean_precision"])

best_window = max(all_results, key=lambda w: all_results[w]["mean_precision"])

print("\n===== 최종 결과 =====")
print("최적 window:", best_window)
print("최적 window의 평균 precision:", all_results[best_window]["mean_precision"])


########################################
# 11. 결과 표로 보기(선택)
########################################
result_table = pd.DataFrame({
    "window": list(all_results.keys()),
    "mean_precision": [all_results[w]["mean_precision"] for w in all_results.keys()]
})

print("\n===== 요약표 =====")
print(result_table.sort_values("mean_precision", ascending=False).reset_index(drop=True))