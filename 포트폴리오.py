import FinanceDataReader as fdr
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# [STEP 1] 자료 준비: 데이터 소환하기
# 1. 애플(AAPL), 테슬라(TSLA), 메타(META)의 주가 데이터를 한 번에 가져온다.
stocks = fdr.DataReader(['AAPL', 'TSLA', 'META'], start='2012-01-01')

# 2. 상장일이 서로 달라 비어 있는 데이터(NaN)가 있다면 제거한다.
stocks.dropna(inplace=True)

# 데이터 확인
print(stocks)


# [STEP 2] 성격 파악: 수익률과 리스크(변동성) 계산

# 일간 수익률(daily_ret) 계산
# 하루에 주가가 얼마나 볼키하나? (리스크의 기초)
daily_ret = stocks.pct_change()

# 연간 기대 수익률 계산
# 일간 평균 수익률 × 252일
annual_ret = daily_ret.mean() * 252

# 일간 리스크(공분산) 계산
daily_cov = daily_ret.cov()

# 연간 리스크(공분산) 계산
# 일간 공분산 × 252일
annual_cov = daily_cov * 252

print("연간 기대 수익률:")
print(annual_ret)

print("-" * 30)

print("연간 리스크(공분산):")
print(annual_cov)


# [STEP 3] 닥터 스트레인지의 실험: 10만 번의 몬테카를로 시뮬레이션

# 결과를 저장할 빈 창고(리스트) 만들기
port_ret = []       # 포트폴리오 수익률
port_risk = []      # 포트폴리오 리스크
port_weights = []   # 종목별 비중
port_sharpe = []    # 샤프 지수(가성비)

# 10만 번의 가상 투자 시뮬레이션 시작!
for i in range(100000):

    # 1. 랜덤한 비중 생성(3개의 난수 생성 후 합이 1이 되도록 나눔)
    weights = np.random.random(3)
    weights = weights / np.sum(weights)

    # 2. 해당 비중일 때의 포트폴리오 수익률 계산
    returns = np.dot(weights, annual_ret)

    # 3. 해당 비중일 때의 포트폴리오 리스크 계산(표준편차)
    risk = np.sqrt(np.dot(weights.T, np.dot(annual_cov, weights)))

    # 4. 샤프 지수 계산(무위험 이자율 3% 가정)
    # (수익률 - 3%) / 리스크 = 위험 1단위당 초과 수익
    sharpe = (returns - 0.03) / risk

    # 결과 저장
    port_ret.append(returns)
    port_risk.append(risk)
    port_weights.append(weights)
    port_sharpe.append(sharpe)


# 결과 데이터프레임(표)으로 정리
portfolio = {
    'Return': port_ret,
    'Risk': port_risk,
    'Sharpe': port_sharpe
}

for i, s in enumerate(stocks.columns):
    portfolio[s] = [w[i] for w in port_weights]

df_port = pd.DataFrame(portfolio)

print(df_port)


# [STEP 4] 황금 비율 찾기: 샤프 지수가 가장 높은 곳은?

# 샤프 지수가 가장 높은(최대값) 행을 찾는다.
max_sharpe = df_port.loc[df_port['Sharpe'] == df_port['Sharpe'].max()]['Sharpe'].max()

# 결과 출력
print("가장 효율적인 포트폴리오(황금 비율):")
print(max_sharpe)

# 책 문맥상 여기서는 실제 최적 행 자체도 함께 확인하는 흐름
ymax_sharpe = df_port.loc[df_port['Sharpe'] == df_port['Sharpe'].max()]
print(ymax_sharpe)


# [STEP 5] 시각화: 효율적 투자선 그리기

# 1. 10만 개의 점을 산점도로 그린다.(X축: 리스크, Y축: 수익률)
# 색깔(c)은 샤프 지수에 따라 다르게 표시한다.
df_port.plot.scatter(
    x='Risk',
    y='Return',
    c='Sharpe',
    cmap='viridis',
    edgecolors='k',
    figsize=(10, 7),
    grid=True
)

# 2. 우리가 찾은 ‘최적의 포트폴리오(1등)’를 빨간색 별로 표시한다.
plt.scatter(
    x=ymax_sharpe['Risk'],
    y=ymax_sharpe['Return'],
    c='r',
    marker='*',
    s=300
)

plt.title('Efficient Frontier (Portfolio Optimization)')
plt.xlabel('Risk (Volatility)')
plt.ylabel('Expected Returns')
plt.show()