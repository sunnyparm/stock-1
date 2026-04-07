import FinanceDataReader as fdr
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# [STEP 1] Load price data
stocks = fdr.DataReader(["AAPL", "TSLA", "META"], start="2012-01-01")
stocks.dropna(inplace=True)

print(stocks)


# [STEP 2] Calculate annualized return and risk inputs
daily_ret = stocks.pct_change()
annual_ret = daily_ret.mean() * 252
daily_cov = daily_ret.cov()
annual_cov = daily_cov * 252

print("Annual expected returns:")
print(annual_ret)

print("-" * 30)

print("Annual covariance matrix:")
print(annual_cov)


# [STEP 3] Monte Carlo simulation
port_ret = []
port_risk = []
port_weights = []
port_sharpe = []

for i in range(100000):
    weights = np.random.random(3)
    weights = weights / np.sum(weights)

    returns = np.dot(weights, annual_ret)
    risk = np.sqrt(np.dot(weights.T, np.dot(annual_cov, weights)))
    sharpe = (returns - 0.03) / risk

    port_ret.append(returns)
    port_risk.append(risk)
    port_weights.append(weights)
    port_sharpe.append(sharpe)


portfolio = {
    "Return": port_ret,
    "Risk": port_risk,
    "Sharpe": port_sharpe,
}

for i, s in enumerate(stocks.columns):
    portfolio[s] = [w[i] for w in port_weights]

df_port = pd.DataFrame(portfolio)

print(df_port)


# [STEP 4] Select the portfolio with the highest Sharpe ratio
best_idx = df_port["Sharpe"].idxmax()
ymax_sharpe = df_port.loc[best_idx]
max_sharpe = ymax_sharpe["Sharpe"]

print("Max Sharpe ratio:")
print(max_sharpe)

print("Best portfolio:")
print(f"Expected return: {ymax_sharpe['Return']:.4f}")
print(f"Risk (volatility): {ymax_sharpe['Risk']:.4f}")
print(f"AAPL weight: {ymax_sharpe['AAPL']:.4f}")
print(f"TSLA weight: {ymax_sharpe['TSLA']:.4f}")
print(f"META weight: {ymax_sharpe['META']:.4f}")


# [STEP 5] Plot efficient frontier
df_port.plot.scatter(
    x="Risk",
    y="Return",
    c="Sharpe",
    cmap="viridis",
    edgecolors="k",
    figsize=(10, 7),
    grid=True,
)

plt.scatter(
    x=ymax_sharpe["Risk"],
    y=ymax_sharpe["Return"],
    c="r",
    marker="*",
    s=300,
)

plt.title("Efficient Frontier (Portfolio Optimization)")
plt.xlabel("Risk (Volatility)")
plt.ylabel("Expected Returns")
plt.show()
