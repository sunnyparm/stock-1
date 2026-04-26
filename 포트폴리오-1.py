import FinanceDataReader as fdr
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


ETF_INFO = {
    "396500": "TIGER 은행고배당플러스TOP10",
    "476080": "TIGER 미국나스닥100타겟데일리커버드콜",
    "458730": "TIGER 미국배당다우존스타겟데일리커버드콜",
    "441680": "SOL 국제금커버드콜액티브",
    "251340": "PLUS 고배당주채권혼합",
}

START_DATE = "2023-01-01"
RISK_FREE_RATE = 0.03
SIMULATION_COUNT = 100000


def load_close_prices(symbols, start):
    close_frames = []

    for symbol in symbols:
        df = fdr.DataReader(symbol, start=start)[["Close"]].copy()
        df.columns = [symbol]
        close_frames.append(df)

    prices = pd.concat(close_frames, axis=1).dropna()
    return prices


def simulate_portfolios(annual_ret, annual_cov, symbols, simulation_count):
    port_ret = []
    port_risk = []
    port_weights = []
    port_sharpe = []

    for _ in range(simulation_count):
        weights = np.random.random(len(symbols))
        weights = weights / np.sum(weights)

        returns = np.dot(weights, annual_ret)
        risk = np.sqrt(np.dot(weights.T, np.dot(annual_cov, weights)))
        sharpe = (returns - RISK_FREE_RATE) / risk

        port_ret.append(returns)
        port_risk.append(risk)
        port_weights.append(weights)
        port_sharpe.append(sharpe)

    portfolio = {
        "Return": port_ret,
        "Risk": port_risk,
        "Sharpe": port_sharpe,
    }

    for i, symbol in enumerate(symbols):
        portfolio[symbol] = [w[i] for w in port_weights]

    return pd.DataFrame(portfolio)


def main():
    symbols = list(ETF_INFO.keys())
    prices = load_close_prices(symbols, START_DATE)

    print("종가 데이터:")
    print(prices.tail())

    daily_ret = prices.pct_change().dropna()
    annual_ret = daily_ret.mean() * 252
    annual_cov = daily_ret.cov() * 252

    print("\n연간 기대수익률:")
    print(annual_ret)

    print("\n연간 공분산 행렬:")
    print(annual_cov)

    df_port = simulate_portfolios(
        annual_ret=annual_ret,
        annual_cov=annual_cov,
        symbols=symbols,
        simulation_count=SIMULATION_COUNT,
    )

    best_idx = df_port["Sharpe"].idxmax()
    best_portfolio = df_port.loc[best_idx]

    print("\n최대 샤프지수:")
    print(f"{best_portfolio['Sharpe']:.4f}")

    print("\n최적 포트폴리오 정보:")
    print(f"기대수익률: {best_portfolio['Return']:.4f}")
    print(f"위험(변동성): {best_portfolio['Risk']:.4f}")

    print("\n최적 포트폴리오 비중:")
    for symbol in symbols:
        name = ETF_INFO[symbol]
        print(f"{name} ({symbol}): {best_portfolio[symbol]:.4%}")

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
        x=best_portfolio["Risk"],
        y=best_portfolio["Return"],
        c="r",
        marker="*",
        s=300,
    )

    plt.title("ETF Portfolio Optimization")
    plt.xlabel("Risk (Volatility)")
    plt.ylabel("Expected Returns")
    plt.show()


if __name__ == "__main__":
    main()
