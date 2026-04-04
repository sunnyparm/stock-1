import FinanceDataReader as fdr
import matplotlib.pyplot as plt
from matplotlib import font_manager, rcParams
import pandas as pd
import seaborn as sns


TICKERS = [
    "005930",  # Samsung Electronics
    "000660",  # SK Hynix
    "035420",  # Naver
    "005380",  # Hyundai Motor
    "051910",  # LG Chem
    "035720",  # Kakao
]
TICKER_NAME_FALLBACK = {
    "005930": "삼성전자",
    "000660": "SK하이닉스",
    "035420": "NAVER",
    "005380": "현대차",
    "051910": "LG화학",
    "035720": "카카오",
}
START_DATE = "2023-01-01"
TOP_N = 5
SHOW_HEATMAP = True


def configure_plot_font():
    preferred_fonts = ["Malgun Gothic", "AppleGothic", "NanumGothic"]
    available_fonts = {font.name for font in font_manager.fontManager.ttflist}

    for font_name in preferred_fonts:
        if font_name in available_fonts:
            rcParams["font.family"] = font_name
            rcParams["axes.unicode_minus"] = False
            return


def get_ticker_name_map(tickers):
    ticker_name_map = {
        ticker: TICKER_NAME_FALLBACK.get(ticker, ticker)
        for ticker in tickers
    }
    missing_tickers = [ticker for ticker in tickers if ticker not in TICKER_NAME_FALLBACK]

    if not missing_tickers:
        return ticker_name_map

    try:
        krx_listing = fdr.StockListing("KRX")
    except Exception as exc:
        print(f"[warn] failed to load KRX listing, using fallback names: {exc}")
        return ticker_name_map

    if "Code" not in krx_listing.columns or "Name" not in krx_listing.columns:
        return ticker_name_map

    filtered = krx_listing[krx_listing["Code"].isin(missing_tickers)][["Code", "Name"]]

    for row in filtered.itertuples(index=False):
        ticker_name_map[row.Code] = row.Name

    return ticker_name_map


def format_ticker_label(ticker, ticker_name_map):
    return f"{ticker}({ticker_name_map.get(ticker, ticker)})"


def fetch_close_prices(tickers, start_date):
    price_frames = []

    for ticker in tickers:
        try:
            df = fdr.DataReader(ticker, start=start_date)
        except Exception as exc:
            print(f"[skip] {ticker}: {exc}")
            continue

        if df.empty or "Close" not in df.columns:
            print(f"[skip] {ticker}: close price not available")
            continue

        close_series = df["Close"].rename(ticker)
        price_frames.append(close_series)

    if not price_frames:
        raise ValueError("No price data was loaded.")

    prices = pd.concat(price_frames, axis=1).dropna(how="all")
    prices = prices.dropna(axis=1, how="all")

    if prices.shape[1] < 2:
        raise ValueError("At least two tickers with valid data are required.")

    return prices


def make_correlation_pairs(corr_matrix, ticker_name_map):
    pair_rows = []
    columns = list(corr_matrix.columns)

    for i in range(len(columns)):
        for j in range(i + 1, len(columns)):
            left = columns[i]
            right = columns[j]
            corr_value = corr_matrix.loc[left, right]

            pair_rows.append(
                {
                    "ticker_a": left,
                    "name_a": ticker_name_map.get(left, left),
                    "ticker_b": right,
                    "name_b": ticker_name_map.get(right, right),
                    "correlation": corr_value,
                    "abs_correlation": abs(corr_value),
                }
            )

    pair_df = pd.DataFrame(pair_rows)

    if pair_df.empty:
        raise ValueError("No ticker pairs were created.")

    return pair_df


def show_heatmap(corr_matrix):
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        corr_matrix,
        annot=True,
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        fmt=".2f",
        linewidths=0.5,
    )
    plt.title("Stock Return Correlation Heatmap")
    plt.tight_layout()
    plt.show()


def main():
    configure_plot_font()
    ticker_name_map = get_ticker_name_map(TICKERS)
    prices = fetch_close_prices(TICKERS, START_DATE)
    daily_returns = prices.pct_change().dropna()
    corr_matrix = daily_returns.corr()
    pair_df = make_correlation_pairs(corr_matrix, ticker_name_map)
    display_labels = {
        ticker: format_ticker_label(ticker, ticker_name_map)
        for ticker in corr_matrix.columns
    }
    prices_display = prices.rename(columns=display_labels)
    corr_display = corr_matrix.rename(index=display_labels, columns=display_labels)

    highest_pairs = pair_df.sort_values(
        by="correlation", ascending=False
    ).head(TOP_N)
    lowest_pairs = pair_df.sort_values(
        by="correlation", ascending=True
    ).head(TOP_N)

    print("=== Close Prices ===")
    print(prices_display.tail())
    print()

    print("=== Daily Return Correlation Matrix ===")
    print(corr_display.round(4))
    print()

    print(f"=== Top {TOP_N} Highest Correlation Pairs ===")
    print(
        highest_pairs[["ticker_a", "name_a", "ticker_b", "name_b", "correlation"]]
        .to_string(index=False)
    )
    print()

    print(f"=== Top {TOP_N} Lowest Correlation Pairs ===")
    print(
        lowest_pairs[["ticker_a", "name_a", "ticker_b", "name_b", "correlation"]]
        .to_string(index=False)
    )
    print()

    if SHOW_HEATMAP:
        show_heatmap(corr_display)


if __name__ == "__main__":
    main()
