"""sp500.py - S&P 500 constituent tickers."""

from wiki_scraper import scrape_wikipedia_tickers


def get_sp500_tickers() -> list[str]:
    return scrape_wikipedia_tickers(
        "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", min_rows=400)


if __name__ == "__main__":
    tickers = get_sp500_tickers()
    print(f"S&P 500: {len(tickers)} tickers")
    print(tickers[:10], "...")