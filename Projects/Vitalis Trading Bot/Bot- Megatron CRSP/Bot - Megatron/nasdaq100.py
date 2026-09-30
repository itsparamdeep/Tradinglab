"""nasdaq100.py - Nasdaq-100 constituent tickers."""

from wiki_scraper import scrape_wikipedia_tickers


def get_nasdaq100_tickers() -> list[str]:
    return scrape_wikipedia_tickers(
        "https://en.wikipedia.org/wiki/List_of_NASDAQ-100_companies", min_rows=90)


if __name__ == "__main__":
    tickers = get_nasdaq100_tickers()
    print(f"Nasdaq-100: {len(tickers)} tickers")
    print(tickers[:10], "...")