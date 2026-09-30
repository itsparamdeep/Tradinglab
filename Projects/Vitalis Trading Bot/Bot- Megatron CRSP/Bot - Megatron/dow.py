"""dow.py - Dow Jones Industrial Average constituent tickers."""

from wiki_scraper import scrape_wikipedia_tickers


def get_dow_tickers() -> list[str]:
    return scrape_wikipedia_tickers(
        "https://en.wikipedia.org/wiki/List_of_Dow_Jones_Industrial_Average_companies", min_rows=25)



if __name__ == "__main__":
    tickers = get_dow_tickers()
    print(f"Dow: {len(tickers)} tickers")
    print(tickers)