"""
wiki_scraper.py
=================

Shared helper for pulling a list of tickers off a Wikipedia page.
Used by sp500.py, nasdaq100.py, and dow.py - each of those files is
thin on purpose, all the actual scraping logic lives here ONCE, so a
fix here fixes it everywhere instead of needing to be copy-pasted into
three places and inevitably drifting out of sync.
"""

import io
import pandas as pd
import requests


def scrape_wikipedia_tickers(url: str, min_rows: int) -> list[str]:
    """Fetch a Wikipedia page and return tickers from whichever table
    has a 'Symbol' or 'Ticker' column with at least min_rows rows.

    Two defensive choices here:
    1. A User-Agent header - Wikipedia returns HTTP 403 to requests
       with no header at all (what pandas sends by default).
    2. Searching every table for a plausible column, instead of
       assuming tables[0] is the right one - table order and column
       names vary page to page and can change without notice.
    """
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    resp = requests.get(url, headers=headers, timeout=15)
    resp.raise_for_status()
    tables = pd.read_html(io.StringIO(resp.text))

    for t in tables:
        for col in t.columns:
            if str(col).strip().lower() in ("symbol", "ticker") and len(t) >= min_rows:
                return sorted(t[col].astype(str).str.replace(".", "-", regex=False).tolist())

    raise ValueError(f"no Symbol/Ticker column with >= {min_rows} rows found at {url}")