"""
megatron_universe.py - which companies Megatron watches, and their sectors.

Tickers: S&P 500 + Nasdaq-100 + Dow, deduplicated (same as Roger Watcher).
Sectors: the S&P 500 Wikipedia table already carries a GICS Sector
column, so sector comes free. Nasdaq-100/Dow names outside the S&P 500
(a small handful, mostly foreign-listed Nasdaq names) get "Unknown".

KNOWN LIMITATION - SURVIVORSHIP BIAS
This is TODAY'S membership. A 10-year backfill built on it silently
leaves out every company that went bankrupt, got acquired, or was
dropped from the index since then - and those are disproportionately
the losers. That flatters any historical result. It's fixable later
(the S&P 500 Wikipedia page has a historical changes table), and
megatron.py's status command reminds you it's there until it is.
"""

import io

import pandas as pd
import requests

from nasdaq100 import get_nasdaq100_tickers
from dow import get_dow_tickers

SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}


def get_sp500_with_sectors() -> dict[str, str]:
    """{ticker: GICS sector}, searching every table for one that has
    both columns, same check-don't-assume approach as wiki_scraper."""
    resp = requests.get(SP500_URL, headers=HEADERS, timeout=15)
    resp.raise_for_status()
    for t in pd.read_html(io.StringIO(resp.text)):
        cols = {str(c).strip().lower(): c for c in t.columns}
        if "symbol" in cols and "gics sector" in cols and len(t) >= 400:
            tickers = t[cols["symbol"]].astype(str).str.replace(".", "-", regex=False)
            return dict(zip(tickers, t[cols["gics sector"]].astype(str)))
    raise ValueError("no S&P 500 table with Symbol and GICS Sector columns found")


def build_universe() -> pd.DataFrame:
    """One row per unique ticker: ticker, sector."""
    sectors = get_sp500_with_sectors()
    all_tickers = set(sectors) | set(get_nasdaq100_tickers()) | set(get_dow_tickers())
    return pd.DataFrame({
        "ticker": sorted(all_tickers),
        "sector": [sectors.get(t, "Unknown") for t in sorted(all_tickers)],
    })
