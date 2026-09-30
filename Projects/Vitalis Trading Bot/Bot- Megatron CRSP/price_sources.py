"""
price_sources.py
Current prices without a broker API. Tries, in order:
  1. Alpaca market data  (free account, real-time IEX feed, up to 100 symbols per call)
  2. Finnhub             (free key, real-time IEX quotes, ~60 calls/minute, 1 symbol per call)
  3. nothing             -> the screener falls back to yfinance on its own

Keys are read from environment variables so they never end up in your repo:
    Mac/Linux:  export ALPACA_KEY_ID=...  ALPACA_SECRET=...  FINNHUB_KEY=...
    Windows:    setx ALPACA_KEY_ID "..."   (then open a new terminal)
You only need ONE of the two services.
"""

import os
import time

import requests


def _alpaca(tickers, key, secret):
    prices = {}
    headers = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}
    syms = {t.replace("-", "."): t for t in tickers}           # BRK-B -> BRK.B
    names = list(syms)
    for i in range(0, len(names), 100):
        r = requests.get("https://data.alpaca.markets/v2/stocks/snapshots",
                         params={"symbols": ",".join(names[i:i + 100]), "feed": "iex"},
                         headers=headers, timeout=20)
        r.raise_for_status()
        for sym, snap in r.json().items():
            trade = (snap or {}).get("latestTrade") or {}
            if trade.get("p"):
                prices[syms[sym]] = float(trade["p"])
    return prices


def _finnhub(tickers, key):
    prices = {}
    for t in tickers:
        r = requests.get("https://finnhub.io/api/v1/quote",
                         params={"symbol": t.replace("-", "."), "token": key}, timeout=15)
        if r.status_code == 429:                  # rate limited: wait and retry once
            time.sleep(10)
            r = requests.get("https://finnhub.io/api/v1/quote",
                             params={"symbol": t.replace("-", "."), "token": key}, timeout=15)
        if r.ok and r.json().get("c"):
            prices[t] = float(r.json()["c"])
        time.sleep(1.05)                          # stay under 60 calls/minute
    return prices


def live_prices(tickers):
    """Returns {ticker: price} from the first configured source, or {} if none."""
    if os.getenv("ALPACA_KEY_ID") and os.getenv("ALPACA_SECRET"):
        p = _alpaca(tickers, os.environ["ALPACA_KEY_ID"], os.environ["ALPACA_SECRET"])
        print(f"Alpaca: {len(p)}/{len(tickers)} prices")
        return p
    if os.getenv("FINNHUB_KEY"):
        print(f"Finnhub: fetching {len(tickers)} quotes (~{len(tickers) // 57 + 1} min)")
        p = _finnhub(tickers, os.environ["FINNHUB_KEY"])
        print(f"Finnhub: {len(p)}/{len(tickers)} prices")
        return p
    print("No ALPACA or FINNHUB keys set: using yfinance prices")
    return {}


if __name__ == "__main__":
    print(live_prices(["AAPL", "BKNG", "BRK-B", "MSFT"]))
