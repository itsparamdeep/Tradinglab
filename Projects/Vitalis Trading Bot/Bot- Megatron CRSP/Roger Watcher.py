"""
Roger Watcher (v1)
====================

Thought process: a fundamentally different job from everything above, not a backtester, a live "what's happening right now" scanner.
Built stateless first on purpose, prove the simplest version works before adding memory, then given real logging, CSV, then Excel with one sheet per run,
once printing to a terminal and losing the output stopped being good enough.
Aim: surface unusual moves across a genuinely broad watchlist, the full S&P 500, Nasdaq-100, and Dow deduplicated,
plus FX majors and crypto, without checking hundreds of tickers by hand.
"""

import os
from datetime import datetime

import pandas as pd
import yfinance as yf
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter

from sp500 import get_sp500_tickers
from nasdaq100 import get_nasdaq100_tickers
from dow import get_dow_tickers

# The scraping logic itself now lives in wiki_scraper.py, used by
# sp500.py / nasdaq100.py / dow.py, each imported above. Roger no
# longer has its own copy - one shared implementation, three thin
# call sites, same as those files were built to do.

# The 7 USD major pairs - a fixed, well-known set. Unlike an index, there's
# no list to scan for; this IS the whole list, by definition.
FX_MAJORS = ["EURUSD=X", "GBPUSD=X", "USDJPY=X", "USDCHF=X", "AUDUSD=X", "USDCAD=X", "NZDUSD=X"]

# Raw string (the r prefix) matters here, not a style choice: this path
# contains \U (in \Users), and \U starts a Unicode escape sequence in a
# normal Python string. Written without the r, this line would crash
# with a SyntaxError before the script even runs. r"..." tells Python
# to treat every backslash literally, exactly as typed.
#
# .xlsx, not .csv - a plain CSV has no concept of separate sheets at
# all, that's a real Excel workbook feature. This is a NEW, separate
# file from the old "Roger Watcher Work Output.csv" - that one keeps
# whatever was already logged to it, untouched; this one starts fresh.
LOG_FILE = r"C:\Users\param\OneDrive\Desktop\Paramspace\Paramspace\Projects\Vitalis Trading Bot\Bot- Roger Range reversal\Roger Watcher Work Output.xlsx"


def build_watchlist() -> dict:
    """Combines S&P 500 + Nasdaq-100 + Dow into ONE deduplicated stock
    list. The set() here is not a style choice - AAPL and MSFT sit in
    all three indices, and without deduplicating first, a ticker
    appearing twice would silently overwrite its own entry later in
    ticker_to_class (dict keys can't repeat, so the second one wins
    with no error or warning). Dedupe before that point, not after.
    """
    stocks = set(get_sp500_tickers()) | set(get_nasdaq100_tickers()) | set(get_dow_tickers())
    return {
        "stock": sorted(stocks),
        "fx": FX_MAJORS,
        "crypto": ["BTC-USD", "ETH-USD"],
    }


WATCHLIST = None  # built at runtime by build_watchlist() - see __main__
MOVE_THRESHOLD_PCT = 2.0
PERIOD = "5y"
INTERVAL = "1D"


def fetch_recent(tickers: list[str], period: str = PERIOD, interval: str = INTERVAL) -> pd.DataFrame:
    """Pull ALL tickers in one batched call.

    Why batched matters: yf.download(single_ticker) in a loop, once per
    symbol, is both slower (network round-trip per ticker) and more
    likely to get you rate-limited by Yahoo than one call carrying the
    whole list. group_by="ticker" makes the result a DataFrame with a
    two-level column structure: df["AAPL"]["Close"], df["BTC-USD"]["Close"],
    etc. - each ticker gets its own mini-table of Open/High/Low/Close/Volume.
    """
    df = yf.download(tickers, period=period, interval=interval,
                      group_by="ticker", auto_adjust=True, progress=False)
    return df


def compute_moves(df: pd.DataFrame, watchlist: dict) -> list[dict]:
    """For each ticker: percent change from the first close in the
    window to the most recent close.

    Two defensive checks matter here, and they're not optional extras:
    1. try/except KeyError - if a ticker symbol was wrong, or that
       market happened to be closed the whole window, df[ticker] won't
       exist at all. Skip it, don't crash the whole scan over one bad
       symbol.
    2. len(closes) < 2 - you need at least a START point and an END
       point to compute a change. One data point has nothing to compare
       against.
    """
    # Flip the watchlist inside out: instead of "class -> list of tickers",
    # build "ticker -> its class", so given just a ticker we can label it.
    ticker_to_class = {t: cls for cls, tickers in watchlist.items() for t in tickers}

    moves = []
    for ticker, asset_class in ticker_to_class.items():
        try:
            closes = df[ticker]["Close"].dropna()
        except KeyError:
            continue

        if len(closes) < 2:
            continue

        first_price = closes.iloc[0]
        last_price = closes.iloc[-1]
        pct_change = (last_price / first_price - 1) * 100

        moves.append(dict(
            ticker=ticker,
            asset_class=asset_class,
            first_price=round(float(first_price), 4),
            last_price=round(float(last_price), 4),
            pct_change=round(float(pct_change), 2),
        ))

    return moves


def report(moves: list[dict], threshold: float = MOVE_THRESHOLD_PCT) -> None:
    """Print only the movers whose |pct_change| clears the threshold,
    ordered from most negative to most positive. Everything below
    threshold is deliberately left out - the point of a watcher is to
    surface what's unusual, not to reprint the whole watchlist every
    time."""
    movers = [m for m in moves if abs(m["pct_change"]) >= threshold]
    # Ascending on the SIGNED value, not abs() - this is what actually
    # puts every loss first (worst at the top) and every gain last
    # (biggest at the bottom). Sorting by abs() instead would put a
    # -5% and a +5% next to each other since they're the same size,
    # which throws away the thing we actually want ordered: direction.
    movers.sort(key=lambda m: m["pct_change"])

    if not movers:
        print(f"[Watcher] nothing moved >= {threshold}% in this window.")
        return

    print(f"[Watcher] {len(movers)} mover(s) >= {threshold}%:\n")
    for m in movers:
        sign = "+" if m["pct_change"] >= 0 else ""
        print(f"  [{m['asset_class']:>6}] {m['ticker']:<10} "
              f"{sign}{m['pct_change']}%   ({m['first_price']} -> {m['last_price']})")


def log_moves(moves: list[dict], threshold: float = MOVE_THRESHOLD_PCT, path: str = LOG_FILE) -> None:
    """Write this run's movers into a NEW SHEET inside one growing Excel
    workbook, one sheet per run, instead of appending rows to one flat
    table. Opening the file shows a row of sheet tabs along the bottom,
    each one a separate run's results.

    Mechanically this is different from writing a CSV: there's no
    "append to the end of the file" here. Every run has to load the
    whole workbook into memory, add a new sheet to it, and save the
    entire file back out. For a workbook with a few dozen small sheets
    this is fast and not worth worrying about; it's simply a different
    kind of operation than the one-line file append a CSV allows.

    Sheet names can't contain : \\ / ? * [ ] and are capped at 31
    characters - a raw timestamp like "01:52:45" would be rejected
    outright for the colons, so they're swapped for hyphens before
    ever becoming a sheet name.
    """
    movers = [m for m in moves if abs(m["pct_change"]) >= threshold]
    if not movers:
        return  # nothing unusual this run - nothing to log
    movers.sort(key=lambda m: m["pct_change"])  # same ordering as report(): - to +

    timestamp = datetime.now().strftime("%Y-%m-%d %H-%M-%S")  # hyphens, not colons - Excel-legal from the start
    sheet_name = f"Run {timestamp}"[:31]

    if os.path.exists(path):
        wb = load_workbook(path)
    else:
        wb = Workbook()
        # A brand-new Workbook() always starts with one default empty
        # sheet called "Sheet" - drop it so the file doesn't carry a
        # permanent, useless blank tab alongside the real run sheets.
        wb.remove(wb["Sheet"])

    ws = wb.create_sheet(title=sheet_name)

    headers = ["ticker", "asset_class", "first_price", "last_price", "pct_change"]
    ws.append(headers)
    for cell in ws[1]:
        cell.font = Font(bold=True)  # real bold - this is the actual capability a .csv never had

    for m in movers:
        ws.append([m["ticker"], m["asset_class"], m["first_price"], m["last_price"], m["pct_change"]])

    # Size each column to fit its widest value, header included, so
    # nothing shows up truncated the moment you open the file.
    for col_idx, header in enumerate(headers, start=1):
        key = header
        widest = max([len(header)] + [len(str(m[key])) for m in movers])
        ws.column_dimensions[get_column_letter(col_idx)].width = widest + 2

    wb.save(path)
    print(f"[Watcher] logged {len(movers)} mover(s) to sheet '{sheet_name}' in {path}")



if __name__ == "__main__":
    print("[Watcher] building watchlist from S&P 500 + Nasdaq-100 + Dow + FX majors + crypto...")
    watchlist = build_watchlist()
    all_tickers = [t for tickers in watchlist.values() for t in tickers]
    print(f"[Watcher] {len(all_tickers)} unique tickers "
          f"({len(watchlist['stock'])} stocks after dedup, {len(watchlist['fx'])} fx, "
          f"{len(watchlist['crypto'])} crypto)")

    print(f"[Watcher] checking over {PERIOD} ({INTERVAL} bars) - this takes longer now, "
          f"~500+ tickers in one batch instead of 3...")
    data = fetch_recent(all_tickers)
    moves = compute_moves(data, watchlist)
    report(moves)
    log_moves(moves)