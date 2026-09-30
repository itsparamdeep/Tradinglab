"""
megatron.py - the entry point.

    python megatron.py backfill        # first time: 10 years of history (~20-40 min)
    python megatron.py backfill 5      # or pick how many years
    python megatron.py update          # daily: new rows + newly-completed labels
    python megatron.py status          # what's in the database right now

BACKFILL AND UPDATE ARE THE SAME OPERATION, DIFFERENT WINDOW SIZES
Both download prices, compute features/market context/labels, and
INSERT OR IGNORE into the database. Update just uses a 2-year window:
enough history for the 252-day features, and enough overlap to fill in
labels for dates whose future has now arrived. Because inserts ignore
existing rows, running update twice in a day, or after missing a week,
is always safe: it only ever adds what's missing.

WHAT MEGATRON IS AT THIS STAGE
Memory, not intelligence yet. It observes and records. The learning
piece is built on top of this once the data is in place, and it will
be judged the same way everything else in this project was: out of
sample, walk-forward, against a baseline, not by how impressive it
sounds.
"""

import sys
import time

import pandas as pd
import yfinance as yf

import megatron_store as store
from megatron_features import ticker_features, market_features, compute_labels
from megatron_universe import build_universe

BATCH_SIZE = 100       # tickers per yfinance call - big enough to be fast, small enough not to get throttled
BATCH_PAUSE_SEC = 1.0


def download(tickers: list[str], period: str) -> dict[str, pd.DataFrame]:
    """{ticker: OHLCV DataFrame}, in batches. Tickers that come back
    empty (delisted, bad symbol) are simply absent from the result."""
    out = {}
    for i in range(0, len(tickers), BATCH_SIZE):
        chunk = tickers[i:i + BATCH_SIZE]
        print(f"  downloading {i + 1}-{i + len(chunk)} of {len(tickers)}...")
        data = yf.download(chunk, period=period, interval="1d", group_by="ticker",
                           auto_adjust=True, progress=False, threads=True)
        for t in chunk:
            try:
                df = data[t].dropna(how="all")
            except KeyError:
                continue
            if len(df):
                df.index = pd.to_datetime(df.index).tz_localize(None)
                out[t] = df
        time.sleep(BATCH_PAUSE_SEC)
    return out


def _dated(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.index = pd.to_datetime(df.index).strftime("%Y-%m-%d")
    return df.rename_axis("date").reset_index()


def run(period: str, command: str, universe: pd.DataFrame = None) -> dict:
    if store.SOURCE != "yfinance":
        raise SystemExit(f"MEGATRON_SOURCE is {store.SOURCE!r}. This is the yfinance pipeline; "
                         f"for CRSP use: python megatron_crsp.py backfill 2011")
    conn = store.connect()
    universe = universe if universe is not None else build_universe()
    tickers = universe["ticker"].tolist()
    print(f"[Megatron] {command}: {len(tickers)} tickers, period={period}")

    prices = download(tickers + ["SPY", "^VIX"], period)
    spy, vix = prices.pop("SPY", None), prices.pop("^VIX", None)
    if spy is None:
        raise RuntimeError("SPY download failed - market context and labels both depend on it")

    today = pd.Timestamp.now().strftime("%Y-%m-%d")
    counts = {}
    counts["tickers"] = store.insert_ignore(conn, "tickers", universe.assign(first_seen=today))
    counts["market"] = store.insert_ignore(conn, "market", _dated(market_features(spy, vix)))

    feature_frames = []
    for t, df in prices.items():
        f = ticker_features(df)
        if len(f):
            feature_frames.append(_dated(f).assign(ticker=t))
    counts["features"] = store.insert_ignore(conn, "features", pd.concat(feature_frames)) if feature_frames else 0

    closes = pd.DataFrame({t: df["Close"] for t, df in prices.items()})
    labels = compute_labels(closes, spy["Close"])
    labels["date"] = pd.to_datetime(labels["date"]).dt.strftime("%Y-%m-%d")
    counts["labels"] = store.insert_ignore(conn, "labels", labels)

    missing = sorted(set(tickers) - set(prices))
    store.log_run(conn, command, sum(counts.values()), f"no data for {len(missing)} tickers")
    conn.close()

    print(f"[Megatron] new rows -> features: {counts['features']:,}  labels: {counts['labels']:,}  "
          f"market: {counts['market']:,}  tickers: {counts['tickers']:,}")
    if missing:
        print(f"[Megatron] no price data for {len(missing)} tickers: {missing[:10]}{' ...' if len(missing) > 10 else ''}")
    return counts


def status() -> None:
    conn = store.connect()
    q = lambda sql: conn.execute(sql).fetchone()
    f = q("SELECT COUNT(*), COUNT(DISTINCT ticker), MIN(date), MAX(date) FROM features")
    lab = q("SELECT COUNT(*), MAX(date) FROM labels WHERE horizon = 20")
    m = q("SELECT COUNT(*), MIN(date), MAX(date) FROM market")
    last = q("SELECT run_at, command FROM runs ORDER BY rowid DESC LIMIT 1")
    sectors = conn.execute("SELECT sector, COUNT(*) FROM tickers GROUP BY sector ORDER BY 2 DESC").fetchall()
    conn.close()

    print(f"features : {f[0]:,} rows, {f[1]} tickers, {f[2]} -> {f[3]}")
    print(f"labels   : {lab[0]:,} rows at 20-day horizon, labeled through {lab[1]}")
    print(f"market   : {m[0]:,} days, {m[1]} -> {m[2]}")
    print(f"last run : {last[1]} at {last[0]}" if last else "last run : never")
    print("sectors  : " + ", ".join(f"{s} ({n})" for s, n in sectors))
    print(f"source   : {store.SOURCE}  ({store.DB_PATH})")
    if not store.SURVIVORSHIP_FREE:
        print("\nWARNING: universe is TODAY'S index membership, so history excludes companies that")
        print("were dropped or went bankrupt. Results on this data are flattered (survivorship bias).")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd == "backfill":
        years = int(sys.argv[2]) if len(sys.argv) > 2 else 10
        run(f"{years}y", f"backfill {years}y")
    elif cmd == "update":
        run("2y", "update")
    elif cmd == "status":
        status()
    else:
        print(__doc__)
