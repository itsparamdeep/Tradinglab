"""
megatron_crsp.py - Megatron's CRSP data plug. PART OF THE CONSTITUTION
(tamper-checked), because it decides which companies exist on each date
and how returns are measured.

    python megatron_crsp.py test            # quick check: one month's universe, a few seconds
    python megatron_crsp.py backfill 2011   # build the research database from 2011 onward

Needs your WRDS password saved in pgpass.conf (see the WRDS setup steps).
Builds a SEPARATE database, megatron_crsp.db. To point Megatron's
evaluator and evolution at it, set this once per PowerShell session:
    $env:MEGATRON_SOURCE = "crsp"

WHAT THIS FIXES VERSUS THE YFINANCE VERSION
1. Survivorship bias. The universe on each date is the 500 largest US
   common stocks by market value AS OF THE PREVIOUS MONTH-END, including
   companies that later went bankrupt, were acquired, or were dropped.
2. Delistings. CRSP's daily return series already contains the final
   delisting return (checked: company 10002 delisted 2013-02-15, and its
   2013-02-19 row carries the delisting return with the delisting flag).
3. Permanent IDs. Companies are identified by CRSP PERMNO, stored as
   "P14593" style IDs, never by ticker. Tickers change and get recycled.

WHY PRICES ARE BUILT FROM RETURNS, NOT CLOSING PRICES
On the delisting day there is no closing price, only a return. Computing
returns from prices would silently drop that final return, which for a
bankruptcy is the worst day of all. So each company's history is a
total-return index: compound (1 + daily return). This includes
dividends and the delisting return automatically. After a delisting,
the index is held flat (like holding cash), so a 20-day outcome that
spans the delisting shows the real loss instead of vanishing.

THE POINT-IN-TIME UNIVERSE RULE
Rankings are formed on the last trading day of month m and used for the
whole of month m+1. A company that collapses mid-month is still in the
universe that month, which is exactly the case survivorship bias hides.

COMMON STOCK, IN CRSP'S NEW (CIZ) FORMAT
securitytype EQTY, securitysubtype COM, sharetype NS (ordinary shares),
usincflg Y (US-incorporated), issuertype ACOR/CORP, listed on NYSE (N),
NYSE American (A), or Nasdaq (Q). Excludes funds, ADRs, preferreds,
units, and foreign-incorporated companies.

SECTORS
CRSP gives SIC industry codes, not GICS sectors, so companies are grouped
into broad industry buckets from their SIC code (sic_group below). Coarser
than GICS, but consistent across the whole history.

DATA RIGHTS
WRDS data is licensed for academic research. This database is for
research and validation, not for running a live trading operation.
"""

import os
import sys
from datetime import date

import numpy as np
import pandas as pd
import psycopg

import megatron_store as store
from megatron_features import compute_labels, market_features, ticker_features

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CRSP_DB = os.path.join(SCRIPT_DIR, "megatron_crsp.db")
WRDS = dict(host="wrds-pgdata.wharton.upenn.edu", port=9737, dbname="wrds",
            user=os.environ.get("WRDS_USERNAME", "paramdeep"),
            sslmode="require", connect_timeout=30, autocommit=True)

UNIVERSE_SIZE = 500
CALENDAR_PERMNO = 14593          # Apple: traded every day, so its dates define the trading calendar
WARMUP_DAYS = 420                # extra calendar days before start, for 252-day features
BATCH = 150                      # companies per download request
DELISTED_MAX_FILL = None         # delisted companies: hold flat until the end
GAP_MAX_FILL = 5                 # everyone else: fill at most 5 missing days (halts), never beyond

COMMON_STOCK = """securitytype = 'EQTY' AND securitysubtype = 'COM' AND sharetype = 'NS'
    AND usincflg = 'Y' AND issuertype IN ('ACOR', 'CORP') AND primaryexch IN ('N', 'A', 'Q')"""

RAW_SCHEMA = """
CREATE TABLE IF NOT EXISTS crsp_daily (
    permno INTEGER, date TEXT, ticker TEXT, ret REAL, vol REAL, cumfacshr REAL, delisted TEXT,
    PRIMARY KEY (permno, date)
);
CREATE TABLE IF NOT EXISTS crsp_universe (
    member_month TEXT, permno INTEGER, ticker TEXT, siccd INTEGER, mktcap REAL,
    PRIMARY KEY (member_month, permno)
);
CREATE TABLE IF NOT EXISTS crsp_market (date TEXT PRIMARY KEY, vwretd REAL);
"""


def use_crsp_db():
    store.DB_PATH = CRSP_DB
    conn = store.connect()
    conn.executescript(RAW_SCHEMA)
    return conn


_CONN = None


def _connection():
    """One connection, reused for the whole run, so WRDS's two-factor check
    (Duo) only has to be approved once instead of once per question."""
    global _CONN
    if _CONN is None or _CONN.closed:
        print("[CRSP] connecting to WRDS (approve the Duo notification if one appears)...")
        _CONN = psycopg.connect(**WRDS)
    return _CONN


def query(sql, params=()):
    """Ask WRDS one question; return the answer as a DataFrame with plain numbers."""
    cur = _connection().execute(sql, params)
    df = pd.DataFrame(cur.fetchall(), columns=[d.name for d in cur.description])
    for c in df.columns:
        if df[c].dtype == object:
            converted = pd.to_numeric(df[c], errors="coerce")
            if converted.notna().sum() == df[c].notna().sum():  # only convert true number columns
                df[c] = converted
    return df


def sic_group(sic) -> str:
    if sic is None or pd.isna(sic):
        return "Unknown"
    s = int(sic)
    two = s // 100
    if s < 1000: return "Agriculture"
    if s < 1500 or two == 29: return "Energy & Mining"
    if s < 2000: return "Construction"
    if s < 4000:
        return {28: "Chemicals & Pharma", 35: "Machinery & Computers", 36: "Electronics",
                38: "Instruments & Medical"}.get(two, "Other Manufacturing")
    if two == 48: return "Telecom"
    if s < 4900: return "Transportation"
    if s < 5000: return "Utilities"
    if s < 5200: return "Wholesale"
    if s < 6000: return "Retail"
    if s < 6800: return "Finance & Real Estate"
    if two == 73: return "Software & Services"
    if two == 80: return "Health Services"
    if s < 9000: return "Other Services"
    return "Other"


# ------------------------------------------------------------------ download

def fetch_universe(start, end, n=UNIVERSE_SIZE):
    """Top-n common stocks by market value on each month's last trading day.
    member_month = the FOLLOWING month, the one the ranking is used for."""
    df = query(f"""
        WITH month_last AS (
            SELECT MAX(dlycaldt) AS d FROM crsp.dsf_v2
            WHERE permno = %s AND dlycaldt BETWEEN %s AND %s
            GROUP BY date_trunc('month', dlycaldt)
        ), ranked AS (
            SELECT s.dlycaldt, s.permno, s.ticker, s.siccd, s.dlycap,
                   ROW_NUMBER() OVER (PARTITION BY s.dlycaldt ORDER BY s.dlycap DESC) AS rk
            FROM crsp.dsf_v2 s JOIN month_last m ON s.dlycaldt = m.d
            WHERE s.dlycap > 0 AND {COMMON_STOCK}
        )
        SELECT dlycaldt, permno, ticker, siccd, dlycap FROM ranked WHERE rk <= %s
    """, (CALENDAR_PERMNO, start, end, n))
    df["member_month"] = (pd.to_datetime(df["dlycaldt"]) + pd.offsets.MonthBegin(1)).dt.strftime("%Y-%m")
    return df.rename(columns={"dlycap": "mktcap"})[["member_month", "permno", "ticker", "siccd", "mktcap"]]


def fetch_daily(permnos, start, end):
    frames = []
    for i in range(0, len(permnos), BATCH):
        chunk = [int(p) for p in permnos[i:i + BATCH]]
        print(f"  daily data: companies {i + 1}-{i + len(chunk)} of {len(permnos)}...")
        frames.append(query("""
            SELECT permno, dlycaldt AS date, ticker, dlyret AS ret, dlyvol AS vol,
                   dlycumfacshr AS cumfacshr, dlydelflg AS delisted
            FROM crsp.dsf_v2 WHERE permno = ANY(%s) AND dlycaldt BETWEEN %s AND %s
        """, (chunk, start, end)))
    return pd.concat(frames, ignore_index=True)


def fetch_market(start, end):
    """CRSP value-weighted market return (dividends included), from the
    calendar company's rows. DISTINCT because that view can repeat a date
    on dividend days."""
    return query("""
        SELECT DISTINCT dlycaldt AS date, vwretd FROM crsp.wrds_dsfv2_query
        WHERE permno = %s AND dlycaldt BETWEEN %s AND %s ORDER BY 1
    """, (CALENDAR_PERMNO, start, end))


def backfill(start_year: int, end: str = "2025-12-31"):
    conn = use_crsp_db()
    start = f"{start_year}-01-01"
    warm_start = (pd.Timestamp(start) - pd.Timedelta(days=WARMUP_DAYS)).strftime("%Y-%m-%d")
    print(f"[CRSP] universe: top {UNIVERSE_SIZE} each month, {start} -> {end}")
    uni = fetch_universe(warm_start, end)
    uni = uni[uni["member_month"] >= start[:7]]
    print(f"[CRSP] {uni['member_month'].nunique()} months, {uni['permno'].nunique()} distinct companies "
          f"(today's index would show only ~{UNIVERSE_SIZE})")
    store.insert_ignore(conn, "crsp_universe", uni.assign(permno=uni["permno"].astype(int)))

    raw = fetch_daily(sorted(uni["permno"].unique()), warm_start, end)
    raw["date"] = pd.to_datetime(raw["date"]).dt.strftime("%Y-%m-%d")
    store.insert_ignore(conn, "crsp_daily", raw)
    mkt = fetch_market(warm_start, end)
    mkt["date"] = pd.to_datetime(mkt["date"]).dt.strftime("%Y-%m-%d")
    store.insert_ignore(conn, "crsp_market", mkt)
    print(f"[CRSP] downloaded {len(raw):,} daily rows")
    build(conn)


# ------------------------------------------------------------------ build Megatron tables

def total_return_panel(raw: pd.DataFrame, calendar: pd.DatetimeIndex):
    """dates x companies total-return index, plus split-adjusted volume.
    Missing returns inside a company's life count as 0 (no change);
    delisted companies are held flat after their last day."""
    raw = raw.copy()
    raw["date"] = pd.to_datetime(raw["date"])
    raw["ret"] = raw["ret"].fillna(0.0)
    raw["adj_vol"] = raw["vol"] * raw["cumfacshr"].fillna(1.0)
    rets = raw.pivot_table(index="date", columns="permno", values="ret").reindex(calendar)
    index = (1 + rets.fillna(0.0)).cumprod().where(rets.notna())
    delisted = set(raw.loc[raw["delisted"] == "Y", "permno"])
    for p in index.columns:
        index[p] = index[p].ffill(limit=None if p in delisted else GAP_MAX_FILL)
    volume = raw.pivot_table(index="date", columns="permno", values="adj_vol").reindex(calendar)
    return index, volume


def build(conn=None):
    """Turn the downloaded CRSP tables into Megatron's standard tables
    (features, market, labels, tickers). Safe to rerun: no network needed."""
    conn = conn or use_crsp_db()
    raw = pd.read_sql_query("SELECT * FROM crsp_daily", conn)
    uni = pd.read_sql_query("SELECT * FROM crsp_universe", conn)
    mkt = pd.read_sql_query("SELECT * FROM crsp_market ORDER BY date", conn)
    if raw.empty:
        print("[CRSP] no downloaded data yet - run: python megatron_crsp.py backfill 2011")
        return

    calendar = pd.DatetimeIndex(pd.to_datetime(mkt["date"]))
    index, volume = total_return_panel(raw, calendar)

    members = set(zip(uni["member_month"], uni["permno"].astype(int)))
    month_of = pd.Series(calendar.strftime("%Y-%m"), index=calendar)
    # The delisting-return row exists only to carry the final return; nobody can
    # trade the stock that day. So Megatron never OBSERVES a company on or after
    # it (the index still includes that return, so outcomes before it show the loss).
    delist_day = (raw.loc[raw["delisted"] == "Y"].assign(date=lambda d: pd.to_datetime(d["date"]))
                     .groupby("permno")["date"].min())
    feature_rows = []
    for p in index.columns:
        df = pd.DataFrame({"Close": index[p], "Volume": volume[p]}).dropna(subset=["Close"])
        f = ticker_features(df)
        if p in delist_day.index:
            f = f[f.index < delist_day[p]]
        f = f[[(month_of[d], int(p)) in members for d in f.index]]  # only while in the universe
        if len(f):
            f = f.copy()
            f.index = f.index.strftime("%Y-%m-%d")
            feature_rows.append(f.rename_axis("date").reset_index().assign(ticker=f"P{int(p)}"))
    features = pd.concat(feature_rows, ignore_index=True)

    bench = pd.DataFrame({"Close": (1 + mkt["vwretd"].fillna(0.0)).cumprod().values}, index=calendar)
    try:
        import yfinance as yf
        vix = yf.download("^VIX", start=str(calendar.min().date()), end=str(calendar.max().date()),
                          auto_adjust=True, progress=False)
        vix.columns = [c[0] if isinstance(c, tuple) else c for c in vix.columns]
    except Exception:
        vix = None
    market = market_features(bench, vix if vix is not None and len(vix) else None)
    market.index = market.index.strftime("%Y-%m-%d")

    closes = index.copy()
    closes.columns = [f"P{int(p)}" for p in closes.columns]
    labels = compute_labels(closes, bench["Close"])
    labels["date"] = pd.to_datetime(labels["date"]).dt.strftime("%Y-%m-%d")
    keep = set(zip(features["date"], features["ticker"]))
    labels = labels[[k in keep for k in zip(labels["date"], labels["ticker"])]]

    latest = uni.sort_values("member_month").groupby("permno").tail(1)
    tickers = pd.DataFrame({"ticker": [f"P{int(p)}" for p in latest["permno"]],
                            "sector": [sic_group(s) for s in latest["siccd"]],
                            "first_seen": str(date.today())})

    for table in ("features", "labels", "market", "tickers"):
        conn.execute(f"DELETE FROM {table}")
    conn.commit()
    n_f = store.insert_ignore(conn, "features", features)
    n_l = store.insert_ignore(conn, "labels", labels)
    n_m = store.insert_ignore(conn, "market", market.rename_axis("date").reset_index())
    n_t = store.insert_ignore(conn, "tickers", tickers)
    store.log_run(conn, "crsp build", n_f + n_l, f"{index.shape[1]} companies")
    print(f"[CRSP] built features {n_f:,}, labels {n_l:,}, market {n_m:,}, companies {n_t:,}")


def test():
    """Cheap check that the universe query works: one recent month only."""
    uni = fetch_universe("2025-11-01", "2025-11-30")
    print(f"[CRSP] universe for {uni['member_month'].iloc[0]}: {len(uni)} companies")
    print(uni.sort_values("mktcap", ascending=False).head(10)[["permno", "ticker", "siccd", "mktcap"]]
          .assign(sector=lambda d: d["siccd"].map(sic_group)).to_string(index=False))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "test"
    if cmd == "backfill":
        backfill(int(sys.argv[2]) if len(sys.argv) > 2 else 2011)
    elif cmd == "build":
        build()
    else:
        test()
