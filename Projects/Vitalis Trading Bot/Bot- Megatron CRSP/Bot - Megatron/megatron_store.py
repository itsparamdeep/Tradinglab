"""
megatron_store.py - Megatron's memory.

One SQLite database file (megatron.db) next to this script. SQLite is
built into Python: no server, no install, one file you can back up by
copying it.

Why a database instead of CSV: at 500+ tickers x 10 years this is over
a million rows. The CSV version had to reread the whole file every run
just to check for duplicates. Here the PRIMARY KEY on each table makes
the database itself refuse duplicates, and INSERT OR IGNORE means
re-running anything is always safe.

TABLES
    features  (date, ticker)          price-based features, point-in-time
    market    (date)                  market-wide context: SPY, VIX
    labels    (date, ticker, horizon) what actually happened next
    tickers   (ticker)                sector, when first seen
    runs                              log of every run, for auditing
"""

import os
import sqlite3
from datetime import datetime

import pandas as pd

# Which data plug Megatron is using. Set per PowerShell session:
#     $env:MEGATRON_SOURCE = "crsp"      (research database built from WRDS/CRSP)
# Anything else, or unset, means the yfinance database.
SOURCE = os.environ.get("MEGATRON_SOURCE", "yfinance").strip().lower()
SOURCES = {
    "yfinance": dict(db="megatron.db", survivorship_free=False),
    "crsp": dict(db="megatron_crsp.db", survivorship_free=True),
}
if SOURCE not in SOURCES:
    raise ValueError(f"unknown MEGATRON_SOURCE {SOURCE!r}; use one of {list(SOURCES)}")
SURVIVORSHIP_FREE = SOURCES[SOURCE]["survivorship_free"]
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), SOURCES[SOURCE]["db"])

SCHEMA = """
CREATE TABLE IF NOT EXISTS features (
    date TEXT, ticker TEXT,
    return_5d REAL, return_20d REAL, return_60d REAL, return_252d REAL,
    volatility_20d REAL, volatility_60d REAL, rsi_14 REAL,
    pct_from_52w_high REAL, dist_sma50 REAL, dist_sma200 REAL, volume_ratio REAL,
    PRIMARY KEY (date, ticker)
);
CREATE TABLE IF NOT EXISTS market (
    date TEXT PRIMARY KEY,
    spy_return_20d REAL, spy_dist_sma200 REAL, vix REAL
);
CREATE TABLE IF NOT EXISTS labels (
    date TEXT, ticker TEXT, horizon INTEGER,
    fwd_return REAL, fwd_excess_return REAL,
    PRIMARY KEY (date, ticker, horizon)
);
CREATE TABLE IF NOT EXISTS tickers (
    ticker TEXT PRIMARY KEY, sector TEXT, first_seen TEXT
);
CREATE TABLE IF NOT EXISTS runs (
    run_at TEXT, command TEXT, rows_written INTEGER, note TEXT
);
"""


def connect(path: str | None = None) -> sqlite3.Connection:
    # path=None, resolved INSIDE the function, not path=DB_PATH in the
    # signature: a default argument is evaluated once, when the function
    # is defined, so changing store.DB_PATH later would silently be ignored.
    conn = sqlite3.connect(path or DB_PATH)
    conn.executescript(SCHEMA)
    return conn


def insert_ignore(conn: sqlite3.Connection, table: str, df: pd.DataFrame) -> int:
    """Insert rows, silently skipping any whose primary key already
    exists. Returns how many rows were actually new."""
    if df.empty:
        return 0
    cols = list(df.columns)
    placeholders = ",".join("?" * len(cols))
    clean = df.astype(object).where(df.notna(), None)  # NaN -> SQL NULL
    before = conn.total_changes
    conn.executemany(
        f"INSERT OR IGNORE INTO {table} ({','.join(cols)}) VALUES ({placeholders})",
        clean.itertuples(index=False, name=None),
    )
    conn.commit()
    return conn.total_changes - before


def log_run(conn: sqlite3.Connection, command: str, rows_written: int, note: str = "") -> None:
    conn.execute("INSERT INTO runs VALUES (?, ?, ?, ?)",
                 (datetime.now().isoformat(timespec="seconds"), command, rows_written, note))
    conn.commit()
