"""
megatron_earnings.py - earnings surprises. PART OF THE CONSTITUTION
(tamper-checked), because it decides when information becomes visible.

    python megatron_earnings.py fetch      # once a day: up to 25 companies (free-tier limit)
    python megatron_earnings.py build      # turn raw earnings into daily features
    python megatron_earnings.py status     # coverage so far

WHY EARNINGS
Post-earnings announcement drift: stocks that beat expectations tend
to keep drifting up for weeks, misses keep drifting down. Documented
since the late 1960s and still one of the most persistent anomalies.
Crucially for Megatron, it's genuinely DIFFERENT information from the
price features it already has.

SOURCE: Alpha Vantage, function=EARNINGS
One request per company returns every quarter: report date, reported
EPS, analyst estimate, surprise. The free key allows 25 requests a
day and 5 a minute, so the full universe takes about three weeks of
daily runs. The fetcher is resumable: each run takes the next 25
companies never fetched, then refreshes the oldest ones so new quarters
get picked up.

Your key goes in a file named .env in this folder, one line:
    ALPHAVANTAGE_API_KEY=yourkey
.env is in .gitignore, so it never reaches GitHub. Never paste the key
into code or chat.

THE POINT-IN-TIME RULE (the reason this file is protected)
A surprise becomes visible on the FIRST TRADING DAY AFTER its report
date. Never on the report date itself: many companies report after the
close, and the report-time field isn't reliably filled in. For
pre-market reports this costs one day of a drift that lasts weeks; in
exchange, lookahead is impossible.

FEATURES (one row per stock per trading day)
    eps_surprise_pct    latest surprise %, capped at +/-100 (a $0.01
                        estimate makes percentages explode)
    sue                 standardized unexpected earnings: latest surprise
                        divided by the standard deviation of this
                        company's PREVIOUS 8 surprises (at least 4 needed).
                        A $0.05 beat is huge for a steady utility and
                        noise for a volatile tech name.
    days_since_earnings trading days since the surprise became visible
    beat_streak         consecutive beats, including the latest
All four become NULL once the latest report is more than
STALE_AFTER_TRADING_DAYS old: a missed or delayed report shouldn't let
last year's surprise pose as current news.

KNOWN LIMITATION
Alpha Vantage gives today's version of the history. If a company
restated an old quarter, Megatron sees the restated figure, not what
was known at the time. Small effect for EPS surprises, but not zero.
"""

import os
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
import requests

import megatron_store as store

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
API_URL = "https://www.alphavantage.co/query"
DAILY_CALL_BUDGET = 25
SECONDS_BETWEEN_CALLS = 13       # free tier: 5 per minute, with margin
REFRESH_AFTER_DAYS = 45          # after this, re-fetch so new quarters appear
STALE_AFTER_TRADING_DAYS = 70    # ~100 calendar days, i.e. a missed quarter
SUE_WINDOW, SUE_MIN_HISTORY = 8, 4
SURPRISE_PCT_CLIP = 100.0

FEATURE_COLUMNS = ["eps_surprise_pct", "sue", "days_since_earnings", "beat_streak"]

SCHEMA = """
CREATE TABLE IF NOT EXISTS earnings (
    ticker TEXT, fiscal_date_ending TEXT, reported_date TEXT, report_time TEXT,
    reported_eps REAL, estimated_eps REAL, surprise REAL, surprise_pct REAL,
    PRIMARY KEY (ticker, fiscal_date_ending)
);
CREATE TABLE IF NOT EXISTS earnings_fetch_log (
    ticker TEXT PRIMARY KEY, fetched_at TEXT, n_quarters INTEGER, status TEXT
);
CREATE TABLE IF NOT EXISTS earnings_features (
    date TEXT, ticker TEXT,
    eps_surprise_pct REAL, sue REAL, days_since_earnings REAL, beat_streak REAL,
    PRIMARY KEY (date, ticker)
);
"""


class RateLimited(RuntimeError):
    pass


def connect():
    conn = store.connect()
    conn.executescript(SCHEMA)
    return conn


def load_api_key():
    key = os.environ.get("ALPHAVANTAGE_API_KEY")
    if key:
        return key
    path = os.path.join(SCRIPT_DIR, ".env")
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                if line.strip().startswith("ALPHAVANTAGE_API_KEY="):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("no Alpha Vantage key found. Create a file named .env in this folder "
                       "containing one line: ALPHAVANTAGE_API_KEY=yourkey")


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None  # Alpha Vantage writes missing values as the string "None"


def parse_earnings(payload: dict, ticker: str) -> pd.DataFrame:
    for k in ("Note", "Information"):
        if k in payload:
            raise RateLimited(payload[k])
    if "Error Message" in payload:
        raise ValueError(payload["Error Message"])
    rows = []
    for q in payload.get("quarterlyEarnings", []):
        rd = q.get("reportedDate")
        if not rd or rd == "None":
            continue
        rows.append(dict(
            ticker=ticker, fiscal_date_ending=q.get("fiscalDateEnding"), reported_date=rd,
            report_time=q.get("reportTime"), reported_eps=_num(q.get("reportedEPS")),
            estimated_eps=_num(q.get("estimatedEPS")), surprise=_num(q.get("surprise")),
            surprise_pct=_num(q.get("surprisePercentage")),
        ))
    return pd.DataFrame(rows)


def pick_tickers(conn, n):
    """Never-fetched companies first, then the longest-ago fetched ones
    that are due for a refresh."""
    universe = [r[0] for r in conn.execute("SELECT ticker FROM tickers ORDER BY ticker")]
    log = dict(conn.execute("SELECT ticker, fetched_at FROM earnings_fetch_log").fetchall())
    never = [t for t in universe if t not in log]
    cutoff = (datetime.now() - pd.Timedelta(days=REFRESH_AFTER_DAYS)).isoformat()
    due = sorted((t for t in universe if t in log and log[t] < cutoff), key=lambda t: log[t])
    return (never + due)[:n]


def fetch(max_calls=DAILY_CALL_BUDGET, session=requests, pause=SECONDS_BETWEEN_CALLS):
    if store.SOURCE != "yfinance":
        raise SystemExit("earnings fetching works with the yfinance database only for now "
                         "(CRSP companies use permanent IDs, not tickers; IBES comes later)")
    conn = connect()
    key = load_api_key()
    todo = pick_tickers(conn, max_calls)
    if not todo:
        print("[Earnings] every company is fetched and up to date.")
        return 0
    done = 0
    for i, t in enumerate(todo):
        if i:
            time.sleep(pause)
        try:
            # Alpha Vantage writes share classes with a dot (BRK.B); Megatron uses a dash (BRK-B)
            resp = session.get(API_URL, params=dict(function="EARNINGS", symbol=t.replace("-", "."),
                                                    apikey=key), timeout=30)
            df = parse_earnings(resp.json(), t)
            status = "ok" if len(df) else "empty"
        except RateLimited as e:
            print(f"[Earnings] daily limit reached after {done} companies. Run again tomorrow. ({str(e)[:80]})")
            break
        except Exception as e:
            df, status = pd.DataFrame(), f"error: {e}"[:200]
        if len(df):
            conn.execute("DELETE FROM earnings WHERE ticker = ?", (t,))
            store.insert_ignore(conn, "earnings", df)
        conn.execute("INSERT OR REPLACE INTO earnings_fetch_log VALUES (?, ?, ?, ?)",
                     (t, datetime.now().isoformat(timespec="seconds"), len(df), status))
        conn.commit()
        done += 1
        print(f"  {t:<6} {status:<6} {len(df)} quarters")
    store.log_run(conn, "earnings fetch", done, "")
    return done


def _beat_streak(surprises):
    out, run = [], 0
    for s in surprises:
        if s is None or pd.isna(s):
            out.append(np.nan)
            run = 0
            continue
        run = run + 1 if s > 0 else 0
        out.append(float(run))
    return out


def build_features(conn=None):
    """Rebuild earnings_features for every (date, ticker) in the features
    table. Safe to rerun any time: every row only ever uses surprises that
    became visible on or before its own date."""
    conn = conn or connect()
    ev = pd.read_sql_query("SELECT ticker, reported_date, surprise, surprise_pct FROM earnings", conn)
    grid = pd.read_sql_query("SELECT date, ticker FROM features", conn)
    conn.execute("DELETE FROM earnings_features")
    conn.commit()
    if ev.empty or grid.empty:
        print("[Earnings] nothing to build yet.")
        return 0

    calendar = np.sort(pd.to_datetime(grid["date"].unique()).values)
    ev["reported_date"] = pd.to_datetime(ev["reported_date"])
    pos = np.searchsorted(calendar, ev["reported_date"].values, side="right")  # first trading day AFTER
    ev = ev[pos < len(calendar)].copy()
    ev["effective"] = calendar[pos[pos < len(calendar)]]
    ev["effective_pos"] = pos[pos < len(calendar)]

    ev = ev.sort_values(["ticker", "reported_date"])
    ev["eps_surprise_pct"] = ev["surprise_pct"].clip(-SURPRISE_PCT_CLIP, SURPRISE_PCT_CLIP)
    prior_std = (ev.groupby("ticker")["surprise"]
                   .transform(lambda s: s.shift(1).rolling(SUE_WINDOW, min_periods=SUE_MIN_HISTORY).std()))
    ev["sue"] = ev["surprise"] / prior_std.where(prior_std > 0)
    ev["beat_streak"] = ev.groupby("ticker")["surprise"].transform(lambda s: pd.Series(_beat_streak(list(s)), index=s.index))

    grid["date_dt"] = pd.to_datetime(grid["date"])
    grid["pos"] = np.searchsorted(calendar, grid["date_dt"].values)
    grid = grid.sort_values("date_dt")
    ev = ev.sort_values("effective")
    merged = pd.merge_asof(grid, ev[["ticker", "effective", "effective_pos"] + FEATURE_COLUMNS[:2] + ["beat_streak"]],
                           left_on="date_dt", right_on="effective", by="ticker", direction="backward")
    merged["days_since_earnings"] = (merged["pos"] - merged["effective_pos"]).astype(float)
    stale = merged["days_since_earnings"] > STALE_AFTER_TRADING_DAYS
    merged.loc[stale, FEATURE_COLUMNS] = np.nan
    out = merged.dropna(subset=["effective"])[["date", "ticker"] + FEATURE_COLUMNS]
    out = out[~out[FEATURE_COLUMNS].isna().all(axis=1)]

    n = store.insert_ignore(conn, "earnings_features", out)
    store.log_run(conn, "earnings build", n, "")
    print(f"[Earnings] built {n:,} daily earnings-feature rows")
    return n


def status():
    conn = connect()
    universe = conn.execute("SELECT COUNT(*) FROM tickers").fetchone()[0]
    ok = conn.execute("SELECT COUNT(*) FROM earnings_fetch_log WHERE status = 'ok'").fetchone()[0]
    tried = conn.execute("SELECT COUNT(*) FROM earnings_fetch_log").fetchone()[0]
    q = conn.execute("SELECT COUNT(*), MIN(reported_date), MAX(reported_date) FROM earnings").fetchone()
    feats = conn.execute("SELECT COUNT(*) FROM earnings_features").fetchone()[0]
    left = max(universe - tried, 0)
    print(f"companies fetched : {ok} ok / {tried} tried / {universe} total "
          f"({left} left, about {-(-left // DAILY_CALL_BUDGET)} more days at {DAILY_CALL_BUDGET}/day)")
    print(f"quarters stored   : {q[0]:,}  ({q[1]} -> {q[2]})")
    print(f"feature rows      : {feats:,}")
    problems = conn.execute("SELECT ticker, status FROM earnings_fetch_log WHERE status != 'ok' LIMIT 10").fetchall()
    if problems:
        print("not ok            : " + ", ".join(f"{t} ({s[:30]})" for t, s in problems))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd == "fetch":
        fetch(int(sys.argv[2]) if len(sys.argv) > 2 else DAILY_CALL_BUDGET)
        build_features()
    elif cmd == "build":
        build_features()
    else:
        status()
