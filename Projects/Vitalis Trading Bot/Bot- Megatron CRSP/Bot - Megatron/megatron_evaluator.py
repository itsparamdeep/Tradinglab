"""
megatron_evaluator.py - MEGATRON'S CONSTITUTION. Evolution may never change this.

An evolving system optimizes whatever score it's given, and it will
find shortcuts: peeking at future data, loosening the test, retrying
until something looks good by luck. This file is the judge, and it's
built so none of those shortcuts work.

WHAT'S LOCKED HERE
1. The goal: 20-day forward return in excess of SPY (HORIZON). Changing
   what success means is a human decision, not something to evolve.
2. The lockbox: the most recent LOCKBOX_YEARS of data is never touched
   during evolution. A design can be opened against it exactly once.
3. The scoring: walk-forward only, with purging (below).
4. The trial count: every evaluation is recorded HERE, not by the caller,
   so no design can escape being counted.
5. Tamper check: the first run stores a fingerprint (SHA-256 hash) of
   this file, megatron_features.py, and megatron_store.py. If any of them later changes,
   evaluation refuses to run until a human deliberately reseals it
   (python megatron_evolve.py reseal "reason"), which is logged.

PURGING, AND WHY IT MATTERS
A 20-day label on a training row dated two weeks before the test period
"knows" prices from inside the test period. Keeping that row in training
leaks the future into the model. Every training row whose label window
reaches into the test period (or the lockbox) is dropped. Skipping this
is one of the most common reasons backtests look great and fail live.

HOW A DESIGN IS SCORED
Information coefficient (IC): on each test date, the rank correlation
between what the model predicted and what actually happened across all
stocks. 0 = no skill, 0.02-0.05 is genuinely useful in real markets,
anything above ~0.1 on real data should make you suspicious of a bug.
    fitness = mean IC - (small penalty x complexity)
complexity = base features + half the parts of each invented formula.
The penalty means a simpler design wins a tie.

OVERLAPPING LABELS AND THE RISING BAR
Rows are sampled every SAMPLE_EVERY trading days but labels span HORIZON
days, so neighbouring labels share most of their future. The t-statistic
uses an effective sample size shrunk by SAMPLE_EVERY/HORIZON to account
for that. And the bar for "significant" rises with the number of designs
tried: required t = max(2, sqrt(2 x ln(trials))), roughly the best score
you'd expect from that many designs with no real skill at all.
"""

import hashlib
import json
import math
import os
from datetime import datetime

import numpy as np
import pandas as pd

import megatron_store as store
from megatron_earnings import SCHEMA as EARNINGS_SCHEMA
from megatron_formula import parse as parse_formula, node_count
from megatron_models import build_model, prepare_X, prepare_y

HORIZON = 20
SAMPLE_EVERY = 5
LOCKBOX_YEARS = 2
N_FOLDS = 4
MIN_TRAIN_ROWS = 2000
MIN_STOCKS_PER_DATE = 10
COMPLEXITY_PENALTY = 0.0002

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROTECTED_FILES = ["megatron_evaluator.py", "megatron_features.py", "megatron_store.py", "megatron_formula.py",
                   "megatron_earnings.py", "megatron_crsp.py"]

SCHEMA = """
CREATE TABLE IF NOT EXISTS designs (
    id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, generation INTEGER,
    parent_ids TEXT, change TEXT, config TEXT,
    fitness REAL, mean_ic REAL, ic_t REAL, n_test_dates INTEGER, n_features REAL
);
CREATE TABLE IF NOT EXISTS lockbox (
    design_id INTEGER PRIMARY KEY, run_at TEXT, mean_ic REAL, ic_t REAL, passed INTEGER
);
CREATE TABLE IF NOT EXISTS constitution (file TEXT PRIMARY KEY, sha256 TEXT, sealed_at TEXT);
"""


class ConstitutionError(RuntimeError):
    pass


def connect():
    conn = store.connect()
    conn.executescript(SCHEMA)
    conn.executescript(EARNINGS_SCHEMA)
    return conn


# ---------------------------------------------------------------- tamper check

def _fingerprint(name):
    with open(os.path.join(SCRIPT_DIR, name), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def seal(conn):
    now = datetime.now().isoformat(timespec="seconds")
    for name in PROTECTED_FILES:
        conn.execute("INSERT OR REPLACE INTO constitution VALUES (?, ?, ?)", (name, _fingerprint(name), now))
    conn.commit()


def verify_constitution(conn):
    sealed = dict(conn.execute("SELECT file, sha256 FROM constitution").fetchall())
    if not sealed:
        seal(conn)
        return
    changed = [n for n in PROTECTED_FILES if sealed.get(n) != _fingerprint(n)]
    if changed:
        raise ConstitutionError(
            f"protected file(s) changed since sealing: {changed}. If this was a deliberate human "
            f"edit, run: python megatron_evolve.py reseal \"what you changed and why\"")


def reseal(conn, reason):
    seal(conn)
    store.log_run(conn, "reseal", 0, reason)


# ---------------------------------------------------------------- data

_PANEL_CACHE = {}


def load_panel(conn):
    key = (store.DB_PATH, HORIZON)
    if key in _PANEL_CACHE:
        return _PANEL_CACHE[key]
    df = pd.read_sql_query("""
        SELECT f.*, m.spy_return_20d, m.spy_dist_sma200, m.vix,
               e.eps_surprise_pct, e.sue, e.days_since_earnings, e.beat_streak,
               t.sector, l.fwd_excess_return AS target
        FROM features f
        JOIN labels l ON l.date = f.date AND l.ticker = f.ticker AND l.horizon = ?
        LEFT JOIN market m ON m.date = f.date
        LEFT JOIN earnings_features e ON e.date = f.date AND e.ticker = f.ticker
        LEFT JOIN tickers t ON t.ticker = f.ticker
    """, conn, params=(HORIZON,))
    if df.empty:
        raise RuntimeError("no labeled data yet - run: python megatron.py backfill")
    df["date"] = pd.to_datetime(df["date"])
    df["sector"] = df["sector"].fillna("Unknown")
    dates = np.sort(df["date"].unique())
    df = df[df["date"].isin(dates[::SAMPLE_EVERY])].reset_index(drop=True)
    _PANEL_CACHE[key] = df
    return df


def _label_reach():
    """How far into the future (in calendar days, with a margin) a label
    dated t can see. Used for purging."""
    return pd.Timedelta(days=math.ceil(HORIZON * 7 / 5) + 5)


def split(df):
    """(research, lockbox). Research rows whose labels would reach into
    the lockbox are purged."""
    lockbox_start = df["date"].max() - pd.DateOffset(years=LOCKBOX_YEARS)
    research = df[df["date"] + _label_reach() < lockbox_start]
    lockbox = df[df["date"] >= lockbox_start]
    return research, lockbox


def walk_forward_folds(research, train_years):
    """Test on each of the last N_FOLDS years of the research period in turn,
    training only on the train_years before each, purged."""
    end = research["date"].max()
    for k in range(N_FOLDS, 0, -1):
        test_start, test_end = end - pd.DateOffset(years=k), end - pd.DateOffset(years=k - 1)
        test = research[(research["date"] > test_start) & (research["date"] <= test_end)]
        train = research[(research["date"] >= test_start - pd.DateOffset(years=train_years))
                         & (research["date"] + _label_reach() <= test_start)]
        if len(train) >= MIN_TRAIN_ROWS and not test.empty:
            yield train, test


# ---------------------------------------------------------------- scoring

def ic_stats(preds):
    ic = (preds.groupby("date")[["pred", "target"]]
          .apply(lambda g: g["pred"].rank().corr(g["target"].rank()) if len(g) >= MIN_STOCKS_PER_DATE else np.nan)
          .dropna())
    if len(ic) < 5 or ic.std() == 0:
        return dict(mean_ic=0.0, ic_t=0.0, n_test_dates=len(ic))
    n_eff = len(ic) * min(1.0, SAMPLE_EVERY / HORIZON)
    return dict(mean_ic=float(ic.mean()), ic_t=float(ic.mean() / ic.std() * math.sqrt(n_eff)),
                n_test_dates=len(ic))


def required_t(conn):
    n = conn.execute("SELECT COUNT(*) FROM designs").fetchone()[0]
    return max(2.0, math.sqrt(2 * math.log(max(n, 1))))


def _fit_predict(cfg, train, test):
    model = build_model(cfg)
    model.fit(prepare_X(train, cfg), prepare_y(train))
    return test[["date", "ticker", "target"]].assign(pred=model.predict(prepare_X(test, cfg)))


def complexity(cfg):
    """Each base feature counts 1; each invented formula counts half its
    number of parts. A long convoluted formula has to earn its keep."""
    return len(cfg["features"]) + sum(node_count(f) for f in cfg.get("formulas", [])) / 2


def evaluate(cfg, conn, generation=0, parent_ids="", change="baseline"):
    """Score one design on the research period and RECORD it. Every call
    counts as a trial, whatever the result."""
    verify_constitution(conn)
    for text in cfg.get("formulas", []):
        parse_formula(text)  # anything outside the locked vocabulary is rejected here
    research, _ = split(load_panel(conn))
    preds = [_fit_predict(cfg, tr, te) for tr, te in walk_forward_folds(research, cfg["train_years"])]
    stats = ic_stats(pd.concat(preds)) if preds else dict(mean_ic=0.0, ic_t=0.0, n_test_dates=0)
    fitness = stats["mean_ic"] - COMPLEXITY_PENALTY * complexity(cfg)

    cur = conn.execute(
        "INSERT INTO designs (created_at, generation, parent_ids, change, config, fitness, mean_ic, ic_t, "
        "n_test_dates, n_features) VALUES (?,?,?,?,?,?,?,?,?,?)",
        (datetime.now().isoformat(timespec="seconds"), generation, parent_ids, change,
         json.dumps(cfg, sort_keys=True), fitness, stats["mean_ic"], stats["ic_t"],
         stats["n_test_dates"], complexity(cfg)))
    conn.commit()
    return dict(id=cur.lastrowid, fitness=fitness, **stats)


def open_lockbox(design_id, conn):
    """The one-time final exam. Train on the most recent research data,
    test on the lockbox years no design has ever seen. Refuses to run
    twice for the same design: a second look would make it just another
    tuning set."""
    verify_constitution(conn)
    if conn.execute("SELECT 1 FROM lockbox WHERE design_id = ?", (design_id,)).fetchone():
        raise ConstitutionError(f"design {design_id} has already been tested on the lockbox; results are final")
    row = conn.execute("SELECT config FROM designs WHERE id = ?", (design_id,)).fetchone()
    if row is None:
        raise ValueError(f"no design with id {design_id}")
    cfg = json.loads(row[0])

    research, lockbox = split(load_panel(conn))
    train = research[research["date"] >= research["date"].max() - pd.DateOffset(years=cfg["train_years"])]
    stats = ic_stats(_fit_predict(cfg, train, lockbox))
    passed = stats["mean_ic"] > 0 and stats["ic_t"] >= 2.0

    conn.execute("INSERT INTO lockbox VALUES (?, ?, ?, ?, ?)",
                 (design_id, datetime.now().isoformat(timespec="seconds"),
                  stats["mean_ic"], stats["ic_t"], int(passed)))
    conn.commit()
    return dict(design_id=design_id, passed=passed, **stats)
