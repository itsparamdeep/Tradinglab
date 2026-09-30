"""
megatron_features.py - what Megatron observes, and what it later learns against.

THE ONE RULE EVERYTHING HERE OBEYS: POINT-IN-TIME
Every feature on date t uses only prices from t and earlier. Every
calculation is a trailing rolling window or a backward-looking change,
never anything centered or forward-looking. That's what makes the
10-year backfill honest: the value stored for 2019-03-14 is exactly
what you could have computed on 2019-03-14. test_no_lookahead() in the
test suite proves this rather than assuming it.

LABELS ARE THE ONE DELIBERATE EXCEPTION, AND LIVE IN A SEPARATE TABLE
A label is by definition about the future: "what happened in the h
trading days after date t." Keeping labels in their own table, never
mixed into features, is what stops future information from ever
leaking into what the model sees as an input.

WHY EXCESS RETURN, NOT RAW RETURN
fwd_excess_return = stock's forward return MINUS SPY's forward return
over the same window. Raw forward return is mostly "was the market up"
- in a bull year, nearly everything has a positive label, and a model
trained on that learns the market's direction, not anything about
individual stocks. Excess return isolates what the stock did on its
own, which is the thing worth learning.
"""

import numpy as np
import pandas as pd

LABEL_HORIZONS = (5, 20, 60)  # ~1 week, ~1 month, ~1 quarter of trading days


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + gain / loss.replace(0, np.nan))


def ticker_features(df: pd.DataFrame) -> pd.DataFrame:
    """All features, for every date in df, in one vectorized pass.
    df: one ticker's daily OHLCV, oldest first. Returns a DataFrame
    indexed by date. Rows without enough history for the core
    features are dropped; longer windows (252d, 200d SMA) are allowed
    to be empty early on and get stored as NULL."""
    close, volume = df["Close"], df["Volume"]
    daily = close.pct_change()

    out = pd.DataFrame(index=df.index)
    for n in (5, 20, 60, 252):
        out[f"return_{n}d"] = close.pct_change(n)
    out["volatility_20d"] = daily.rolling(20).std()
    out["volatility_60d"] = daily.rolling(60).std()
    out["rsi_14"] = rsi(close)
    out["pct_from_52w_high"] = close / close.rolling(252, min_periods=60).max() - 1
    out["dist_sma50"] = close / close.rolling(50).mean() - 1
    out["dist_sma200"] = close / close.rolling(200).mean() - 1
    out["volume_ratio"] = volume / volume.rolling(20).mean()

    out = out.replace([np.inf, -np.inf], np.nan)
    return out.dropna(subset=["return_20d", "volatility_20d", "rsi_14", "dist_sma50"])


def market_features(spy: pd.DataFrame, vix: pd.DataFrame | None) -> pd.DataFrame:
    """One row per date: the market backdrop every stock sits in."""
    close = spy["Close"]
    out = pd.DataFrame(index=spy.index)
    out["spy_return_20d"] = close.pct_change(20)
    out["spy_dist_sma200"] = close / close.rolling(200).mean() - 1
    out["vix"] = vix["Close"].reindex(spy.index) if vix is not None else np.nan
    return out.dropna(subset=["spy_return_20d"])


def compute_labels(closes: pd.DataFrame, spy_close: pd.Series,
                    horizons=LABEL_HORIZONS) -> pd.DataFrame:
    """closes: dates x tickers panel of closing prices.
    For each horizon h: return from the close on date t to the close h
    trading days later, and that same return minus SPY's.

    The most recent h dates get NO label - their future hasn't happened
    yet. .dropna() removes them rather than filling anything in, and
    they get labeled automatically on a later update once enough time
    has passed."""
    spy = spy_close.reindex(closes.index)
    frames = []
    for h in horizons:
        fwd = closes.shift(-h) / closes - 1
        spy_fwd = spy.shift(-h) / spy - 1
        excess = fwd.sub(spy_fwd, axis=0)
        long = pd.DataFrame({
            "fwd_return": fwd.stack(),
            "fwd_excess_return": excess.stack(),
        }).dropna()
        long["horizon"] = h
        frames.append(long)
    out = pd.concat(frames).reset_index()
    out.columns = ["date", "ticker", "fwd_return", "fwd_excess_return", "horizon"]
    return out[["date", "ticker", "horizon", "fwd_return", "fwd_excess_return"]]
