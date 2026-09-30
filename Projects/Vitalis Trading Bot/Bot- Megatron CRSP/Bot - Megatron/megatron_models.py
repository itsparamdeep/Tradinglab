"""
megatron_models.py - the part of Megatron that IS allowed to evolve.

Everything here is a modeling choice: which algorithm, which features,
how inputs are normalized. megatron_evolve.py mutates these choices freely.
What a design is scored against lives in megatron_evaluator.py, which is locked.

TWO MODEL TYPES, DELIBERATELY SIMPLE TO START
    ridge - linear regression with a penalty that stops it leaning too
            hard on any one feature. Fast, stable, hard to overfit.
            The honest baseline everything else has to beat.
    gbm   - gradient-boosted trees (many small decision trees, each
            fixing the previous ones' mistakes). Can learn interactions
            like "momentum only matters when volatility is low".
Neural networks join later as a third type, and only stay if they beat
these two on unseen data.

CROSS-SECTIONAL RANKING (cs_rank)
Raw features aren't comparable across stocks: a 3% daily volatility is
calm for a biotech and wild for a utility. Ranking each feature among
all stocks on the same date (0 = lowest, 1 = highest, then centered)
asks the question that actually matters: "is this stock's momentum
high COMPARED TO everything else today?" sector_neutral goes further
and ranks within the stock's own sector.

MARKET FEATURES ARE NEVER RANKED
SPY's return and the VIX are identical for every stock on a given date,
so ranking them would turn them into a constant. They're passed through
raw. On their own they can't separate one stock from another; their
value is in interactions ("momentum works differently when VIX is
high"), which only the tree model can learn.
"""

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline

from megatron_formula import evaluate as evaluate_formula

MARKET_FEATURES = {"spy_return_20d", "spy_dist_sma200", "vix"}


def prepare_X(df, cfg):
    """Base features, plus one column per invented formula (f0, f1, ...).
    Formulas are computed on raw values first, then treated like any
    other stock feature (ranked across stocks if cs_rank is on)."""
    feats = list(cfg["features"])
    X = df[feats].copy()
    formula_cols = []
    for i, text in enumerate(cfg.get("formulas", [])):
        X[f"f{i}"] = evaluate_formula(text, df)
        formula_cols.append(f"f{i}")
    stock = [f for f in feats if f not in MARKET_FEATURES] + formula_cols
    if cfg.get("cs_rank", True) and stock:
        keys = [df["date"], df["sector"]] if cfg.get("sector_neutral") else df["date"]
        X[stock] = X[stock].groupby(keys).rank(pct=True) - 0.5
    return X


def prepare_y(df):
    """Train on each stock's RANK of excess return that date, not the raw
    number. One stock jumping 80% on a buyout shouldn't dominate what the
    model learns about the other 500."""
    return df.groupby("date")["target"].rank(pct=True) - 0.5


def build_model(cfg):
    if cfg["model"] == "ridge":
        return make_pipeline(SimpleImputer(strategy="median"), Ridge(alpha=cfg["ridge_alpha"]))
    if cfg["model"] == "gbm":
        return HistGradientBoostingRegressor(
            max_depth=cfg["gbm_depth"], learning_rate=cfg["gbm_lr"],
            max_iter=cfg["gbm_iter"], min_samples_leaf=cfg["gbm_leaf"], random_state=0,
        )
    raise ValueError(f"unknown model type {cfg['model']!r}")
