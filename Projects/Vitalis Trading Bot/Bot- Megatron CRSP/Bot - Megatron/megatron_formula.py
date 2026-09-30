"""
megatron_formula.py - Megatron's formula language. PART OF THE CONSTITUTION.

The vocabulary Megatron (and later its language-model "mind") uses to
invent new features, like:

    mul(rank(return_20d), lt(volatility_20d, 0))
    div(return_5d, volatility_20d)
    sector_rank(sub(dist_sma50, dist_sma200))

THE VOCABULARY IS LOCKED, THE SENTENCES ARE FREE
This file is protected by the evaluator's tamper check. Megatron can
write any formula it likes, but only from the words defined here. If it
could add its own words, it could add one that quietly reads the future.

WHY LOOKAHEAD IS IMPOSSIBLE HERE, NOT JUST DETECTED
Every input is an already point-in-time feature, and every operation
either works on a single row (mul, div, sign...) or compares stocks on
the SAME date (rank, zscore, sector_rank). No operation reaches across
dates at all, so nothing written in this language can see tomorrow.
Time-series operations (lags, rolling windows over features) can be
added later, deliberately, by a human, with their own tests.

WHY NOTHING IS EVER eval()'d
Formulas are parsed with Python's own syntax-tree module and checked
node by node against a whitelist: known function names, known feature
names, plain numbers. Anything else (attribute access, imports,
lambdas, keyword arguments, strings) is rejected before evaluation.
"""

import ast

import numpy as np
import pandas as pd

INPUTS = {
    "return_5d", "return_20d", "return_60d", "return_252d", "volatility_20d", "volatility_60d",
    "rsi_14", "pct_from_52w_high", "dist_sma50", "dist_sma200", "volume_ratio",
    "spy_return_20d", "spy_dist_sma200", "vix",
    "eps_surprise_pct", "sue", "days_since_earnings", "beat_streak",
}

UNARY = {"neg": lambda x: -x, "abs": np.abs, "sign": np.sign}
BINARY = {
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "mul": lambda a, b: a * b,
    "div": lambda a, b: a / b.where(b.abs() > 1e-12),
    "max": np.maximum,
    "min": np.minimum,
    "gt": lambda a, b: (a > b).astype(float),
    "lt": lambda a, b: (a < b).astype(float),
}
CROSS_SECTIONAL = {"rank", "zscore", "sector_rank"}   # compare stocks on the same date
OPS = {**{k: 1 for k in UNARY}, **{k: 2 for k in BINARY}, **{k: 1 for k in CROSS_SECTIONAL}, "clip": 3}

MAX_NODES = 15  # keeps formulas readable and limits how much a single idea can overfit


class FormulaError(ValueError):
    pass


def _check(node):
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in OPS:
            raise FormulaError(f"unknown operation: {ast.unparse(node.func)}")
        if node.keywords or len(node.args) != OPS[node.func.id]:
            raise FormulaError(f"{node.func.id} takes exactly {OPS[node.func.id]} argument(s)")
        if node.func.id == "clip":
            _check(node.args[0])
            for bound in node.args[1:]:
                if not _is_number(bound):
                    raise FormulaError("clip bounds must be plain numbers")
            return
        for arg in node.args:
            _check(arg)
    elif isinstance(node, ast.Name):
        if node.id not in INPUTS:
            raise FormulaError(f"unknown input: {node.id}")
    elif _is_number(node):
        return
    else:
        raise FormulaError(f"not allowed in a formula: {ast.unparse(node)}")


def _is_number(node):
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        node = node.operand
    return isinstance(node, ast.Constant) and type(node.value) in (int, float)


def parse(text: str) -> ast.AST:
    """Parse and validate. Raises FormulaError for anything outside the vocabulary."""
    try:
        tree = ast.parse(text, mode="eval").body
    except SyntaxError as e:
        raise FormulaError(f"not a valid formula: {text!r}") from e
    _check(tree)
    if node_count(tree) > MAX_NODES:
        raise FormulaError(f"formula too complex ({node_count(tree)} parts, max {MAX_NODES})")
    return tree


def node_count(tree) -> int:
    if isinstance(tree, str):
        tree = ast.parse(tree, mode="eval").body
    return sum(1 for n in ast.walk(tree) if isinstance(n, (ast.Call, ast.Name, ast.Constant)))


def evaluate(text: str, df: pd.DataFrame) -> pd.Series:
    """Compute a formula for every row of df. df needs the input columns
    plus 'date' (and 'sector' if sector_rank is used)."""
    tree = parse(text)

    def run(node):
        if isinstance(node, ast.Name):
            return df[node.id].astype(float)
        if _is_number(node):
            return pd.Series(float(ast.literal_eval(node)), index=df.index)
        op, args = node.func.id, node.args
        if op == "clip":
            return run(args[0]).clip(float(ast.literal_eval(args[1])), float(ast.literal_eval(args[2])))
        if op in UNARY:
            return UNARY[op](run(args[0]))
        if op in BINARY:
            return BINARY[op](run(args[0]), run(args[1]))
        x = run(args[0])
        if op == "rank":
            return x.groupby(df["date"]).rank(pct=True) - 0.5
        if op == "sector_rank":
            return x.groupby([df["date"], df["sector"]]).rank(pct=True) - 0.5
        g = x.groupby(df["date"])  # zscore
        return (x - g.transform("mean")) / g.transform("std")

    return run(tree).replace([np.inf, -np.inf], np.nan)
