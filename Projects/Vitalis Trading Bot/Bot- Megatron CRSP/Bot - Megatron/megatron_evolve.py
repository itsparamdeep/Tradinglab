"""
megatron_evolve.py - how Megatron redesigns itself.

    python megatron_evolve.py baseline            # score generation zero (run once, first)
    python megatron_evolve.py run 5               # evolve for 5 generations
    python megatron_evolve.py status              # trials so far, the rising bar, the leaders
    python megatron_evolve.py seed sue days_since_earnings   # test one specific idea directly
    python megatron_evolve.py show 7              # full recipe of design 7, including invented formulas
    python megatron_evolve.py tree 7              # family tree of design 7: where it came from
    python megatron_evolve.py lockbox 7           # ONE-TIME final exam for design 7
    python megatron_evolve.py reseal "reason"     # after a deliberate human edit to a protected file

HOW EVOLUTION WORKS HERE
A design's "DNA" is a small config: which features it uses, which model,
how it normalizes inputs, how much history it trains on, and the model's
own settings. Each generation:
  1. Parents = the best designs found so far (by fitness).
  2. Children are made by MUTATION (change one or two genes, e.g. drop a
     feature, switch ridge to trees) or CROSSOVER (mix genes from two
     good parents).
  3. Every child is scored by megatron_evaluator.py - the locked judge - and
     recorded with its parents and what changed, forming a family tree.
  4. Repeat. Good designs have children; bad ones don't.
Nothing here can touch the goal, the data, the lockbox, or the scoring.

WHEN TO OPEN THE LOCKBOX
Only after evolution has had a real run, only for your top 1-3 designs,
and only if their research t-stat clears the rising bar shown by
status. Each design gets exactly one look. If a winner fails the
lockbox, evolution overfit - that's valuable information, not a bug.
"""

import copy
import json
import random
import sys

import megatron_evaluator as ev
from megatron_formula import BINARY, UNARY, FormulaError, parse

STOCK_FEATURES = ["return_5d", "return_20d", "return_60d", "return_252d", "volatility_20d",
                  "volatility_60d", "rsi_14", "pct_from_52w_high", "dist_sma50", "dist_sma200",
                  "volume_ratio"]
MARKET_FEATURES = ["spy_return_20d", "spy_dist_sma200", "vix"]
EARNINGS_FEATURES = ["eps_surprise_pct", "sue", "days_since_earnings", "beat_streak"]
ALL_FEATURES = STOCK_FEATURES + MARKET_FEATURES + EARNINGS_FEATURES
FORMULA_LEAVES = STOCK_FEATURES + EARNINGS_FEATURES

GENES = {
    "model": ["ridge", "gbm"],
    "train_years": [2, 3, 5],
    "cs_rank": [True, False],
    "sector_neutral": [True, False],
    "ridge_alpha": [0.1, 1.0, 10.0, 100.0],
    "gbm_depth": [2, 3, 4, 6],
    "gbm_lr": [0.03, 0.05, 0.1],
    "gbm_iter": [100, 200, 400],
    "gbm_leaf": [50, 200, 1000],
}

# Generation zero: the simplest reasonable design. Everything evolution
# finds has to beat this, or it isn't worth its extra complexity.
BASELINE = dict(features=list(STOCK_FEATURES), formulas=[], model="ridge", train_years=3, cs_rank=True,
                sector_neutral=False, ridge_alpha=10.0, gbm_depth=3, gbm_lr=0.05,
                gbm_iter=200, gbm_leaf=200)
MIN_FEATURES = 2
MAX_FORMULAS = 4


def random_formula(rng, depth=2):
    """A random, always-valid sentence in the formula language. Leaves are
    features or (occasionally) zero; branches are operations."""
    if depth == 0 or rng.random() < 0.3:
        return "0" if rng.random() < 0.05 else rng.choice(FORMULA_LEAVES)
    kind = rng.choice(["unary", "binary", "binary", "binary", "rank"])
    if kind == "unary":
        return f"{rng.choice(sorted(UNARY))}({random_formula(rng, depth - 1)})"
    if kind == "rank":
        return f"{rng.choice(['rank', 'zscore', 'sector_rank'])}({random_formula(rng, depth - 1)})"
    a, b = random_formula(rng, depth - 1), random_formula(rng, depth - 1)
    return f"{rng.choice(sorted(BINARY))}({a}, {b})"


INTERACTION_TEMPLATES = [
    "mul({a}, sign({b}))",           # a's effect flips depending on b's side
    "mul(rank({a}), rank({b}))",     # a matters more when b is also high/low
    "mul({a}, {b})",
    "div({a}, abs({b}))",            # a scaled by b's size (e.g. return per unit of volatility)
    "sub(rank({a}), rank({b}))",     # a relative to b
    "mul({a}, gt({b}, 0))",          # a only counts when b is positive
]


def new_formula(rng):
    """Half the time: a two-feature interaction from a known-useful shape.
    Otherwise: a fully random tree, for ideas no template anticipates."""
    if rng.random() < 0.5:
        a, b = rng.sample(FORMULA_LEAVES, 2)
        return rng.choice(INTERACTION_TEMPLATES).format(a=a, b=b)
    for _ in range(50):
        text = random_formula(rng, depth=rng.choice([2, 3]))
        if "(" not in text:
            continue
        try:
            parse(text)
            return text
        except FormulaError:
            continue
    return "mul(return_20d, sign(volatility_20d))"


MODEL_GENES = {"ridge": {"ridge_alpha"}, "gbm": {"gbm_depth", "gbm_lr", "gbm_iter", "gbm_leaf"}}
SHARED_GENES = {"model", "train_years", "cs_rank", "sector_neutral"}


def active_genes(cfg):
    """Genes that actually change this design's behavior. Tree settings do
    nothing on a ridge model; mutating them would create a duplicate that
    still costs a trial and raises the bar for everything else."""
    genes = SHARED_GENES | MODEL_GENES[cfg["model"]]
    if not cfg.get("cs_rank", True):
        genes = genes - {"sector_neutral"}  # sector_neutral only matters when ranking
    return sorted(genes)


def _key(cfg):
    """Identity of a design: only the parts that affect behavior."""
    keep = set(active_genes(cfg)) | {"features"}
    canon = {k: cfg[k] for k in keep}
    canon["formulas"] = sorted(cfg.get("formulas", []))
    return json.dumps(canon, sort_keys=True)


def mutate(cfg, rng):
    child, notes = copy.deepcopy(cfg), []
    for _ in range(rng.choice([1, 2])):
        gene = rng.choice(active_genes(child) + ["features"] * 3 + ["formulas"] * 3)
        if gene == "formulas":
            forms = child.setdefault("formulas", [])
            if forms and (len(forms) >= MAX_FORMULAS or rng.random() < 0.4):
                gone = forms.pop(rng.randrange(len(forms)))
                notes.append(f"-formula {gone}")
            else:
                f = new_formula(rng)
                forms.append(f)
                notes.append(f"+formula {f}")
        elif gene == "features":
            unused = [f for f in ALL_FEATURES if f not in child["features"]]
            if unused and (rng.random() < 0.5 or len(child["features"]) <= MIN_FEATURES):
                f = rng.choice(unused)
                child["features"].append(f)
                notes.append(f"+{f}")
            else:
                f = rng.choice(child["features"])
                child["features"].remove(f)
                notes.append(f"-{f}")
        else:
            options = [v for v in GENES[gene] if v != child[gene]]
            if not options:
                continue  # gene has only one allowed value - nothing to mutate to
            child[gene] = rng.choice(options)
            notes.append(f"{gene}={child[gene]}")
    child["features"] = sorted(child["features"])
    return child, "mutate: " + (", ".join(notes) or "no-op")


def crossover(a, b, rng):
    child = {g: rng.choice([a[g], b[g]]) for g in GENES}
    pool = sorted(set(a["features"]) | set(b["features"]))
    feats = [f for f in pool if rng.random() < 0.5]
    while len(feats) < MIN_FEATURES:
        feats.append(rng.choice([f for f in pool if f not in feats]))
    child["features"] = sorted(feats)
    formula_pool = sorted(set(a.get("formulas", [])) | set(b.get("formulas", [])))
    child["formulas"] = [f for f in formula_pool if rng.random() < 0.5][:MAX_FORMULAS]
    return child, "crossover"


def _all_designs(conn):
    rows = conn.execute("SELECT id, config, fitness, generation FROM designs").fetchall()
    return [dict(id=r[0], cfg=json.loads(r[1]), fitness=r[2], generation=r[3]) for r in rows]


def baseline():
    conn = ev.connect()
    if conn.execute("SELECT COUNT(*) FROM designs").fetchone()[0]:
        print("[Evolve] baseline already exists - see: python megatron_evolve.py status")
        return
    r = ev.evaluate(BASELINE, conn, generation=0, change="baseline")
    print(f"[Evolve] baseline = design {r['id']}: mean IC {r['mean_ic']:.4f}, t {r['ic_t']:.2f}, "
          f"fitness {r['fitness']:.4f}")


def run(generations=5, pop_size=8, seed=None):
    conn = ev.connect()
    rng = random.Random(seed)
    designs = _all_designs(conn)
    if not designs:
        baseline()
        designs = _all_designs(conn)
    seen = {_key(d["cfg"]) for d in designs}
    gen = max(d["generation"] for d in designs)

    for _ in range(generations):
        gen += 1
        parents = sorted(designs, key=lambda d: d["fitness"], reverse=True)[:max(2, pop_size // 2)]
        made, attempts = 0, 0
        while made < pop_size and attempts < pop_size * 20:
            attempts += 1
            if len(parents) > 1 and rng.random() < 0.3:
                pa, pb = rng.sample(parents, 2)
                cfg, change = crossover(pa["cfg"], pb["cfg"], rng)
                pids = f"{pa['id']},{pb['id']}"
            else:
                pa = rng.choice(parents)
                cfg, change = mutate(pa["cfg"], rng)
                pids = str(pa["id"])
            if _key(cfg) in seen:
                continue  # don't waste a trial re-testing an identical design
            seen.add(_key(cfg))
            r = ev.evaluate(cfg, conn, generation=gen, parent_ids=pids, change=change)
            designs.append(dict(id=r["id"], cfg=cfg, fitness=r["fitness"], generation=gen))
            made += 1
        best = max(designs, key=lambda d: d["fitness"])
        print(f"[Evolve] generation {gen}: {made} new designs, best so far = design {best['id']} "
              f"(fitness {best['fitness']:.4f})")


def status(top=10):
    conn = ev.connect()
    n = conn.execute("SELECT COUNT(*) FROM designs").fetchone()[0]
    if not n:
        print("no designs yet - run: python megatron_evolve.py baseline")
        return
    bar = ev.required_t(conn)
    print(f"data source: {ev.store.SOURCE}" + ("" if ev.store.SURVIVORSHIP_FREE else "  (WARNING: survivorship-biased)"))
    print(f"designs tried: {n}   |   t-stat needed to count as real: {bar:.2f} (rises as more are tried)\n")
    print(f"{'id':>4} {'gen':>4} {'fitness':>9} {'mean IC':>8} {'t':>6}  {'feat':>4}  model   note")
    for r in conn.execute("SELECT id, generation, fitness, mean_ic, ic_t, n_features, config, change "
                          "FROM designs ORDER BY fitness DESC LIMIT ?", (top,)):
        cfg = json.loads(r[6])
        flag = "clears bar" if r[4] >= bar else ""
        print(f"{r[0]:>4} {r[1]:>4} {r[2]:>9.4f} {r[3]:>8.4f} {r[4]:>6.2f}  {r[5]:>4}  {cfg['model']:<6}  {flag}")
    opened = conn.execute("SELECT design_id, mean_ic, ic_t, passed FROM lockbox").fetchall()
    if opened:
        print("\nlockbox results (final, one look each):")
        for d, ic, t, p in opened:
            print(f"  design {d}: IC {ic:.4f}, t {t:.2f} -> {'PASSED' if p else 'FAILED (overfit)'}")


def seed(extra_features, formulas=()):
    """Test ONE specific idea directly: the baseline plus the given features
    and/or formulas. Counts as a trial like any other, and becomes a parent
    evolution can build on if it scores well."""
    conn = ev.connect()
    unknown = [f for f in extra_features if f not in ALL_FEATURES]
    if unknown:
        raise SystemExit(f"unknown feature(s): {unknown}. Known: {', '.join(ALL_FEATURES)}")
    cfg = copy.deepcopy(BASELINE)
    cfg["features"] = sorted(set(cfg["features"]) | set(extra_features))
    cfg["formulas"] = list(formulas)
    gen = conn.execute("SELECT COALESCE(MAX(generation), 0) FROM designs").fetchone()[0]
    note = "seed: +" + ", +".join(list(extra_features) + list(formulas))
    r = ev.evaluate(cfg, conn, generation=gen, change=note)
    print(f"[Evolve] {note} = design {r['id']}: mean IC {r['mean_ic']:.4f}, t {r['ic_t']:.2f}, "
          f"fitness {r['fitness']:.4f}   (bar is t {ev.required_t(conn):.2f})")


def show(design_id):
    conn = ev.connect()
    r = conn.execute("SELECT id, generation, fitness, mean_ic, ic_t, change, config FROM designs WHERE id = ?",
                     (design_id,)).fetchone()
    if r is None:
        print(f"no design {design_id}")
        return
    cfg = json.loads(r[6])
    print(f"design {r[0]} (generation {r[1]}): fitness {r[2]:.4f}, mean IC {r[3]:.4f}, t {r[4]:.2f}")
    print(f"  came from: {r[5]}")
    print(f"  model: {cfg['model']}, train_years: {cfg['train_years']}, cs_rank: {cfg['cs_rank']}, "
          f"sector_neutral: {cfg['sector_neutral']}")
    print(f"  features ({len(cfg['features'])}): {', '.join(cfg['features'])}")
    for f in cfg.get("formulas", []):
        print(f"  invented formula: {f}")


def tree(design_id):
    conn = ev.connect()
    frontier, depth, seen = [str(design_id)], 0, set()
    while frontier:
        nxt = []
        for did in frontier:
            if did in seen:
                continue
            seen.add(did)
            r = conn.execute("SELECT id, generation, fitness, change, parent_ids FROM designs WHERE id = ?",
                             (int(did),)).fetchone()
            if r is None:
                continue
            print(f"{'  ' * depth}design {r[0]} (gen {r[1]}, fitness {r[2]:.4f}): {r[3]}")
            nxt += [p for p in (r[4] or "").split(",") if p]
        frontier, depth = nxt, depth + 1


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd == "baseline":
        baseline()
    elif cmd == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 5)
    elif cmd == "status":
        status()
    elif cmd == "seed":
        args = sys.argv[2:]
        seed([a for a in args if "(" not in a], [a for a in args if "(" in a])
    elif cmd == "show":
        show(int(sys.argv[2]))
    elif cmd == "tree":
        tree(int(sys.argv[2]))
    elif cmd == "lockbox":
        r = ev.open_lockbox(int(sys.argv[2]), ev.connect())
        print(f"design {r['design_id']} on the lockbox: IC {r['mean_ic']:.4f}, t {r['ic_t']:.2f} -> "
              f"{'PASSED' if r['passed'] else 'FAILED (evolution overfit this one)'}")
    elif cmd == "reseal":
        reason = " ".join(sys.argv[2:]) or "no reason given"
        ev.reseal(ev.connect(), reason)
        print(f"constitution resealed. logged reason: {reason}")
    else:
        print(__doc__)
