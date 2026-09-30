# Megatron

**A research lab for the stock market that runs itself: it collects data, invents trading ideas, tests them honestly, and keeps only the ones that survive.**

Megatron is **not** a trading bot. It never buys or sells anything. Its job is to find out what actually works, and to refuse to believe things that don't.

---

## How it's organized: a small research team

| Role | What it does | Files |
|---|---|---|
| **The librarian** | Collects and organizes market history: prices, earnings surprises, which companies existed on each date | `megatron.py`, `megatron_crsp.py`, `megatron_earnings.py`, `megatron_universe.py`, `megatron_features.py` |
| **The scientist** | Comes up with ideas and tries them: different signals, different models, invented formulas | `megatron_evolve.py`, `megatron_formula.py`, `megatron_models.py` |
| **The judge** | Scores every idea on data it was never built on, and refuses to be fooled by luck | `megatron_evaluator.py` |
| **The notebook** | Remembers every idea ever tried, including every failure | `megatron.db`, `megatron_crsp.db` (local only, not on GitHub) |

**The one rule that makes it trustworthy: the scientist can never touch the judge.** The judge's files (the "constitution") are fingerprinted. If any of them changes, Megatron refuses to run until a human deliberately reseals it, and the reason is logged.

---

## How the judge stays honest

- **No lookahead.** Every feature on a given date uses only information available on that date. Earnings surprises only appear the trading day after they're reported.
- **Walk-forward testing with purging.** Ideas are trained on the past and tested on the future, and any training data whose outcome overlaps the test period is removed.
- **The lockbox.** The most recent two years are never used during research. A finished design can be tested on them exactly once.
- **A rising bar.** The more ideas are tried, the stronger the evidence required, because testing many ideas makes some look good by pure luck.
- **Simplicity wins ties.** More complex designs pay a penalty.

---

## Data sources

| Source | Used for | Notes |
|---|---|---|
| **CRSP via WRDS** | Research database (`megatron_crsp.py`) | Survivorship-free: includes companies that later failed or were acquired, with their delisting returns. Universe = the 500 largest US common stocks each month. Licensed for academic research only. Updated yearly, so it lags. |
| **yfinance** | Recent days and daily updates (`megatron.py`) | Today's index members only, so historical results on it are flattered by survivorship bias. Megatron prints a warning whenever it's in use. |
| **Alpha Vantage** | Earnings surprises (`megatron_earnings.py`) | Free tier: 25 companies per day. Key stored in `.env`, never in code. |

---

## Running it

Choose the database for each PowerShell session (default is yfinance):

```powershell
$env:MEGATRON_SOURCE = "crsp"
```

| Task | Command |
|---|---|
| Build the CRSP research database | `python megatron_crsp.py backfill 2011` |
| Build / update the yfinance database | `python megatron.py backfill` then daily `python megatron.py update` |
| Fetch earnings (daily, yfinance database) | `python megatron_earnings.py fetch` |
| What's in the database | `python megatron.py status` |
| First design (generation zero) | `python megatron_evolve.py baseline` |
| Evolve | `python megatron_evolve.py run 10` |
| Test one specific idea | `python megatron_evolve.py seed sue days_since_earnings` |
| Leaderboard and the current bar | `python megatron_evolve.py status` |
| Full recipe / family tree of a design | `python megatron_evolve.py show 7` / `tree 7` |
| One-time final exam | `python megatron_evolve.py lockbox 7` |
| After deliberately editing a protected file | `python megatron_evolve.py reseal "what changed and why"` |

**Secrets never go in code or on GitHub:** the Alpha Vantage key lives in `.env`, the WRDS password in PostgreSQL's `pgpass.conf`. Databases (`*.db`) and `.env` are in `.gitignore`.

---

## Where it stands

- **Working:** data pipelines, the constitution, evolution, the formula language, earnings features, the CRSP plug.
- **First real result:** on price-only data, evolution doubled the signal strength (mean IC 0.015 to 0.033) but did not clear the significance bar. Megatron correctly concluded it had not yet proven anything.
- **In progress:** earnings coverage (filling daily), the first full CRSP build.

## Where it's going

1. **The mind:** a local language model that reads the notebook and proposes targeted hypotheses instead of random ones.
2. **Forward tracking:** predictions saved before outcomes happen, scored afterward. A track record that can't be faked.
3. **Earnings from I/B/E/S** and fundamentals from Compustat, on the CRSP database.
4. **Much later, only if the track record earns it:** turning proven signals into strategies with costs and position sizing, paper trading first, a locked risk manager, and a human approving everything.

**The goal: a system that gets better at finding real edges over time, and that can be trusted because it's built to say "no" when the evidence isn't there.**
