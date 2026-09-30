"""
megatron_ibes.py - earnings surprises from IBES, for the CRSP research
database. PART OF THE CONSTITUTION (tamper-checked): it decides which
company each surprise belongs to and when.

    python megatron_ibes.py test          # link quality + Apple's latest surprises (seconds)
    python megatron_ibes.py load 2011     # load all surprises and build earnings features

WHY IBES INSTEAD OF ALPHA VANTAGE
IBES records the analyst consensus as it actually stood before each
announcement, for every covered company, back decades, with no daily
request limit. It's the source most earnings-drift research uses.

WHICH TABLE, AND WHY THE "u"
IBES keeps two versions of most tables. Tables ending in "u" (surpsumu)
are UNADJUSTED: actual EPS and the consensus exactly as they stood at
the time. The others are adjusted for later stock splits and then
rounded, which distorts small numbers badly (Apple's 1988 EPS of $0.84
shrinks to a fraction of a cent after its splits). A surprise is actual
minus consensus, so both must be on the same basis: surpsumu gives that.

LINKING IBES TO CRSP
IBES uses its own company codes. WRDS's link table maps them to CRSP
permanent IDs, with a validity window (sdate to edate) and a quality
score (1 is best). A surprise is only attached to a company if the link
was valid ON THE ANNOUNCEMENT DATE and the score is LINK_MAX_SCORE or
better. A wrong link would hand one company's earnings to another.

TIMING
Not decided here. Surprises go into the same `earnings` table the Alpha
Vantage version uses, and megatron_earnings.build_features() applies the
already-tested rule: visible from the first trading day AFTER the
announcement. IBES shows most large companies report after the close
(Apple: 4:31 PM), which is exactly the case that rule protects against.
"""

import sys

import pandas as pd

import megatron_crsp as crsp
import megatron_earnings as earn
import megatron_store as store

LINK_MAX_SCORE = 2          # 1 = best match; higher scores are progressively weaker matches
BATCH = 300                 # companies per request
TINY_CONSENSUS = 0.01       # below this, a surprise percentage is meaningless (dividing by ~0)

SURPRISE_SQL = """
    SELECT l.permno, s.ticker AS ibes_ticker, s.pyear, s.pmon, s.anndats,
           s.actual, s.surpmean, s.surpstdev, s.suescore
    FROM ibes.surpsumu s
    JOIN wrdsapps_link_crsp_ibes.ibcrsphist l
      ON l.ticker = s.ticker AND s.anndats BETWEEN l.sdate AND l.edate AND l.score <= %s
    WHERE s.measure = 'EPS' AND s.fiscalp = 'QTR'
      AND s.anndats BETWEEN %s AND %s AND l.permno = ANY(%s)
"""


def fetch_surprises(permnos, start, end):
    frames = []
    for i in range(0, len(permnos), BATCH):
        chunk = [int(p) for p in permnos[i:i + BATCH]]
        print(f"  IBES surprises: companies {i + 1}-{i + len(chunk)} of {len(permnos)}...")
        frames.append(crsp.query(SURPRISE_SQL, (LINK_MAX_SCORE, start, end, chunk)))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def to_earnings_rows(s: pd.DataFrame) -> pd.DataFrame:
    """Reshape IBES surprises into Megatron's standard `earnings` table,
    keyed by the CRSP ID ("P14593"), so the tested feature builder can use them."""
    s = s.dropna(subset=["actual", "surpmean", "anndats"]).copy()
    surprise = s["actual"] - s["surpmean"]
    pct = (100 * surprise / s["surpmean"].abs()).where(s["surpmean"].abs() >= TINY_CONSENSUS)
    return pd.DataFrame({
        "ticker": "P" + s["permno"].astype(int).astype(str),
        "fiscal_date_ending": s["pyear"].astype(int).astype(str) + "-" + s["pmon"].astype(int).astype(str).str.zfill(2),
        "reported_date": pd.to_datetime(s["anndats"]).dt.strftime("%Y-%m-%d"),
        "report_time": None,
        "reported_eps": s["actual"],
        "estimated_eps": s["surpmean"],
        "surprise": surprise,
        "surprise_pct": pct,
    })


def load(start_year: int, end: str = "2025-12-31"):
    conn = crsp.use_crsp_db()
    conn.executescript(earn.SCHEMA)
    permnos = sorted(int(p) for (p,) in conn.execute("SELECT DISTINCT permno FROM crsp_universe"))
    if not permnos:
        raise SystemExit("no CRSP universe yet - run: python megatron_crsp.py backfill 2011")
    start = f"{start_year - 3}-01-01"  # 3 extra years so SUE has past surprises to compare against
    raw = fetch_surprises(permnos, start, end)
    rows = to_earnings_rows(raw)
    conn.execute("DELETE FROM earnings")
    conn.commit()
    n = store.insert_ignore(conn, "earnings", rows)
    covered = rows["ticker"].nunique()
    print(f"[IBES] {n:,} quarterly surprises for {covered} of {len(permnos)} companies")
    earn.build_features(conn)
    store.log_run(conn, "ibes load", n, f"{covered} companies")


def test():
    scores = crsp.query("SELECT score, COUNT(*) AS links FROM wrdsapps_link_crsp_ibes.ibcrsphist "
                        "GROUP BY score ORDER BY score")
    print("[IBES] link quality (score 1 = best; Megatron keeps <= %d):" % LINK_MAX_SCORE)
    print(scores.to_string(index=False))
    apple = to_earnings_rows(fetch_surprises([14593], "2024-01-01", "2026-12-31"))
    print("\n[IBES] Apple's latest quarterly EPS surprises:")
    print(apple.sort_values("reported_date").tail(4)[
        ["reported_date", "reported_eps", "estimated_eps", "surprise", "surprise_pct"]].to_string(index=False))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "test"
    if cmd == "load":
        load(int(sys.argv[2]) if len(sys.argv) > 2 else 2011)
    else:
        test()
