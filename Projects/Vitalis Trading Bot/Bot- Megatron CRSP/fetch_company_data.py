"""
fetch_company_data.py
========================

Pull any single company's real financial statements from SEC EDGAR, as
the three DataFrames damodaran_metrics.compute_metrics() and
damodaran_financials.compute_financial_metrics() both expect.

NO NEW API NEEDED. edgartools + SEC EDGAR's own public data API - the
same one already used by edgar_explore.py and damodaran_scan.py all
night - already covers every US public company by ticker. This file
doesn't add a new data source; it pulls the one already in use out
into its own small, reusable piece, the same instinct as
wiki_scraper.py: one shared implementation instead of the same fetch
logic duplicated across files.

USE THIS WHEN: you want ONE company's real data right now, to poke at
directly or feed straight into compute_metrics(), without running the
whole 500+ company scan in damodaran_scan.py.

    from fetch_company_data import fetch_statements
    income_df, balance_df, cashflow_df = fetch_statements("MSFT")

damodaran_scan.py imports this same function rather than keeping its
own copy - if SEC ever changes something about how filings need to be
pulled, it gets fixed here once, not in two places that can drift out
of sync.
"""

from edgar import Company, set_identity
from edgar.xbrl import XBRLS

set_identity("Your Name your.email@example.com")  # <-- your real info, same SEC requirement as every other file here

YEARS_OF_10KS = 8  # matches what's actually available for AAPL - not every company will have this many


def fetch_statements(ticker: str, n_years: int = YEARS_OF_10KS):
    """Pull and stitch n_years of 10-Ks for ANY US public company, by
    ticker. Returns (income_df, balance_df, cashflow_df) - drop these
    straight into damodaran_metrics.compute_metrics() or
    damodaran_financials.compute_financial_metrics()."""
    company = Company(ticker)
    filings = company.get_filings(form="10-K").head(n_years)
    if len(filings) < 3:
        raise ValueError(f"only {len(filings)} 10-Ks found for {ticker} - not enough history to compute a reliable average")

    xbrls = XBRLS.from_filings(filings)
    stitched = xbrls.statements
    income_df = stitched.income_statement().to_dataframe()
    balance_df = stitched.balance_sheet().to_dataframe()
    cashflow_df = stitched.cash_flow_statement().to_dataframe()
    return income_df, balance_df, cashflow_df


if __name__ == "__main__":
    import sys
    from damodaran_metrics import compute_metrics, average_reinvestment_rate

    ticker = sys.argv[1] if len(sys.argv) > 1 else "MSFT"
    print(f"[{ticker}] pulling {YEARS_OF_10KS} years of real 10-K data from EDGAR...")
    income_df, balance_df, cashflow_df = fetch_statements(ticker)
    print(f"[{ticker}] income statement: {income_df.shape}, balance sheet: {balance_df.shape}, "
          f"cash flow: {cashflow_df.shape}")

    metrics = compute_metrics(income_df, balance_df, cashflow_df)
    if metrics.empty:
        print(f"\n[{ticker}] no usable years - likely a financial company (see damodaran_financials.py "
              f"for that model instead) or missing line items this model needs.")
    else:
        print(f"\n{ticker} - Damodaran FCFF metrics, real data:")
        print(metrics.to_string(index=False))
        print(f"\n5-year average Reinvestment Rate: {average_reinvestment_rate(metrics):.1%}")
