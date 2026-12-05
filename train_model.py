"""
train_model.py - Train the Modified Jones model on 1,000+ companies and save the results
into the model/ folder, which app.py loads automatically.

Run it in Google Colab (see train_model_colab.ipynb) or on your laptop:

  Option A - free public SEC EDGAR data (no login needed):
      python train_model.py --source sec --years 2021-2025 --user-agent "Your Name you@bu.edu"

  Option B - WRDS Compustat, industry-specific coefficients (training only, as the course requires):
      python train_model.py --source wrds --wrds-csv compustat_funda.csv --user-agent "Your Name you@bu.edu"
      (or --wrds-username yourname to query WRDS directly with the `wrds` package)

Outputs (commit the whole model/ folder to GitHub):
  model/jones_coefficients.csv  - estimated a1, a2, a3 (all industries + each 2-digit SIC industry for WRDS)
                                  and the percentiles of abnormal accruals used as peer benchmarks
  model/screener_sample.csv     - latest-year SEC data for 1,000+ companies (powers the Screener tab)
  model/demo_panels.csv         - saved SEC data for a few demo tickers (back-up if the SEC is unreachable)
  model/training_summary.txt    - regression results to quote in your presentation
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

import jones_core as jc

MODEL_DIR = Path(__file__).parent / "model"
DEFAULT_DEMO_TICKERS = "AAPL,MSFT,NVDA,TSLA,AMZN,KO,WMT,GE,NFLX,SMCI"

WRDS_SQL = """
    select a.gvkey, a.fyear, a.datadate, a.at, a.sale, a.rect, a.ppent, a.ni, a.oancf, a.sich, b.sic
    from comp.funda as a
    left join comp.company as b on a.gvkey = b.gvkey
    where a.indfmt = 'INDL' and a.datafmt = 'STD' and a.popsrc = 'D' and a.consol = 'C'
      and a.curcd = 'USD' and a.fyear between {start} and {end}
"""


def parse_years(text: str) -> list:
    if "-" in text:
        start, end = (int(x) for x in text.split("-"))
        return list(range(start, end + 1))
    return [int(x) for x in text.split(",")]


def progress(frac: float, msg: str) -> None:
    print(f"  [{frac:4.0%}] {msg}", flush=True)


def load_wrds(args, years: list) -> pd.DataFrame:
    if args.wrds_csv:
        print(f"Reading WRDS Compustat export: {args.wrds_csv}")
        return pd.read_csv(args.wrds_csv, low_memory=False)
    import wrds  # pip install wrds  (asks for your WRDS password + Duo approval)
    db = wrds.Connection(wrds_username=args.wrds_username)
    # one extra year at the start so the first year has lagged values
    raw = db.raw_sql(WRDS_SQL.format(start=years[0] - 1, end=years[-1]))
    db.close()
    return raw


def save_demo_panels(get_json, ticker_table: pd.DataFrame, tickers: list) -> pd.DataFrame:
    rows = []
    for t in tickers:
        found = jc.find_company(t, ticker_table)
        if not found:
            print(f"  demo: {t} not found, skipped")
            continue
        cik, name = found
        panel = jc.company_panel(get_json(jc.SEC_COMPANYFACTS_URL.format(cik=cik)))
        prof = jc.company_profile(get_json, cik)
        panel = panel.reset_index()
        panel["ticker"], panel["cik"], panel["name"] = jc.normalize_ticker(t), cik, prof["name"] or name
        panel["sic"], panel["sic_description"], panel["fye"] = prof["sic"], prof["sic_description"], prof["fiscal_year_end"]
        rows.append(panel)
        print(f"  demo: {t} ({len(panel)} fiscal years)")
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def main() -> None:
    ap = argparse.ArgumentParser(description="Train the Modified Jones model on 1,000+ companies.")
    ap.add_argument("--source", choices=["sec", "wrds"], default="sec")
    ap.add_argument("--years", default=None, help="e.g. 2021-2025 (default: last 5 complete years)")
    ap.add_argument("--user-agent", default=jc.DEFAULT_USER_AGENT, help='"Your Name you@bu.edu" (required by the SEC)')
    ap.add_argument("--wrds-csv", default=None, help="Compustat Fundamentals Annual export (CSV)")
    ap.add_argument("--wrds-username", default=None)
    ap.add_argument("--min-industry-obs", type=int, default=jc.MIN_INDUSTRY_OBS)
    ap.add_argument("--demo-tickers", default=DEFAULT_DEMO_TICKERS)
    ap.add_argument("--skip-sec-extras", action="store_true", help="don't build screener/demo files")
    args = ap.parse_args()

    years = parse_years(args.years) if args.years else jc.default_training_years(5)
    MODEL_DIR.mkdir(exist_ok=True)
    client = jc.SecClient(args.user_agent)
    get_json = jc.memoize(client.get_json)

    # ---------------- 1. Build the training sample (1,000+ companies) ----------------
    if args.source == "sec":
        print(f"Building SEC EDGAR training sample for FY{years[0]}-FY{years[-1]} ...")
        sample = jc.build_sec_sample(get_json, years, progress=progress)
        source_label, group_col = "SEC EDGAR XBRL frames", None
    else:
        raw = load_wrds(args, years)
        sample = jc.build_compustat_sample(raw)
        sample = sample[sample["fyear"].between(years[0], years[-1])]
        source_label, group_col = "WRDS Compustat Fundamentals Annual", "sic2"

    n_firms = sample["firm_id"].nunique()
    print(f"Training sample: {len(sample):,} firm-years from {n_firms:,} companies")
    if n_firms < 1000:
        print("  WARNING: fewer than 1,000 companies - consider adding more years.")

    # ---------------- 2. Estimate the model ----------------
    coefs = jc.fit_modified_jones(sample, group_col=group_col, min_obs=args.min_industry_obs,
                                  source=source_label, years=f"FY{years[0]}-FY{years[-1]}")
    coefs.to_csv(MODEL_DIR / "jones_coefficients.csv", index=False)
    all_row = coefs[coefs["industry"] == "ALL"].iloc[0]

    summary = [
        "Modified Jones Model - training results",
        f"Source: {source_label}, FY{years[0]}-FY{years[-1]}",
        f"Firm-years: {int(all_row['n_obs']):,}   Companies: {int(all_row['n_firms']):,}",
        "",
        "All-industry regression: TA/A(t-1) = a1*1/A(t-1) + a2*dREV/A(t-1) + a3*PPE/A(t-1)",
        f"  a1 = {all_row['a1']:.4f}  (t = {all_row['t1']:.2f})",
        f"  a2 = {all_row['a2']:.4f}  (t = {all_row['t2']:.2f})",
        f"  a3 = {all_row['a3']:.4f}  (t = {all_row['t3']:.2f})",
        f"  R-squared = {all_row['r2']:.3f}",
        "",
        "Abnormal accrual percentiles (peer benchmarks, % of lagged assets):",
        "  " + "  ".join(f"{c}={all_row[c] * 100:+.1f}%" for c in jc.QCOLS),
        "",
        f"Industry-specific models estimated: {len(coefs) - 1}",
    ]
    (MODEL_DIR / "training_summary.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print("\n".join(summary))

    if args.skip_sec_extras:
        return

    # ---------------- 3. Screener sample + demo back-up (public SEC data) ----------------
    tickers = jc.load_ticker_table(get_json)
    latest = jc.latest_complete_year()
    print(f"\nBuilding screener sample for FY{latest} ...")
    screener = jc.build_sec_sample(get_json, [latest], progress=progress)
    screener = jc.attach_tickers(screener, tickers)
    keep = ["cik", "ticker", "name", "fyear", "assets", "assets_lag", "receivables", "receivables_lag", "ppe",
            "revenue", "revenue_lag", "net_income", "cfo", "total_accruals", "d_rev", "d_rec", "ta_scaled",
            "inv_assets", "drev_scaled", "drec_scaled", "ppe_scaled", "firm_id"]
    screener[keep].to_csv(MODEL_DIR / "screener_sample.csv", index=False)
    print(f"  saved {len(screener):,} companies to model/screener_sample.csv")

    print("\nSaving demo back-up data ...")
    demo = save_demo_panels(get_json, tickers, [t for t in args.demo_tickers.split(",") if t.strip()])
    if not demo.empty:
        demo.to_csv(MODEL_DIR / "demo_panels.csv", index=False)
    print("\nDone. Upload the model/ folder to your GitHub repo, and the app will use it automatically.")


if __name__ == "__main__":
    main()
