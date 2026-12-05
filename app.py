"""
AC420 Team Project - Earnings Manipulation Detector (Modified Jones Model)
Boston University Questrom School of Business - Fall 2026

Type any US-listed ticker -> the app pulls the company's 10-K data from SEC EDGAR,
measures its accruals, and compares them with what the Modified Jones model
(trained on 1,000+ companies) says is "normal". Large unexplained (abnormal)
accruals are a classic red flag for earnings manipulation.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import jones_core as jc

# =====================================================================
# EDIT THESE BEFORE YOU DEPLOY
# =====================================================================
APP_TITLE = "Earnings Manipulation Detector"
TEAM = "Mathias Daniel & PARTNER NAME"
GITHUB_URL = "https://github.com/YOUR_GITHUB_USERNAME/YOUR_REPO_NAME"
COLAB_URL = ""  # paste your shared Colab training-notebook link here (leave "" if you did not use Colab)
SEC_USER_AGENT = "Mathias Daniel YOUR_BU_EMAIL@bu.edu"  # the SEC requires your name + a real e-mail
# =====================================================================

BASE_DIR = Path(__file__).parent
MODEL_DIR = BASE_DIR / "model"
COEF_FILE = MODEL_DIR / "jones_coefficients.csv"
SCREENER_FILE = MODEL_DIR / "screener_sample.csv"
DEMO_FILE = MODEL_DIR / "demo_panels.csv"
SOURCE_FILES = ["app.py", "jones_core.py", "train_model.py", "requirements.txt"]

RISK_STYLE = {
    "High": ("🔴", st.error),
    "Elevated": ("🟠", st.warning),
    "Normal": ("🟢", st.success),
    "Unusually negative": ("🔵", st.info),
}

st.set_page_config(page_title=APP_TITLE, page_icon="🔎", layout="wide")


# ---------------------------------------------------------------------
# Data access (cached so the SEC is not hit on every click)
# ---------------------------------------------------------------------
def user_agent() -> str:
    # Optional: add SEC_USER_AGENT = "Name email" in Streamlit Cloud -> Settings -> Secrets
    # (Streamlit exposes root-level secrets as environment variables).
    return os.environ.get("SEC_USER_AGENT") or SEC_USER_AGENT


@st.cache_resource
def sec_client() -> jc.SecClient:
    return jc.SecClient(user_agent())


@st.cache_data(ttl=24 * 3600, show_spinner=False, max_entries=300)
def sec_json(url: str):
    return sec_client().get_json(url)


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def ticker_table() -> pd.DataFrame:
    return jc.load_ticker_table(sec_json)


@st.cache_data(
    ttl=7 * 24 * 3600,
    show_spinner="Training the Modified Jones model on 1,000+ companies from SEC EDGAR "
                 "(first run only - about a minute)...",
)
def get_model() -> pd.DataFrame:
    """Pre-trained coefficients from model/ if present; otherwise train live on SEC data."""
    if COEF_FILE.exists():
        return pd.read_csv(COEF_FILE, dtype={"industry": str})
    years = jc.default_training_years(3)
    sample = jc.build_sec_sample(sec_json, years)
    if len(sample) < 500:
        raise jc.SecError("Not enough SEC data was downloaded to train the model. Please try again.")
    return jc.fit_modified_jones(
        sample, source="SEC EDGAR XBRL frames (trained live)", years=f"FY{years[0]}-FY{years[-1]}"
    )


@st.cache_data(ttl=24 * 3600, show_spinner="Downloading the latest SEC data for every US company (first run only)...")
def load_screener_sample():
    if SCREENER_FILE.exists():
        return pd.read_csv(SCREENER_FILE), "Saved SEC EDGAR snapshot (model/screener_sample.csv)"
    year = jc.latest_complete_year()
    sample = jc.build_sec_sample(sec_json, [year])
    try:
        sample = jc.attach_tickers(sample, ticker_table())
    except jc.SecError:
        sample["ticker"] = ""
    return sample, f"SEC EDGAR XBRL frames, FY{year} (live)"


@st.cache_data(show_spinner=False)
def load_demo_panels() -> pd.DataFrame:
    if DEMO_FILE.exists():
        return pd.read_csv(DEMO_FILE, parse_dates=["fiscal_year_end"])
    return pd.DataFrame()


def demo_company(ticker: str):
    """Offline back-up: a saved SEC snapshot for a few tickers (made by train_model.py)."""
    demo = load_demo_panels()
    if demo.empty:
        return None
    rows = demo[demo["ticker"] == ticker]
    if rows.empty:
        return None
    first = rows.iloc[0]
    profile = {
        "cik": int(first["cik"]),
        "name": str(first["name"]),
        "sic": int(first["sic"]) if pd.notna(first["sic"]) else None,
        "sic_description": str(first.get("sic_description", "") or ""),
        "fiscal_year_end": str(first.get("fye", "") or ""),
    }
    panel = rows.set_index("fiscal_year_end")[jc.PANEL_FIELDS].sort_index()
    return {
        "ticker": ticker,
        "profile": profile,
        "vars": jc.add_model_variables(panel),
        "data_source": "Saved SEC EDGAR snapshot (model/demo_panels.csv)",
    }


def analyze_company(ticker: str) -> dict:
    t = jc.normalize_ticker(ticker)
    try:
        found = jc.find_company(t, ticker_table())
        if found is None:
            raise LookupError(
                f"'{ticker}' is not in the SEC's list of US-listed companies. Check the spelling "
                "(e.g. BRK-B, not BRK.B) or try another ticker."
            )
        cik, name = found
        facts = sec_json(jc.SEC_COMPANYFACTS_URL.format(cik=cik))
        profile = jc.company_profile(sec_json, cik)
        profile["name"] = profile["name"] or name
        panel = jc.company_panel(facts)
        return {"ticker": t, "profile": profile, "vars": jc.add_model_variables(panel),
                "data_source": "SEC EDGAR XBRL company facts (live)"}
    except jc.SecError as exc:
        backup = demo_company(t)
        if backup:
            backup["note"] = f"Live SEC data was unavailable ({exc}). Showing a saved snapshot instead."
            return backup
        raise


# ---------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------
def ordinal(x: float) -> str:
    n = int(round(x))
    suffix = "th" if 11 <= n % 100 <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def verdict_text(name: str, fy: int, da: float, pct: float, risk: str, peers: str) -> str:
    base = f"In FY{fy}, **{name}** had abnormal accruals of **{da:+.1%} of total assets** - higher than about **{pct:.0f}%** of {peers}. "
    if risk == "High":
        return base + ("Reported earnings were far higher than its cash flows and business activity can explain. "
                       "**This is a red flag** that deserves a closer look at revenue recognition, receivables and "
                       "reserves. It is *not* proof of manipulation.")
    if risk == "Elevated":
        return base + ("Earnings are noticeably ahead of cash flow. Not alarming on its own, but worth monitoring - "
                       "especially if it repeats for several years.")
    if risk == "Unusually negative":
        return base + ("Accruals are far *below* normal: earnings are much lower than the model predicts. This can "
                       "signal a 'big bath' (large write-offs now that make future earnings look better), "
                       "conservative accounting, or one-time charges.")
    return base + "That is within the normal range for US companies - no accrual red flag."


def render_analysis(result: dict, coefs: pd.DataFrame, use_industry: bool) -> None:
    prof = result["profile"]
    ticker = result["ticker"]
    coef_row, model_label = jc.select_coefficients(coefs, prof.get("sic"), use_industry)
    rows = jc.scorable_rows(result["vars"])
    if rows.empty:
        st.warning(
            f"Not enough annual 10-K data for {ticker} to run the model (it needs at least two "
            "consecutive fiscal years of assets, revenue, PPE, net income and operating cash flow). "
            "Foreign companies filing 20-F reports under IFRS are not covered."
        )
        return
    scored = jc.score(rows, coef_row)
    labels = [f"FY{y}" for y in scored["fyear"]]
    latest = scored.iloc[-1]
    emoji, box = RISK_STYLE.get(latest["risk"], ("⚪", st.info))

    st.subheader(f"{prof['name']} ({ticker})")
    sic_txt = f"SIC {prof['sic']} - {prof['sic_description']}" if prof.get("sic") else "SIC n/a"
    st.caption(f"CIK {prof['cik']} · {sic_txt} · Fiscal year ends {prof.get('fiscal_year_end') or 'n/a'} · "
               f"Data: {result['data_source']} · {model_label}")
    if result.get("note"):
        st.info(result["note"])
    if jc.is_financial(prof.get("sic")):
        st.warning("This looks like a bank, insurer or other financial firm (SIC 6000-6999). Accrual models are "
                   "designed for industrial companies, so treat these results with extra caution.")
    if bool(latest.get("rec_missing", False)):
        st.info("Accounts receivable are not reported for this company, so the change in receivables is set to 0 "
                "(the model reduces to the original Jones model).")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(f"Abnormal accruals FY{int(latest['fyear'])}", f"{latest['da']:+.1%}",
              help="Discretionary accruals as a % of last year's total assets.")
    m2.metric("Percentile vs. peers", ordinal(latest["da_percentile"]),
              help="Share of peer companies in the training sample (its industry, or all 1,000+ firms) with lower abnormal accruals.")
    m3.metric("Risk level", f"{emoji} {latest['risk']}",
              help="High >= 95th percentile, Elevated >= 90th, Unusually negative <= 5th.")
    m4.metric(f"{len(scored)}-year average", f"{scored['da'].mean():+.1%}",
              help="Persistent positive abnormal accruals are more worrying than a single year.")

    peers = (f"companies in its industry (2-digit SIC {coef_row['industry']}) in our training sample"
             if str(coef_row["industry"]) != "ALL" else "the 1,000+ companies in our training sample")
    box(verdict_text(prof["name"], int(latest["fyear"]), latest["da"], latest["da_percentile"], latest["risk"], peers))

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Abnormal accruals vs. red-flag thresholds**")
        chart = pd.DataFrame({
            "Abnormal accruals": scored["da"].to_numpy() * 100,
            "95th pct. (High)": float(coef_row["q95"]) * 100,
            "90th pct. (Elevated)": float(coef_row["q90"]) * 100,
            "5th pct. (Unusually negative)": float(coef_row["q05"]) * 100,
        }, index=pd.Index(labels, name="Fiscal year"))
        st.line_chart(chart, x_label="Fiscal year", y_label="% of lagged total assets")
    with c2:
        st.markdown("**Where total accruals come from**")
        bars = pd.DataFrame({
            "Normal (explained by the model)": scored["nda"].to_numpy() * 100,
            "Abnormal (unexplained)": scored["da"].to_numpy() * 100,
        }, index=pd.Index(labels, name="Fiscal year"))
        st.bar_chart(bars, x_label="Fiscal year", y_label="% of lagged total assets")
        st.caption("The two bars add up to total accruals (net income - operating cash flow).")

    table = pd.DataFrame({
        "Fiscal year": labels,
        "Period end": scored.index.strftime("%Y-%m-%d"),
        "Total assets t-1 ($M)": scored["assets_lag"].round(1),
        "Revenue ($M)": scored["revenue"].round(1),
        "Change in revenue ($M)": scored["d_rev"].round(1),
        "Change in receivables ($M)": scored["d_rec"].round(1),
        "Net PPE ($M)": scored["ppe"].round(1),
        "Net income ($M)": scored["net_income"].round(1),
        "Operating cash flow ($M)": scored["cfo"].round(1),
        "Total accruals ($M)": scored["total_accruals"].round(1),
        "Total accruals (% assets)": (scored["ta_scaled"] * 100).round(2),
        "Normal accruals (% assets)": (scored["nda"] * 100).round(2),
        "Abnormal accruals (% assets)": (scored["da"] * 100).round(2),
        "Peer percentile": scored["da_percentile"].round(0),
        "Risk": scored["risk"],
    })
    st.markdown("**Year-by-year calculation**")
    st.dataframe(table, hide_index=True)
    st.download_button("⬇️ Download these results (CSV)", table.to_csv(index=False).encode("utf-8"),
                       file_name=f"{ticker}_modified_jones.csv", mime="text/csv")

    with st.expander("🔧 Model details: coefficients used for this company"):
        a1, a2, a3 = float(coef_row["a1"]), float(coef_row["a2"]), float(coef_row["a3"])
        st.latex(
            rf"NDA_t = {a1:.3f}\cdot\frac{{1}}{{A_{{t-1}}}} {a2:+.3f}\cdot\frac{{\Delta REV_t-\Delta REC_t}}{{A_{{t-1}}}} "
            rf"{a3:+.3f}\cdot\frac{{PPE_t}}{{A_{{t-1}}}}"
        )
        details = pd.DataFrame({
            "Coefficient": ["a1 (1 / lagged assets)", "a2 (change in revenue)", "a3 (PPE)"],
            "Estimate": [a1, a2, a3],
            "t-statistic": [float(coef_row["t1"]), float(coef_row["t2"]), float(coef_row["t3"])],
        })
        st.dataframe(details.round(4), hide_index=True)
        st.caption(f"{model_label} · R² = {float(coef_row['r2']):.3f} · Training data: {coef_row['source']} "
                   f"({coef_row['years']}) · Assets in $ millions.")


def render_screener(sample: pd.DataFrame, coefs: pd.DataFrame, source: str) -> None:
    coef_row = coefs[coefs["industry"].astype(str) == "ALL"].iloc[0]
    scored = jc.score(sample, coef_row)
    year = int(scored["fyear"].max())
    scored = scored[scored["fyear"] == year].copy()
    for col in ["ticker", "name"]:
        if col not in scored:
            scored[col] = ""
        scored[col] = scored[col].fillna("")

    n = len(scored)
    n_high = int((scored["risk"] == "High").sum())
    n_elev = int((scored["risk"] == "Elevated").sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Companies screened", f"{n:,}")
    c2.metric("🔴 High risk", f"{n_high:,}", f"{n_high / n:.1%} of firms", delta_color="off")
    c3.metric("🟠 Elevated", f"{n_elev:,}", f"{n_elev / n:.1%} of firms", delta_color="off")
    c4.metric("Median abnormal accruals", f"{scored['da'].median():+.1%}")
    st.caption(f"FY{year} · Data: {source} · Scored with the all-industry model.")

    st.markdown("**Distribution of abnormal accruals across all companies**")
    edges = np.arange(-30, 32.5, 2.5)
    clipped = np.clip(scored["da"].to_numpy() * 100, -29.99, 29.99)
    counts, _ = np.histogram(clipped, bins=edges)
    hist = pd.DataFrame({"Number of companies": counts},
                        index=pd.Index((edges[:-1] + 1.25).round(2), name="Abnormal accruals (% of assets)"))
    st.bar_chart(hist, x_label="Abnormal accruals (% of lagged assets; tails grouped at ±30%)",
                 y_label="Number of companies")

    f1, f2 = st.columns([2, 1])
    risks = f1.multiselect("Show risk levels", ["High", "Elevated", "Normal", "Unusually negative"],
                           default=["High", "Elevated"])
    search = f2.text_input("Search company or ticker", "")
    view = scored[scored["risk"].isin(risks)]
    if search.strip():
        s = search.strip().upper()
        view = view[view["ticker"].str.upper().str.contains(s, regex=False)
                    | view["name"].str.upper().str.contains(s, regex=False)]
    view = view.sort_values("da", ascending=False)
    out = pd.DataFrame({
        "Ticker": view["ticker"],
        "Company": view["name"],
        "Abnormal accruals (% assets)": (view["da"] * 100).round(2),
        "Peer percentile": view["da_percentile"].round(0),
        "Risk": view["risk"],
        "Total assets t-1 ($M)": view["assets_lag"].round(1),
        "Revenue ($M)": view["revenue"].round(1),
    })
    st.markdown(f"**{len(out):,} companies match** (sorted from highest abnormal accruals)")
    st.dataframe(out, hide_index=True, height=420)
    st.download_button("⬇️ Download screener results (CSV)", out.to_csv(index=False).encode("utf-8"),
                       file_name=f"modified_jones_screener_FY{year}.csv", mime="text/csv")
    st.caption("Tip: copy a ticker from this list into the Company Analyzer tab to see its year-by-year detail.")


# ---------------------------------------------------------------------
# Page layout
# ---------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Settings")
    use_industry = st.toggle(
        "Use industry-specific coefficients",
        value=True,
        help="When the model was trained with industry codes (WRDS Compustat), each company is compared with "
             "its own 2-digit SIC industry. Otherwise the all-industry model is used.",
    )
    st.divider()
    st.markdown(f"**{APP_TITLE}**  \nAC420 Intro to Financial Analytics  \nBoston University Questrom  \n{TEAM}")

st.title("🔎 Earnings Manipulation Detector")
st.markdown("Spot companies whose reported profits run far ahead of their cash flows, using the "
            "**Modified Jones Model** trained on **1,000+ US companies**.")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1. Company Analyzer",
    "2. Screen 1,000+ Companies",
    "3. App Source Code",
    "4. Sources & AI Attribution",
    "5. Theory & Help",
])

# ==========================================
# TAB 1: COMPANY ANALYZER
# ==========================================
with tab1:
    st.header("Is this company's profit backed by cash?")
    st.markdown("Enter a US stock ticker. The app downloads the company's 10-K data from SEC EDGAR, "
                "calculates its **abnormal accruals**, and compares them with 1,000+ other companies.")
    with st.form("analyze_form"):
        col_in, col_btn = st.columns([3, 1], vertical_alignment="bottom")
        ticker_in = col_in.text_input("Stock ticker", value="AAPL", max_chars=10,
                                      help="Examples: AAPL, MSFT, NVDA, TSLA, KO, WMT, GE, NFLX")
        submitted = col_btn.form_submit_button("Analyze", type="primary")
    st.caption("Try: AAPL · MSFT · NVDA · TSLA · AMZN · KO · WMT · GE · NFLX")

    if submitted and ticker_in.strip():
        try:
            with st.spinner(f"Downloading {jc.normalize_ticker(ticker_in)}'s 10-K data from SEC EDGAR..."):
                st.session_state["result"] = analyze_company(ticker_in)
            st.session_state.pop("error", None)
        except LookupError as exc:
            st.session_state["error"] = str(exc)
            st.session_state.pop("result", None)
        except jc.SecError as exc:
            st.session_state["error"] = f"SEC EDGAR could not be reached right now: {exc}"
            st.session_state.pop("result", None)

    if st.session_state.get("error"):
        st.error(st.session_state["error"])
    elif st.session_state.get("result"):
        try:
            render_analysis(st.session_state["result"], get_model(), use_industry)
        except jc.SecError as exc:
            st.error(f"The model could not be loaded: {exc}")

# ==========================================
# TAB 2: SCREENER (1,000+ COMPANIES)
# ==========================================
with tab2:
    st.header("Screen 1,000+ companies at once")
    st.markdown("Runs the Modified Jones model on **every US company** with complete 10-K data for the latest "
                "fiscal year and ranks them by abnormal accruals. Companies at the top have the biggest gap "
                "between reported earnings and what their business activity explains.")
    if st.button("Run the screener", type="primary"):
        st.session_state["screener_on"] = True
    if st.session_state.get("screener_on"):
        try:
            screener_sample, screener_source = load_screener_sample()
            render_screener(screener_sample, get_model(), screener_source)
        except jc.SecError as exc:
            st.error(f"SEC EDGAR could not be reached right now: {exc}")

# ==================================================================================
# TAB 3: (A) GITHUB LINK, (B) COLAB CODE (IF USED), (C) ACTUAL STREAMLIT PYTHON CODE
# ==================================================================================
with tab3:
    st.header("Full Application Source Code")
    st.markdown(f"🔗 **GitHub repository:** [{GITHUB_URL}]({GITHUB_URL})")
    if COLAB_URL:
        st.markdown(f"📓 **Colab notebook used to train the model on 1,000+ companies:** [{COLAB_URL}]({COLAB_URL})")
    st.info("Below is all of the Python code powering this app, read directly from the files deployed from our "
            "GitHub repository - so it always matches the running version.")
    for fname in SOURCE_FILES:
        path = BASE_DIR / fname
        with st.expander(f"📄 {fname}", expanded=(fname == "app.py")):
            if path.exists():
                st.code(path.read_text(encoding="utf-8"),
                        language="python" if fname.endswith(".py") else "text", line_numbers=True)
            else:
                st.warning(f"{fname} was not found in the deployed repository.")

# ==========================================
# TAB 4: CODE SOURCES & ATTRIBUTION
# ==========================================
with tab4:
    st.header("Sources, Data, Libraries & AI Attribution")
    st.subheader("1. AI assistance")
    st.markdown(
        """
* **Claude (Anthropic):** generated the first draft of the app code (the Streamlit tab layout, SEC EDGAR
  data download functions, the Modified Jones estimation and scoring functions, and the training script),
  and helped draft explanatory text. **Our team** chose the research question and model, reviewed and tested the
  code, ran the training, checked results against the original papers, and wrote/edited the final explanations.
* *(Add any other AI tools you used and what they did.)*
"""
    )
    st.subheader("2. Data sources")
    st.markdown(
        """
* **SEC EDGAR XBRL APIs (public domain, free):** `companyfacts` (each company's 10-K numbers),
  `frames` (one value per company for every US filer, used to train the model on 1,000+ companies),
  `submissions` (industry SIC code, fiscal year end) and `company_tickers.json` (ticker → CIK).
  *Reference: [SEC EDGAR API documentation](https://www.sec.gov/search-filings/edgar-application-programming-interfaces)*
* **WRDS Compustat Fundamentals Annual** *(only if used)*: used **only for model training** (estimating
  industry coefficients), as required by the course. Only the estimated coefficients are stored in this app -
  no raw WRDS data is published.
"""
    )
    st.subheader("3. Academic & financial references")
    st.markdown(
        """
* Jones, J. J. (1991). Earnings management during import relief investigations. *Journal of Accounting
  Research*, 29(2), 193-228. - the original accruals model.
* Dechow, P. M., Sloan, R. G., & Sweeney, A. P. (1995). Detecting earnings management. *The Accounting Review*,
  70(2), 193-225. - the **Modified** Jones model (subtracting the change in receivables).
* Kothari, S. P., Leone, A. J., & Wasley, C. E. (2005). Performance matched discretionary accrual measures.
  *Journal of Accounting and Economics*, 39(1), 163-197. - cross-sectional estimation and its limitations.
* Beneish, M. D. (1999). The detection of earnings manipulation. *Financial Analysts Journal*, 55(5), 24-36. -
  the M-Score, the alternative model we considered.
* AC420 lecture materials (Prof. Wysocki): "Abnormal" patterns in accounting data / earnings management, and the
  Streamlit app requirements and example app (https://ac420example.streamlit.app/), whose 4-tab structure we followed.
"""
    )
    st.subheader("4. Open-source libraries")
    st.markdown(
        """
* **Streamlit** - web app, tabs, forms, metrics, charts. *[docs.streamlit.io](https://docs.streamlit.io)*
* **pandas** - data cleaning, merging and time-series panels. *[pandas.pydata.org](https://pandas.pydata.org)*
* **NumPy** - OLS regression (least squares), percentiles. *[numpy.org](https://numpy.org)*
* **requests** - downloading data from the SEC APIs. *[requests.readthedocs.io](https://requests.readthedocs.io)*
"""
    )

# ==========================================
# TAB 5: THEORY & HELP PAGE
# ==========================================
with tab5:
    st.header("How the Detector Works - and How to Use It")

    st.subheader("The 30-second version")
    st.markdown(
        """
A company's **profit** and its **cash** should move together over time. When profits are high but cash isn't
coming in, the gap is made of **accruals** - accounting estimates such as revenue booked before the customer pays.
Some accruals are perfectly normal for a growing business. This app estimates how much of a company's accruals
are **normal**, and flags the part that is **abnormal** - the part managers have the most discretion over.
"""
    )
    with st.expander("For management: why should we care?"):
        st.markdown(
            """
* Earnings manipulation destroys value: restatements, SEC enforcement, lawsuits and stock-price crashes.
* Auditors, short sellers, lenders and regulators use accrual screens like this one to decide where to look first.
* Managers have **incentives** to inflate earnings: bonuses tied to EPS, beating analyst forecasts, avoiding debt-covenant
  violations, and raising equity or selling insider shares at a high price.
"""
        )
    with st.expander("For customers / investors: what does the result mean?"):
        st.markdown(
            """
* 🟢 **Normal** - earnings are in line with cash flow and business activity.
* 🟠 **Elevated** (above the 90th percentile) - earnings are noticeably ahead of cash. Watch it, especially if it repeats.
* 🔴 **High** (above the 95th percentile) - a red flag worth investigating. **It is not proof of fraud.**
* 🔵 **Unusually negative** (below the 5th percentile) - earnings far below normal: possible "big bath" write-offs,
  conservative accounting, or one-time charges.
"""
        )

    st.subheader("1. Accruals: where manipulation hides")
    st.latex(r"\text{Net income} = \text{Operating cash flow} + \text{Total accruals}")
    st.latex(r"TA_t = NI_t - CFO_t")
    st.markdown("Total accruals (TA) include changes in receivables, inventory, payables and depreciation. Because they "
                "rely on estimates, they are where earnings can be managed.")

    st.subheader("2. The Jones model: what accruals are 'normal'?")
    st.markdown("Jones (1991) explains normal accruals with business activity: sales growth (more working capital) "
                "and fixed assets (more depreciation). Everything is divided by last year's total assets so "
                "large and small companies can be compared:")
    st.latex(
        r"\frac{TA_{i,t}}{A_{i,t-1}} = \alpha_1\frac{1}{A_{i,t-1}} + \alpha_2\frac{\Delta REV_{i,t}}{A_{i,t-1}}"
        r" + \alpha_3\frac{PPE_{i,t}}{A_{i,t-1}} + \varepsilon_{i,t}"
    )

    st.subheader("3. The Modified Jones model (Dechow, Sloan & Sweeney, 1995)")
    st.markdown(
        r"""
The original model treats all revenue growth as normal - but booking **fake credit sales** is one of the
easiest ways to manipulate earnings. The modified model assumes that growth in **receivables** (sales not yet paid
in cash) is *not* automatically normal, so it subtracts the change in receivables ($\Delta REC$) when computing
normal accruals:
"""
    )
    st.latex(
        r"NDA_{i,t} = \hat\alpha_1\frac{1}{A_{i,t-1}} + \hat\alpha_2\frac{\Delta REV_{i,t}-\Delta REC_{i,t}}{A_{i,t-1}}"
        r" + \hat\alpha_3\frac{PPE_{i,t}}{A_{i,t-1}}"
    )
    st.latex(r"DA_{i,t} = \frac{TA_{i,t}}{A_{i,t-1}} - NDA_{i,t}")
    st.markdown(
        r"""
* $NDA$ = non-discretionary (normal) accruals, $DA$ = discretionary (abnormal) accruals.
* $A_{t-1}$ = lagged total assets, $\Delta REV$ = change in revenue, $\Delta REC$ = change in accounts receivable,
  $PPE$ = net property, plant & equipment.
"""
    )

    st.subheader("4. How this app trains the model on 1,000+ companies")
    st.markdown(
        """
1. **Training data.** For each recent fiscal year we collect the six inputs for **every US company** with complete
   10-K data (thousands of firms) from the SEC's XBRL *frames* API - or, for industry-specific coefficients, from
   WRDS Compustat (used for training only).
2. **Cleaning.** Companies with less than $10M of assets are dropped (dividing by tiny assets creates extreme values),
   financial firms are excluded where industry codes are available, and all variables are winsorized at the 1st and
   99th percentiles to limit the effect of outliers.
3. **Estimation.** We run an OLS regression of scaled total accruals on the three Jones variables
   (no constant, as in Jones 1991) to estimate α1, α2 and α3 - across all companies, and by 2-digit SIC industry
   when industry codes are available.
4. **Peer benchmark.** We compute every training company's abnormal accruals and save the percentiles
   (1st ... 99th). Your company's result is ranked against this distribution.
5. **Scoring.** For the ticker you enter, the app pulls the numbers **as first reported** in each 10-K (restatements
   later "clean up" manipulated numbers), applies the coefficients, and computes abnormal accruals for every year.
"""
    )

    st.subheader("5. Limitations (read before drawing conclusions)")
    st.markdown(
        """
* **A flag is not proof.** Fast-growing, restructuring or acquisitive companies can have large abnormal accruals for
  legitimate reasons (Kothari et al., 2005).
* **Accrual models have limited power** - they miss many manipulations and flag some honest firms (false positives).
* **Accruals reverse.** Inflated earnings today usually come back as lower earnings later, so look at several years.
* **Industry differences.** Use industry coefficients when available; the all-industry model is a rougher benchmark.
* **Data.** XBRL tags differ across companies; acquisitions and divestitures distort changes in revenue and
  receivables; foreign IFRS filers (20-F) and most banks/insurers are not covered.
* **Ethics.** Results describe accounting patterns, not anyone's intent. Do not publicly accuse a company of fraud
  based on this screen - use it to decide where to look more closely.
"""
    )

    st.subheader("6. How to use the app")
    st.markdown(
        """
1. Go to **1. Company Analyzer**, type a ticker (e.g. `AAPL`) and click **Analyze**.
2. Read the **Risk level** and **percentile**, then the plain-English verdict.
3. Look at the **chart**: is the company above the red-flag lines for one year or several years in a row?
4. Check the **year-by-year table** to see which input (revenue growth, receivables, cash flow) drives the result,
   and download it as CSV.
5. Use **2. Screen 1,000+ Companies** to find the companies with the highest abnormal accruals this year.
6. On a phone, the sidebar (settings) is behind the **>** arrow in the top-left corner.
"""
    )
    with st.expander("Troubleshooting & FAQ"):
        st.markdown(
            """
* **"Ticker not found"** - use the US ticker; class shares use a dash (`BRK-B`).
* **"Not enough annual data"** - the company needs two consecutive 10-Ks with assets, revenue, PPE, net income and
  operating cash flow. Recent IPOs and foreign 20-F filers may not have this.
* **First run is slow** - the first time, the app downloads SEC data for thousands of companies. After that, results
  are cached for 24 hours.
* **Why not the Beneish M-Score?** Its coefficients were estimated on 1982-1992 data and have not been updated; the
  Modified Jones model can be re-estimated on current data, which is what this app does.
"""
        )

st.divider()
st.caption(f"{APP_TITLE} · AC420 · Boston University Questrom · {TEAM} · For educational purposes only - not investment advice.")
