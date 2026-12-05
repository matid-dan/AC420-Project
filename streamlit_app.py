"""
AC420 Team Project - Earnings Manipulation Detector (Modified Jones Model)
Boston University Questrom School of Business - Fall 2026

ONE-FILE STREAMLIT APP.
Type any US-listed ticker -> the app pulls the company's 10-K data from SEC EDGAR,
measures its accruals, and compares them with what the Modified Jones model
(trained live on 1,000+ US companies from SEC EDGAR) says is "normal".
Large unexplained (abnormal) accruals are a classic red flag for earnings manipulation.
"""
import time
from datetime import date

import numpy as np
import pandas as pd
import requests
import streamlit as st

# =====================================================================
# EDIT THESE BEFORE YOU DEPLOY
# =====================================================================
APP_TITLE = "Earnings Manipulation Detector"
TEAM = "Mathias Daniel & PARTNER NAME"
GITHUB_URL = "https://github.com/YOUR_GITHUB_USERNAME/YOUR_REPO_NAME"
SEC_USER_AGENT = "Mathias Daniel YOUR_BU_EMAIL@bu.edu"  # SEC requires your real name + e-mail
# =====================================================================

st.set_page_config(page_title=APP_TITLE, page_icon="🔎", layout="wide")

# ---------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------
TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
COMPANYFACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
FRAME_URL = "https://data.sec.gov/api/xbrl/frames/us-gaap/{tag}/USD/{period}.json"

# XBRL tags for each model input, in priority order (first tag found wins)
COMPANY_TAGS = {
    "assets": ["Assets"],
    "receivables": ["AccountsReceivableNetCurrent", "ReceivablesNetCurrent"],
    "ppe": ["PropertyPlantAndEquipmentNet",
            "PropertyPlantAndEquipmentAndFinanceLeaseRightOfUseAssetAfterAccumulatedDepreciationAndAmortization"],
    "revenue": ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet",
                "RevenueFromContractWithCustomerIncludingAssessedTax"],
    "net_income": ["NetIncomeLoss", "ProfitLoss"],
    "cfo": ["NetCashProvidedByUsedInOperatingActivities",
            "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"],
}
# Fewer tags for the training download (each tag = one download covering every company)
FRAME_TAGS = {
    "assets": ["Assets"],
    "receivables": ["AccountsReceivableNetCurrent"],
    "ppe": ["PropertyPlantAndEquipmentNet"],
    "revenue": ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet"],
    "net_income": ["NetIncomeLoss"],
    "cfo": ["NetCashProvidedByUsedInOperatingActivities"],
}
INSTANT_FIELDS = {"assets", "receivables", "ppe"}  # balance-sheet items (a point in time)
FIELDS = list(COMPANY_TAGS.keys())
REGRESSORS = ["inv_assets", "drev_scaled", "ppe_scaled"]
Q_LEVELS = [1, 5, 10, 25, 50, 75, 90, 95, 99]  # percentiles of abnormal accruals saved as peer benchmarks
MIN_LAGGED_ASSETS_M = 10.0  # drop tiny firms (< $10M assets); 1/A explodes for them

RISK_STYLE = {"High": ("🔴", "error"), "Elevated": ("🟠", "warning"),
              "Normal": ("🟢", "success"), "Unusually negative": ("🔵", "info")}


class SecError(RuntimeError):
    """SEC EDGAR data could not be downloaded."""


# ---------------------------------------------------------------------
# 1. Downloading from SEC EDGAR (free public data; requires a User-Agent)
# ---------------------------------------------------------------------
@st.cache_resource
def sec_session() -> requests.Session:
    session = requests.Session()
    session.headers.update({"User-Agent": SEC_USER_AGENT, "Accept-Encoding": "gzip, deflate"})
    return session


def sec_get(url: str):
    """Download JSON from the SEC with retries (max ~7 requests/second, per SEC fair-access rules)."""
    last_error = ""
    for attempt in range(3):
        time.sleep(0.15)
        try:
            resp = sec_session().get(url, timeout=30)
        except requests.RequestException as exc:
            last_error = str(exc)
            time.sleep(1 + attempt)
            continue
        if resp.status_code == 404:
            return None
        if resp.status_code == 403:
            raise SecError("SEC EDGAR blocked the request (HTTP 403). Put your real name and e-mail in "
                           "SEC_USER_AGENT at the top of app.py, commit, then reboot the app.")
        if resp.status_code == 429 or resp.status_code >= 500:
            last_error = f"HTTP {resp.status_code}"
            time.sleep(2 * (attempt + 1))
            continue
        if resp.status_code != 200:
            raise SecError(f"HTTP {resp.status_code} from {url}")
        return resp.json()
    raise SecError(f"Could not reach SEC EDGAR ({last_error}). Please try again in a minute.")


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def ticker_table() -> pd.DataFrame:
    raw = sec_get(TICKERS_URL)
    if not raw:
        raise SecError("Could not download the SEC ticker list.")
    df = pd.DataFrame(list(raw.values())).rename(columns={"cik_str": "cik", "title": "name"})
    df["ticker"] = df["ticker"].astype(str).str.upper()
    df["cik"] = df["cik"].astype(int)
    return df[["ticker", "cik", "name"]]


def normalize_ticker(ticker: str) -> str:
    return ticker.strip().upper().replace(".", "-").replace(" ", "")


# ---------------------------------------------------------------------
# 2. One company's annual 10-K data (SEC "companyfacts" API)
# ---------------------------------------------------------------------
def annual_values(usgaap: dict, tags: list, instant: bool) -> pd.Series:
    """
    Annual values ($ millions) for one field, indexed by fiscal-year end date.
    Uses each number AS FIRST REPORTED in a 10-K: manipulation shows up in the numbers
    investors originally saw, before a restatement "cleans them up".
    """
    records = []
    for priority, tag in enumerate(tags):
        for fact in usgaap.get(tag, {}).get("units", {}).get("USD", []):
            if not str(fact.get("form", "")).startswith("10-K"):
                continue
            end, val = fact.get("end"), fact.get("val")
            if end is None or val is None:
                continue
            if not instant:
                start = fact.get("start")
                if not start:
                    continue
                days = (pd.Timestamp(end) - pd.Timestamp(start)).days
                if not 330 <= days <= 400:  # keep full-year amounts only
                    continue
            records.append((end, priority, str(fact.get("filed", "")), float(val)))
    if not records:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    df = pd.DataFrame(records, columns=["end", "priority", "filed", "val"])
    df = df.sort_values(["end", "priority", "filed"]).drop_duplicates("end", keep="first")
    series = df.set_index("end")["val"] / 1e6
    series.index = pd.to_datetime(series.index)
    return series


@st.cache_data(ttl=24 * 3600, show_spinner=False, max_entries=100)
def company_data(cik: int):
    """Company profile + annual panel. Only the small result is cached, not the big raw download."""
    sub = sec_get(SUBMISSIONS_URL.format(cik=cik)) or {}
    facts = sec_get(COMPANYFACTS_URL.format(cik=cik)) or {}
    usgaap = facts.get("facts", {}).get("us-gaap", {})
    series = {f: annual_values(usgaap, COMPANY_TAGS[f], f in INSTANT_FIELDS) for f in FIELDS}
    dates = series["assets"].index.union(series["revenue"].index).union(series["net_income"].index)
    panel = pd.DataFrame(index=pd.DatetimeIndex(dates).sort_values())
    for field, values in series.items():
        panel[field] = values.reindex(panel.index)
    try:
        sic = int(sub.get("sic")) if sub.get("sic") else None
    except (TypeError, ValueError):
        sic = None
    fye = str(sub.get("fiscalYearEnd") or "")
    profile = {
        "cik": cik,
        "name": sub.get("name") or facts.get("entityName") or "",
        "sic": sic,
        "sic_description": sub.get("sicDescription") or "",
        "fiscal_year_end": f"{fye[:2]}/{fye[2:]}" if len(fye) == 4 else "n/a",
    }
    return profile, panel


def scale_variables(df: pd.DataFrame) -> pd.DataFrame:
    """Modified Jones variables, all scaled by lagged total assets."""
    d = df.copy()
    lagged_assets = d["assets_lag"].where(d["assets_lag"] > 0)
    d["total_accruals"] = d["net_income"] - d["cfo"]
    d["d_rev"] = d["revenue"] - d["revenue_lag"]
    d["d_rec"] = d["receivables"] - d["receivables_lag"]
    d["ta_scaled"] = d["total_accruals"] / lagged_assets
    d["inv_assets"] = 1.0 / lagged_assets
    d["drev_scaled"] = d["d_rev"] / lagged_assets
    d["drec_scaled"] = d["d_rec"] / lagged_assets
    d["ppe_scaled"] = d["ppe"] / lagged_assets
    return d.replace([np.inf, -np.inf], np.nan)


def fiscal_year(ts) -> int:
    """Compustat convention: fiscal years ending January-May belong to the prior year."""
    ts = pd.Timestamp(ts)
    return ts.year if ts.month >= 6 else ts.year - 1


def company_model_rows(panel: pd.DataFrame) -> pd.DataFrame:
    """Add prior-year values (consecutive fiscal years only) and keep rows the model can score."""
    p = panel.sort_index().copy()
    consecutive = p.index.to_series().diff().dt.days.between(300, 430).to_numpy()
    for col in ["assets", "revenue", "receivables"]:
        p[f"{col}_lag"] = p[col].shift(1).where(consecutive)
    p = scale_variables(p)
    p["fyear"] = [fiscal_year(ts) for ts in p.index]
    p["rec_missing"] = p["drec_scaled"].isna()
    p = p.dropna(subset=["ta_scaled", "inv_assets", "drev_scaled", "ppe_scaled"])
    return p[p["ppe_scaled"] >= 0]


# ---------------------------------------------------------------------
# 3. Training data: SEC "frames" API = one value for EVERY US company per year
# ---------------------------------------------------------------------
@st.cache_data(ttl=24 * 3600, show_spinner=False)
def frame_field(field: str, period: str) -> pd.DataFrame:
    """One row per company (index = CIK): value in $ millions + company name."""
    out = None
    for tag in FRAME_TAGS[field]:
        js = sec_get(FRAME_URL.format(tag=tag, period=period))
        if not js or not js.get("data"):
            continue
        df = pd.DataFrame(js["data"])
        months = pd.to_datetime(df["end"], errors="coerce").dt.month
        df = df[months.isin([12, 1]).to_numpy()]  # Dec/Jan year-ends so balance sheet and income line up
        df = df.drop_duplicates("cik").set_index("cik")
        part = pd.DataFrame({"val": df["val"].astype(float) / 1e6, "name": df["entityName"]})
        out = part if out is None else out.combine_first(part)
    return out if out is not None else pd.DataFrame(columns=["val", "name"])


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def training_sample(year: int) -> pd.DataFrame:
    """Cross-section of every US company (calendar-year filers) with complete data for one year."""
    inst_now, inst_prev, dur_now, dur_prev = f"CY{year}Q4I", f"CY{year - 1}Q4I", f"CY{year}", f"CY{year - 1}"
    assets = frame_field("assets", inst_now)
    df = pd.DataFrame({
        "assets": assets["val"],
        "assets_lag": frame_field("assets", inst_prev)["val"],
        "receivables": frame_field("receivables", inst_now)["val"],
        "receivables_lag": frame_field("receivables", inst_prev)["val"],
        "ppe": frame_field("ppe", inst_now)["val"],
        "revenue": frame_field("revenue", dur_now)["val"],
        "revenue_lag": frame_field("revenue", dur_prev)["val"],
        "net_income": frame_field("net_income", dur_now)["val"],
        "cfo": frame_field("cfo", dur_now)["val"],
    })
    df.index.name = "cik"
    df = df.reset_index()
    df["name"] = df["cik"].map(assets["name"])
    df["fyear"] = year
    df = scale_variables(df)
    df = df.dropna(subset=["ta_scaled", "inv_assets", "drev_scaled", "drec_scaled", "ppe_scaled"])
    df = df[(df["assets_lag"] >= MIN_LAGGED_ASSETS_M) & (df["ppe_scaled"] >= 0)]
    return df.reset_index(drop=True)


def latest_complete_year() -> int:
    """Most recent year for which (almost) every company has filed its 10-K."""
    today = date.today()
    return today.year - 1 if today.month >= 5 else today.year - 2


# ---------------------------------------------------------------------
# 4. Estimating the Modified Jones model (OLS) and scoring companies
# ---------------------------------------------------------------------
def winsorize(df: pd.DataFrame, cols, lower: float = 0.01, upper: float = 0.99) -> pd.DataFrame:
    out = df.copy()
    for col in cols:
        lo, hi = out[col].quantile([lower, upper])
        out[col] = out[col].clip(lo, hi)
    return out


def ols_no_intercept(X: np.ndarray, y: np.ndarray) -> dict:
    """OLS without a constant (as in Jones 1991), with standard errors, t-stats and R-squared."""
    n, k = X.shape
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    s2 = float(resid @ resid) / max(n - k, 1)
    se = np.sqrt(np.diag(s2 * np.linalg.pinv(X.T @ X)))
    sst = float(((y - y.mean()) ** 2).sum())
    return {"beta": beta, "t": beta / se, "r2": 1 - float(resid @ resid) / sst, "n": n}


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def get_model():
    """Train on 1,000+ companies. Returns (coefficients dict, training sample)."""
    year = latest_complete_year()
    sample = training_sample(year)
    years = [year]
    if len(sample) < 1000:  # not enough companies yet -> add the previous year
        sample = pd.concat([training_sample(year - 1), sample], ignore_index=True)
        years = [year - 1, year]
    if len(sample) < 300:
        raise SecError("Not enough SEC data was downloaded to train the model. Please try again in a minute.")

    data = winsorize(sample, ["ta_scaled", "drec_scaled", *REGRESSORS])
    res = ols_no_intercept(data[REGRESSORS].to_numpy(float), data["ta_scaled"].to_numpy(float))
    a1, a2, a3 = (float(b) for b in res["beta"])
    nda = a1 * data["inv_assets"] + a2 * (data["drev_scaled"] - data["drec_scaled"]) + a3 * data["ppe_scaled"]
    da = (data["ta_scaled"] - nda).to_numpy()
    model = {
        "a1": a1, "a2": a2, "a3": a3,
        "t1": float(res["t"][0]), "t2": float(res["t"][1]), "t3": float(res["t"][2]),
        "r2": float(res["r2"]), "n_obs": int(res["n"]),
        "n_firms": int(sample["cik"].nunique()),
        "years": f"FY{years[0]}" if len(years) == 1 else f"FY{years[0]}-FY{years[-1]}",
        "q_values": [float(v) for v in np.percentile(da, Q_LEVELS)],
    }
    return model, sample


def q(model: dict, level: int) -> float:
    return model["q_values"][Q_LEVELS.index(level)]


def risk_level(da: float, model: dict) -> str:
    if da >= q(model, 95):
        return "High"
    if da >= q(model, 90):
        return "Elevated"
    if da <= q(model, 5):
        return "Unusually negative"
    return "Normal"


def score(df: pd.DataFrame, model: dict) -> pd.DataFrame:
    """Normal accruals (NDA), abnormal accruals (DA), peer percentile and risk level."""
    out = df.copy()
    drec = out["drec_scaled"].fillna(0.0)  # receivables not reported -> treat as no change
    out["nda"] = (model["a1"] * out["inv_assets"] + model["a2"] * (out["drev_scaled"] - drec)
                  + model["a3"] * out["ppe_scaled"])
    out["da"] = out["ta_scaled"] - out["nda"]
    out["da_percentile"] = np.interp(out["da"], model["q_values"], Q_LEVELS)
    out["risk"] = [risk_level(v, model) for v in out["da"]]
    return out


# ---------------------------------------------------------------------
# 5. Display helpers
# ---------------------------------------------------------------------
def ordinal(x: float) -> str:
    n = int(round(x))
    suffix = "th" if 11 <= n % 100 <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def verdict_text(name: str, fy: int, da: float, pct: float, risk: str) -> str:
    text = (f"In FY{fy}, **{name}** had abnormal accruals of **{da:+.1%} of total assets**, higher than about "
            f"**{pct:.0f}%** of the 1,000+ companies in our training sample. ")
    if risk == "High":
        return text + ("Reported earnings were far higher than its cash flows and business activity can explain. "
                       "**This is a red flag** that deserves a closer look at revenue recognition, receivables and "
                       "reserves. It is *not* proof of manipulation.")
    if risk == "Elevated":
        return text + ("Earnings are noticeably ahead of cash flow. Not alarming on its own, but worth monitoring, "
                       "especially if it repeats for several years.")
    if risk == "Unusually negative":
        return text + ("Accruals are far *below* normal: earnings are much lower than the model predicts. This can "
                       "signal a 'big bath' (large write-offs now that make future earnings look better), "
                       "conservative accounting, or one-time charges.")
    return text + "That is within the normal range for US companies, so there is no accrual red flag."


def show_company(ticker: str, profile: dict, panel: pd.DataFrame, model: dict) -> None:
    rows = company_model_rows(panel)
    if rows.empty:
        st.warning(f"Not enough annual 10-K data for {ticker} to run the model. It needs two consecutive fiscal "
                   "years of total assets, revenue, PPE, net income and operating cash flow. Foreign companies "
                   "filing 20-F reports under IFRS are not covered.")
        return
    scored = score(rows, model)
    labels = [f"FY{y}" for y in scored["fyear"]]
    latest = scored.iloc[-1]
    emoji, box = RISK_STYLE[latest["risk"]]

    st.subheader(f"{profile['name']} ({ticker})")
    sic_txt = f"SIC {profile['sic']}: {profile['sic_description']}" if profile.get("sic") else "SIC n/a"
    st.caption(f"CIK {profile['cik']} · {sic_txt} · Fiscal year ends {profile['fiscal_year_end']} · "
               f"Data: SEC EDGAR 10-K filings")
    if profile.get("sic") and 6000 <= profile["sic"] <= 6999:
        st.warning("This looks like a bank, insurer or other financial firm (SIC 6000-6999). Accrual models are "
                   "designed for industrial companies, so treat these results with extra caution.")
    if bool(latest["rec_missing"]):
        st.info("Accounts receivable are not reported for this company, so the change in receivables is set to 0 "
                "(the model reduces to the original Jones model).")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(f"Abnormal accruals FY{int(latest['fyear'])}", f"{latest['da']:+.1%}",
              help="Discretionary accruals as a % of last year's total assets.")
    m2.metric("Percentile vs. 1,000+ firms", ordinal(latest["da_percentile"]),
              help="Share of companies in the training sample with lower abnormal accruals.")
    m3.metric("Risk level", f"{emoji} {latest['risk']}",
              help="High: 95th percentile or above. Elevated: 90th or above. Unusually negative: 5th or below.")
    m4.metric(f"{len(scored)}-year average", f"{scored['da'].mean():+.1%}",
              help="Positive abnormal accruals that persist for years are more worrying than a single year.")

    getattr(st, box)(verdict_text(profile["name"], int(latest["fyear"]), latest["da"],
                                  latest["da_percentile"], latest["risk"]))

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Abnormal accruals vs. red-flag thresholds**")
        chart = pd.DataFrame({
            "Abnormal accruals": scored["da"].to_numpy() * 100,
            "95th pct. (High)": q(model, 95) * 100,
            "90th pct. (Elevated)": q(model, 90) * 100,
            "5th pct. (Unusually negative)": q(model, 5) * 100,
        }, index=pd.Index(labels, name="Fiscal year"))
        st.line_chart(chart)
        st.caption("Values are % of last year's total assets.")
    with c2:
        st.markdown("**Where total accruals come from**")
        bars = pd.DataFrame({
            "Normal (explained by the model)": scored["nda"].to_numpy() * 100,
            "Abnormal (unexplained)": scored["da"].to_numpy() * 100,
        }, index=pd.Index(labels, name="Fiscal year"))
        st.bar_chart(bars)
        st.caption("The two parts add up to total accruals (net income minus operating cash flow), "
                   "as a % of last year's total assets.")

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
    show_model_details(model)


def show_model_details(model: dict) -> None:
    with st.expander("🔧 Model details: coefficients estimated on 1,000+ companies"):
        st.latex(
            rf"NDA_t = {model['a1']:.3f}\cdot\frac{{1}}{{A_{{t-1}}}} {model['a2']:+.3f}\cdot"
            rf"\frac{{\Delta REV_t-\Delta REC_t}}{{A_{{t-1}}}} {model['a3']:+.3f}\cdot\frac{{PPE_t}}{{A_{{t-1}}}}"
        )
        st.dataframe(pd.DataFrame({
            "Coefficient": ["a1 (1 / lagged assets)", "a2 (change in revenue)", "a3 (PPE)"],
            "Estimate": [round(model["a1"], 4), round(model["a2"], 4), round(model["a3"], 4)],
            "t-statistic": [round(model["t1"], 2), round(model["t2"], 2), round(model["t3"], 2)],
        }), hide_index=True)
        st.caption(f"OLS on {model['n_obs']:,} company-years from {model['n_firms']:,} US companies "
                   f"({model['years']}, SEC EDGAR XBRL data) · R² = {model['r2']:.3f} · Assets in $ millions.")


def show_screener(model: dict, sample: pd.DataFrame) -> None:
    year = int(sample["fyear"].max())
    scored = score(sample[sample["fyear"] == year], model)
    try:
        first_ticker = ticker_table().drop_duplicates("cik").set_index("cik")["ticker"]
        scored["ticker"] = scored["cik"].map(first_ticker).fillna("")
    except SecError:
        scored["ticker"] = ""
    scored["name"] = scored["name"].fillna("")

    n = len(scored)
    n_high = int((scored["risk"] == "High").sum())
    n_elev = int((scored["risk"] == "Elevated").sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Companies screened", f"{n:,}")
    c2.metric("🔴 High risk", f"{n_high:,}", f"{n_high / n:.1%} of firms", delta_color="off")
    c3.metric("🟠 Elevated", f"{n_elev:,}", f"{n_elev / n:.1%} of firms", delta_color="off")
    c4.metric("Median abnormal accruals", f"{scored['da'].median():+.1%}")
    st.caption(f"FY{year} · Data: SEC EDGAR XBRL filings for every US company with complete data.")

    st.markdown("**How abnormal accruals are spread across all companies** (% of lagged assets; tails grouped at ±30%)")
    edges = np.arange(-30, 32.5, 2.5)
    counts, _ = np.histogram(np.clip(scored["da"].to_numpy() * 100, -29.99, 29.99), bins=edges)
    hist = pd.DataFrame({"Number of companies": counts},
                        index=pd.Index((edges[:-1] + 1.25).round(2), name="Abnormal accruals (%)"))
    st.bar_chart(hist)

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
    st.markdown(f"**{len(out):,} companies match** (highest abnormal accruals first)")
    st.dataframe(out, hide_index=True, height=420)
    st.download_button("⬇️ Download screener results (CSV)", out.to_csv(index=False).encode("utf-8"),
                       file_name=f"modified_jones_screener_FY{year}.csv", mime="text/csv")
    st.caption("Tip: type a ticker from this list into the Company Analyzer tab to see its year-by-year detail.")


# ---------------------------------------------------------------------
# 6. Page layout
# ---------------------------------------------------------------------
with st.sidebar:
    st.markdown(f"**{APP_TITLE}**  \nAC420 Intro to Financial Analytics  \nBoston University Questrom  \n{TEAM}")
    st.caption("On a phone, close this menu with the arrow at the top.")

st.title("🔎 Earnings Manipulation Detector")
st.markdown("Spot companies whose reported profits run far ahead of their cash flows, using the "
            "**Modified Jones Model** trained on **1,000+ US companies**.")
if "YOUR_" in SEC_USER_AGENT:
    st.warning("Setup needed: put your real name and e-mail in SEC_USER_AGENT at the top of app.py. "
               "The SEC may block downloads without it.")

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
        ticker_in = st.text_input("Stock ticker", value="AAPL", max_chars=10,
                                  help="Examples: AAPL, MSFT, NVDA, TSLA, KO, WMT, GE, NFLX")
        submitted = st.form_submit_button("Analyze", type="primary")
    st.caption("Try: AAPL · MSFT · NVDA · TSLA · AMZN · KO · WMT · GE · NFLX")

    if submitted and ticker_in.strip():
        st.session_state["ticker"] = normalize_ticker(ticker_in)

    if st.session_state.get("ticker"):
        ticker = st.session_state["ticker"]
        try:
            with st.spinner("Training the model on 1,000+ companies (first run only, about 30-60 seconds)..."):
                model, _ = get_model()
            match = ticker_table()
            match = match[match["ticker"] == ticker]
            if match.empty:
                st.error(f"'{ticker}' is not in the SEC's list of US-listed companies. Check the spelling "
                         "(use BRK-B, not BRK.B) or try another ticker.")
            else:
                with st.spinner(f"Downloading {ticker}'s 10-K data from SEC EDGAR..."):
                    profile, panel = company_data(int(match.iloc[0]["cik"]))
                show_company(ticker, profile, panel, model)
        except SecError as exc:
            st.error(str(exc))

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
            with st.spinner("Training the model on 1,000+ companies (first run only, about 30-60 seconds)..."):
                model, sample = get_model()
            show_screener(model, sample)
            show_model_details(model)
        except SecError as exc:
            st.error(str(exc))

# ==================================================================================
# TAB 3: (A) GITHUB LINK, (B) ACTUAL STREAMLIT PYTHON CODE
# ==================================================================================
with tab3:
    st.header("Full Application Source Code")
    st.markdown(f"🔗 **GitHub repository:** [{GITHUB_URL}]({GITHUB_URL})")
    st.info("Below is the Python code powering this app, read directly from the file deployed from our GitHub "
            "repository, so it always matches the running version.")
    try:
        with open(__file__, "r", encoding="utf-8") as f:
            st.code(f.read(), language="python", line_numbers=True)
    except Exception as e:
        st.error(f"Could not read source file automatically: {e}")

# ==========================================
# TAB 4: CODE SOURCES & ATTRIBUTION
# ==========================================
with tab4:
    st.header("Sources, Data, Libraries & AI Attribution")
    st.subheader("1. AI assistance")
    st.markdown("""
* **Claude (Anthropic):** generated the first draft of the app code (the Streamlit tab layout, SEC EDGAR
  download functions, the Modified Jones estimation and scoring) and helped draft explanatory text.
  **Our team** chose the research question and model, reviewed and tested the code, and checked results against
  the original papers. *(Edit this so it accurately describes what each of you did.)*
""")
    st.subheader("2. Data sources")
    st.markdown("""
* **SEC EDGAR XBRL APIs (public domain, free):** `companyfacts` (each company's 10-K numbers), `frames`
  (one value per company for every US filer, used to train the model on 1,000+ companies), `submissions`
  (industry SIC code, fiscal year end) and `company_tickers.json` (ticker to CIK).
  *Reference: [SEC EDGAR API documentation](https://www.sec.gov/search-filings/edgar-application-programming-interfaces)*
""")
    st.subheader("3. Academic & financial references")
    st.markdown("""
* Jones, J. J. (1991). Earnings management during import relief investigations. *Journal of Accounting
  Research*, 29(2), 193-228. The original accruals model.
* Dechow, P. M., Sloan, R. G., & Sweeney, A. P. (1995). Detecting earnings management. *The Accounting Review*,
  70(2), 193-225. The **Modified** Jones model (subtracting the change in receivables).
* Kothari, S. P., Leone, A. J., & Wasley, C. E. (2005). Performance matched discretionary accrual measures.
  *Journal of Accounting and Economics*, 39(1), 163-197. Cross-sectional estimation and its limitations.
* Beneish, M. D. (1999). The detection of earnings manipulation. *Financial Analysts Journal*, 55(5), 24-36.
  The M-Score, the alternative model we considered.
* AC420 lecture materials (Prof. Wysocki): earnings management and "abnormal" accounting patterns, and the
  example app (https://ac420example.streamlit.app/), whose tab structure we followed.
""")
    st.subheader("4. Open-source libraries")
    st.markdown("""
* **Streamlit**: web app, tabs, forms, metrics, charts. *[docs.streamlit.io](https://docs.streamlit.io)*
* **pandas**: data cleaning, merging and time-series panels. *[pandas.pydata.org](https://pandas.pydata.org)*
* **NumPy**: OLS regression (least squares) and percentiles. *[numpy.org](https://numpy.org)*
* **requests**: downloading data from the SEC APIs. *[requests.readthedocs.io](https://requests.readthedocs.io)*
""")

# ==========================================
# TAB 5: THEORY & HELP PAGE
# ==========================================
with tab5:
    st.header("How the Detector Works and How to Use It")

    st.subheader("The 30-second version")
    st.markdown("""
A company's **profit** and its **cash** should move together over time. When profits are high but cash isn't
coming in, the gap is made of **accruals**: accounting estimates such as revenue booked before the customer pays.
Some accruals are perfectly normal for a growing business. This app estimates how much of a company's accruals
are **normal** and flags the part that is **abnormal**, which is the part managers have the most discretion over.
""")
    with st.expander("For management: why should we care?"):
        st.markdown("""
* Earnings manipulation destroys value through restatements, SEC enforcement, lawsuits and stock-price crashes.
* Auditors, short sellers, lenders and regulators use accrual screens like this one to decide where to look first.
* Managers have **incentives** to inflate earnings: bonuses tied to EPS, beating analyst forecasts, avoiding
  debt-covenant violations, and raising equity or selling insider shares at a high price.
""")
    with st.expander("For investors and clients: what does the result mean?"):
        st.markdown("""
* 🟢 **Normal**: earnings are in line with cash flow and business activity.
* 🟠 **Elevated** (90th percentile or above): earnings are noticeably ahead of cash. Watch it, especially if it repeats.
* 🔴 **High** (95th percentile or above): a red flag worth investigating. **It is not proof of fraud.**
* 🔵 **Unusually negative** (5th percentile or below): earnings far below normal. Possible "big bath" write-offs,
  conservative accounting, or one-time charges.
""")

    st.subheader("1. Accruals: where manipulation hides")
    st.latex(r"\text{Net income} = \text{Operating cash flow} + \text{Total accruals}")
    st.latex(r"TA_t = NI_t - CFO_t")
    st.markdown("Total accruals (TA) include changes in receivables, inventory and payables, plus depreciation. "
                "Because they rely on estimates, they are where earnings can be managed.")

    st.subheader("2. The Jones model: what accruals are 'normal'?")
    st.markdown("Jones (1991) explains normal accruals with business activity: sales growth (more working capital) "
                "and fixed assets (more depreciation). Everything is divided by last year's total assets so "
                "large and small companies can be compared:")
    st.latex(r"\frac{TA_{i,t}}{A_{i,t-1}} = \alpha_1\frac{1}{A_{i,t-1}} + \alpha_2\frac{\Delta REV_{i,t}}{A_{i,t-1}}"
             r" + \alpha_3\frac{PPE_{i,t}}{A_{i,t-1}} + \varepsilon_{i,t}")

    st.subheader("3. The Modified Jones model (Dechow, Sloan & Sweeney, 1995)")
    st.markdown(r"""
The original model treats all revenue growth as normal, but booking **fake credit sales** is one of the
easiest ways to manipulate earnings. The modified model does *not* treat growth in **receivables** (sales not
yet paid in cash) as automatically normal, so it subtracts the change in receivables ($\Delta REC$) when
computing normal accruals:
""")
    st.latex(r"NDA_{i,t} = \hat\alpha_1\frac{1}{A_{i,t-1}} + \hat\alpha_2\frac{\Delta REV_{i,t}-\Delta REC_{i,t}}"
             r"{A_{i,t-1}} + \hat\alpha_3\frac{PPE_{i,t}}{A_{i,t-1}}")
    st.latex(r"DA_{i,t} = \frac{TA_{i,t}}{A_{i,t-1}} - NDA_{i,t}")
    st.markdown(r"""
* $NDA$ = non-discretionary (normal) accruals; $DA$ = discretionary (abnormal) accruals.
* $A_{t-1}$ = lagged total assets, $\Delta REV$ = change in revenue, $\Delta REC$ = change in accounts receivable,
  $PPE$ = net property, plant & equipment.
""")

    st.subheader("4. How this app trains the model on 1,000+ companies")
    st.markdown("""
1. **Training data.** For the latest complete fiscal year, the app downloads the six inputs for **every US
   company** from the SEC's XBRL *frames* API and keeps the companies with complete data (thousands of firms).
2. **Cleaning.** Companies with less than $10M of assets are dropped (dividing by tiny assets creates extreme
   values), and all variables are winsorized at the 1st and 99th percentiles to limit the effect of outliers.
3. **Estimation.** An OLS regression of scaled total accruals on the three Jones variables (no constant, as in
   Jones 1991) estimates α1, α2 and α3 across all companies.
4. **Peer benchmark.** The app computes every training company's abnormal accruals and saves the percentiles.
   Your company's result is ranked against this distribution.
5. **Scoring.** For the ticker you enter, the app uses each number **as first reported** in the 10-K (a later
   restatement can "clean up" manipulated numbers), applies the coefficients, and computes abnormal accruals for
   every year.
""")

    st.subheader("5. Limitations (read before drawing conclusions)")
    st.markdown("""
* **A flag is not proof.** Fast-growing, restructuring or acquisitive companies can have large abnormal accruals
  for legitimate reasons (Kothari et al., 2005).
* **Accrual models have limited power.** They miss many manipulations and flag some honest firms (false positives).
* **Accruals reverse.** Inflated earnings today usually come back as lower earnings later, so look at several years.
* **One model for all industries.** Industries have different normal accrual levels; industry-specific
  coefficients would be a more precise benchmark.
* **Data.** XBRL tags differ across companies; acquisitions and divestitures distort changes in revenue and
  receivables; foreign IFRS filers (20-F) and most banks and insurers are not covered.
* **Ethics.** Results describe accounting patterns, not anyone's intent. Don't publicly accuse a company of fraud
  based on this screen; use it to decide where to look more closely.
""")

    st.subheader("6. How to use the app")
    st.markdown("""
1. Go to **1. Company Analyzer**, type a ticker (e.g. `AAPL`) and click **Analyze**.
2. Read the **Risk level** and **percentile**, then the plain-English verdict.
3. Look at the **chart**: is the company above the red-flag lines for one year or several years in a row?
4. Check the **year-by-year table** to see which input (revenue growth, receivables, cash flow) drives the result,
   and download it as CSV.
5. Use **2. Screen 1,000+ Companies** to find the companies with the highest abnormal accruals this year.
""")
    with st.expander("Troubleshooting & FAQ"):
        st.markdown("""
* **"Ticker not found"**: use the US ticker; class shares use a dash (`BRK-B`).
* **"Not enough annual data"**: the company needs two consecutive 10-Ks with assets, revenue, PPE, net income and
  operating cash flow. Recent IPOs and foreign 20-F filers may not have this.
* **The first run is slow**: the first time, the app downloads SEC data for thousands of companies. After that,
  results are cached for 24 hours.
* **Why not the Beneish M-Score?** Its coefficients were estimated on 1982-1992 data and have not been updated.
  The Modified Jones model can be re-estimated on current data, which is what this app does.
""")

st.divider()
st.caption(f"{APP_TITLE} · AC420 · Boston University Questrom · {TEAM} · For educational purposes only, not investment advice.")
