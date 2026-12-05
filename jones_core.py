"""
jones_core.py - Modified Jones Model engine (no Streamlit code in this file).

Used by:
  * app.py          -> the Streamlit web app
  * train_model.py  -> training the model on 1,000+ companies (SEC EDGAR or WRDS Compustat)

Model (Jones 1991; Dechow, Sloan & Sweeney 1995):
  Estimation (cross-section of 1,000+ firms):
      TA/A(t-1) = a1 * 1/A(t-1) + a2 * dREV/A(t-1) + a3 * PPE/A(t-1) + e
  Normal ("non-discretionary") accruals for a firm, Modified Jones version:
      NDA = a1 * 1/A(t-1) + a2 * (dREV - dREC)/A(t-1) + a3 * PPE/A(t-1)
  Abnormal ("discretionary") accruals:
      DA = TA/A(t-1) - NDA

All dollar amounts are converted to $ millions, so coefficients estimated on
WRDS Compustat (reported in millions) and on SEC EDGAR (reported in dollars)
are directly comparable.
"""
from __future__ import annotations

import time
from datetime import date
from typing import Callable, Optional

import numpy as np
import pandas as pd
import requests

GetJson = Callable[[str], Optional[dict]]

# ---------------------------------------------------------------------------
# SEC EDGAR endpoints (free, public, no API key - but a User-Agent is required)
# ---------------------------------------------------------------------------
DEFAULT_USER_AGENT = "AC420 BU Questrom student project your_email@bu.edu"
SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
SEC_COMPANYFACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
SEC_FRAME_URL = "https://data.sec.gov/api/xbrl/frames/us-gaap/{tag}/USD/{period}.json"

# XBRL tags for each model input, in priority order (first tag found wins).
XBRL_TAGS = {
    "assets": ["Assets"],
    "receivables": ["AccountsReceivableNetCurrent", "ReceivablesNetCurrent"],
    "ppe": [
        "PropertyPlantAndEquipmentNet",
        "PropertyPlantAndEquipmentAndFinanceLeaseRightOfUseAssetAfterAccumulatedDepreciationAndAmortization",
    ],
    "revenue": [
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
    ],
    "net_income": ["NetIncomeLoss", "ProfitLoss"],
    "cfo": [
        "NetCashProvidedByUsedInOperatingActivities",
        "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
    ],
}
INSTANT_FIELDS = {"assets", "receivables", "ppe"}  # balance-sheet items (a point in time)
PANEL_FIELDS = list(XBRL_TAGS.keys())

REGRESSORS = ["inv_assets", "drev_scaled", "ppe_scaled"]
QUANTILE_LEVELS = (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)
QCOLS = [f"q{int(round(q * 100)):02d}" for q in QUANTILE_LEVELS]
MIN_LAGGED_ASSETS_M = 10.0  # drop tiny firms (< $10M assets): 1/A explodes for them
MIN_INDUSTRY_OBS = 30  # minimum firm-years to estimate industry-specific coefficients


class SecError(RuntimeError):
    """Raised when SEC EDGAR data cannot be downloaded."""


# ---------------------------------------------------------------------------
# Downloading
# ---------------------------------------------------------------------------
class SecClient:
    """Polite SEC EDGAR client: declared User-Agent, <= ~8 requests/second, retries."""

    def __init__(self, user_agent: str = DEFAULT_USER_AGENT, min_interval: float = 0.125, timeout: int = 30):
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"})
        self.min_interval = min_interval
        self.timeout = timeout
        self._last_request = 0.0

    def get_json(self, url: str) -> Optional[dict]:
        last_error: object = None
        for attempt in range(4):
            wait = self.min_interval - (time.monotonic() - self._last_request)
            if wait > 0:
                time.sleep(wait)
            self._last_request = time.monotonic()
            try:
                resp = self.session.get(url, timeout=self.timeout)
            except requests.RequestException as exc:
                last_error = exc
                time.sleep(1.0 * (attempt + 1))
                continue
            if resp.status_code == 404:
                return None
            if resp.status_code == 403:
                raise SecError(
                    "SEC EDGAR refused the request (HTTP 403). Put your name and a real e-mail "
                    "address in SEC_USER_AGENT, then try again in a minute."
                )
            if resp.status_code == 429 or resp.status_code >= 500:
                last_error = f"HTTP {resp.status_code}"
                time.sleep(1.5 * (attempt + 1))
                continue
            resp.raise_for_status()
            return resp.json()
        raise SecError(f"Could not reach SEC EDGAR ({url}): {last_error}")


def memoize(get_json: GetJson) -> GetJson:
    """Wrap a downloader so each URL is fetched only once per run."""
    cache: dict = {}

    def wrapped(url: str):
        if url not in cache:
            cache[url] = get_json(url)
        return cache[url]

    return wrapped


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def latest_complete_year(today: Optional[date] = None) -> int:
    """Most recent calendar year for which (almost) all 10-Ks have been filed."""
    today = today or date.today()
    return today.year - 1 if today.month >= 5 else today.year - 2


def default_training_years(n_years: int = 3) -> list:
    last = latest_complete_year()
    return list(range(last - n_years + 1, last + 1))


def fiscal_year(ts) -> int:
    """Compustat convention: fiscal years ending Jan-May belong to the prior year."""
    ts = pd.Timestamp(ts)
    return ts.year if ts.month >= 6 else ts.year - 1


def to_sic2(sic) -> Optional[str]:
    try:
        sic_int = int(float(sic))
    except (TypeError, ValueError):
        return None
    if sic_int <= 0:
        return None
    return f"{sic_int // 100:02d}"


def is_financial(sic) -> bool:
    try:
        return 6000 <= int(float(sic)) <= 6999
    except (TypeError, ValueError):
        return False


def normalize_ticker(ticker: str) -> str:
    return ticker.strip().upper().replace(".", "-").replace(" ", "")


def winsorize(df: pd.DataFrame, cols, lower: float = 0.01, upper: float = 0.99) -> pd.DataFrame:
    out = df.copy()
    for col in cols:
        lo, hi = out[col].quantile([lower, upper])
        out[col] = out[col].clip(lo, hi)
    return out


# ---------------------------------------------------------------------------
# Company look-ups
# ---------------------------------------------------------------------------
def load_ticker_table(get_json: GetJson) -> pd.DataFrame:
    raw = get_json(SEC_TICKERS_URL)
    if not raw:
        raise SecError("Could not download the SEC ticker list.")
    df = pd.DataFrame(list(raw.values())).rename(columns={"cik_str": "cik", "title": "name"})
    df["ticker"] = df["ticker"].astype(str).str.upper()
    df["cik"] = df["cik"].astype(int)
    return df[["ticker", "cik", "name"]]


def find_company(ticker: str, ticker_table: pd.DataFrame):
    """Return (cik, name) for a ticker, or None."""
    match = ticker_table[ticker_table["ticker"] == normalize_ticker(ticker)]
    if match.empty:
        return None
    return int(match.iloc[0]["cik"]), str(match.iloc[0]["name"])


def attach_tickers(df: pd.DataFrame, ticker_table: pd.DataFrame) -> pd.DataFrame:
    first_ticker = ticker_table.drop_duplicates("cik").set_index("cik")["ticker"]
    out = df.copy()
    out["ticker"] = out["cik"].map(first_ticker).fillna("")
    return out


def company_profile(get_json: GetJson, cik: int) -> dict:
    sub = get_json(SEC_SUBMISSIONS_URL.format(cik=cik)) or {}
    try:
        sic = int(sub.get("sic")) if sub.get("sic") else None
    except (TypeError, ValueError):
        sic = None
    fye = str(sub.get("fiscalYearEnd") or "")
    return {
        "cik": cik,
        "name": sub.get("name") or "",
        "sic": sic,
        "sic_description": sub.get("sicDescription") or "",
        "fiscal_year_end": f"{fye[:2]}/{fye[2:]}" if len(fye) == 4 else "",
        "tickers": sub.get("tickers") or [],
    }


# ---------------------------------------------------------------------------
# One company's annual data (SEC companyfacts API)
# ---------------------------------------------------------------------------
def _annual_values(usgaap: dict, tags: list, instant: bool) -> pd.Series:
    """
    Annual values for one field from 10-K filings, in $ millions, indexed by
    fiscal-period end date. For each date we keep the highest-priority tag and the
    value AS FIRST REPORTED (earliest 10-K): manipulation shows up in the numbers
    investors originally saw, before any restatement "cleans them up".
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


def company_panel(companyfacts: Optional[dict]) -> pd.DataFrame:
    """Annual panel (one row per fiscal year end) of the six model inputs, $ millions."""
    usgaap = (companyfacts or {}).get("facts", {}).get("us-gaap", {})
    series = {f: _annual_values(usgaap, XBRL_TAGS[f], f in INSTANT_FIELDS) for f in PANEL_FIELDS}
    dates = series["assets"].index.union(series["revenue"].index).union(series["net_income"].index)
    panel = pd.DataFrame(index=pd.DatetimeIndex(dates).sort_values())
    for field, values in series.items():
        panel[field] = values.reindex(panel.index)
    panel.index.name = "fiscal_year_end"
    return panel


def scale_variables(df: pd.DataFrame) -> pd.DataFrame:
    """Compute the Modified Jones variables, all scaled by lagged total assets."""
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


def add_model_variables(panel: pd.DataFrame) -> pd.DataFrame:
    """Add prior-year values (only for consecutive fiscal years) and scaled variables."""
    p = panel.sort_index().copy()
    gap_days = p.index.to_series().diff().dt.days
    consecutive = gap_days.between(300, 430).to_numpy()
    for col in ["assets", "revenue", "receivables"]:
        p[f"{col}_lag"] = p[col].shift(1).where(consecutive)
    p = scale_variables(p)
    p["fyear"] = [fiscal_year(ts) for ts in p.index]
    p["rec_missing"] = p["drec_scaled"].isna()
    return p


def scorable_rows(vars_df: pd.DataFrame) -> pd.DataFrame:
    """Rows with everything the model needs (missing receivables -> treated as no change)."""
    needed = ["ta_scaled", "inv_assets", "drev_scaled", "ppe_scaled"]
    out = vars_df.dropna(subset=needed)
    return out[out["ppe_scaled"] >= 0]


# ---------------------------------------------------------------------------
# Training sample #1: SEC EDGAR "frames" API -> every US filer for a given year
# ---------------------------------------------------------------------------
def _frame_series(get_json: GetJson, field: str, period: str, calendar_only: bool = True) -> pd.Series:
    """One value per company (index = CIK) for a field and period, $ millions."""
    out = None
    for tag in XBRL_TAGS[field]:
        js = get_json(SEC_FRAME_URL.format(tag=tag, period=period))
        if not js or not js.get("data"):
            continue
        df = pd.DataFrame(js["data"])
        if calendar_only:  # keep Dec/Jan fiscal year ends so balance sheet and income line up
            months = pd.to_datetime(df["end"], errors="coerce").dt.month
            df = df[months.isin([12, 1]).to_numpy()]
        s = df.drop_duplicates("cik").set_index("cik")["val"].astype(float) / 1e6
        out = s if out is None else out.combine_first(s)
    return out if out is not None else pd.Series(dtype=float)


def _frame_names(get_json: GetJson, period: str) -> pd.Series:
    js = get_json(SEC_FRAME_URL.format(tag="Assets", period=period))
    if not js or not js.get("data"):
        return pd.Series(dtype=str)
    df = pd.DataFrame(js["data"])
    return df.drop_duplicates("cik").set_index("cik")["entityName"]


def build_sec_sample(get_json: GetJson, years, progress: Optional[Callable[[float, str], None]] = None) -> pd.DataFrame:
    """Cross-section of all US companies (calendar-year filers) for each year."""
    get_json = memoize(get_json)
    frames = []
    years = list(years)
    for i, y in enumerate(years):
        if progress:
            progress(i / len(years), f"Downloading SEC data for {y} ...")
        cur_i, prev_i, cur_d, prev_d = f"CY{y}Q4I", f"CY{y - 1}Q4I", f"CY{y}", f"CY{y - 1}"
        df = pd.DataFrame({
            "assets": _frame_series(get_json, "assets", cur_i),
            "assets_lag": _frame_series(get_json, "assets", prev_i),
            "receivables": _frame_series(get_json, "receivables", cur_i),
            "receivables_lag": _frame_series(get_json, "receivables", prev_i),
            "ppe": _frame_series(get_json, "ppe", cur_i),
            "revenue": _frame_series(get_json, "revenue", cur_d),
            "revenue_lag": _frame_series(get_json, "revenue", prev_d),
            "net_income": _frame_series(get_json, "net_income", cur_d),
            "cfo": _frame_series(get_json, "cfo", cur_d),
        })
        df.index.name = "cik"
        df = df.reset_index()
        df["name"] = df["cik"].map(_frame_names(get_json, cur_i))
        df["fyear"] = y
        frames.append(df)
    if progress:
        progress(1.0, "Download complete")
    sample = pd.concat(frames, ignore_index=True)
    sample = clean_training_sample(scale_variables(sample))
    sample["firm_id"] = sample["cik"]
    return sample


# ---------------------------------------------------------------------------
# Training sample #2: WRDS Compustat (Fundamentals Annual export)
# ---------------------------------------------------------------------------
def build_compustat_sample(raw: pd.DataFrame) -> pd.DataFrame:
    """
    Expects Compustat columns: gvkey, fyear, at, sale, rect, ppent, ni, oancf,
    and sich and/or sic. (Same definitions as the SEC tags: net PPE, net income.)
    """
    df = raw.copy()
    df.columns = [c.lower() for c in df.columns]
    sic = pd.Series(np.nan, index=df.index)
    for col in ["sich", "sic"]:
        if col in df:
            sic = sic.fillna(pd.to_numeric(df[col], errors="coerce"))
    df["sic_num"] = sic
    df = df.dropna(subset=["gvkey", "fyear"]).sort_values(["gvkey", "fyear"])
    df = df.drop_duplicates(["gvkey", "fyear"], keep="last")
    grp = df.groupby("gvkey")
    consecutive = (df["fyear"] - grp["fyear"].shift(1)) == 1
    out = pd.DataFrame({
        "firm_id": df["gvkey"],
        "fyear": df["fyear"].astype(int),
        "sic": df["sic_num"],
        "assets": df["at"],
        "assets_lag": grp["at"].shift(1).where(consecutive),
        "revenue": df["sale"],
        "revenue_lag": grp["sale"].shift(1).where(consecutive),
        "receivables": df["rect"],
        "receivables_lag": grp["rect"].shift(1).where(consecutive),
        "ppe": df["ppent"],
        "net_income": df["ni"],
        "cfo": df["oancf"],
    })
    out = scale_variables(out)
    out = out[~out["sic"].apply(is_financial)]  # banks/insurers: accrual models don't fit them
    out["sic2"] = out["sic"].apply(to_sic2)
    return clean_training_sample(out)


def clean_training_sample(df: pd.DataFrame) -> pd.DataFrame:
    required = ["ta_scaled", "inv_assets", "drev_scaled", "drec_scaled", "ppe_scaled"]
    d = df.dropna(subset=required)
    d = d[(d["assets_lag"] >= MIN_LAGGED_ASSETS_M) & (d["ppe_scaled"] >= 0)]
    return d.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Estimation (OLS) and scoring
# ---------------------------------------------------------------------------
def ols_no_intercept(X: np.ndarray, y: np.ndarray) -> dict:
    """OLS without a constant (as in Jones 1991), with standard errors and t-stats."""
    n, k = X.shape
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    s2 = float(resid @ resid) / max(n - k, 1)
    try:
        cov = s2 * np.linalg.inv(X.T @ X)
        se = np.sqrt(np.diag(cov))
    except np.linalg.LinAlgError:
        se = np.full(k, np.nan)
    sst = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - float(resid @ resid) / sst if sst > 0 else np.nan
    return {"beta": beta, "se": se, "t": beta / se, "r2": r2, "n": n}


def fit_modified_jones(sample: pd.DataFrame, group_col: Optional[str] = None, min_obs: int = MIN_INDUSTRY_OBS,
                       source: str = "", years: str = "") -> pd.DataFrame:
    """
    Estimate the model on the whole sample ("ALL") and, if group_col is given,
    separately for every industry with at least min_obs firm-years.
    Also stores the distribution (quantiles) of abnormal accruals, used as peer benchmarks.
    """
    data = sample.dropna(subset=["ta_scaled", "drec_scaled", *REGRESSORS])
    data = winsorize(data, ["ta_scaled", "drec_scaled", *REGRESSORS])
    groups = [("ALL", data)]
    if group_col and group_col in data.columns:
        for name, d in data.groupby(group_col):
            if name is not None and len(d) >= min_obs:
                groups.append((str(name), d))
    rows = []
    for name, d in groups:
        res = ols_no_intercept(d[REGRESSORS].to_numpy(float), d["ta_scaled"].to_numpy(float))
        a1, a2, a3 = res["beta"]
        nda = a1 * d["inv_assets"] + a2 * (d["drev_scaled"] - d["drec_scaled"]) + a3 * d["ppe_scaled"]
        da = (d["ta_scaled"] - nda).to_numpy()
        row = {
            "industry": name,
            "n_obs": res["n"],
            "n_firms": int(d["firm_id"].nunique()) if "firm_id" in d else res["n"],
            "a1": a1, "a2": a2, "a3": a3,
            "t1": res["t"][0], "t2": res["t"][1], "t3": res["t"][2],
            "r2": res["r2"],
            "da_std": float(np.std(da, ddof=1)),
            "source": source,
            "years": years,
        }
        row.update(dict(zip(QCOLS, np.quantile(da, QUANTILE_LEVELS))))
        rows.append(row)
    return pd.DataFrame(rows)


def select_coefficients(coefs: pd.DataFrame, sic=None, use_industry: bool = True):
    """Industry (2-digit SIC) coefficients if available, else the all-industry model."""
    if use_industry and sic is not None:
        code = to_sic2(sic)
        match = coefs[coefs["industry"].astype(str) == str(code)]
        if code and not match.empty:
            row = match.iloc[0]
            return row, f"Industry model: 2-digit SIC {code} ({int(row['n_obs']):,} firm-years)"
    row = coefs[coefs["industry"].astype(str) == "ALL"].iloc[0]
    return row, f"All-industry model ({int(row['n_obs']):,} firm-years)"


def percentile_vs_peers(da: float, coef_row) -> float:
    q_values = np.array([float(coef_row[c]) for c in QCOLS])
    return float(np.interp(da, q_values, np.array(QUANTILE_LEVELS) * 100))


def risk_level(da: float, coef_row) -> str:
    if pd.isna(da):
        return "n/a"
    if da >= float(coef_row["q95"]):
        return "High"
    if da >= float(coef_row["q90"]):
        return "Elevated"
    if da <= float(coef_row["q05"]):
        return "Unusually negative"
    return "Normal"


def score(df: pd.DataFrame, coef_row) -> pd.DataFrame:
    """Add normal accruals (NDA), abnormal accruals (DA), peer percentile and risk level."""
    out = df.copy()
    a1, a2, a3 = float(coef_row["a1"]), float(coef_row["a2"]), float(coef_row["a3"])
    drec = out["drec_scaled"].fillna(0.0)
    out["nda"] = a1 * out["inv_assets"] + a2 * (out["drev_scaled"] - drec) + a3 * out["ppe_scaled"]
    out["da"] = out["ta_scaled"] - out["nda"]
    out["da_percentile"] = [percentile_vs_peers(v, coef_row) for v in out["da"]]
    out["risk"] = [risk_level(v, coef_row) for v in out["da"]]
    return out
