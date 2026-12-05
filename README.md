# 🔎 Earnings Manipulation Detector

**Spot companies whose reported profits run far ahead of their cash flows, using the Modified Jones Model trained on 1,000+ US companies.**

---

## The problem

Earnings manipulation is costly for investors, auditors and lenders. When it is discovered, it leads to restatements, SEC enforcement, lawsuits and stock-price crashes. Manipulated earnings usually leave a trace: **profit that isn't backed by cash.** That gap is made up of *accruals*, which are accounting estimates such as revenue booked before the customer pays.

Some accruals are normal for a growing business. The question is: **how much of a company's accruals can be explained by normal business activity, and how much can't?** This app answers that question for any US-listed company in seconds.

## What the app does

Type in any US stock ticker. The app then:

1. **Downloads** the company's 10-K numbers directly from SEC EDGAR (free, public data).
2. **Calculates total accruals:** net income minus operating cash flow.
3. **Splits them** into *normal* accruals (explained by sales growth and fixed assets) and *abnormal* accruals (unexplained), using the Modified Jones Model.
4. **Benchmarks** the result against 1,000+ US companies and assigns a risk level with a plain-English explanation.

### App tabs

| Tab | What's inside |
|---|---|
| **1. Company Analyzer** | Enter a ticker to get abnormal accruals, a peer percentile and a risk level (🟢 Normal / 🟠 Elevated / 🔴 High / 🔵 Unusually negative), a written verdict, charts, a year-by-year calculation table and a CSV download |
| **2. Screen 1,000+ Companies** | Runs the model on every US company with complete data, ranks them by abnormal accruals, and lets you filter, search and download the list |
| **3. App Source Code** | The full Python code of the app, read directly from this repository |
| **4. Sources & AI Attribution** | Data sources, academic references, libraries and AI tools used |
| **5. Theory & Help** | The accounting concepts explained for management, specialists and investors, plus instructions, limitations and an FAQ |

## How it works

### The Modified Jones Model (Dechow, Sloan & Sweeney, 1995)

**Step 1: Learn what "normal" accruals look like.** The app estimates this regression across 1,000+ companies (all variables scaled by last year's total assets):

```math
\frac{TA_{i,t}}{A_{i,t-1}} = \alpha_1\frac{1}{A_{i,t-1}} + \alpha_2\frac{\Delta REV_{i,t}}{A_{i,t-1}} + \alpha_3\frac{PPE_{i,t}}{A_{i,t-1}} + \varepsilon_{i,t}
```

**Step 2: Compute normal (non-discretionary) accruals for the company.** The *modification* subtracts the change in receivables, because booking fake credit sales is one of the easiest ways to inflate earnings:

```math
NDA_{i,t} = \hat\alpha_1\frac{1}{A_{i,t-1}} + \hat\alpha_2\frac{\Delta REV_{i,t}-\Delta REC_{i,t}}{A_{i,t-1}} + \hat\alpha_3\frac{PPE_{i,t}}{A_{i,t-1}}
```

**Step 3: Whatever is left over is abnormal (discretionary) accruals, which is the red-flag measure:**

```math
DA_{i,t} = \frac{TA_{i,t}}{A_{i,t-1}} - NDA_{i,t}
```

Where TA = total accruals (net income − operating cash flow), A = total assets, ΔREV = change in revenue, ΔREC = change in accounts receivable, and PPE = net property, plant & equipment.

### Training on 1,000+ companies

| Step | What happens |
|---|---|
| **Data** | The SEC's XBRL *frames* API returns one value per company for every US filer. The app downloads the six model inputs for the latest complete fiscal year and keeps companies with complete data and December/January year-ends, so balance-sheet and income-statement dates line up. If fewer than 1,000 companies qualify, it adds the prior year. |
| **Cleaning** | Companies with less than $10M of assets are dropped (dividing by tiny assets creates extreme values). All variables are winsorized at the 1st and 99th percentiles. |
| **Estimation** | OLS regression without a constant, as in Jones (1991), implemented with NumPy least squares. The app reports the coefficients, t-statistics and R². |
| **Benchmark** | The app computes every training company's abnormal accruals and saves the percentiles, which serve as the peer distribution. |
| **Scoring** | For the ticker you enter, the app uses each number **as first reported** in the 10-K (a later restatement can "clean up" manipulated numbers) and scores every available year. |

### Reading the results

| Risk level | Rule | Meaning |
|---|---|---|
| 🔴 **High** | Abnormal accruals ≥ 95th percentile | Earnings are far ahead of cash and business activity. A red flag worth investigating, **not proof of fraud** |
| 🟠 **Elevated** | ≥ 90th percentile | Earnings are noticeably ahead of cash. Monitor it, especially if it repeats |
| 🟢 **Normal** | Between the 5th and 90th percentiles | No accrual red flag |
| 🔵 **Unusually negative** | ≤ 5th percentile | Earnings are far below normal. Possible "big bath" write-offs, conservative accounting or one-time charges |

## Data sources

All data is free and public, from **SEC EDGAR's XBRL APIs**. No API key is needed:

- `companyfacts`: each company's reported 10-K numbers
- `frames`: one value per company for every US filer (the training data)
- `submissions`: industry (SIC) code and fiscal year end
- `company_tickers.json`: ticker → CIK lookup

XBRL tags used: `Assets`, `AccountsReceivableNetCurrent`, `PropertyPlantAndEquipmentNet`, `RevenueFromContractWithCustomerExcludingAssessedTax` / `Revenues` / `SalesRevenueNet`, `NetIncomeLoss`, `NetCashProvidedByUsedInOperatingActivities`, with fallback tags for individual companies.

## Run it yourself

The whole app is a single file, `app.py`.

```bash
pip install streamlit pandas numpy requests
streamlit run app.py
```

Before running, open `app.py` and set `SEC_USER_AGENT` to your name and e-mail. The SEC requires every request to identify who is sending it.

**Deploying on Streamlit Community Cloud:** create an app at [share.streamlit.io](https://share.streamlit.io), select this repository, and set the main file to `app.py`. The first analysis trains the model, which takes about 30–60 seconds. Results are then cached for 24 hours.

## Limitations

- **A flag is not proof.** Fast-growing, restructuring or acquisitive companies can have large abnormal accruals for legitimate reasons.
- **Accrual models have limited power.** They miss some manipulation and flag some honest firms.
- **Accruals reverse over time,** so look at several years rather than a single one.
- **One model covers all industries.** Industry-specific coefficients would give a more precise benchmark.
- **Data coverage:** XBRL tags vary across companies; acquisitions distort revenue and receivables changes; foreign IFRS filers (20-F) and most banks and insurers aren't covered.
- **Ethics:** results describe accounting patterns, not anyone's intent. Use the app to decide where to look more closely, not to accuse a company of fraud.

## References

- Jones, J. J. (1991). Earnings management during import relief investigations. *Journal of Accounting Research*, 29(2), 193–228.
- Dechow, P. M., Sloan, R. G., & Sweeney, A. P. (1995). Detecting earnings management. *The Accounting Review*, 70(2), 193–225.
- Kothari, S. P., Leone, A. J., & Wasley, C. E. (2005). Performance matched discretionary accrual measures. *Journal of Accounting and Economics*, 39(1), 163–197.
- Beneish, M. D. (1999). The detection of earnings manipulation. *Financial Analysts Journal*, 55(5), 24–36.
- AC420 course materials and example app (https://ac420example.streamlit.app/), whose tab structure this app follows.

## AI attribution

**Claude (Anthropic)** generated the first draft of the app code (the Streamlit layout, SEC EDGAR download functions, and the Modified Jones estimation and scoring) and helped draft documentation. Our team chose the research question and model, reviewed and tested the code, and checked the methodology against the original papers. *(Edit this so it accurately describes what each team member did.)*

## Built with

[Streamlit](https://streamlit.io) · [pandas](https://pandas.pydata.org) · [NumPy](https://numpy.org) · [Requests](https://requests.readthedocs.io)

---

*For educational purposes only. This is not investment advice.*
