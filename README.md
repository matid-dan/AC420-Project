# Earnings Manipulation Detector (Modified Jones Model)

AC420 Intro to Financial Analytics, Boston University Questrom, Fall 2026
Team: Mathias Daniel & PARTNER NAME

A Streamlit web app that flags possible earnings manipulation. You type any US ticker, and the app:

1. downloads the company's 10-K numbers from **SEC EDGAR** (free, public data),
2. computes **total accruals** (net income minus operating cash flow),
3. uses the **Modified Jones Model** (Dechow, Sloan & Sweeney 1995), **trained on 1,000+ US companies**, to split them into *normal* and *abnormal* accruals, and
4. ranks the abnormal accruals against peers (High above the 95th percentile, Elevated above the 90th).

A second tab screens **every US company with complete data** (1,000+ firms) and ranks them by abnormal accruals.

## Files
| File | What it does |
|---|---|
| `app.py` | The Streamlit app (5 tabs: Analyzer, Screener, Source Code, Sources & AI, Theory & Help) |
| `jones_core.py` | Model engine: SEC downloads, Modified Jones estimation (OLS), scoring |
| `train_model.py` | Trains the model on 1,000+ companies (SEC EDGAR or WRDS Compustat) and writes `model/` |
| `train_model_colab.ipynb` | Colab notebook that runs `train_model.py` |
| `model/` | *(created by training)* coefficients, screener data, demo back-up |
| `requirements.txt` | Python packages for Streamlit Cloud |

## Deploy (about 10 minutes)
1. Edit the block at the top of `app.py`: `TEAM`, `GITHUB_URL`, `COLAB_URL`, and **`SEC_USER_AGENT` (your name and BU e-mail; the SEC requires it)**.
2. Create a **public** GitHub repo and upload all the files.
3. Go to https://share.streamlit.io, click **Create app**, pick the repo, branch `main`, and main file `app.py`. Choose a custom URL and deploy.
4. Open the app and analyze a ticker. The first run trains the model live on SEC data (about 1 minute); after that it's cached.

## Make the app fast and demo-proof (recommended)
Run `train_model_colab.ipynb` in Colab (or `python train_model.py --source sec --years 2021-2025 --user-agent "Name email@bu.edu"`).
It creates `model/jones_coefficients.csv`, `model/screener_sample.csv`, `model/demo_panels.csv` and `model/training_summary.txt`.
Upload the `model/` folder to the repo. The app then loads instantly and still works for the demo tickers if the SEC is unreachable.

**WRDS option (industry-specific coefficients):** `python train_model.py --source wrds --wrds-csv compustat_funda.csv --years 2021-2025`.
WRDS is used only for training. Only the estimated coefficients are saved, never raw WRDS data.
