# Black–Scholes Option Pricing in the Indian Equity Index Market

A research-oriented Streamlit web application for the academic project
**“The Black–Scholes Option Pricing Model in the Indian Equity Index Market.”**

It implements a mathematically correct, dividend-adjusted Black–Scholes–Merton
pricing engine for NIFTY 50 / BANK NIFTY options, an experimental machine-learning
pricing module (Random Forest + Gradient Boosting), comparative error metrics,
interactive sensitivity analysis, and a full academic write-up.

## Data integrity (read this first)

This app **does not fabricate real NSE option prices**.

- **Real data** comes in through CSV upload.
- The bundled sample (`data/sample_synthetic_options.csv`) and anything made by
  the synthetic generator are **clearly labelled `data_source = synthetic`** and
  exist only so the app runs out of the box.
- Metrics computed on synthetic data are **demonstration only** and do **not**
  represent real-market model accuracy. The UI says so wherever synthetic data
  is in use.

## Installation

```bash
# 1. (recommended) create a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2. install dependencies
pip install -r requirements.txt

# 3. run
streamlit run app.py
```

Python 3.9+ recommended. `yfinance` is optional — the app runs fully without
internet; the live-spot tab simply reports that the fetch is unavailable.

## Using the app

1. **Indian Index Data** — upload a real options CSV, or generate labelled
   synthetic demo data to explore.
2. **Black–Scholes Calculator** — price any single contract; see d1/d2, Greeks,
   put–call parity and the formulas.
3. **Machine Learning Models** — train RF + Gradient Boosting with a
   chronological, leakage-free split; see train/test counts and feature importance.
4. **Model Comparison** — Market vs BSM vs ML with MAE / RMSE / MAPE, error by
   moneyness, predicted-vs-actual, and a downloadable prediction file.
5. **Sensitivity Analysis** — price vs volatility, time, spot, and strike.
6. **Research Findings** — the full write-up for the report.

## CSV schema

Required columns:

```
date, underlying, spot, strike, expiry, option_type, market_price
```

Optional columns (sensible defaults applied if absent):

```
risk_free_rate, dividend_yield, data_source
```

- `date`, `expiry` — `YYYY-MM-DD`
- `option_type` — `call` or `put` (also accepts CE/PE, c/p)
- `market_price` — observed premium (the test target)
- Time to expiry (years) is derived as `(expiry − date) / 365`.

A valid example ships in `data/sample_synthetic_options.csv`.

## Project structure

```
bs_indian_options/
├── app.py                  # Streamlit app (7 pages, dark terminal UI)
├── requirements.txt
├── README.md
├── data/
│   └── sample_synthetic_options.csv   # CLEARLY LABELLED synthetic demo data
└── src/
    ├── pricing.py          # dividend-adjusted BSM, Greeks, implied vol, parity
    ├── data_loader.py      # CSV validation, synthetic generator, optional yfinance
    ├── ml_models.py        # RF + Gradient Boosting, chronological split, no leakage
    ├── metrics.py          # MAE / RMSE / MAPE (zero-safe), bias
    ├── sensitivity.py      # parameter sweeps
    ├── viz.py              # Plotly dark-theme charts
    └── content.py          # academic research narrative
```

## Methodology notes

- **Volatility** for the Black–Scholes benchmark is estimated **independently**
  of the premium being tested (realised-vol proxy or a user-set value) — it is
  deliberately **not** backed out of the same market price, which would make the
  comparison circular.
- **No leakage**: `market_price` and any implied-volatility column are excluded
  from the ML feature matrix.
- **Chronological split**: when a usable `date` column is present, the model
  trains on the earliest observations and is tested on the most recent.
- **MAPE** floors near-zero prices so deep-OTM premiums don’t distort the percentage.

## Limitations

Synthetic metrics are illustrative only; ML models interpolate within their
training distribution and extrapolate poorly; a single realised-vol estimate is
a simplification (GARCH / India VIX would be stronger); the European formula
approximates American single-stock options. See the **Research Findings** page
for the full list.

---

*Academic research tool. Not investment advice.*
