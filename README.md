# Day-Ahead Electricity Demand Forecasting

Forecasting hourly electricity demand across US balancing authorities and
benchmarking machine-learning models against the official **day-ahead demand
forecast (DF)** published via the EIA. Built for the *Time Series Analysis* final
project, using exogenous features (natural gas generation, total interchange) and
a focus on peak-hour robustness.

---

## Overview

Hourly electricity data is pulled from the **EIA Open Data API v2** (region demand,
the operators' own day-ahead forecast, fuel-type generation, and interchange),
combined into a single panel across respondents, and used to train forecasting
models. The central question: *can ML models with exogenous signals beat the
utilities' own day-ahead forecast — and where does that forecast struggle?*

### Data (EIA API)

- **D** — actual demand
- **DF** — day-ahead demand forecast (the benchmark to beat)
- **NG** — net generation by fuel type
- **TI** — total interchange between regions

Data is fetched live from the API (with pagination + retries) and cached as
Parquet. Large data files are **not** committed — see "Getting started."

## Approach

```
EIA API (region / fuel / interchange) ──► dedup + combine ──► forecast-safe
                                                              feature engineering
                                                              (calendar, lags, exog)
                                                                     │
                          ┌──────────────────────────────────────────┼──────────────────────┐
                          ▼                       ▼                    ▼                       ▼
                  Benchmark: DF            Random Forest          XGBoost               SARIMAX
                (day-ahead forecast)      (D_only / D_TI_NG)   (D_only / D_TI_NG)    (per-series)
                          └──────────────────────────────────────────┴──────────────────────┘
                                                                     │
                          held-out test eval ──► peak vs off-peak ──► respondent-level diagnostics
```

Models are compared across **feature sets** (demand-only vs. demand + temperature/
interchange + natural gas) with global time-based splits, hyperparameter tuning,
and metrics reported relative to the DF benchmark.

## Results

The day-ahead forecast (DF) is a **strong benchmark**: roughly **7.6% MAPE**
(MAE ≈ 1723, RMSE ≈ 4245) on the held-out window. The analysis quantifies where
ML models and exogenous features add value and where they don't:

- **Off-peak hours**: the tuned tree-based models (Random Forest, XGBoost) are
  competitive with — and on some metrics better than — DF, with off-peak MAE in the
  ~1080–1210 range vs. DF's ~1254.
- **Peak hours**: errors rise sharply for *every* approach (DF peak MAE jumps to
  ~7900), confirming peak demand as the hardest regime and the main risk surface.
- **Exogenous features (NG, TI)**: adding them (`D_TI_NG` vs `D_only`) produces
  mixed, generally modest gains — useful in some respondent/feature combinations.
- **Respondent-level diagnostics**: performance varies widely by balancing
  authority, so a single global model masks real heterogeneity.

The honest headline: beating a professional day-ahead forecast is hard, and the
project's value is in *characterizing* the benchmark's failure modes (peaks,
specific respondents) rather than claiming a blanket win.

## Repository structure

```
.
├── notebooks/
│   ├── 01_data_access_eia_api.ipynb   # pull hourly data from the EIA API (paginated)
│   ├── 02_combined_dataset.ipynb      # merge region / fuel / interchange panels
│   └── 03_final_modeling.ipynb        # features, tuning, DF benchmark, peak analysis
├── docs/
│   └── slide-deck.pptx
├── requirements.txt
├── .env.example
├── .gitignore
└── LICENSE
```

## Getting started

> Developed on **Google Colab**; the data notebooks mount Drive and cache Parquet
> files there. The API key is read from the environment, never hardcoded.

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Get a free [EIA Open Data](https://www.eia.gov/opendata/) API key, then copy
   `.env.example` to `.env` and fill in `EIA_API_KEY` (or `export EIA_API_KEY=...`).
3. Run `01_data_access_eia_api.ipynb` to fetch and cache the data, then
   `02 → 03` to build features and reproduce the modeling and benchmark analysis.

## Notes

- Cached data (`*.parquet`) is git-ignored — it's regenerated from the API by notebook 01.
- The previously hardcoded API key has been removed; the notebook now loads it from `EIA_API_KEY`. **If that key was ever committed elsewhere, regenerate it on the EIA site.**

## License

Released under the [MIT License](LICENSE).
