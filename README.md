# Supply-Chain Demand Forecasting — Raw Material Deliveries

> Conservative, quantile-based forecasting of cumulative raw-material deliveries
> for an industrial smelting operation. Built as an industry consulting project
> for the *Modern Machine Learning in Practice* course (TDT4173, NTNU).

![Python](https://img.shields.io/badge/Python-3.x-blue)
![XGBoost](https://img.shields.io/badge/XGBoost-2.x-brightgreen)
![Prophet](https://img.shields.io/badge/Prophet-time--series-orange)
![Optuna](https://img.shields.io/badge/Optuna-HPO-purple)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## Overview

This project tackles a real supply-chain forecasting problem: predicting the
**cumulative weight of incoming raw-material deliveries** for the first five
months of the year, per material, so that downstream production (smelting) can
be planned without over-committing resources.

The task was set as a Kaggle-style competition where each submission was scored
against frozen "virtual teams". It was framed around a deliberately
**asymmetric objective**: over-predicting is more costly than under-predicting,
because an over-optimistic forecast can lead to planning a smelt that cannot
actually be completed with the materials on hand.

| | |
|---|---|
| **Domain** | Industrial supply chain / logistics forecasting |
| **Problem type** | Quantile regression (time series) |
| **Objective** | Pinball / quantile loss at **α = 0.2** (penalises over-prediction) |
| **Horizon** | Cumulative deliveries, 1 Jan → any end date up to 31 May |
| **Models** | Facebook **Prophet** (best result) and **XGBoost** + Optuna |
| **Granularity** | Independent, per-material (`rm_id`) forecasting |

> **Industry context.** The brief originated from a consultancy engagement
> (Append Consulting × Hydro ASA). The underlying operational data is
> proprietary and is **not** redistributed in this repository — see
> [`data/README.md`](data/README.md). Everything published here (analysis,
> feature engineering, modelling, report) is our own work.

---

## The problem, precisely

For each raw material `rm_id` and each requested forecast window
`[1 Jan 2025, end_date]`, predict the total **net weight (kg)** delivered in
that window. Submissions are scored with the quantile loss at α = 0.2:

```
QuantileLoss_0.2(F, A) = max( 0.2 · (A − F),  0.8 · (F − A) )
```

where `A` is the actual cumulative weight and `F` the forecast. Because the
0.8 weight falls on over-prediction (`F > A`), the optimal model is
**intentionally conservative** and leans toward slight under-forecasting — which
matches the operational reality: you can usually keep smelting with what is on
hand, but you cannot run a smelt you planned on materials that never arrived.

---

## Approach

### 1. Exploratory Data Analysis

The EDA wasn't decoration — every modelling decision traces back to a finding.
Highlights:

- **Unit anomalies.** A handful of purchase orders were recorded in pounds
  rather than kilograms; standardised everything to kg before aggregation.
- **Pareto / ABC structure.** ~16 of 203 materials account for ~80 % of total
  received volume; a small set of suppliers dominates a long tail. Modelling
  effort was concentrated where it matters.
- **COVID discontinuity.** 2020–2022 showed extreme, atypical volatility
  (stagnation → all-time peak → contraction). These years were treated as a
  structural break rather than signal.
- **Seasonality & calendar effects.** Strong day-of-week patterns (mid-week
  peaks, weekend troughs), month-end slowdowns, and a clear halving of volumes
  on national holidays (Norwegian calendar).
- **Material lifecycles.** Some materials are phased out or substituted over
  time; distinguishing *active* from *discontinued* materials prevents
  systematic over-forecasting.

### 2. Model A — Prophet (best leaderboard result)

A **per-material Prophet** model (one model per active `rm_id`). The key insight
was to **reframe the target**: instead of forecasting sparse, zero-inflated daily
arrivals, the model fits the **smooth cumulative growth curve**, which turns
noise into signal and plays directly to Prophet's strengths.

- Additive decomposition: trend + weekly seasonality + Norwegian holidays +
  a working-days regressor.
- Active-material and minimum-history filters to avoid training on dead series.
- Conservative trend flexibility (`changepoint_prior_scale = 0.008`) for stable,
  generalisable forecasts.
- Monotonic post-processing (cumulative sums can't decrease) plus a
  volume-aware **shrink factor** that pulls down predictions for uncertain
  low-volume materials — a built-in risk-management layer aligned with the
  asymmetric loss.

### 3. Model B — XGBoost + Optuna

A single global gradient-boosting model with **horizon-agnostic training**:
samples span windows from 1 to 151 days, so one model serves any requested
horizon. The real engine here is the **feature engineering** (30+ features):

- **Calendar / window**: window length, business days, weekend count, cyclical
  month encoding, days-to-month-end.
- **Purchase-order signals**: scheduled quantities falling inside the window.
- **Historical aggregates & rolling stats**: 7/30/90-day receivals, means,
  std, linear trends, counts, coefficient of variation, zero-day ratio.
- **Logistics features**: typical truckload size, expected truck count.
- **Lead-time & supplier reliability** scores.
- **Seasonal priors** (per-material month / day-of-week averages) as
  regularisation anchors for sparse materials.
- A **Croston intermittent-demand baseline** fed in as a feature — letting the
  trees learn residual corrections on top of a domain-appropriate prior.

Hyperparameters were tuned with **Optuna** (TPE sampler). A deliberate finding:
*more* trials improved local validation but degraded leaderboard scores
(validation-set overfitting), so the search was capped where the public/local
gap stayed stable. A chronological per-material validation split was used to
avoid look-ahead leakage.

---

## Results

- **Prophet** produced the **best public-leaderboard solution**, thanks to the
  cumulative-curve reframing and per-material specialisation.
- **XGBoost** reached a best public-leaderboard quantile error of **~5136** and
  was competitive once the full engineered feature set was in place, but did not
  surpass Prophet.
- Both models satisfy the core business constraint: **conservative, stable
  forecasts** that prefer slight under-prediction.

The final XGBoost configuration (feature list, tuned hyperparameters, quantile
level) is documented in
[`models/best_xgb_model_meta.json`](models/best_xgb_model_meta.json).

> Full methodology, all experiments (including approaches that didn't make the
> cut), figures, and interpretation are in
> **[`report/project_report.pdf`](report/project_report.pdf)** (41 pages).

---

## Repository structure

```
.
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── notebooks/
│   ├── 01_prophet_forecasting.ipynb     # Prophet pipeline (best result)
│   └── 02_xgboost_forecasting.ipynb     # XGBoost + Optuna pipeline
├── models/
│   ├── README.md
│   └── best_xgb_model_meta.json         # final config: features, params, α, scores
├── report/
│   └── project_report.pdf               # full technical report
├── docs/
│   └── kaggle_metric.ipynb              # official quantile-loss scoring function
└── data/
    └── README.md                        # schema + how to obtain/place the data
```

---

## Reproducing

```bash
# 1. Environment
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Data
#    Place the original CSVs under data/ as described in data/README.md
#    (not redistributed here).

# 3. Run
jupyter notebook notebooks/01_prophet_forecasting.ipynb
```

> The original competition required CPU-only execution for byte-for-byte
> reproducibility; results can differ slightly across hardware due to the
> stochastic nature of the optimisers. To match leaderboard scores exactly,
> pin library versions in `requirements.txt`.

---

## Skills demonstrated

- **Time-series & quantile forecasting** under an asymmetric business loss.
- **Two complementary modelling paradigms**: additive decomposition (Prophet)
  vs. gradient-boosted trees (XGBoost), with a reasoned comparison.
- **Domain-driven feature engineering** (30+ features) including Croston
  intermittent-demand modelling and supplier-reliability scores.
- **Hyperparameter optimisation** with Optuna, and an honest treatment of
  validation-set overfitting.
- **Rigorous EDA → modelling traceability** and clear technical communication.

**Stack:** Python · pandas · NumPy · Prophet · XGBoost · Optuna · Matplotlib · Seaborn

---

## Authors

- Anass Chebbaki
- Silvia Bortoluzzi
- Alessandro Rimondi

Course project for **TDT4173 — Modern Machine Learning in Practice**, NTNU.
Problem brief by Append Consulting AS in collaboration with Hydro ASA.

## License

Source code and documentation: [MIT](LICENSE). The underlying datasets are
proprietary and are **not** covered by this license or included in the repo.
