# 🛡️ FinTech Fraud Detection Platform

End-to-end ML system for imbalanced financial fraud detection — **XGBoost champion model** with **cost-based decisioning**, **$-weighted business metrics**, **decile lift analysis**, **segmentation**, and **PSI/KS drift monitoring**.

> **Attribution:** This repository is a reproduction and improvement of [fahadamjad009/fintech-fraud-detection-platform](https://github.com/fahadamjad009/fintech-fraud-detection-platform) (MIT License, original work by Fahad Amjad). The original pipeline, dashboard and API layout are preserved; the following changes were made on top of it:
>
> - **Decision layer** — XGBoost threshold re-optimised on net benefit (0.97 → 0.44); net benefit now subtracts leaked fraud dollars; dashboard reads the threshold from the optimiser output instead of hard-coded values.
> - **Business assumptions** — test-window duration computed from the `Time` column (9.6 h → 48 h), so the FTE requirement drops from 3.4 to 0.7 analysts.
> - **Drift monitoring** — real time split (first vs second half) instead of synthetic noise, equal-frequency PSI bins, PSI-only flagging at 0.25 (30 features → 8 flagged).
> - **Delivery** — API serves the XGBoost model with the 0.44 default threshold; dashboard reads live API request logs.
> - **Validation** — stratified bootstrap 95% CIs, out-of-time (day 1 → day 2) check, and a same-definition LightGBM comparison.

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![FastAPI](https://img.shields.io/badge/FastAPI-Scoring%20API-009688?logo=fastapi&logoColor=white)](api/app.py)
[![XGBoost](https://img.shields.io/badge/XGBoost-Champion%20Model-FF6600)](src/models/train_xgb.py)
[![Dataset](https://img.shields.io/badge/Dataset-Kaggle%20CC%20Fraud-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

![Hero — Executive Summary at cost-optimum threshold](docs/screenshots/00_hero_executive.png)

---

## 📊 Headline numbers

XGBoost champion at cost-optimum threshold **0.44**, evaluated on stratified 20% holdout:

| Metric | Value | Context |
|---|---|---|
| **$-weighted catch rate** | **82.8%** (95% CI 64.1–98.7%) | $8,818 of $10,645 fraud volume caught |
| **Top-decile fraud capture** | **93.9%** (95% CI 88.8–98.0%) | Top 10% of scores → 93.9% of all fraud (98.7% of fraud $) · **9.4× lift** |
| **Net financial benefit** | **$6,337** (95% CI $2,050–$11,610) | After $655 operational cost on 131 alerts (caught $8,818 − leaked $1,826 − cost $655) |
| **Alert rate** | **0.230%** | 131 alerts of 56,962 transactions reviewed |
| **PR-AUC / ROC-AUC** | **0.868** (95% CI 0.806–0.922) / 0.982 | XGBoost champion |
| **Brier score** | **0.0009** | Probability calibration (lower is better) |
| **Score KS statistic** | **0.91** | Class separation (higher is better) |

> 95% CIs from stratified bootstrap (1,000 resamples) of the 20% holdout (`reports/bootstrap_ci.json`); wide intervals reflect the small number of fraud cases (98 in holdout).

Baseline for comparison: Logistic Regression PR-AUC 0.72 / ROC-AUC 0.97. The XGBoost lift in PR-AUC matters because PR is the right metric for imbalanced data (0.17% fraud rate). A same-definition LightGBM check reached PR-AUC 0.852 / net benefit $6,446 vs XGBoost 0.868 / $6,337 — the gap sits inside the bootstrap CI, so XGBoost stays the champion.

### Robustness checks (beyond the point estimates)

| Check | What it does | Result | Reading |
|---|---|---|---|
| **Stratified bootstrap** (1,000 resamples, 98 fraud cases) | Resamples the holdout to quantify sampling uncertainty | PR-AUC 0.806–0.922 · $-catch 64.1–98.7% · net benefit $2,050–$11,610 | Intervals are wide — point estimates are not over-precise |
| **Out-of-time split** (`src/models/validate_oot.py`) | Trains on day 1 only, picks the threshold from day-1 5-fold OOF scores, tests once on day 2 (140,020 transactions, 211 fraud cases) | PR-AUC 0.8679 → 0.7955 · ROC-AUC 0.9819 → 0.9794 · $-catch 82.8% → 67.2% · net benefit per test transaction $0.111 → $0.048 | The random 80/20 split is optimistic mainly in PR-AUC and dollar capture, not ROC-AUC; thresholds do not transfer (day-1 CV picked 0.11, yet the fixed 0.44 actually earned more out-of-time: $7,371 vs $6,750) → recalibrate thresholds on recent data before deployment |
| **LightGBM same-definition comparison** (`src/models/train_lightgbm.py`) | Same split, features and net-benefit formula; `scale_pos_weight` chosen by 5-fold CV on the training split | PR-AUC 0.852 · ROC-AUC 0.978 · net benefit $6,446 on 90 alerts | Within the bootstrap CI of XGBoost (0.868 / 0.982 / $6,337 on 131 alerts) → keep XGBoost; LightGBM is sensitive to extreme positive weights (`spw≈577` dropped PR-AUC to 0.675) |

> All three checks are read-only: they write their own JSON reports and do not alter the champion artifacts. The OOT result is a single split of a 48-hour dataset, so part of the gap reflects the smaller day-1 training set (145k vs 228k rows).

---

## 🎯 What this is

A production-minded fraud detection pipeline on the Kaggle Credit Card Fraud benchmark (284,807 transactions, PCA-anonymized features, 0.17% fraud). The differentiator is the **business layer** stacked on top of the model: $-weighted metrics, cost-based threshold optimization, decile lift, segment performance, drift monitoring — the kind of output a fraud product team would actually use to make daily decisions.

**The full stack:**

- 🧪 **Offline training** — Logistic Regression baseline → XGBoost champion, stratified 80/20 split (`random_state=42`)
- 💰 **Cost-based decisioning** — every threshold ties to an explicit dollar outcome via configurable FP cost + leak multiplier
- 📈 **$-weighted business metrics** — fraud teams report in dollars, not just recall
- 🔬 **Decile lift table** — industry-standard concentration view
- 📡 **PSI + KS drift monitoring** — catches silent model decay
- 🖥️ **Interactive Streamlit dashboard** — threshold slider drives live recomputation of all business metrics from a pre-baked 101-point sweep
- ⚡ **FastAPI real-time scoring service** — production-style inference endpoint

---

## 🖼️ Dashboard walkthrough

The Streamlit dashboard has six tabs. Each is built to answer a specific question a fraud team would ask.

### Executive Summary — *"What's the state of the system right now?"*

Live KPIs at top, color-coded decision-state banner, hero callouts, and a threshold trade-off curve so you can see — in one screen — whether the current operating point is leaving money on the table.

![Threshold trade-off curve](docs/screenshots/01_threshold_tradeoff.png)

### Business Impact — *"What's it worth in dollars at this threshold?"*

Drag the threshold slider in the sidebar; every metric recalculates live. Catch performance, dollar flow, and cost/benefit are surfaced separately so the trade-offs are explicit.

![Business impact grid](docs/screenshots/02_business_impact.png)

### Operations & Decile Lift — *"How concentrated is the fraud, and can my team handle the queue?"*

The decile lift table — sorted by score, bucketed into 10 — shows where the fraud actually lives. Top decile captures 93.9% of fraud (98.7% of fraud dollars) with 9.4× lift. Below it: alert sizing and analyst capacity planning, with FTE math against your configured cases-per-hour.

![Decile lift table](docs/screenshots/03_decile_lift.png)

![Alert volume and capacity planning](docs/screenshots/04_alert_capacity.png)

### Model Performance — *"Is the model actually any good?"*

Champion vs Baseline comparison, Brier score for probability calibration, score KS for class separation, plus the full diagnostic plot set (PR/ROC, score distribution, threshold sweep, cost curve).

![Champion vs Baseline + model quality metrics](docs/screenshots/05_model_performance.png)

### Segments — *"Where is the model weak?"*

Performance by transaction amount and hour-of-day. Small transactions are the model's weakness here (yellow bar) — exactly the kind of honest segment view that informs whether to ensemble with a separate small-ticket model.

![Segment performance by transaction amount](docs/screenshots/06_segments.png)

### Monitoring & Drift — *"Is the production world still the world the model was trained on?"*

Production-style drift monitoring with **PSI** (bin-shift magnitude, computed on **equal-frequency decile bins** placed at reference quantiles) and **KS** (distributional significance). Color-coded severity flags per feature, with industry-standard thresholds (PSI <0.10 stable, 0.10–0.25 watch, >0.25 alert).

![Drift detection table](docs/screenshots/07_drift_monitoring.png)

> ⚠️ *Drift here compares the first vs second half of the 48-hour dataset (split at the Time median); no synthetic noise is added. In production this would compare a sliding window of live traffic against the training distribution.*

**Current snapshot:** 30 monitored features → **8 flagged** (PSI > 0.25: V1, V3, V28, V25, V15, V5, V22, V11), **7 watch**, **15 stable**. Equal-frequency binning matters for long-tailed features: V1 has KS 0.41 but its equal-width PSI was only 0.025 (nearly all mass fell into one bin); with quantile bins its PSI is 1.417 and it ranks first. The 0.10 / 0.25 cut-offs are an industry convention — the PSI values themselves depend on the binning scheme.

---

## 🏗️ Architecture

```mermaid
flowchart LR
    A[Raw Kaggle CSV<br/>284k transactions] --> B[CSV to Parquet]
    B --> C[Feature engineering<br/>+ Amount_log]
    C --> D[Stratified 80/20<br/>split, seed 42]
    D --> E1[Logistic<br/>Regression<br/>baseline]
    D --> E2[XGBoost<br/>champion]
    E2 --> F[Cost-based<br/>threshold<br/>optimiser]
    E2 --> G[business_metrics<br/>module Tier 1-5]
    G --> H[business_metrics.json<br/>+ decile_lift.csv<br/>+ figures/]
    H --> I[Streamlit<br/>dashboard<br/>6 tabs]
    E2 --> J[FastAPI<br/>scoring API]
    C --> K[PSI + KS<br/>drift detector]
    K --> H

    style E2 fill:#00C896,color:#000,stroke:#00C896
    style I fill:#FF4B4B,color:#fff,stroke:#FF4B4B
    style J fill:#009688,color:#fff,stroke:#009688
    style H fill:#FFD700,color:#000,stroke:#FFD700
```

Detailed design notes: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) · field-level data contract: [`docs/data_contract.md`](docs/data_contract.md).

---

## 📁 Repository structure

```
fintech-fraud-detection-platform/
├── api/
│   └── app.py                          FastAPI real-time scoring endpoint
├── dashboards/
│   └── app.py                          Streamlit consultant-tier dashboard (6 tabs, ~750 lines)
├── data/
│   ├── raw/                            Kaggle CSV (gitignored)
│   ├── processed/                      Parquet (gitignored)
│   └── features/                       Engineered feature matrix (gitignored)
├── docs/
│   ├── ARCHITECTURE.md                 System design
│   ├── data_contract.md                Field definitions
│   └── screenshots/                    Dashboard screenshots in this README
├── models/                             Trained .joblib artifacts (gitignored)
├── monitoring/
│   ├── detect_drift.py                 PSI + KS drift detector
│   └── reports/                        Drift report snapshots (committed)
├── pipelines/
│   └── run_ingestion.ps1               Windows ingestion runner
├── reports/
│   ├── business_metrics.json           Tier 1-5 metrics + 101-point threshold sweep
│   ├── decile_lift_table.csv           Industry-standard decile table
│   ├── baseline_metrics.json           LR baseline
│   ├── xgb_metrics.json                XGBoost champion
│   ├── cost_threshold_optimum.json     Cost-based optimal threshold
│   ├── xgb_threshold_optimum.json      Net-benefit optimum for XGBoost (0.44)
│   ├── bootstrap_ci.json               Stratified bootstrap 95% CIs
│   ├── oot_validation.json             Out-of-time (day 1 -> day 2) check
│   ├── lightgbm_metrics.json           LightGBM same-definition comparison
│   └── figures/                        PR/ROC/cost/comparison plots + dashboard screenshots
└── src/
    ├── ingestion/                      Kaggle to Parquet pipeline
    ├── features/                       Feature engineering (Amount_log)
    ├── models/                         Train LR + XGB (+ LightGBM check), threshold optimiser, bootstrap CI, OOT validation, model comparison
    ├── analytics/                      <- business_metrics.py (the consulting layer)
    └── validation/                     Schema checks for raw data
```

---

## 🚀 Run locally (Windows / PowerShell)

```powershell
# 1) Clone
git clone https://github.com/JuneBreeze/fintech-fraud-detection-platform.git
cd fintech-fraud-detection-platform

# 2) Virtual env (Python 3.11+)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3) Install dependencies
pip install -r requirements.txt

# 4) Get the dataset
#    Download creditcard.csv from Kaggle and place at data/raw/creditcard.csv
#    https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

# 5) Run the pipeline (each step is idempotent)
python src/ingestion/convert_to_parquet.py
python src/features/build_features.py
python src/models/train_baseline_logreg.py
python src/models/train_xgb.py
python src/models/cost_threshold_optimiser.py
python -m src.models.optimise_xgb_threshold
python src/models/make_baseline_plots.py
python src/models/compare_models.py
python monitoring/detect_drift.py
python -m src.analytics.business_metrics

# Optional read-only checks (each writes its own JSON report)
python -m src.models.bootstrap_ci
python -m src.models.validate_oot
python -m src.models.train_lightgbm

# 6) Launch the Streamlit dashboard
streamlit run dashboards/app.py
# Opens at http://localhost:8501

# 7) (Optional) Launch the FastAPI scoring service
uvicorn api.app:app --reload --port 8000
# Swagger UI at http://localhost:8000/docs
```

---

## 🧮 The business metrics layer

`src/analytics/business_metrics.py` is the consulting differentiator. It recreates the XGBoost champion holdout and computes:

**Tier 1 — Business Impact**
- $-weighted catch rate (the metric fraud teams actually report)
- Fraud $ caught / leaked / total at risk
- Operational cost = alert volume × cost per FP
- Net financial benefit = caught − op cost − (leaked × multiplier)
- Approval & decline rates

**Tier 2 — Operations**
- Full decile lift table (industry standard)
- Cumulative gains (count + $-weighted)
- Alert volume + daily-equivalent + FTE capacity math

**Tier 3 — Model quality**
- Brier score (probability calibration)
- Score KS statistic (class separation)

**Tier 4 — Drift monitoring**
- PSI + KS per feature (see `monitoring/detect_drift.py`)

**Tier 5 — Segment performance**
- By transaction amount bucket (Small / Medium / Large / XL)
- By hour-of-day (24-hour profile)

**101-point threshold sweep**
- Every business metric pre-computed at thresholds 0.00 to 1.00 in 0.01 steps
- Enables the dashboard slider to do live recomputation without loading the model in the dashboard process (read-only against pre-baked JSON)

Outputs: `reports/business_metrics.json` (80 KB), `reports/decile_lift_table.csv`.

---

## ⚠️ Honest limitations

- **Benchmark data** — Kaggle Credit Card Fraud, PCA-anonymized V1–V28. Patterns are real but feature names are abstract.
- **48-hour holdout window** — the test set spans ~48 hours of transactions (span of the Time column). Numbers in this README are **not annualized**.
- **Drift uses a real time split** — the monitoring tab compares the first half (reference) vs the second half (current) of the 48-hour data, split at the Time median. In production, replace "current" with a sliding window of live traffic.
- **Drift is monitored, not acted on** — 8 of 30 features flag PSI > 0.25 between the two halves, but no retraining trigger is wired; the out-of-time check above quantifies the performance drop instead.
- **Out-of-time check is a single split** — day 1 → day 2 only (211 fraud cases), and the day-1 training set is half the size of the random split, so part of the PR-AUC gap reflects less training data rather than leakage alone.
- **Cost parameters are configurable** — the defaults ($5 per FP, 1.0× leak multiplier) are illustrative; adjust the dashboard sidebar to your unit economics.
- **Local-only serving** — both the FastAPI scoring endpoint and the Streamlit dashboard run locally; the dashboard is read-only against pre-computed artifacts.
- **Single-table benchmark** — no external data joins, no graph features, no behavioral history.

---

## 🛠️ Tech stack

**ML & data**
Python 3.11 · XGBoost (champion) · scikit-learn (baseline + utilities) · pandas · NumPy · pyarrow · SciPy · joblib

**Apps & serving**
Streamlit (dashboard) · FastAPI + Uvicorn (scoring endpoint) · Plotly + Matplotlib (visualizations)

**Quality & ops**
Pydantic (request/response schemas) · python-dotenv (env config) · PSI + KS test (drift monitoring) · `pyproject.toml` PEP 621 metadata · MIT license

---

## 📜 License

MIT — see [LICENSE](LICENSE).

---

*Original project by [Fahad Amjad](https://github.com/fahadamjad009) (MIT License). Reproduction, fixes and added validation by Le Junchen ([@JuneBreeze](https://github.com/JuneBreeze)).*
