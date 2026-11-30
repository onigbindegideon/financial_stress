# Mobile Money Liquidity Stress Early Warning System

An end-to-end machine learning pipeline that detects early behavioral warning signs of financial hardship in mobile money transactions—predicting which customers are likely to experience liquidity stress within the **next 30 days** using **six months (`M6` oldest → `M1` latest)** of transactional history.

---

## Table of Contents
1. [Problem Statement & Evaluation Metric](#problem-statement--evaluation-metric)
2. [Key Exploratory Data Insights](#key-exploratory-data-insights)
3. [Feature Engineering Architecture](#feature-engineering-architecture)
4. [Modeling, Calibration & Ensembling](#modeling-calibration--ensembling)
5. [Experimental Progression & Results](#experimental-progression--results)
6. [Interpretability & Diagnostics](#interpretability--diagnostics)
7. [Project Structure & Setup](#project-structure--setup)

---

## Problem Statement & Evaluation Metric

Mobile money is central to daily financial life across Africa, enabling households and small businesses to receive income, pay bills, and manage liquidity. Before formal default occurs, financial strain surfaces as subtle shifts in transaction cadence, balance buffers, and channel usage.

* **Objective:** Predict binary probability `liquidity_stress_next_30d` (`1` = stress, `0` = no stress) from 183 raw demographic and monthly aggregated transaction features (`M1` latest to `M6` oldest).
* **Evaluation Metric (Weighted Error — Lower is Better):**
  \[\text{Weighted Error} = 0.60 \times \text{Log Loss} + 0.40 \times (1 - \text{ROC-AUC})\]
  Because **Log Loss carries 60% weight**, predicted probabilities must be sharply ranked *and* well-calibrated without overconfident false positives.

---

## Key Exploratory Data Insights

* **Target Distribution:** `85.0%` Non-Stressed (`0`) vs. `15.0%` Liquidity Stressed (`1`). Natural class priors were preserved (no synthetic oversampling) to protect Log Loss calibration.
* **The `M4 → M3` Balance & Cash-Flow Cliff:** Stressed customers initially hold healthy balances in `M6–M4`, experience a sharp collapse in daily average balance and net cash flow between `M4` and `M3`, and remain trapped in negative net cash burn through `M2` and `M1`.
* **Segment Risk Hierarchy:** High-Value Customers (`HVC`, ~19% stress rate) and Low-Value Customers (`LVC`, ~17% stress rate) exhibit significantly higher vulnerability than Medium-Value Customers (`MVC`, ~12.5%).
* **Data Integrity:** Zero missing values, zero negative balance anomalies, and age cleanly bounded between `18` and `70`.

---

## Feature Engineering Architecture

Expanded the dataset from **183 raw columns to 286 features** across six behavioral domains:

1. **Monthly Cash-Flow Reconstruction (`M1`–`M6`):** Reconstructed `total_inflow` (`received + deposit + transfer_from_bank`), `total_outflow` (`paybill + merchantpay + mm_send + withdraw`), `net_flow`, and `in_out_ratio` per month.
2. **Balance Trajectory & Cliff Indicators:** Captured `bal_cliff_m3_m4`, `bal_recent_vs_old_ratio` (`M1–M3` vs. `M4–M6`), `bal_m1_vs_max_ratio`, 6-month volatility (`bal_std_6m`, `bal_cv_6m`), and consecutive balance drop streaks.
3. **Linear Trend Slopes (`M6 → M1` & `M3 → M1`):** Vectorized OLS slopes for balance, net cash flow, inflows, and outflows across 6-month and 3-month horizons.
4. **Liquidity Runway & Cash-Out Urgency:** Measured `m1_liquidity_runway` (`balance / outflow`), `m1_cashout_urgency` (`withdraw / inflow`), and `m1_borrow_share` (`P2P received / inflow`).
5. **Channel Value, Volume & Ticket-Size Shifts:** Computed `M1–M3` vs. `M4–M6` ratios and average transaction sizes (`total_value / volume`) across all 7 transaction channels (`paybill`, `merchantpay`, `transfer_from_bank`, `mm_send`, `received`, `deposit`, `withdraw`).
6. **Leak-Free Out-of-Fold Peer Normalization:** Compared individual `M1` balance and net flow against `segment` peer medians computed strictly inside each training fold.

---

## Modeling, Calibration & Ensembling

* **Leak-Free Validation Strategy:** Locked away an untouched **20% Stratified Holdout Test Set** prior to modeling; performed all feature selection, peer normalization, model training, calibration, and weight optimization via **5-Fold Stratified Cross-Validation** on the remaining 80%.
* **Heterogeneous Tree Ensemble:** Combined three distinct gradient boosting architectures:
  * **CatBoost** (Symmetric trees with native categorical statistics)
  * **LightGBM** (Leaf-wise gradient boosting)
  * **XGBoost** (Depth-wise gradient boosting with native categorical splits)
* **Platt Scaling & Weight Optimization:** Applied logistic calibration (`Platt scaling`) on out-of-fold logits for each model family, then used `scipy.optimize.minimize` to learn optimal blend weights (`CatBoost: 0.527`, `LightGBM: 0.275`, `XGBoost: 0.198`).

---

## Experimental Progression & Results

| Iteration | Features | Log Loss (60%) | ROC-AUC (40%) | Weighted Error |
| :--- | :---: | :---: | :---: | :---: |
| **1. Raw Baseline (LightGBM)** | 183 | `0.27683` | `0.88281` | `0.21298` |
| **2. Feature Engineering v1** | 264 | `0.24682` | `0.90865` | `0.18463` |
| **3. Feature Engineering v2** | 286 | `0.24450` | `0.91017` | `0.18263` |
| **4. CatBoost Single (Calibrated)** | 286 | `0.24294` | `0.91139` | `0.18121` |
| **5. 3-Model Calibrated Ensemble (5-Fold OOF)** | **286** | **`0.24185`** | **`0.91210`** | **`0.18027`** |
| **6. Final Evaluation (Untouched 20% Holdout)** | **286** | **`0.25144`** | **`0.90688`** | **`0.18811`** |

---

## Interpretability & Diagnostics

* **Top Predictive Signals (SHAP & Split Importance):** `bal_recent_vs_old_ratio`, `withdraw_val_recent_vs_old`, `paybill_val_recent_vs_old`, `nf_recent_sum`, `in_out_ratio_recent_mean`, and `inflow_slope_6m`.
* **Saved Diagnostic Artifacts:**
  * `eda_dashboard.png` — 6-month balance trajectories, net cash-flow cliffs, and categorical stress rates.
  * `top_20_features.png` — Feature importance comparison validating engineered ratios over raw columns.
  * `calibration_and_separation.png` — Holdout reliability curve and predicted probability separation across classes.
  * `shap_summary.png` — SHAP beeswarm impact plot across top risk drivers.

---

## Project Structure & Setup

```text
├── train.csv                        # Raw 6-month mobile money behavioral dataset
├── liquidity_stress_pipeline.ipynb  # End-to-end EDA, FE, CV, Ensembling, Calibration & SHAP
├── eda_dashboard.png                # Exploratory visual diagnostics
├── top_20_features.png              # Engineered feature importance plot
├── calibration_and_separation.png   # Holdout calibration & class separation curves
├── shap_summary.png                 # SHAP feature impact beeswarm plot
└── README.md
```

### Quickstart
```bash
pip install numpy pandas matplotlib seaborn scikit-learn lightgbm xgboost catboost shap scipy
```

