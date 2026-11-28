# Telco Customer Churn Prediction



End-to-end, leakage-free machine learning pipeline, SHAP explainability study, and interactive Streamlit risk-scoring application built on the IBM Telco Customer Churn dataset.

---

## Problem Statement

Acquiring a new telecom subscriber is substantially more expensive than retaining an existing customer. Because missing an at-risk churner (False Negative) is costlier than sending a retention incentive to a loyal customer (False Positive), this project builds a reproducible churn risk scoring system optimized for **recall-weighted retention economics** rather than naive classification accuracy.

---

## Dataset

- **Source:** [IBM Telco Customer Churn Sample Data](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv) (`data/raw/telco_churn.csv`)
- **Size:** 7,043 customer records × 21 columns (0 duplicate rows, 0 duplicate `customerID`s)
- **Target (`Churn`):** 5,174 `No` (73.46%) vs. 1,869 `Yes` (26.54%) — a **2.77 : 1** class imbalance
- **Data quality note:** `TotalCharges` is stored as text because 11 rows contain blank strings. All 11 correspond to brand-new customers (`tenure == 0`, `Churn == "No"`), so deterministic cleaning maps `TotalCharges` to `0.0` when `tenure == 0` and falls back to training-fold median imputation inside `ColumnTransformer`.

### Exploratory Highlights

| Segment / Factor | Observed Churn Rate |
| :--- | :---: |
| Contract: `Month-to-month` vs. `One year` vs. `Two year` | **42.71%** vs. 11.27% vs. 2.83% |
| Tenure `0–12m` vs. `49–72m` | **47.44%** vs. 9.51% |
| Internet: `Fiber optic` vs. `DSL` vs. `No internet` | **41.89%** vs. 18.96% vs. 7.40% |
| Payment: `Electronic check` vs. auto-pay (`Credit card` / `Bank transfer`) | **45.29%** vs. 15.24% / 16.71% |

---

## Approach & Leakage Prevention

1. **Stateless Cleaning & Stratified Split (`src/data.py`):**
   - Drop `customerID`, coerce `TotalCharges` to numeric (`0.0` when `tenure == 0`), standardize `"No internet service"` and `"No phone service"` to `"No"`, and encode `Churn` to `0/1`.
   - Split **80/20 stratified** (`random_state=42`) into `data/processed/train.csv` (5,634 rows) and `data/processed/test.csv` (1,409 rows) **before** fitting any imputer, scaler, encoder, or sampler.
2. **Stateless Feature Engineering (`src/features.py`):**
   - `FeatureEngineer` transformer inside the sklearn `Pipeline` creates `tenure_group`, `num_services`, `avg_monthly_charge`, `has_streaming`, `has_protection_bundle`, and `is_month_to_month_and_electronic_check` identically at CV, training, evaluation, and Streamlit inference time.
3. **5-Fold Stratified CV & Imbalance Comparison (`src/train.py`):**
   - Compared Logistic Regression, Random Forest, XGBoost, and LightGBM with class weighting (`class_weight="balanced"` / `scale_pos_weight=2.7686`) vs. `SMOTE(random_state=42)` inside `imblearn.pipeline.Pipeline` (resampling training folds only).
4. **1-SD Model Selection & Optuna Tuning:**
   - Selected the simplest/most interpretable model within 1 standard deviation of the top 5-fold CV PR-AUC, then tuned hyperparameters via **40 Optuna trials** (`TPESampler(seed=42)`).
5. **Cost-Optimal Thresholding:**
   - Selected the classification threshold using **out-of-fold (OOF) predicted probabilities on `train.csv` only** (`test.csv` never touched during training or tuning).

---

## Feature Engineering Ablation (5-Fold CV on Training Set Only)

From `reports/feature_engineering_cv.json`:

| Model | Variant | ROC-AUC | PR-AUC | Recall | Delta (ROC-AUC / PR-AUC) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| LogisticRegression | Without / With | 0.8458 / 0.8455 | 0.6599 / 0.6596 | 0.8027 / 0.7953 | `-0.0003` / `-0.0003` |
| RandomForest | Without / With | 0.8263 / 0.8287 | 0.6151 / 0.6155 | 0.6482 / 0.6555 | `+0.0024` / `+0.0004` |
| XGBoost | Without / With | 0.8446 / 0.8449 | 0.6641 / 0.6634 | 0.7880 / 0.7826 | `+0.0003` / `-0.0007` |
| LightGBM | Without / With | 0.8455 / 0.8439 | 0.6643 / 0.6604 | 0.7839 / 0.7813 | `-0.0016` / `-0.0039` |

**Honest takeaway:** Engineered features produced negligible CV differences (`-0.0016` to `+0.0024` ROC-AUC, well within fold standard deviation ~0.011–0.012), because gradient-boosted trees and additive log-odds models already capture most of the underlying signal. `FeatureEngineer` was retained in the pipeline because it tightened Logistic Regression fold variance (`PR-AUC std`: `0.0197` → `0.0118`) and adds interpretable business concepts for SHAP explanations.

---

## Model Choice Rationale (Class Weights vs. SMOTE & 1-SD Rule)

From `reports/cv_model_comparison.json` (5-fold CV on 5,634 training rows):

| Model | Imbalance Setting | ROC-AUC | PR-AUC | Recall | Precision | F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **LogisticRegression** | `class_weight='balanced'` | **0.8455 ± 0.0104** | 0.6596 ± 0.0118 | **0.7953 ± 0.0345** | 0.5152 | 0.6252 |
| LogisticRegression | `SMOTE(random_state=42)` | 0.8436 ± 0.0101 | 0.6547 ± 0.0120 | 0.7893 ± 0.0361 | 0.5212 | 0.6278 |
| RandomForest | `class_weight='balanced'` | 0.8291 ± 0.0106 | 0.6172 ± 0.0301 | 0.6528 ± 0.0235 | 0.5674 | 0.6071 |
| RandomForest | `SMOTE(random_state=42)` | 0.8258 ± 0.0105 | 0.6108 ± 0.0299 | 0.5779 ± 0.0219 | 0.6016 | 0.5892 |
| LightGBM | `scale_pos_weight=2.7686` | 0.8433 ± 0.0123 | 0.6585 ± 0.0231 | 0.7786 ± 0.0209 | 0.5275 | 0.6288 |
| LightGBM | `SMOTE(random_state=42)` | 0.8410 ± 0.0105 | 0.6535 ± 0.0198 | 0.6134 ± 0.0266 | **0.6132** | 0.6126 |
| XGBoost | `scale_pos_weight=2.7686` | 0.8448 ± 0.0104 | **0.6635 ± 0.0218** | 0.7793 ± 0.0262 | 0.5302 | **0.6310** |
| XGBoost | `SMOTE(random_state=42)` | 0.8425 ± 0.0108 | 0.6543 ± 0.0237 | 0.6080 ± 0.0367 | 0.6072 | 0.6070 |

- **Class weighting beat SMOTE across every model family** on both ROC-AUC and PR-AUC.
- **Why Logistic Regression won:** The top PR-AUC was `XGBoost (scale_pos_weight)` at `0.6635 ± 0.0218` (1-SD cutoff `0.6417`). `LogisticRegression (class_weight='balanced')` matched boosting within 1 SD (`PR-AUC = 0.6596 ± 0.0118`), achieved the highest CV `ROC-AUC` (`0.8455`), and is linear, transparent, and fast to explain exactly via `shap.LinearExplainer`.
- **Optuna Tuning (40 trials):** `C = 0.5972`, `l1_ratio = 0.8614`, `solver = "saga"`, `max_iter = 3000` (5-fold CV `PR-AUC = 0.6607`, `ROC-AUC = 0.8458`).

---

## Cost Assumption & Threshold Selection

- **Cost Model:** Missing a churner (`FN`) is assumed to cost **5×** a wasted retention offer (`FP`): $\text{Cost} = 1 \cdot \text{FP} + 5 \cdot \text{FN}$.
- Minimizing average OOF cost on `train.csv` selected **`threshold = 0.33`** (OOF expected cost `0.4290` vs. `0.4647` at `0.50`).

### Cost-Ratio Sensitivity Analysis (`reports/metrics.json`)

Each optimal threshold was picked strictly on training OOF predictions for that ratio and then evaluated on `test.csv`:

| FN : FP Ratio | OOF Optimal Threshold | Test Recall | Test Precision | Test F1 | Test Accuracy | Test Expected Cost / Customer |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 2 : 1 | 0.620 | 0.6872 | 0.5636 | 0.6193 | 0.7757 | 0.3073 |
| 3 : 1 | 0.470 | 0.8155 | 0.4927 | 0.6143 | 0.7282 | 0.3698 |
| **5 : 1** | **0.330** | **0.9225** | **0.4417** | **0.5974** | **0.6700** | **0.4123** |
| 10 : 1 | 0.215 | 0.9572 | 0.3934 | 0.5576 | 0.5969 | 0.5053 |

---

## Final Held-Out Test Results (`reports/metrics.json`)

Evaluated **once** on `data/processed/test.csv` (1,409 rows, 26.54% churn) with the frozen pipeline and threshold `0.33`:

| Metric | Test @ `0.50` (95% CI) | Test @ `0.33` (95% CI) | Train OOF @ `0.33` |
| :--- | :---: | :---: | :---: |
| **ROC-AUC** | 0.8422 (`0.8207 – 0.8625`) | **0.8422 (`0.8207 – 0.8625`)** | 0.8455 |
| **PR-AUC** | 0.6357 | **0.6357** | 0.6579 |
| **Recall** | 0.7888 (`0.7471 – 0.8267`) | **0.9225 (`0.8938 – 0.9493`)** | 0.9117 |
| **Precision** | 0.5060 (`0.4652 – 0.5453`) | **0.4417 (`0.4060 – 0.4763`)** | 0.4369 |
| **F1 Score** | 0.6165 | **0.5974** | 0.5907 |
| **Accuracy** | 0.7395 | **0.6700** | — |
| **Expected Cost / Customer (5:1)** | 0.4847 (683.0 total) | **0.4123 (581.0 total)** | 0.4290 |
| **Confusion Matrix (TN / FP / FN / TP)** | 747 / 288 / 79 / 295 | 599 / 436 / 29 / 345 | — |

- **CV vs. Test Comparison:** ROC-AUC generalized within `-0.0033` (`0.8455` → `0.8422`) and recall/cost at `0.33` held closely (`0.9225` recall vs. `0.9117` OOF; `0.4123` cost vs. `0.4290` OOF). However, **PR-AUC dropped by `-0.0222` (`0.6579` → `0.6357`)** on the held-out split; a 1,000-resample bootstrap on `test.csv` (`reports/pr_auc_ci.json`) places the 95% CI for test PR-AUC at **`0.5840 – 0.6860`**, which comfortably spans the OOF value and indicates the gap is consistent with finite-sample variance on 374 test positives.
- **Informational 4-Model Test Comparison** *(selection was made via CV, not test metrics; evaluated at `0.50` default threshold)*:
  - `LogisticRegression (Tuned Final)`: ROC-AUC `0.8422`, PR-AUC `0.6357`, Brier `0.1669`, F1 `0.6165`, Cost `0.4847` (`0.4123` at `0.33`)
  - `RandomForest (class_weight)`: ROC-AUC `0.8255`, PR-AUC `0.6130`, Brier `0.1544`, F1 `0.5905`, Cost `0.6111`
  - `LightGBM (scale_pos_weight)`: ROC-AUC `0.8412`, PR-AUC `0.6593`, Brier `0.1621`, F1 `0.6198`, Cost `0.4890`
  - `XGBoost (scale_pos_weight)`: ROC-AUC `0.8438`, PR-AUC `0.6560`, Brier `0.1601`, F1 `0.6310`, Cost `0.4691`

### Key Evaluation Figures

| Confusion Matrices (`0.50` vs. `0.33`) | Precision-Recall Trade-off & Cost Curve |
| :---: | :---: |
| ![Confusion Matrices](reports/figures/confusion_matrices.png) | ![Cost Curve](reports/figures/threshold_cost_curve.png) |

| Test ROC Curve | Test Precision-Recall Curve |
| :---: | :---: |
| ![ROC Curve](reports/figures/roc_curve.png) | ![PR Curve](reports/figures/pr_curve.png) |

![Calibration Curve](reports/figures/calibration_curve.png)

---

## SHAP Explainability & Retention Hypotheses

Using `shap.LinearExplainer` with all 5,634 training rows as background (`base_value = -0.6344` log-odds; units are **log-odds**):

- **Top Individual Features (mean \|SHAP\|):**
  1. `tenure`: `0.8362` (coef `-0.9374` per SD → longer tenure strongly lowers churn risk)
  2. `InternetService_Fiber optic`: `0.4297` (coef `+0.8728` → increases risk)
  3. `Contract_Month-to-month`: `0.3808` (coef `+0.7692` → increases risk)
  4. `InternetService_No`: `0.2936` (coef `-0.8598` → decreases risk)
  5. `Contract_Two year`: `0.2882` (coef `-0.7904` → decreases risk)
- **Additivity-Preserving Grouped Importance (mean \|sum of group SHAP\|):**
  `Internet & Services` (`0.7308`) > `Tenure & Lifecycle` (`0.7213`) > `Contract Type` (`0.5878`) > `Charges & Billing` (`0.1799`) > `Payment & Risk Interaction` (`0.1677`) > `Demographics` (`0.0904`).
- **Retention Hypotheses to Test (Associative, Not Proven Causes):**
  1. *Contract migration A/B test:* Offer `Month-to-month` customers in months `0–12` an annual-plan discount or loyalty credit at month 2–3.
  2. *Fiber optic value bundle A/B test:* Trial `OnlineSecurity` / `TechSupport` add-ons (both negative log-odds drivers) for high-risk Fiber + streaming accounts.
  3. *Auto-pay nudge A/B test:* Offer a small one-time bill credit to convert `Electronic check` payers to automatic bank transfer or credit card.

| Global SHAP Beeswarm | Grouped Feature Importance |
| :---: | :---: |
| ![SHAP Beeswarm](reports/figures/shap_summary_beeswarm.png) | ![Grouped Importance](reports/figures/shap_grouped_importance.png) |

---

## Streamlit App & Risk Bands

The app outputs a class-weighted **Risk Score** (not a calibrated probability) grouped into three bands calibrated on **training OOF predictions only** (`reports/oof_risk_bands.json`):

| Risk Band | Score Range | Share of Customers (Train OOF) | Observed Churn Rate |
| :--- | :---: | :---: | :---: |
| **Low** | `< 0.33` | 44.62% (2,514) | 5.25% |
| **Elevated** | `0.33 – 0.70` | 31.54% (1,777) | 28.25% |
| **High** | `>= 0.70` | 23.84% (1,343) | 64.11% |

### App Screenshot Placeholder

> *[App Screenshot Placeholder — run `streamlit run app/streamlit_app.py` locally and capture a screenshot here.]*

---

## How to Run

Tested on **Python 3.13.7** with pinned dependencies in `requirements.txt`.

```bash
# 1. Create and activate virtual environment
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

# 2. Install pinned dependencies
pip install -r requirements.txt

# 3. Run data prep, training, evaluation, and SHAP explainability
python -m src.data
python -m src.train
python -m src.evaluate
python -m src.explain
python -m src.predict

# 4. Run unit tests
pytest -v

# 5. Launch the Streamlit app
streamlit run app/streamlit_app.py
```

---

## Streamlit Community Cloud Deployment Notes

- **Main file path:** `app/streamlit_app.py` (or `churn-prediction/app/streamlit_app.py` if the Git repository root is the parent folder)
- **Python version:** Select **Python 3.13** in Streamlit Community Cloud *Advanced settings*.
- **Committed runtime artifacts required by the app:** `models/churn_pipeline.joblib`, `models/model_metadata.json`, `reports/metrics.json`, `reports/oof_risk_bands.json`, and `data/processed/train.csv` (for the `shap.LinearExplainer` background distribution).
- **Deployment pitfalls addressed:**
  - All paths are resolved via `pathlib.Path(__file__).resolve().parent.parent` with zero hardcoded or OS-specific paths.
  - Model, metadata, and SHAP explainer are cached via `@st.cache_resource` so reruns stay sub-second.
  - Headless Matplotlib backend (`matplotlib.use("Agg")`) prevents GUI thread errors on Linux containers.
  - Logical consistency (`InternetService == "No"` forces add-ons to `"No"`) is enforced in both the UI and `src/predict.py`.

---

## Project Structure

```text
churn-prediction/
├── app/
│   └── streamlit_app.py          # Interactive risk scoring + SHAP UI
├── data/
│   ├── raw/telco_churn.csv       # Original IBM dataset (unmodified)
│   └── processed/                # Cleaned stratified train.csv & test.csv
├── models/
│   ├── churn_pipeline.joblib     # Frozen FeatureEngineer + Preprocessor + LR
│   └── model_metadata.json       # Threshold (0.33), params, cost config
├── notebooks/
│   └── 01_eda.ipynb              # Exploratory analysis & business insights
├── reports/
│   ├── figures/                  # EDA, threshold, evaluation, & SHAP plots
│   ├── cv_model_comparison.json
│   ├── feature_engineering_cv.json
│   ├── metrics.json              # Final held-out test metrics & CIs
│   ├── oof_risk_bands.json       # Train OOF band calibration
│   ├── optuna_best_params.json
│   ├── shap_summary.json
│   └── threshold_selection.json
├── src/
│   ├── data.py                   # Cleaning, splitting, ColumnTransformer
│   ├── features.py               # Stateless FeatureEngineer & CV ablation
│   ├── train.py                  # CV comparison, Optuna, OOF thresholding
│   ├── evaluate.py               # Held-out test evaluation & plots
│   ├── explain.py                # SHAP LinearExplainer & customer helper
│   └── predict.py                # Single-customer validation & risk scoring
├── tests/
│   ├── test_data.py
│   └── test_predict.py
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Limitations & Future Work

### Limitations
1. **Risk scores are not calibrated probabilities:** `class_weight="balanced"` inflates raw predicted scores (`Brier = 0.1669` on test); treat scores as triage ranks and use the OOF risk bands rather than literal probabilities.
2. **SHAP is associative, not causal:** Log-odds attributions explain model behavior on observational data and do not prove that changing a feature causes retention.
3. **Single static dataset:** Trained and tested on one 7,043-row IBM Telco snapshot without temporal splits or seasonality.
4. **Assumed 5:1 cost ratio:** Optimal threshold (`0.33`) depends directly on the `FN:FP = 5:1` business assumption (as shown in the sensitivity table, changing to `2:1` shifts the optimal threshold to `0.62`).
5. **`tenure = 0` extrapolation:** Brand-new customers have zero billing history (`TotalCharges = 0.0`), so their scores rely strictly on contract/service selections and are less reliable.

### Future Work
- **Post-hoc probability calibration:** Fit Platt scaling (`CalibratedClassifierCV`) or isotonic regression on OOF predictions if downstream systems require true churn probabilities alongside cost-optimal decisions.
- **Data & concept drift monitoring:** Track PSI / feature distribution shifts and rolling cohort churn rates once deployed.
- **Controlled retention experiments:** Run randomized A/B tests on the `Elevated` (`0.33–0.70`) and `High` (`>= 0.70`) segments to measure true incremental retention uplift per dollar spent.
#   T e l c o - C h u r n - R i s k - S c o r e r 
 
 
