# Telco Customer Churn Prediction

**Predicting which telecom subscribers are likely to leave—and explaining *why*—so retention teams can act before customers cancel.**

Built as an end-to-end, reproducible ML portfolio project featuring a leakage-free scikit-learn pipeline, cost-optimized decision thresholding, SHAP explainability, unit tests, and an interactive Streamlit web app.

---

### At a Glance

- **Goal:** Catch as many churning customers as possible without wasting retention offers, assuming missing a churner costs **5×** more than a wasted offer.
- **Model Chosen:** ElasticNet **Logistic Regression** (`class_weight="balanced"`), selected over XGBoost and LightGBM because it matched their cross-validation performance within 1 standard deviation while remaining transparent and fast to explain.
- **Held-Out Test Results (1,409 customers):**
  - **92.25% Recall** (`95% CI: 0.8938 – 0.9493`) and **44.17% Precision** (`95% CI: 0.4060 – 0.4763`) at the cost-optimal threshold (`0.33`), catching **345 of 374** churners (cutting missed churners from `79` at default `0.50` down to `29`).
  - **0.8422 ROC-AUC** (`95% CI: 0.8207 – 0.8625`) and **0.6357 PR-AUC** (`95% CI: 0.5840 – 0.6860`).
  - **14.9% Lower Expected Cost:** Reduced cost from `0.4847` units/customer (at `0.50`) to **`0.4123`** units/customer (at `0.33`).

---

## 1. The Business Problem

In subscription telecom, winning a new customer costs far more than keeping an existing one. Yet standard accuracy is a trap here: **73.46%** of customers stay, so a model that predicts *"nobody churns"* is already 73.5% accurate while catching zero churners.

Instead of optimizing accuracy at a default `0.50` cutoff, this project frames churn prediction around **asymmetric business costs**:
- **False Positive (wasted offer):** `1` cost unit (e.g., an unnecessary retention discount or outreach).
- **False Negative (missed churner):** `5` cost units (lost recurring revenue + replacement cost).

---

## 2. Dataset & Exploratory Insights

- **Source:** [IBM Telco Customer Churn Sample Dataset](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv) (`data/raw/telco_churn.csv`)
- **Size:** `7,043` customers × `21` columns (`0` duplicates).
- **Churn Rate:** `1,869` churned (**26.54%**) vs. `5,174` stayed (**73.46%**) — a **2.77 : 1** class imbalance.
- **Data Quality Catch:** `TotalCharges` was stored as text because `11` rows contained blank strings. All `11` were brand-new customers (`tenure = 0`, `Churn = "No"`), so cleaning sets their `TotalCharges` to `0.0` deterministically.

Exploratory analysis (`notebooks/01_eda.ipynb`) revealed four clear churn patterns:

| Customer Attribute | High-Churn Segment | Low-Churn Segment |
| :--- | :--- | :--- |
| **Contract Type** | Month-to-month: **42.71%** (88.6% of all churners) | Two-year contract: **2.83%** |
| **Tenure** | First 12 months (`0–12m`): **47.44%** | Loyal (`49–72m`): **9.51%** |
| **Internet Service** | Fiber optic: **41.89%** | DSL: **18.96%** / No internet: **7.40%** |
| **Payment Method** | Electronic check: **45.29%** | Auto credit card: **15.24%** / Auto bank: **16.71%** |

---

## 3. How the Pipeline Works (No Data Leakage)

Every step follows strict train/test isolation so no test information leaks into preprocessing, tuning, or threshold selection:

1. **Clean & Split First (`src/data.py`):** Strip whitespace, drop `customerID`, fix `tenure = 0` blank `TotalCharges` (`0.0`), standardize `"No internet service"` / `"No phone service"` to `"No"`, and run a **stratified 80/20 split** (`random_state=42`) into `train.csv` (`5,634` rows) and `test.csv` (`1,409` rows) *before* fitting any scaler, imputer, or encoder.
2. **Stateless Feature Engineering (`src/features.py`):** A custom `FeatureEngineer` step inside the scikit-learn `Pipeline` computes 6 domain features (`tenure_group`, `num_services`, `avg_monthly_charge`, `has_streaming`, `has_protection_bundle`, `is_month_to_month_and_electronic_check`) identically during training, testing, and live app inference.
3. **Compare Models & Imbalance Strategies (`src/train.py`):** Evaluated Logistic Regression, Random Forest, XGBoost, and LightGBM on **5-fold stratified CV** (`train.csv` only), comparing class weights vs. `SMOTE` (applied inside `imblearn.pipeline.Pipeline` to training folds only).
4. **Tune & Pick Threshold (`src/train.py`):** Tuned the chosen model with **40 Optuna trials**, then used **out-of-fold (OOF)** training predictions to pick the threshold (`0.33`) that minimizes `1*FP + 5*FN`.
5. **Evaluate Once (`src/evaluate.py`):** Froze the pipeline (`models/churn_pipeline.joblib`) and evaluated `test.csv` **exactly once**, adding 1,000-resample bootstrap 95% confidence intervals.

---

## 4. Key Results

Evaluated on the held-out test set (`1,409` customers, `26.54%` churn). All numbers come directly from `reports/metrics.json` and `reports/pr_auc_ci.json`.

### Held-Out Test Performance (`0.50` Default vs. `0.33` Chosen Threshold)

| Metric | Default Cutoff (`0.50`) | Cost-Optimal Cutoff (`0.33`) | Train OOF (`0.33`) |
| :--- | :---: | :---: | :---: |
| **ROC-AUC** *(ranking quality)* | 0.8422 (`0.8207 – 0.8625`) | **0.8422** *(95% CI: `0.8207 – 0.8625`)* | 0.8455 |
| **PR-AUC** *(positive-class ranking)* | 0.6357 (`0.5840 – 0.6860`) | **0.6357** *(95% CI: `0.5840 – 0.6860`)* | 0.6579 |
| **Recall** *(churners caught)* | 78.88% (`295 / 374`) | **92.25%** *(`345 / 374`, CI: `0.8938 – 0.9493`)* | 91.17% |
| **Precision** *(hit rate of flags)* | 50.60% | **44.17%** *(95% CI: `0.4060 – 0.4763`)* | 43.69% |
| **F1 Score** | 0.6165 | **0.5974** | 0.5907 |
| **Accuracy** | 73.95% | **67.00%** | — |
| **Expected Cost / Customer (5:1)** | 0.4847 (`683.0` total) | **0.4123** (`581.0` total) | 0.4290 |
| **Confusion Matrix (TN / FP / FN / TP)** | 747 / 288 / 79 / 295 | **599 / 436 / 29 / 345** | — |

- **CV vs. Test Generalization:** ROC-AUC (`0.8455` → `0.8422`), recall (`91.17%` → `92.25%`), and expected cost (`0.4290` → `0.4123`) generalized closely. Test PR-AUC was `0.0222` lower than Train OOF (`0.6579` → `0.6357`), which falls well inside the 95% bootstrap confidence interval (`0.5840 – 0.6860`) and reflects finite-sample variance across 374 test churners.

| Confusion Matrices (`0.50` vs. `0.33`) | Expected Cost vs. Decision Threshold |
| :---: | :---: |
| ![Confusion Matrices](reports/figures/confusion_matrices.png) | ![Cost Curve](reports/figures/threshold_cost_curve.png) |

| Test ROC Curve | Test Precision-Recall Curve |
| :---: | :---: |
| ![ROC Curve](reports/figures/roc_curve.png) | ![PR Curve](reports/figures/pr_curve.png) |

### What Changes If the Business Cost Ratio Changes?

Instead of retraining, changing the `FN:FP` assumption simply shifts the OOF threshold (`reports/metrics.json`):

| Assumed FN : FP Cost Ratio | OOF Threshold | Test Recall | Test Precision | Test Expected Cost / Customer |
| :---: | :---: | :---: | :---: | :---: |
| **2 : 1** *(conservative outreach)* | `0.620` | 68.72% | 56.36% | 0.3073 |
| **3 : 1** | `0.470` | 81.55% | 49.27% | 0.3698 |
| **5 : 1** *(chosen baseline)* | **`0.330`** | **92.25%** | **44.17%** | **0.4123** |
| **10 : 1** *(aggressive capture)* | `0.215` | 95.72% | 39.34% | 0.5053 |

---

## 5. Honest Model Selection & Ablation Findings

- **Class Weights Beat SMOTE Across Every Model:** On 5-fold CV, `class_weight="balanced"` / `scale_pos_weight=2.7686` outperformed `SMOTE(random_state=42)` for all four algorithms on both ROC-AUC and PR-AUC. Interpolating between one-hot encoded categoricals via SMOTE slightly degraded ranking quality.
- **Why Logistic Regression Won (1-SD Rule):** `XGBoost` led CV PR-AUC at `0.6635 ± 0.0218` (1-SD cutoff `0.6417`). `LogisticRegression (class_weight="balanced")` scored `0.6596 ± 0.0118` PR-AUC (well within 1 SD), achieved the **highest CV ROC-AUC (`0.8455`)** and **lowest fold variance**, and offers exact SHAP interpretability. Optuna (40 trials) selected `C=0.5972`, `l1_ratio=0.8614` (`solver="saga"`), nudging CV PR-AUC to `0.6607` and zeroing out 7 redundant features.
- **Engineered Features Gave No Significant Gain (Null Ablation):** Adding the 6 engineered features changed 5-fold CV metrics by only `-0.0016` to `+0.0024` ROC-AUC and `-0.0039` to `+0.0004` PR-AUC (pure noise within fold std). I kept `FeatureEngineer` in the pipeline because it nearly halved Logistic Regression's PR-AUC fold variance (`0.0197` → `0.0118`) and makes domain attributes explicit for SHAP.

<details>
<summary><strong>Click to expand full CV comparison, feature ablation, and informational test tables</strong></summary>

#### Feature Engineering Ablation (5-Fold CV on Training Set Only, `reports/feature_engineering_cv.json`)

| Model | ROC-AUC (Without → With) | PR-AUC (Without → With) | Recall (Without → With) |
| :--- | :---: | :---: | :---: |
| LogisticRegression | `0.8458` → `0.8455` (`-0.0003`) | `0.6599` → `0.6596` (`-0.0003`) | `0.8027` → `0.7953` (`-0.0074`) |
| RandomForest | `0.8263` → `0.8287` (`+0.0024`) | `0.6151` → `0.6155` (`+0.0004`) | `0.6482` → `0.6555` (`+0.0073`) |
| XGBoost | `0.8446` → `0.8449` (`+0.0003`) | `0.6641` → `0.6634` (`-0.0007`) | `0.7880` → `0.7826` (`-0.0054`) |
| LightGBM | `0.8455` → `0.8439` (`-0.0016`) | `0.6643` → `0.6604` (`-0.0039`) | `0.7839` → `0.7813` (`-0.0026`) |

#### Class Weights vs. SMOTE (5-Fold CV on Training Set Only, `reports/cv_model_comparison.json`)

| Model | Imbalance Setting | ROC-AUC | PR-AUC | Recall | Precision | F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **LogisticRegression** | `class_weight='balanced'` | **0.8455 ± 0.0104** | 0.6596 ± 0.0118 | **0.7953** | 0.5152 | 0.6252 |
| LogisticRegression | `SMOTE(random_state=42)` | 0.8436 ± 0.0101 | 0.6547 ± 0.0120 | 0.7893 | 0.5212 | 0.6278 |
| RandomForest | `class_weight='balanced'` | 0.8291 ± 0.0106 | 0.6172 ± 0.0301 | 0.6528 | 0.5674 | 0.6071 |
| RandomForest | `SMOTE(random_state=42)` | 0.8258 ± 0.0105 | 0.6108 ± 0.0299 | 0.5779 | 0.6016 | 0.5892 |
| LightGBM | `scale_pos_weight=2.7686` | 0.8433 ± 0.0123 | 0.6585 ± 0.0231 | 0.7786 | 0.5275 | 0.6288 |
| LightGBM | `SMOTE(random_state=42)` | 0.8410 ± 0.0105 | 0.6535 ± 0.0198 | 0.6134 | **0.6132** | 0.6126 |
| XGBoost | `scale_pos_weight=2.7686` | 0.8448 ± 0.0104 | **0.6635 ± 0.0218** | 0.7793 | 0.5302 | **0.6310** |
| XGBoost | `SMOTE(random_state=42)` | 0.8425 ± 0.0108 | 0.6543 ± 0.0237 | 0.6080 | 0.6072 | 0.6070 |

#### All 4 Model Families on Test Set *(Informational Only — Selection Was Made via CV)*

| Model | ROC-AUC | PR-AUC | Brier Score | Recall @ `0.50` | Precision @ `0.50` | F1 @ `0.50` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **LogisticRegression (Tuned Final)** | 0.8422 | 0.6357 | 0.1669 | **0.7888** *(0.9225 @ 0.33)* | 0.5060 *(0.4417 @ 0.33)* | 0.6165 |
| RandomForest (`class_weight`) | 0.8255 | 0.6130 | **0.1544** | 0.6497 | **0.5412** | 0.5905 |
| LightGBM (`scale_pos_weight`) | 0.8412 | **0.6593** | 0.1621 | 0.7781 | 0.5150 | 0.6198 |
| XGBoost (`scale_pos_weight`) | **0.8438** | 0.6560 | 0.1601 | **0.7888** | 0.5258 | **0.6310** |

</details>

---

## 6. What Drives Churn? (SHAP Explainability)

Using `shap.LinearExplainer` with all `5,634` training rows as the background (`base_value = -0.6344` log-odds; units are **log-odds**):

- **Top Individual Drivers (by mean \|SHAP\|):**
  1. `tenure` (`0.8362`, coef `-0.9374`/SD): Longer tenure strongly lowers churn risk.
  2. `InternetService_Fiber optic` (`0.4297`, coef `+0.8728`): Fiber optic subscribers show much higher churn risk.
  3. `Contract_Month-to-month` (`0.3808`, coef `+0.7692`): Month-to-month flexibility strongly pushes risk up, while `Contract_Two year` (`0.2882`, coef `-0.7904`) pushes risk down.
  4. `InternetService_No` (`0.2936`, coef `-0.8598`): Phone-only customers rarely churn.
  5. `StreamingMovies_Yes` (`0.2201`), `StreamingTV_Yes` (`0.2107`), and `PaymentMethod_Electronic check` (`0.1774`, coef `+0.3975`) all push risk up, while `OnlineSecurity_Yes` (`-0.4010`) and `TechSupport_Yes` (`-0.3391`) push risk down.
- **Why Grouped SHAP Matters:** Correlated features share credit (`MonthlyCharges` was zeroed by ElasticNet in favor of service dummies, and `has_streaming` slightly offsets `StreamingTV` + `StreamingMovies`). Summing signed SHAP values within each business group first gives the clearest picture:
  **`Internet & Services` (`0.7308`) > `Tenure & Lifecycle` (`0.7213`) > `Contract Type` (`0.5878`) > `Charges & Billing` (`0.1799`) > `Payment & Risk Interaction` (`0.1677`) > `Demographics` (`0.0904`)**.

### Retention Hypotheses to Test (Not Proven Causes)

Because SHAP explains observational model associations rather than causal lift, these actions should be validated via **randomized A/B tests**:
1. **Early-Tenure Contract Migration:** Offer `Month-to-month` subscribers in months `0–12` a loyalty credit or discounted 1-year upgrade at month 2–3.
2. **Fiber Optic Security/Support Trial:** Offer high-risk Fiber + streaming accounts a complimentary 3-month `OnlineSecurity` / `TechSupport` bundle trial.
3. **Auto-Pay Conversion Nudge:** Test a small one-time bill credit for switching `Electronic check` payers to automatic bank transfer or credit card.

| Global SHAP Summary (Beeswarm) | Grouped Feature Importance |
| :---: | :---: |
| ![SHAP Beeswarm](reports/figures/shap_summary_beeswarm.png) | ![Grouped SHAP Importance](reports/figures/shap_grouped_importance.png) |

---

## 7. Interactive Streamlit App

The app (`app/streamlit_app.py`) lets anyone configure a customer profile in the sidebar and immediately see:
- **Churn Risk Score (`0–1`):** Explicitly labeled as a class-weighted *risk score* (not a calibrated probability).
- **Risk Band & Flag:** Anchored on training OOF empirical churn rates (`reports/oof_risk_bands.json`):
  - **Low (`< 0.33`):** `44.62%` of customers — **5.25%** observed churn rate *(Not Flagged)*
  - **Elevated (`0.33 – 0.70`):** `31.54%` of customers — **28.25%** observed churn rate *(Flagged)*
  - **High (`>= 0.70`):** `23.84%` of customers — **64.11%** observed churn rate *(Flagged)*
- **Top 5 Local SHAP Factors:** Shown in plain English (`"pushes risk up"` / `"pushes risk down"` in log-odds).
- **Guardrails:** Setting `InternetService = "No"` disables and locks all 6 internet add-ons to `"No"`; setting `tenure = 0` locks `TotalCharges = $0.00` and displays a reliability caveat.

> *[App Screenshot Placeholder — run `streamlit run app/streamlit_app.py` locally to preview and capture a screenshot.]*

---

## 8. Quick Start (Run Locally)

Tested on **Python 3.13.7** with pinned dependencies in `requirements.txt`.

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 2. Install pinned dependencies
pip install -r requirements.txt

# 3. Reproduce cleaning, training, evaluation, and SHAP outputs
python -m src.data
python -m src.train
python -m src.evaluate
python -m src.explain
python -m src.predict

# 4. Run unit tests (10 tests covering cleaning, consistency, unseen categories, & validation)
pytest -v

# 5. Launch the Streamlit app
streamlit run app/streamlit_app.py
```

### Streamlit Community Cloud Deployment Notes

- **Main file path:** `app/streamlit_app.py` *(or `churn-prediction/app/streamlit_app.py` if the repo root is one level above)*
- **Python version:** Set **Python 3.13** in Streamlit Cloud *Advanced settings*.
- **Why it works out of the box:** Uses `pathlib` relative paths only, caches the pipeline and SHAP explainer with `@st.cache_resource`, sets `matplotlib.use("Agg")` before `pyplot` for headless Linux rendering, and commits the compact runtime artifacts (`models/*`, `reports/metrics.json`, `reports/oof_risk_bands.json`, and `data/processed/train.csv`).

---

## 9. Project Structure

```text
churn-prediction/
├── app/
│   └── streamlit_app.py          # Interactive risk-scoring & SHAP UI
├── data/
│   ├── raw/telco_churn.csv       # Original IBM dataset (7,043 rows, unmodified)
│   └── processed/                # Stratified train.csv (5,634) & test.csv (1,409)
├── models/
│   ├── churn_pipeline.joblib     # Frozen FeatureEngineer + Preprocessor + LR
│   └── model_metadata.json       # Chosen threshold (0.33), params, cost setup
├── notebooks/
│   └── 01_eda.ipynb              # Executed EDA notebook & business insights
├── reports/
│   ├── figures/                  # EDA, threshold, ROC/PR, calibration, & SHAP plots
│   ├── metrics.json              # Held-out test metrics, 95% CIs, & sensitivity
│   ├── pr_auc_ci.json            # 1,000-resample bootstrap 95% CI for test PR-AUC
│   ├── oof_risk_bands.json       # Train OOF risk band shares & churn rates
│   ├── shap_summary.json         # Global, grouped, & sample SHAP attributions
│   └── ...                       # CV ablation, Optuna params, threshold curves
├── src/
│   ├── data.py                   # Stateless cleaning, stratified split, preprocessor
│   ├── features.py               # Stateless FeatureEngineer & CV ablation
│   ├── train.py                  # Model comparison, Optuna tuning, OOF thresholding
│   ├── evaluate.py               # Held-out test evaluation, CIs, & diagnostic plots
│   ├── explain.py                # SHAP LinearExplainer global/local helpers
│   └── predict.py                # Input validation, consistency rules, & scoring API
├── tests/
│   ├── test_data.py              # Cleaning & stratification tests
│   └── test_predict.py           # Prediction range, consistency, & edge-case tests
├── .gitignore
├── README.md
└── requirements.txt
```

---

## 10. Limitations & What I Would Do Next

### Honest Limitations
1. **Risk scores are not calibrated probabilities:** `class_weight="balanced"` shifts predicted scores upward (`Brier = 0.1669` on test, see [calibration curve](reports/figures/calibration_curve.png)). Use the empirical OOF Risk Bands rather than treating raw scores as churn percentages.
2. **SHAP is associative, not causal:** Log-odds explanations show what predicts churn in historical data, not guaranteed retention lift.
3. **Single static snapshot:** The IBM sample has `7,043` rows with no timestamps, so seasonal shifts and concept drift are untested.
4. **Assumed 5:1 cost ratio:** The `0.33` cutoff assumes missing a churner costs 5× a wasted offer and that targeted offers succeed—real campaign ROI depends on actual LTV and offer acceptance rates.
5. **`tenure = 0` extrapolation:** Only `11` rows had `tenure = 0` (`0` churned), so predictions for brand-new customers rely solely on contract and service selections.

### Future Work
- **Probability calibration:** Add out-of-fold Platt scaling (`CalibratedClassifierCV`) if downstream finance systems require calibrated $P(\text{churn}) \times \text{LTV}$ calculations.
- **Drift & performance monitoring:** Track feature PSI, score drift, and cohort churn rates over time once deployed.
- **Controlled A/B retention testing:** Test targeted retention offers on the `Elevated` and `High` bands against a holdout control group to measure true incremental retention uplift.
