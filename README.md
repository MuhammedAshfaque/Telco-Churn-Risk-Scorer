# Telco Churn Risk Scorer

![Python](https://img.shields.io/badge/Python-3.13.7-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.1-F7931E.svg)
![SHAP](https://img.shields.io/badge/Explainability-SHAP_0.54.1-purple.svg)
![Streamlit](https://img.shields.io/badge/App-Streamlit_1.67.0-FF4B4B.svg)
![Tests](https://img.shields.io/badge/pytest-10_passing-brightgreen.svg)

An end-to-end, leakage-free customer churn prediction pipeline, SHAP explainability study, and interactive Streamlit risk-scoring app built on the IBM Telco Customer Churn dataset (`7,043` customers).

Instead of optimizing naive accuracy on an imbalanced dataset, the pipeline pairs **5-fold cross-validated model selection (1-SD parsimony rule)** with **cost-optimal thresholding (`5:1` FN:FP cost ratio)**—achieving **`0.8422` ROC-AUC** (`95% CI: 0.8207–0.8625`) and **`0.9225` Recall** (`95% CI: 0.8938–0.9493`) on the held-out test set while cutting expected retention cost per customer by **14.9%** vs. the default `0.50` cutoff (`0.4847` -> `0.4123`).

---

## Table of Contents

- [Problem Statement & Dataset](#problem-statement--dataset)
- [Architecture & Leakage Prevention](#architecture--leakage-prevention)
- [Feature Engineering Ablation](#feature-engineering-ablation)
- [Model Comparison & 1-SD Selection](#model-comparison--1-sd-selection)
- [Cost-Based Thresholding & Sensitivity](#cost-based-thresholding--sensitivity)
- [Held-Out Test Results](#held-out-test-results)
- [SHAP Explainability & Retention Hypotheses](#shap-explainability--retention-hypotheses)
- [Streamlit App & Risk Bands](#streamlit-app--risk-bands)
- [Quickstart & Deployment](#quickstart--deployment)
- [Project Structure](#project-structure)
- [Limitations & Future Work](#limitations--future-work)

---

## Problem Statement & Dataset

Acquiring a new telecom subscriber costs far more than offering a targeted retention incentive to an existing customer. Missing a churning customer (False Negative) is therefore costlier than sending an offer to a customer who would have stayed (False Positive).

- **Source:** [IBM Telco Customer Churn Sample Data](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv) (`data/raw/telco_churn.csv`)
- **Size:** `7,043` rows x `21` columns (`0` duplicate rows, `0` duplicate `customerID`s)
- **Target (`Churn`):** `5,174` `No` (`73.46%`) vs. `1,869` `Yes` (`26.54%`) — a **`2.77 : 1`** class imbalance
- **Data Quality Finding:** `TotalCharges` is stored as text because `11` rows contain blank strings. All `11` belong to brand-new customers (`tenure == 0`, `Churn == "No"`). Deterministic cleaning sets `TotalCharges = 0.0` when `tenure == 0`, with training-fold median imputation inside `ColumnTransformer` as a fallback.

### Key Exploratory Findings (`notebooks/01_eda.ipynb`)

| Segment / Attribute | Observed Churn Rate | Takeaway |
| :--- | :---: | :--- |
| **Contract:** `Month-to-month` vs. `One year` vs. `Two year` | **42.71%** vs. 11.27% vs. 2.83% | Month-to-month accounts represent 88.6% of all churners |
| **Tenure:** `0–12m` vs. `13–24m` vs. `25–48m` vs. `49–72m` | **47.44%** vs. 28.71% vs. 20.39% vs. 9.51% | Churn risk drops sharply after the first year |
| **Internet Service:** `Fiber optic` vs. `DSL` vs. `No internet` | **41.89%** vs. 18.96% vs. 7.40% | Fiber optic subscribers churn at >2x the DSL rate |
| **Payment Method:** `Electronic check` vs. `Credit card (auto)` | **45.29%** vs. 15.24% | Manual electronic-check payers churn ~3x more than auto-pay |
| **Monthly Charges (Median):** Churned vs. Retained | **$79.65** vs. $64.43 | Higher monthly bills correlate with higher churn |

---

## Architecture & Leakage Prevention

```text
raw CSV (7,043)
  │
  ▼  src/data.py: stateless clean_data() [drop customerID, TotalCharges=0 at tenure=0, normalize categories]
  │
  ├──▶ 80% Train Split (5,634 rows) ──▶ 5-Fold Stratified CV + Optuna + OOF Threshold Selection
  │       └─ Inside Pipeline: FeatureEngineer -> ColumnTransformer -> [SMOTE in train folds only] -> Classifier
  │
  └──▶ 20% Held-Out Test Split (1,409 rows) ──▶ Evaluated ONCE by src/evaluate.py with frozen model & threshold
```

- **Zero cross-row leakage:** `split_data()` (`stratify=y`, `random_state=42`) runs before any `SimpleImputer`, `StandardScaler`, `OneHotEncoder`, or `SMOTE` is fitted.
- **Train/Inference parity:** `FeatureEngineer` (`src/features.py`) is a stateless scikit-learn transformer embedded inside `models/churn_pipeline.joblib`, so training, evaluation, SHAP explanation, and Streamlit inference run the exact same feature transformations.

---

## Feature Engineering Ablation

Six domain features were tested inside the pipeline (`tenure_group`, `num_services`, `avg_monthly_charge`, `has_streaming`, `has_protection_bundle`, `is_month_to_month_and_electronic_check`) using identical **5-fold stratified CV on `train.csv` only** (`reports/feature_engineering_cv.json`):

| Model | ROC-AUC (Without -> With) | PR-AUC (Without -> With) | Delta (ROC-AUC / PR-AUC) |
| :--- | :---: | :---: | :---: |
| **LogisticRegression** | 0.8458 -> 0.8455 | 0.6599 -> 0.6596 | `-0.0003` / `-0.0003` |
| **RandomForest** | 0.8263 -> 0.8287 | 0.6151 -> 0.6155 | `+0.0024` / `+0.0004` |
| **XGBoost** | 0.8446 -> 0.8449 | 0.6641 -> 0.6634 | `+0.0003` / `-0.0007` |
| **LightGBM** | 0.8455 -> 0.8439 | 0.6643 -> 0.6604 | `-0.0016` / `-0.0039` |

**Honest takeaway:** Engineered features yielded no statistically meaningful CV gain (all deltas are within `±0.004`, far smaller than the `~0.011–0.025` fold standard deviation). `FeatureEngineer` was retained because it tightened Logistic Regression's PR-AUC fold-to-fold std (`0.0197` -> `0.0118`) and provides domain-level concepts for SHAP analysis.

---

## Model Comparison & 1-SD Selection

All four model families were compared across **class weighting** (`class_weight="balanced"` / `scale_pos_weight=2.7686`) vs. **`SMOTE(random_state=42)`** inside `imblearn.pipeline.Pipeline` on 5-fold stratified CV (`train.csv` only, `reports/cv_model_comparison.json`):

| Model | Imbalance Method | ROC-AUC | PR-AUC | Recall | Precision | F1 |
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
- **Why Logistic Regression won (1-SD Rule):** Top CV PR-AUC was `XGBoost (scale_pos_weight)` at `0.6635 ± 0.0218` (1-SD cutoff: `0.6417`). `LogisticRegression (class_weight="balanced")` scored `0.6596 ± 0.0118` PR-AUC (well within 1 SD), achieved the **highest CV ROC-AUC (`0.8455`)** and **highest Recall (`0.7953`)**, and offers lower variance plus exact linear SHAP explanations.
- **Optuna Tuning (40 trials, `TPESampler(seed=42)`):** Selected ElasticNet regularization (`C = 0.5972`, `l1_ratio = 0.8614`, `solver = "saga"`), achieving 5-fold CV `PR-AUC = 0.6607` and `ROC-AUC = 0.8458` while zeroing out 7 redundant/collinear features.

---

## Cost-Based Thresholding & Sensitivity

Assuming a missed churner (`FN`) costs **5x** a wasted retention offer (`FP`), expected unit cost is `Cost = 1 * FP + 5 * FN`. Minimizing this on **training OOF predictions only** (`reports/threshold_selection.json`) selected **`threshold = 0.33`** (OOF cost `0.4290` vs. `0.4647` at `0.50`).

*Note: Because `class_weight="balanced"` shifts scores upward, `0.33` on balanced scores plays the role that `~0.167` would play on calibrated probabilities.*

### Cost-Ratio Sensitivity (`reports/metrics.json`)

For each ratio, the optimal threshold was determined on training OOF predictions and then evaluated on `test.csv`:

| FN : FP Ratio | OOF Optimal Threshold | Test Recall | Test Precision | Test F1 | Test Accuracy | Test Cost / Customer |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 2 : 1 | 0.620 | 0.6872 | 0.5636 | 0.6193 | 0.7757 | 0.3073 |
| 3 : 1 | 0.470 | 0.8155 | 0.4927 | 0.6143 | 0.7282 | 0.3698 |
| **5 : 1** | **0.330** | **0.9225** | **0.4417** | **0.5974** | **0.6700** | **0.4123** |
| 10 : 1 | 0.215 | 0.9572 | 0.3934 | 0.5576 | 0.5969 | 0.5053 |

---

## Held-Out Test Results

Evaluated **once** on `data/processed/test.csv` (`1,409` rows, `26.54%` churn) using the frozen pipeline and `0.33` threshold (`reports/metrics.json` & `reports/pr_auc_ci.json`):

| Metric | Test @ `0.50` (95% CI) | Test @ `0.33` (95% CI) | Train OOF @ `0.33` |
| :--- | :---: | :---: | :---: |
| **ROC-AUC** | 0.8422 (`0.8207 – 0.8625`) | **0.8422 (`0.8207 – 0.8625`)** | 0.8455 |
| **PR-AUC** | 0.6357 (`0.5840 – 0.6860`) | **0.6357 (`0.5840 – 0.6860`)** | 0.6579 |
| **Recall** | 0.7888 (`0.7471 – 0.8267`) | **0.9225 (`0.8938 – 0.9493`)** | 0.9117 |
| **Precision** | 0.5060 (`0.4652 – 0.5453`) | **0.4417 (`0.4060 – 0.4763`)** | 0.4369 |
| **F1 Score** | 0.6165 | **0.5974** | 0.5907 |
| **Accuracy** | 0.7395 | **0.6700** | — |
| **Expected Cost / Customer (5:1)** | 0.4847 (683.0 total) | **0.4123 (581.0 total)** | 0.4290 |
| **Confusion Matrix (`TN / FP / FN / TP`)** | 747 / 288 / 79 / 295 | 599 / 436 / 29 / 345 | — |

- **CV vs. Test Generalization:** ROC-AUC generalized within `-0.0033` (`0.8455` -> `0.8422`), and threshold `0.33` reduced missed churners on `test.csv` from `79` to `29` (`Recall = 0.9225`). Test PR-AUC dropped by `-0.0222` (`0.6579` -> `0.6357`); a 1,000-resample bootstrap (`reports/pr_auc_ci.json`) places the 95% CI for test PR-AUC at **`0.5840 – 0.6860`**, confirming the gap is consistent with finite-sample variance across 374 test positives.
- **Informational 4-Model Test Comparison** *(selection was made via CV, not test scores; evaluated at `0.50`)*:
  - `LogisticRegression (Tuned Final)`: ROC-AUC `0.8422`, PR-AUC `0.6357`, Brier `0.1669`, F1 `0.6165`, Cost `0.4847` (`0.4123` at `0.33`)
  - `RandomForest (class_weight)`: ROC-AUC `0.8255`, PR-AUC `0.6130`, Brier `0.1544`, F1 `0.5905`, Cost `0.6111`
  - `LightGBM (scale_pos_weight)`: ROC-AUC `0.8412`, PR-AUC `0.6593`, Brier `0.1621`, F1 `0.6198`, Cost `0.4890`
  - `XGBoost (scale_pos_weight)`: ROC-AUC `0.8438`, PR-AUC `0.6560`, Brier `0.1601`, F1 `0.6310`, Cost `0.4691`

### Evaluation Figures

| Confusion Matrices (`0.50` vs. `0.33`) | Expected Cost Curve (Train OOF) |
| :---: | :---: |
| ![Confusion Matrices](reports/figures/confusion_matrices.png) | ![Cost Curve](reports/figures/threshold_cost_curve.png) |

| Test ROC Curve | Test Precision-Recall Curve |
| :---: | :---: |
| ![ROC Curve](reports/figures/roc_curve.png) | ![PR Curve](reports/figures/pr_curve.png) |

![Calibration Curve](reports/figures/calibration_curve.png)

---

## SHAP Explainability & Retention Hypotheses

Explained with `shap.LinearExplainer` using all 5,634 training rows as background (`base_value = -0.6344` log-odds; `reports/shap_summary.json`):

- **Top Individual Drivers (Mean \|SHAP\| in Log-Odds):**
  1. `tenure`: `0.8362` (coef `-0.9374` per SD -> longer tenure strongly lowers churn risk)
  2. `InternetService_Fiber optic`: `0.4297` (coef `+0.8728` -> increases risk)
  3. `Contract_Month-to-month`: `0.3808` (coef `+0.7692` -> increases risk)
  4. `InternetService_No`: `0.2936` (coef `-0.8598` -> decreases risk)
  5. `Contract_Two year`: `0.2882` (coef `-0.7904` -> decreases risk)
- **Grouped Importance (Additivity-Preserving `mean |sum of group SHAP|`):**
  `Internet & Services` (`0.7308`) > `Tenure & Lifecycle` (`0.7213`) > `Contract Type` (`0.5878`) > `Charges & Billing` (`0.1799`) > `Payment & Risk Interaction` (`0.1677`) > `Demographics` (`0.0904`).
- **Collinearity & Scaling Nuance:** ElasticNet zeroed `MonthlyCharges`, `avg_monthly_charge`, and `num_services` (plus 4 reference dummies) because `MonthlyCharges` is largely collinear with `Fiber optic` + streaming + line add-ons. Additionally, binary features in `StandardScaler` (like `has_streaming`) report per-1-SD coefficients (`-0.1717`, equivalent to `-0.3433` per raw 0->1 unit).
- **Retention Hypotheses to Validate via A/B Tests (Associative, Not Proven Causes):**
  1. *Contract migration:* Test a 1-year contract discount or loyalty credit for `Month-to-month` subscribers in months `0–12`.
  2. *Security/Support bundling:* Trial `OnlineSecurity` / `TechSupport` add-ons (both negative log-odds drivers: `-0.4010` and `-0.3391`) for Fiber optic + streaming customers.
  3. *Auto-pay migration:* Offer a one-time bill credit to convert `Electronic check` payers to automatic bank transfer or credit card.

| Global SHAP Beeswarm | Grouped Feature Importance |
| :---: | :---: |
| ![SHAP Beeswarm](reports/figures/shap_summary_beeswarm.png) | ![Grouped Importance](reports/figures/shap_grouped_importance.png) |

---

## Streamlit App & Risk Bands

`app/streamlit_app.py` serves single-customer predictions via `src/predict.py` and plain-language top-5 SHAP explanations via `src/explain.py`:

- Labels output as a **Churn Risk Score** (not a calibrated probability).
- Dynamically locks and disables all 6 internet add-ons when `InternetService == "No"`.
- Handles `tenure == 0` with `$0.00` `TotalCharges` and displays a low-reliability caveat.
- Maps scores into three bands calibrated strictly on **training OOF predictions** (`reports/oof_risk_bands.json`):

| Risk Band | Score Range | Share of Customers (Train OOF) | Observed Churn Rate |
| :--- | :---: | :---: | :---: |
| **Low** | `< 0.33` | 44.62% (2,514) | 5.25% |
| **Elevated** | `0.33 – 0.70` | 31.54% (1,777) | 28.25% |
| **High** | `>= 0.70` | 23.84% (1,343) | 64.11% |

> *[App Screenshot Placeholder — launch locally with `streamlit run app/streamlit_app.py` to preview the dashboard.]*

---

## Quickstart & Deployment

Tested on **Python 3.13.7** with pinned direct dependencies in `requirements.txt` and verified via a clean-clone reproducibility test (`pytest` + full pipeline rerun producing bit-identical `reports/metrics.json`).

### Local Setup & Execution

```bash
# 1. Create and activate virtual environment
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 2. Install pinned dependencies
pip install -r requirements.txt

# 3. Run pipeline end-to-end
python -m src.data
python -m src.train
python -m src.evaluate
python -m src.explain
python -m src.predict

# 4. Run unit tests (10 tests)
pytest -v

# 5. Launch the Streamlit app
streamlit run app/streamlit_app.py
```

### Streamlit Community Cloud Deployment Notes

- **Main file path:** `app/streamlit_app.py` (or `churn-prediction/app/streamlit_app.py` if your Git repository root is one level up).
- **Python version:** Select **Python 3.13** under *Advanced settings*.
- **Required committed files:** `models/churn_pipeline.joblib`, `models/model_metadata.json`, `reports/metrics.json`, `reports/oof_risk_bands.json`, and `data/processed/train.csv` (SHAP background).
- **Pitfalls addressed:** Relative `pathlib.Path` resolution only, `@st.cache_resource` caching for pipeline and `LinearExplainer`, `matplotlib.use("Agg")` set before `pyplot` import for headless Linux containers, and strict input validation.

---

## Project Structure

```text
churn-prediction/
├── app/
│   └── streamlit_app.py            # Interactive Streamlit risk-scoring & SHAP UI
├── data/
│   ├── raw/telco_churn.csv         # Original IBM dataset (unmodified)
│   └── processed/                  # Cleaned stratified train.csv & test.csv
├── models/
│   ├── churn_pipeline.joblib       # Frozen FeatureEngineer + Preprocessor + LR
│   └── model_metadata.json         # Chosen threshold (0.33), params, cost ratio
├── notebooks/
│   └── 01_eda.ipynb                # Executed EDA notebook & business insights
├── reports/
│   ├── figures/                    # All EDA, threshold, evaluation, & SHAP PNGs
│   ├── cv_model_comparison.json    # 5-fold CV class weights vs. SMOTE
│   ├── feature_engineering_cv.json # 5-fold CV feature ablation
│   ├── metrics.json                # Final held-out test metrics, CIs, sensitivity
│   ├── oof_risk_bands.json         # Train OOF risk band distribution
│   ├── optuna_best_params.json     # Optuna 40-trial tuning summary
│   ├── pr_auc_ci.json              # 1,000-resample bootstrap CI for test PR-AUC
│   ├── shap_summary.json           # Global, grouped, & sample SHAP values
│   └── threshold_selection.json    # OOF threshold sweep summary
├── src/
│   ├── data.py                     # Cleaning, stratified split, ColumnTransformer
│   ├── features.py                 # Stateless FeatureEngineer & CV ablation
│   ├── train.py                    # Model comparison, Optuna, OOF thresholding
│   ├── evaluate.py                 # Single-pass held-out test evaluation & plots
│   ├── explain.py                  # SHAP LinearExplainer & app explanation helper
│   └── predict.py                  # Single-customer validation & predict_one API
├── tests/
│   ├── test_data.py                # Cleaning & stratification tests
│   └── test_predict.py             # Output schema, rules, & unseen-category tests
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Limitations & Future Work

### Limitations
1. **Risk scores are not calibrated probabilities:** `class_weight="balanced"` shifts predicted scores upward (`Brier = 0.1669` on test); rely on the OOF-calibrated risk bands rather than treating scores as literal churn probabilities.
2. **SHAP attributions are associative, not causal:** Log-odds explanations describe historical model correlations and do not prove causal retention lift.
3. **Static single-snapshot dataset:** `telco_churn.csv` (`7,043` rows) lacks timestamps, preventing out-of-time validation or seasonality modeling.
4. **Assumed 5:1 cost ratio:** Threshold `0.33` reflects `COST_FN = 5.0` vs. `COST_FP = 1.0` and assumes uniform outreach effectiveness; shifting the ratio to `2:1` moves the optimal cutoff to `0.62`.
5. **`tenure = 0` extrapolation:** All `11` brand-new (`tenure == 0`) rows in the dataset were non-churners with blank `TotalCharges`, so predictions at `tenure == 0` rely entirely on contract and service selections.

### Future Work
- **Post-hoc probability calibration:** Fit Platt scaling (`CalibratedClassifierCV`) on OOF predictions if downstream expected-value or LTV calculations require true probabilities.
- **Drift & performance monitoring:** Track feature PSI, score distributions, and realized cohort churn post-deployment.
- **Controlled retention experiments:** Run randomized A/B tests across `Elevated` and `High` bands (with holdout controls to prevent intervention feedback bias during retraining).
