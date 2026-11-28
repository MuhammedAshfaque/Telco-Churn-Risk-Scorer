"""Streamlit application for Telco Customer Churn risk scoring and SHAP explanation."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.explain import build_explainer, explain_single_customer
from src.predict import load_model_artifacts, predict_one

METRICS_PATH = PROJECT_ROOT / "reports" / "metrics.json"
OOF_BANDS_PATH = PROJECT_ROOT / "reports" / "oof_risk_bands.json"
TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "train.csv"

FEATURE_DISPLAY_NAMES: dict[str, str] = {
    "tenure": "Tenure (months)",
    "MonthlyCharges": "Monthly Charges ($)",
    "TotalCharges": "Total Charges ($)",
    "SeniorCitizen": "Senior Citizen",
    "num_services": "Number of Active Services",
    "avg_monthly_charge": "Average Monthly Charge ($)",
    "has_streaming": "Has Streaming Add-On",
    "has_protection_bundle": "Has Protection Bundle (2+ Add-Ons)",
    "is_month_to_month_and_electronic_check": "Month-to-Month + Electronic Check",
    "gender_Male": "Gender: Male",
    "Partner_Yes": "Has Partner",
    "Dependents_Yes": "Has Dependents",
    "PhoneService_Yes": "Phone Service: Yes",
    "MultipleLines_Yes": "Multiple Lines: Yes",
    "InternetService_DSL": "Internet Service: DSL",
    "InternetService_Fiber optic": "Internet Service: Fiber optic",
    "InternetService_No": "Internet Service: None",
    "OnlineSecurity_Yes": "Online Security: Yes",
    "OnlineBackup_Yes": "Online Backup: Yes",
    "DeviceProtection_Yes": "Device Protection: Yes",
    "TechSupport_Yes": "Tech Support: Yes",
    "StreamingTV_Yes": "Streaming TV: Yes",
    "StreamingMovies_Yes": "Streaming Movies: Yes",
    "Contract_Month-to-month": "Contract: Month-to-month",
    "Contract_One year": "Contract: One year",
    "Contract_Two year": "Contract: Two year",
    "PaperlessBilling_Yes": "Paperless Billing: Yes",
    "PaymentMethod_Bank transfer (automatic)": "Payment: Bank transfer (auto)",
    "PaymentMethod_Credit card (automatic)": "Payment: Credit card (auto)",
    "PaymentMethod_Electronic check": "Payment: Electronic check",
    "PaymentMethod_Mailed check": "Payment: Mailed check",
    "tenure_group_0-12m": "Tenure Group: 0-12 months",
    "tenure_group_13-24m": "Tenure Group: 13-24 months",
    "tenure_group_25-48m": "Tenure Group: 25-48 months",
    "tenure_group_49+m": "Tenure Group: 49+ months",
}


@st.cache_resource
def get_cached_model_and_explainer() -> tuple[Any, float, dict[str, Any], Any]:
    """Load and cache the frozen pipeline, threshold, metadata, and SHAP explainer."""
    pipeline, threshold, metadata = load_model_artifacts()
    explainer, _ = build_explainer(pipeline, train_path=TRAIN_PATH)
    return pipeline, threshold, metadata, explainer


@st.cache_data
def load_reports() -> tuple[dict[str, Any], dict[str, Any]]:
    """Load evaluation metrics and train-OOF risk band statistics from reports/."""
    with METRICS_PATH.open("r", encoding="utf-8") as f:
        metrics = json.load(f)
    with OOF_BANDS_PATH.open("r", encoding="utf-8") as f:
        oof_bands = json.load(f)
    return metrics, oof_bands


def _format_feature_name(raw_name: str) -> str:
    """Map internal feature name to readable business label."""
    return FEATURE_DISPLAY_NAMES.get(raw_name, raw_name)


def _render_sidebar_inputs() -> dict[str, Any]:
    """Render sidebar controls with logical consistency enforcement."""
    st.sidebar.header("Customer Profile")

    st.sidebar.subheader("Contract & Tenure")
    contract = st.sidebar.selectbox(
        "Contract Type",
        options=["Month-to-month", "One year", "Two year"],
        index=0,
    )
    tenure = st.sidebar.number_input(
        "Tenure (months)",
        min_value=0,
        max_value=120,
        value=12,
        step=1,
        help="Months the customer has stayed with the company (0 = brand-new customer).",
    )
    monthly_charges = st.sidebar.number_input(
        "Monthly Charges ($)",
        min_value=0.0,
        max_value=500.0,
        value=75.0,
        step=1.0,
    )

    if tenure == 0:
        total_charges = 0.0
        st.sidebar.info(
            "Tenure is **0 months** (not yet billed), so **Total Charges** is automatically set to **$0.00**."
        )
        st.sidebar.caption("New customer, no billing history — score is less reliable.")
    else:
        auto_calc = st.sidebar.checkbox(
            "Estimate Total Charges as tenure × Monthly Charges",
            value=True,
            help="Uncheck to enter exact historical cumulative charges manually.",
        )
        estimated_tc = round(float(tenure) * float(monthly_charges), 2)
        if auto_calc:
            total_charges = estimated_tc
            st.sidebar.caption(f"Derived Total Charges: **${total_charges:,.2f}** (`{tenure} × ${monthly_charges:.2f}`)")
        else:
            total_charges = st.sidebar.number_input(
                "Total Charges ($)",
                min_value=0.0,
                max_value=50000.0,
                value=estimated_tc,
                step=10.0,
            )

    st.sidebar.subheader("Internet & Services")
    internet_service = st.sidebar.selectbox(
        "Internet Service",
        options=["Fiber optic", "DSL", "No"],
        index=0,
    )
    no_internet = internet_service == "No"
    if no_internet:
        st.sidebar.caption("Internet add-ons are disabled and forced to **No** when Internet Service is **No**.")

    def _addon_select(label: str, default_yes: bool = False) -> str:
        if no_internet:
            st.sidebar.selectbox(label, options=["No"], index=0, disabled=True, key=f"disabled_{label}")
            return "No"
        return st.sidebar.selectbox(label, options=["No", "Yes"], index=1 if default_yes else 0)

    online_security = _addon_select("Online Security")
    online_backup = _addon_select("Online Backup")
    device_protection = _addon_select("Device Protection")
    tech_support = _addon_select("Tech Support")
    streaming_tv = _addon_select("Streaming TV")
    streaming_movies = _addon_select("Streaming Movies")

    phone_service = st.sidebar.selectbox("Phone Service", options=["Yes", "No"], index=0)
    if phone_service == "No":
        st.sidebar.selectbox("Multiple Lines", options=["No"], index=0, disabled=True, key="disabled_multi")
        multiple_lines = "No"
    else:
        multiple_lines = st.sidebar.selectbox("Multiple Lines", options=["No", "Yes"], index=0)

    st.sidebar.subheader("Billing & Demographics")
    payment_method = st.sidebar.selectbox(
        "Payment Method",
        options=[
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
        index=0,
    )
    paperless_billing = st.sidebar.selectbox("Paperless Billing", options=["Yes", "No"], index=0)
    senior_label = st.sidebar.selectbox("Senior Citizen", options=["No", "Yes"], index=0)
    gender = st.sidebar.selectbox("Gender", options=["Female", "Male"], index=0)
    partner = st.sidebar.selectbox("Partner", options=["No", "Yes"], index=0)
    dependents = st.sidebar.selectbox("Dependents", options=["No", "Yes"], index=0)

    return {
        "gender": gender,
        "SeniorCitizen": 1 if senior_label == "Yes" else 0,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": int(tenure),
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": float(monthly_charges),
        "TotalCharges": float(total_charges),
    }


def _plot_top_shap_factors(factors: list[dict[str, Any]]) -> plt.Figure:
    """Plot horizontal bar chart of top 5 SHAP factors in log-odds units."""
    ordered = list(reversed(factors))
    labels = [_format_feature_name(f["feature"]) for f in ordered]
    vals = [float(f["shap_value"]) for f in ordered]
    colors = ["#C44E52" if v >= 0 else "#2E6F9E" for v in vals]

    fig, ax = plt.subplots(figsize=(7.5, 3.3))
    bars = ax.barh(labels, vals, color=colors)
    ax.axvline(0.0, color="black", linewidth=0.9)
    max_abs = max((abs(v) for v in vals), default=0.5)
    pad = max(max_abs * 0.25, 0.15)
    ax.set_xlim(-max_abs - pad, max_abs + pad)

    for bar, val in zip(bars, vals):
        ha = "left" if val >= 0 else "right"
        offset = 0.02 if val >= 0 else -0.02
        ax.text(val + offset, bar.get_y() + bar.get_height() / 2, f"{val:+.3f}", va="center", ha=ha, fontsize=9)

    ax.set_xlabel("SHAP Contribution (Log-Odds)")
    ax.set_title("Top 5 Factors Driving This Customer's Risk Score")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    return fig


def main() -> None:
    """Render the Streamlit churn prediction & explainability interface."""
    st.set_page_config(
        page_title="Telco Customer Churn Risk Scorer",
        page_icon="📊",
        layout="wide",
    )

    st.title("Telco Customer Churn Risk Prediction")
    st.caption(
        "Portfolio ML application powered by a frozen ElasticNet Logistic Regression pipeline "
        "with cost-optimal thresholding (5:1 FN:FP) and SHAP log-odds explanations."
    )

    pipeline, threshold, _, explainer = get_cached_model_and_explainer()
    metrics, oof_bands = load_reports()

    customer_input = _render_sidebar_inputs()

    tab_predict, tab_about = st.tabs(["Risk Prediction & Explanation", "About Model & Validation"])

    with tab_predict:
        try:
            pred = predict_one(customer_input, pipeline=pipeline, threshold=threshold)
            norm_df = pd.DataFrame([pred["normalized_input"]])
            shap_info = explain_single_customer(
                norm_df,
                pipeline=pipeline,
                explainer=explainer,
                top_k=5,
            )
        except ValueError as exc:
            st.error(f"Invalid customer input: {exc}")
            st.stop()
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not score customer profile: {exc}")
            st.stop()

        col1, col2, col3 = st.columns(3)
        col1.metric(
            label="Churn Risk Score",
            value=f"{pred['risk_score']:.3f}",
            help="Class-weighted logistic regression score (0-1). Not a calibrated probability.",
        )
        col2.metric(
            label="Risk Band",
            value=pred["band"],
            help=f"Low < {threshold:.2f} | Elevated {threshold:.2f}-0.70 | High >= 0.70",
        )
        col3.metric(
            label="Retention Action Flag",
            value="Flagged" if pred["flagged"] else "Not Flagged",
            delta=f"Threshold: {threshold:.2f}",
            delta_color="inverse" if pred["flagged"] else "off",
        )

        band_lookup = {row["band"]: row for row in oof_bands["bands"]}
        band_stats = band_lookup.get(pred["band"])
        if pred["band"] == "High":
            st.error(
                f"**High Risk (score {pred['risk_score']:.3f} >= 0.70):** Customer is flagged for retention outreach. "
                f"In training OOF predictions, {band_stats['observed_churn_rate'] * 100:.1f}% of customers in this band churned."
            )
        elif pred["band"] == "Elevated":
            st.warning(
                f"**Elevated Risk (score {pred['risk_score']:.3f}, between {threshold:.2f} and 0.70):** "
                f"Customer is flagged for proactive retention outreach. In training OOF predictions, "
                f"{band_stats['observed_churn_rate'] * 100:.1f}% of customers in this band churned."
            )
        else:
            st.success(
                f"**Low Risk (score {pred['risk_score']:.3f} < {threshold:.2f}):** Customer is below the retention flag threshold. "
                f"In training OOF predictions, {band_stats['observed_churn_rate'] * 100:.1f}% of customers in this band churned."
            )

        if customer_input["tenure"] == 0:
            st.caption("New customer (`tenure = 0`), no billing history — score is less reliable.")

        st.info(
            "Note: The displayed **Risk Score** comes from a model trained with `class_weight='balanced'`, "
            "which shifts scores upward relative to true event probabilities. Use the **Risk Band** and **Flag** "
            "rather than interpreting the raw score as a literal churn percentage."
        )

        st.subheader("Top 5 Factors Driving This Prediction (SHAP)")
        left_col, right_col = st.columns([1.25, 1.0])
        with left_col:
            fig = _plot_top_shap_factors(shap_info["top_factors"])
            st.pyplot(fig)
            plt.close(fig)

        with right_col:
            st.markdown(
                f"**Baseline log-odds:** `{shap_info['base_value_log_odds']:+.3f}`  \n"
                f"**Customer total log-odds:** `{shap_info['total_log_odds']:+.3f}`"
            )
            for idx, factor in enumerate(shap_info["top_factors"], start=1):
                plain_dir = "pushes risk up" if factor["shap_value"] >= 0 else "pushes risk down"
                label = _format_feature_name(factor["feature"])
                st.markdown(
                    f"{idx}. **{label}** — {plain_dir} (`{factor['shap_value']:+.3f}` log-odds)"
                )

    with tab_about:
        st.subheader("Held-Out Test Performance (Frozen Pipeline)")
        test_33 = metrics["test_metrics_at_chosen_threshold"]
        test_50 = metrics["test_metrics_at_default_0_50"]
        boot = metrics["bootstrap_95_ci"]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            "Test ROC-AUC",
            f"{test_33['roc_auc']:.4f}",
            help=f"95% bootstrap CI: {boot['roc_auc']['ci_95_low']:.4f} - {boot['roc_auc']['ci_95_high']:.4f}",
        )
        m2.metric(
            "Test Recall @ 0.33",
            f"{test_33['recall']:.4f}",
            help=f"95% bootstrap CI: {boot['by_threshold']['0.33']['recall']['ci_95_low']:.4f} - {boot['by_threshold']['0.33']['recall']['ci_95_high']:.4f}",
        )
        m3.metric(
            "Test Precision @ 0.33",
            f"{test_33['precision']:.4f}",
            help=f"95% bootstrap CI: {boot['by_threshold']['0.33']['precision']['ci_95_low']:.4f} - {boot['by_threshold']['0.33']['precision']['ci_95_high']:.4f}",
        )
        m4.metric("Test PR-AUC", f"{test_33['pr_auc']:.4f}")

        st.markdown(
            f"""
- **Model & Selection:** `LogisticRegression` (`class_weight='balanced'`, ElasticNet `C=0.5972`, `l1_ratio=0.8614`), chosen via 5-fold stratified CV on `train.csv` using the 1-SD parsimony rule.
- **Bootstrap 95% CIs (1,000 test resamples):** ROC-AUC `{boot['roc_auc']['point']:.4f}` (`{boot['roc_auc']['ci_95_low']:.4f}` – `{boot['roc_auc']['ci_95_high']:.4f}`), Recall @ 0.33 `{boot['by_threshold']['0.33']['recall']['point']:.4f}` (`{boot['by_threshold']['0.33']['recall']['ci_95_low']:.4f}` – `{boot['by_threshold']['0.33']['recall']['ci_95_high']:.4f}`), Precision @ 0.33 `{boot['by_threshold']['0.33']['precision']['point']:.4f}` (`{boot['by_threshold']['0.33']['precision']['ci_95_low']:.4f}` – `{boot['by_threshold']['0.33']['precision']['ci_95_high']:.4f}`).
- **5:1 Cost Assumption & Threshold (`0.33`):** Missing a churner (False Negative) is assumed to cost **5x** a wasted retention offer (False Positive). Minimizing `1*FP + 5*FN` on training OOF predictions selected threshold **0.33**, lowering test expected cost from `{test_50['expected_cost_per_customer']:.4f}` (at 0.50) to **`{test_33['expected_cost_per_customer']:.4f}`** units/customer.
"""
        )

        st.subheader("Risk Band Calibration (Training OOF Only — 5,634 Customers)")
        band_df = pd.DataFrame(oof_bands["bands"])
        band_display = pd.DataFrame(
            {
                "Risk Band": band_df["band"],
                "Score Range": band_df["score_range"],
                "Customers (Train OOF)": band_df["customer_count"],
                "Share of Customers": (band_df["share_of_customers"] * 100).map(lambda x: f"{x:.2f}%"),
                "Observed Churn Rate": (band_df["observed_churn_rate"] * 100).map(lambda x: f"{x:.2f}%"),
            }
        )
        st.dataframe(band_display, width="stretch", hide_index=True)

        st.subheader("Limitations & Responsible Use")
        st.markdown(
            """
1. **Un-calibrated scores:** `class_weight='balanced'` shifts risk scores upward (`Brier = 0.1669` on test); treat the score as a ranking/triage signal rather than a calibrated probability.
2. **Associative explanations:** SHAP values (`log-odds`) describe how features move predictions in historical data; they do **not** establish causal lift from retention offers (validate interventions via A/B tests).
3. **Single static snapshot:** Trained and evaluated on one IBM Telco dataset (7,043 rows) with no temporal drift or post-campaign feedback loop.
"""
        )


if __name__ == "__main__":
    main()
