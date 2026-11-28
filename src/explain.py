"""SHAP explainability analysis and single-customer explanation helper.

Uses the frozen pipeline from models/ and a training-only background distribution
with shap.LinearExplainer (values in log-odds).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.data import TARGET_COL, clean_data

matplotlib.use("Agg")

FEATURE_GROUPS: dict[str, list[str]] = {
    "Contract Type": [
        "Contract_Month-to-month",
        "Contract_One year",
        "Contract_Two year",
    ],
    "Tenure & Lifecycle": [
        "tenure",
        "tenure_group_0-12m",
        "tenure_group_13-24m",
        "tenure_group_25-48m",
        "tenure_group_49+m",
    ],
    "Internet & Services": [
        "InternetService_DSL",
        "InternetService_Fiber optic",
        "InternetService_No",
        "PhoneService_Yes",
        "MultipleLines_Yes",
        "OnlineSecurity_Yes",
        "OnlineBackup_Yes",
        "DeviceProtection_Yes",
        "TechSupport_Yes",
        "StreamingTV_Yes",
        "StreamingMovies_Yes",
        "num_services",
        "has_streaming",
        "has_protection_bundle",
    ],
    "Charges & Billing": [
        "MonthlyCharges",
        "TotalCharges",
        "avg_monthly_charge",
        "PaperlessBilling_Yes",
    ],
    "Payment & Risk Interaction": [
        "PaymentMethod_Bank transfer (automatic)",
        "PaymentMethod_Credit card (automatic)",
        "PaymentMethod_Electronic check",
        "PaymentMethod_Mailed check",
        "is_month_to_month_and_electronic_check",
    ],
    "Demographics": [
        "SeniorCitizen",
        "gender_Male",
        "Partner_Yes",
        "Dependents_Yes",
    ],
}


def transform_for_model(pipeline: Any, df: pd.DataFrame) -> np.ndarray:
    """Apply FeatureEngineer and ColumnTransformer steps before the classifier."""
    return pipeline[:-1].transform(df)


def get_post_transform_feature_names(pipeline: Any) -> list[str]:
    """Return exact feature names produced by the pipeline's preprocessor."""
    return [str(name) for name in pipeline.named_steps["preprocessor"].get_feature_names_out()]


def build_explainer(
    pipeline: Any,
    background_df: pd.DataFrame | None = None,
    train_path: str | Path = Path("data/processed/train.csv"),
) -> tuple[shap.LinearExplainer, list[str]]:
    """Build a deterministic shap.LinearExplainer from training-only background data."""
    if background_df is None:
        train_df = pd.read_csv(train_path)
        background_df = train_df.drop(columns=[TARGET_COL], errors="ignore")

    X_bg = transform_for_model(pipeline, background_df)
    feature_names = get_post_transform_feature_names(pipeline)
    masker = shap.maskers.Independent(X_bg, max_samples=len(X_bg))
    explainer = shap.LinearExplainer(
        pipeline.named_steps["classifier"],
        masker,
        feature_names=feature_names,
    )
    return explainer, feature_names


def explain_single_customer(
    customer_df: pd.DataFrame,
    pipeline: Any | None = None,
    explainer: shap.LinearExplainer | None = None,
    model_path: str | Path = Path("models/churn_pipeline.joblib"),
    train_path: str | Path = Path("data/processed/train.csv"),
    top_k: int = 5,
) -> dict[str, Any]:
    """Explain one customer's churn prediction and return the top_k SHAP drivers.

    Parameters
    ----------
    customer_df : pd.DataFrame
        Single-row DataFrame matching raw/cleaned customer input schema.
    pipeline : sklearn Pipeline, optional
        Pre-loaded pipeline; loaded from `model_path` if omitted.
    explainer : shap.LinearExplainer, optional
        Pre-built explainer; built from `train_path` if omitted.
    top_k : int, default=5
        Number of top drivers (ranked by |SHAP| in log-odds) to return.

    Returns
    -------
    dict with predicted_probability, base_value_log_odds, total_log_odds, and top_factors.
    """
    if pipeline is None:
        pipeline = joblib.load(model_path)
    if explainer is None:
        explainer, _ = build_explainer(pipeline, train_path=train_path)

    cleaned = clean_data(customer_df)
    if TARGET_COL in cleaned.columns:
        cleaned = cleaned.drop(columns=[TARGET_COL])

    X_trans = transform_for_model(pipeline, cleaned)
    pred_prob = float(pipeline.predict_proba(cleaned)[:, 1][0])
    explanation = explainer(X_trans)

    values = np.asarray(explanation.values[0], dtype=float)
    base_val = float(np.asarray(explanation.base_values).reshape(-1)[0])
    feature_names = list(explanation.feature_names)
    data_row = np.asarray(X_trans[0], dtype=float)

    order = np.argsort(np.abs(values))[::-1][:top_k]
    top_factors = []
    for idx in order:
        sv = float(values[idx])
        top_factors.append(
            {
                "feature": feature_names[idx],
                "shap_value": round(sv, 4),
                "magnitude": round(abs(sv), 4),
                "direction": "increases churn risk" if sv >= 0 else "decreases churn risk",
                "transformed_value": round(float(data_row[idx]), 4),
            }
        )

    return {
        "predicted_probability": round(pred_prob, 4),
        "base_value_log_odds": round(base_val, 4),
        "total_log_odds": round(float(base_val + values.sum()), 4),
        "units": "log-odds",
        "top_factors": top_factors,
    }


def _compute_grouped_importance(
    shap_values: np.ndarray,
    feature_names: list[str],
) -> list[dict[str, Any]]:
    """Aggregate SHAP values by related feature groups using Shapley additivity."""
    name_to_idx = {name: i for i, name in enumerate(feature_names)}
    assigned = {feat for cols in FEATURE_GROUPS.values() for feat in cols}
    if assigned != set(feature_names):
        missing = set(feature_names) - assigned
        extra = assigned - set(feature_names)
        raise ValueError(f"Feature group mismatch: missing={missing}, extra={extra}")

    mean_abs_individual = np.mean(np.abs(shap_values), axis=0)
    rows = []
    for group_name, cols in FEATURE_GROUPS.items():
        idxs = [name_to_idx[c] for c in cols]
        # Sum signed SHAP values per customer within the group first (respecting additivity)
        group_shap_per_customer = shap_values[:, idxs].sum(axis=1)
        mean_abs_grouped = float(np.mean(np.abs(group_shap_per_customer)))
        sum_member_mean_abs = float(mean_abs_individual[idxs].sum())
        rows.append(
            {
                "group": group_name,
                "mean_abs_grouped_shap": round(mean_abs_grouped, 4),
                "sum_of_member_mean_abs_shap": round(sum_member_mean_abs, 4),
                "n_features": len(cols),
                "members": cols,
            }
        )

    rows.sort(key=lambda r: r["mean_abs_grouped_shap"], reverse=True)
    return rows


def _save_beeswarm_plot(explanation: shap.Explanation, out_path: Path) -> Path:
    """Save global SHAP beeswarm plot (top 15 features, log-odds)."""
    plt.figure(figsize=(9.5, 6.2))
    shap.plots.beeswarm(explanation, max_display=15, show=False)
    plt.title("Global SHAP Summary (Top 15 Features, Log-Odds)")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close("all")
    return out_path


def _save_top15_bar_plot(
    feature_names: list[str],
    mean_abs_shap: np.ndarray,
    coefs: np.ndarray,
    out_path: Path,
) -> Path:
    """Save horizontal bar plot of top 15 features by mean |SHAP| colored by effect sign."""
    order = np.argsort(mean_abs_shap)[::-1][:15][::-1]
    names = [feature_names[i] for i in order]
    vals = [mean_abs_shap[i] for i in order]
    colors = ["#C44E52" if coefs[i] >= 0 else "#2E6F9E" for i in order]

    fig, ax = plt.subplots(figsize=(9.2, 5.8))
    bars = ax.barh(names, vals, color=colors)
    for bar, val in zip(bars, vals):
        ax.text(val + 0.008, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=8.5)

    ax.set_xlabel("Mean |SHAP value| (Log-Odds)")
    ax.set_title("Top 15 Churn Drivers by Mean |SHAP| (Red = Increases Risk, Blue = Decreases Risk)")
    ax.set_xlim(0, max(vals) * 1.15)
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    return out_path


def _save_grouped_bar_plot(grouped_rows: list[dict[str, Any]], out_path: Path) -> Path:
    """Save bar plot of grouped SHAP importance (mean |sum of group SHAP|)."""
    ordered = list(reversed(grouped_rows))
    labels = [f"{r['group']} ({r['n_features']})" for r in ordered]
    vals = [r["mean_abs_grouped_shap"] for r in ordered]

    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    bars = ax.barh(labels, vals, color="#4C72B0")
    for bar, val in zip(bars, vals):
        ax.text(val + 0.01, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=9)

    ax.set_xlabel("Mean |Sum of Group SHAP Values| (Log-Odds)")
    ax.set_title("Grouped Feature Importance (Additivity-Preserving Mean |Group SHAP|)")
    ax.set_xlim(0, max(vals) * 1.16)
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    return out_path


def _save_waterfall_plot(
    explanation_row: shap.Explanation,
    title: str,
    out_path: Path,
) -> Path:
    """Save a SHAP waterfall plot for one test customer."""
    plt.figure(figsize=(9.5, 5.5))
    shap.plots.waterfall(explanation_row, max_display=12, show=False)
    plt.title(title, fontsize=11)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close("all")
    return out_path


def run_explainability(
    train_path: str | Path = Path("data/processed/train.csv"),
    test_path: str | Path = Path("data/processed/test.csv"),
    models_dir: str | Path = Path("models"),
    reports_dir: str | Path = Path("reports"),
) -> dict[str, Any]:
    """Run global + local SHAP analysis using frozen pipeline and save plots/summary."""
    models_path = Path(models_dir)
    reports_path = Path(reports_dir)
    figures_dir = reports_path / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    pipeline = joblib.load(models_path / "churn_pipeline.joblib")
    with (models_path / "model_metadata.json").open("r", encoding="utf-8") as f:
        metadata = json.load(f)
    chosen_threshold = float(metadata["chosen_threshold"])

    train_df = pd.read_csv(train_path)
    X_train = train_df.drop(columns=[TARGET_COL])

    test_df = pd.read_csv(test_path)
    X_test = test_df.drop(columns=[TARGET_COL])
    y_test = test_df[TARGET_COL].to_numpy(dtype=int)

    explainer, feature_names = build_explainer(pipeline, background_df=X_train)
    X_test_trans = transform_for_model(pipeline, X_test)
    test_probs = pipeline.predict_proba(X_test)[:, 1]
    test_explanation = explainer(X_test_trans)

    shap_vals = np.asarray(test_explanation.values, dtype=float)
    base_val = float(np.asarray(test_explanation.base_values).reshape(-1)[0])
    coefs = np.asarray(pipeline.named_steps["classifier"].coef_[0], dtype=float)
    mean_abs = np.mean(np.abs(shap_vals), axis=0)
    mean_signed = np.mean(shap_vals, axis=0)
    std_shap = np.std(shap_vals, axis=0)

    # Identify StandardScaler scales so standardized binary features (like has_streaming)
    # clearly document per-SD vs per-0/1-unit log-odds coefficients.
    preprocessor = pipeline.named_steps["preprocessor"]
    num_cols = list(preprocessor.transformers_[0][2])
    num_scales = preprocessor.named_transformers_["num"].named_steps["scaler"].scale_
    num_scale_map = {col: float(sc) for col, sc in zip(num_cols, num_scales)}

    ranked_indices = np.argsort(mean_abs)[::-1]
    all_ranked = []
    for idx in ranked_indices:
        fname = feature_names[idx]
        coef_val = float(coefs[idx])
        is_scaled = fname in num_scale_map
        raw_unit_coef = coef_val / num_scale_map[fname] if is_scaled else coef_val
        all_ranked.append(
            {
                "feature": fname,
                "feature_scaling": "StandardScaler (per 1 SD)" if is_scaled else "OneHot (0/1 unit)",
                "mean_abs_shap": round(float(mean_abs[idx]), 4),
                "mean_shap": round(float(mean_signed[idx]), 4),
                "std_shap": round(float(std_shap[idx]), 4),
                "lr_coefficient_log_odds": round(coef_val, 4),
                "raw_unit_coef_log_odds": round(float(raw_unit_coef), 4),
                "effect_direction": "increases churn risk" if coef_val >= 0 else "decreases churn risk",
            }
        )

    grouped_rows = _compute_grouped_importance(shap_vals, feature_names)

    # Select 3 representative test customers: high-risk, low-risk, and near threshold (0.33)
    high_idx = int(np.argmax(test_probs))
    low_idx = int(np.argmin(test_probs))
    border_idx = int(np.argmin(np.abs(test_probs - chosen_threshold)))

    sample_specs = [
        ("high_risk", high_idx, "High-Risk Customer", figures_dir / "shap_waterfall_high_risk.png"),
        ("low_risk", low_idx, "Low-Risk Customer", figures_dir / "shap_waterfall_low_risk.png"),
        (
            "near_threshold",
            border_idx,
            f"Borderline Customer (Near {chosen_threshold:.2f} Threshold)",
            figures_dir / "shap_waterfall_borderline.png",
        ),
    ]

    beeswarm_path = _save_beeswarm_plot(test_explanation, figures_dir / "shap_summary_beeswarm.png")
    top15_bar_path = _save_top15_bar_plot(
        feature_names,
        mean_abs,
        coefs,
        figures_dir / "shap_top15_bar.png",
    )
    grouped_bar_path = _save_grouped_bar_plot(grouped_rows, figures_dir / "shap_grouped_importance.png")

    sample_customers: dict[str, Any] = {}
    waterfall_paths: dict[str, str] = {}
    for key, idx, label, out_file in sample_specs:
        prob = float(test_probs[idx])
        true_lbl = int(y_test[idx])
        title = f"{label} (Test #{idx}: Pred Prob = {prob:.3f}, True Churn = {true_lbl})"
        _save_waterfall_plot(test_explanation[idx], title, out_file)
        waterfall_paths[key] = str(out_file)

        single_exp = explain_single_customer(
            X_test.iloc[[idx]],
            pipeline=pipeline,
            explainer=explainer,
            top_k=5,
        )
        raw_profile = X_test.iloc[idx].to_dict()
        sample_customers[key] = {
            "test_index": idx,
            "true_churn": true_lbl,
            "predicted_probability": single_exp["predicted_probability"],
            "base_value_log_odds": single_exp["base_value_log_odds"],
            "total_log_odds": single_exp["total_log_odds"],
            "top_5_factors": single_exp["top_factors"],
            "raw_profile": raw_profile,
        }

    summary = {
        "explainer": "shap.LinearExplainer",
        "units": "log-odds",
        "background_source": "data/processed/train.csv",
        "background_rows": int(len(X_train)),
        "explained_source": "data/processed/test.csv",
        "explained_rows": int(len(X_test)),
        "base_value_log_odds": round(base_val, 4),
        "chosen_threshold": chosen_threshold,
        "top_15_features": all_ranked[:15],
        "all_features_ranked": all_ranked,
        "grouped_importance": grouped_rows,
        "sample_customers": sample_customers,
        "figures": {
            "shap_summary_beeswarm": str(beeswarm_path),
            "shap_top15_bar": str(top15_bar_path),
            "shap_grouped_importance": str(grouped_bar_path),
            **waterfall_paths,
        },
    }

    with (reports_path / "shap_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    res = run_explainability()
    print("=== SHAP Explainability Complete ===")
    print(f"Base value (log-odds): {res['base_value_log_odds']:.4f}")
    print("\nTop 10 Features (mean |SHAP| in log-odds):")
    for row in res["top_15_features"][:10]:
        print(
            f"  {row['feature']:38s} | mean|SHAP|={row['mean_abs_shap']:.4f} "
            f"| coef={row['lr_coefficient_log_odds']:+.4f} ({row['effect_direction']})"
        )
    print("\nGrouped Importance (mean |sum of group SHAP| in log-odds):")
    for g in res["grouped_importance"]:
        print(f"  {g['group']:28s} | grouped={g['mean_abs_grouped_shap']:.4f} (n={g['n_features']})")
    print("\nSample Test Customers:")
    for key, info in res["sample_customers"].items():
        print(
            f"  {key:15s} | idx={info['test_index']} | true={info['true_churn']} "
            f"| pred_prob={info['predicted_probability']:.4f} | top1={info['top_5_factors'][0]['feature']} "
            f"({info['top_5_factors'][0]['shap_value']:+.4f})"
        )
