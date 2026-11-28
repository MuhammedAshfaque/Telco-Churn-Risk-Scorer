"""Stateless feature engineering transformer and CV ablation comparison."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.data import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    SEED,
    TARGET_COL,
    build_preprocessor,
)

SERVICE_BINARY_COLS = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

PROTECTION_COLS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
]

ENGINEERED_NUMERIC_FEATURES = [
    "num_services",
    "avg_monthly_charge",
    "has_streaming",
    "has_protection_bundle",
    "is_month_to_month_and_electronic_check",
]

ENGINEERED_CATEGORICAL_FEATURES = ["tenure_group"]

TENURE_BINS = [-1, 12, 24, 48, np.inf]
TENURE_LABELS = ["0-12m", "13-24m", "25-48m", "49+m"]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-grounded, row-wise features without cross-row leakage.

    Engineered features:
    - tenure_group: Lifecycle bucket ('0-12m', '13-24m', '25-48m', '49+m') capturing
      steep early-tenure churn drop-off.
    - num_services: Count of subscribed services (8 binary services + active internet)
      measuring switching cost / product stickiness.
    - avg_monthly_charge: Historical TotalCharges / tenure when tenure > 0; falls back
      to MonthlyCharges when tenure == 0 to avoid division by zero.
    - has_streaming: 1 if StreamingTV or StreamingMovies is 'Yes', else 0.
    - has_protection_bundle: 1 if customer has >= 2 protection/security add-ons among
      OnlineSecurity, OnlineBackup, DeviceProtection, and TechSupport.
    - is_month_to_month_and_electronic_check: High-risk interaction flag for customers
      combining Month-to-month contract with Electronic check payment.
    """
    out = df.copy()

    out["tenure_group"] = pd.cut(
        out["tenure"],
        bins=TENURE_BINS,
        labels=TENURE_LABELS,
    ).astype(str)

    binary_service_count = out[SERVICE_BINARY_COLS].eq("Yes").sum(axis=1)
    has_internet = (out["InternetService"] != "No").astype(int)
    out["num_services"] = (binary_service_count + has_internet).astype(int)

    out["avg_monthly_charge"] = np.where(
        out["tenure"] > 0,
        out["TotalCharges"] / out["tenure"],
        out["MonthlyCharges"],
    ).astype(float)

    out["has_streaming"] = (
        (out["StreamingTV"] == "Yes") | (out["StreamingMovies"] == "Yes")
    ).astype(int)

    out["has_protection_bundle"] = (
        out[PROTECTION_COLS].eq("Yes").sum(axis=1) >= 2
    ).astype(int)

    out["is_month_to_month_and_electronic_check"] = (
        (out["Contract"] == "Month-to-month")
        & (out["PaymentMethod"] == "Electronic check")
    ).astype(int)

    return out


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Stateless sklearn-compatible transformer applying `engineer_features`."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "FeatureEngineer":
        """Stateless fit; records input feature names if available."""
        self.feature_names_in_ = np.asarray(list(X.columns), dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply row-wise feature engineering to a DataFrame."""
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=self.feature_names_in_)
        return engineer_features(X)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        """Return output column names after feature engineering."""
        base = list(input_features) if input_features is not None else list(self.feature_names_in_)
        extra = [
            col
            for col in ENGINEERED_CATEGORICAL_FEATURES + ENGINEERED_NUMERIC_FEATURES
            if col not in base
        ]
        return np.asarray(base + extra, dtype=object)


def build_feature_preprocessor(use_engineered: bool = True) -> ColumnTransformer:
    """Build an unfitted ColumnTransformer for base or base + engineered features."""
    num_cols = list(NUMERIC_FEATURES)
    cat_cols = list(CATEGORICAL_FEATURES)
    if use_engineered:
        num_cols = num_cols + list(ENGINEERED_NUMERIC_FEATURES)
        cat_cols = cat_cols + list(ENGINEERED_CATEGORICAL_FEATURES)
    return build_preprocessor(numeric_features=num_cols, categorical_features=cat_cols)


def _get_comparison_models(scale_pos_weight: float) -> dict[str, Any]:
    """Instantiate baseline and tree models with fixed random seed for ablation."""
    return {
        "LogisticRegression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=SEED,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=SEED,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=SEED,
            n_jobs=-1,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            scale_pos_weight=scale_pos_weight,
            random_state=SEED,
            n_jobs=-1,
            verbose=-1,
        ),
    }


def compare_feature_sets_cv(
    train_path: str | Path = Path("data/processed/train.csv"),
    output_path: str | Path = Path("reports/feature_engineering_cv.json"),
) -> dict[str, Any]:
    """Compare 5-fold stratified CV performance with vs. without engineered features.

    Evaluated strictly on the training split (never touches the test set).
    """
    train_df = pd.read_csv(train_path)
    X_train = train_df.drop(columns=[TARGET_COL])
    y_train = train_df[TARGET_COL]

    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())
    scale_pos_weight = n_neg / n_pos

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scoring = {
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
        "f1": "f1",
        "recall": "recall",
        "precision": "precision",
        "accuracy": "accuracy",
    }

    models = _get_comparison_models(scale_pos_weight)
    results: dict[str, dict[str, Any]] = {}

    for model_name, estimator in models.items():
        results[model_name] = {}
        for variant, use_eng in [("without_engineered", False), ("with_engineered", True)]:
            steps = []
            if use_eng:
                steps.append(("features", FeatureEngineer()))
            steps.append(("preprocessor", build_feature_preprocessor(use_engineered=use_eng)))
            steps.append(("classifier", estimator))

            pipe = Pipeline(steps=steps)
            cv_scores = cross_validate(
                pipe,
                X_train,
                y_train,
                cv=cv,
                scoring=scoring,
                n_jobs=1,
            )

            variant_metrics = {}
            for metric_name in scoring:
                vals = cv_scores[f"test_{metric_name}"]
                variant_metrics[metric_name] = {
                    "mean": round(float(np.mean(vals)), 4),
                    "std": round(float(np.std(vals)), 4),
                }
            results[model_name][variant] = variant_metrics

        deltas = {}
        for metric_name in scoring:
            with_val = results[model_name]["with_engineered"][metric_name]["mean"]
            without_val = results[model_name]["without_engineered"][metric_name]["mean"]
            deltas[metric_name] = round(with_val - without_val, 4)
        results[model_name]["delta_with_minus_without"] = deltas

    payload = {
        "cv_folds": 5,
        "train_rows": int(len(X_train)),
        "engineered_features": ENGINEERED_CATEGORICAL_FEATURES + ENGINEERED_NUMERIC_FEATURES,
        "models": results,
    }

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    return payload


if __name__ == "__main__":
    report = compare_feature_sets_cv()
    print(f"5-fold Stratified CV on training set ({report['train_rows']} rows):")
    for model_name, data in report["models"].items():
        print(f"\n=== {model_name} ===")
        for variant in ("without_engineered", "with_engineered"):
            m = data[variant]
            print(
                f"  {variant:18s} | ROC-AUC: {m['roc_auc']['mean']:.4f} (+/-{m['roc_auc']['std']:.4f}) "
                f"| PR-AUC: {m['pr_auc']['mean']:.4f} (+/-{m['pr_auc']['std']:.4f}) "
                f"| F1: {m['f1']['mean']:.4f} | Recall: {m['recall']['mean']:.4f}"
            )
        d = data["delta_with_minus_without"]
        print(
            f"  {'delta':18s} | ROC-AUC: {d['roc_auc']:+.4f} "
            f"| PR-AUC: {d['pr_auc']:+.4f} | F1: {d['f1']:+.4f} | Recall: {d['recall']:+.4f}"
        )
