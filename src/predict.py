"""Single-customer churn risk prediction using the frozen training pipeline."""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.data import INTERNET_ADDON_COLS, SEED, TARGET_COL, clean_data

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "churn_pipeline.joblib"
DEFAULT_METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"

ELEVATED_CUTOFF = 0.70

ALLOWED_CATEGORICAL_VALUES: dict[str, set[str]] = {
    "gender": {"Male", "Female"},
    "Partner": {"Yes", "No"},
    "Dependents": {"Yes", "No"},
    "PhoneService": {"Yes", "No"},
    "MultipleLines": {"Yes", "No", "No phone service"},
    "InternetService": {"DSL", "Fiber optic", "No"},
    "OnlineSecurity": {"Yes", "No", "No internet service"},
    "OnlineBackup": {"Yes", "No", "No internet service"},
    "DeviceProtection": {"Yes", "No", "No internet service"},
    "TechSupport": {"Yes", "No", "No internet service"},
    "StreamingTV": {"Yes", "No", "No internet service"},
    "StreamingMovies": {"Yes", "No", "No internet service"},
    "Contract": {"Month-to-month", "One year", "Two year"},
    "PaperlessBilling": {"Yes", "No"},
    "PaymentMethod": {
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    },
}

REQUIRED_INPUT_FIELDS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
]


@lru_cache(maxsize=2)
def load_model_artifacts(
    model_path: str = str(DEFAULT_MODEL_PATH),
    metadata_path: str = str(DEFAULT_METADATA_PATH),
) -> tuple[Any, float, dict[str, Any]]:
    """Load and cache the saved sklearn Pipeline and chosen decision threshold."""
    pipeline = joblib.load(model_path)
    with Path(metadata_path).open("r", encoding="utf-8") as f:
        metadata = json.load(f)
    threshold = float(metadata["chosen_threshold"])
    return pipeline, threshold, metadata


def assign_risk_band(risk_score: float, threshold: float = 0.33) -> str:
    """Map a model risk score into Low / Elevated / High bands anchored at the threshold."""
    if risk_score < threshold:
        return "Low"
    if risk_score < ELEVATED_CUTOFF:
        return "Elevated"
    return "High"


def _parse_non_negative_float(value: Any, field_name: str) -> float:
    """Validate and convert a numeric field to a finite non-negative float."""
    if isinstance(value, bool) or value is None or (isinstance(value, str) and value.strip() == ""):
        raise ValueError(f"'{field_name}' must be a valid non-negative number.")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"'{field_name}' must be numeric, got {value!r}.") from exc
    if not math.isfinite(num) or num < 0:
        raise ValueError(f"'{field_name}' must be a finite number >= 0, got {value!r}.")
    return num


def validate_and_prepare_input(raw_input_dict: dict[str, Any]) -> pd.DataFrame:
    """Validate one raw customer dict, enforce domain consistency, and apply clean_data."""
    if not isinstance(raw_input_dict, dict):
        raise ValueError("Customer input must be a dictionary.")

    missing = [field for field in REQUIRED_INPUT_FIELDS if field not in raw_input_dict]
    if missing:
        raise ValueError(f"Missing required customer fields: {', '.join(missing)}")

    record = dict(raw_input_dict)

    # Validate SeniorCitizen (0 or 1)
    sc_val = record["SeniorCitizen"]
    if isinstance(sc_val, bool):
        sc_int = int(sc_val)
    else:
        try:
            sc_float = float(sc_val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"'SeniorCitizen' must be 0 or 1, got {sc_val!r}.") from exc
        if sc_float not in (0.0, 1.0):
            raise ValueError(f"'SeniorCitizen' must be 0 or 1, got {sc_val!r}.")
        sc_int = int(sc_float)
    record["SeniorCitizen"] = sc_int

    # Validate tenure and charges
    tenure_val = _parse_non_negative_float(record["tenure"], "tenure")
    if not float(tenure_val).is_integer():
        raise ValueError(f"'tenure' must be a whole number of months >= 0, got {record['tenure']!r}.")
    record["tenure"] = int(tenure_val)
    record["MonthlyCharges"] = _parse_non_negative_float(record["MonthlyCharges"], "MonthlyCharges")

    raw_tc = record.get("TotalCharges", None)
    if record["tenure"] == 0 and (
        raw_tc is None or (isinstance(raw_tc, str) and raw_tc.strip() == "") or (isinstance(raw_tc, float) and math.isnan(raw_tc))
    ):
        record["TotalCharges"] = 0.0
    else:
        record["TotalCharges"] = _parse_non_negative_float(raw_tc, "TotalCharges")

    # Validate categorical fields
    for col, allowed in ALLOWED_CATEGORICAL_VALUES.items():
        val = str(record[col]).strip()
        if val not in allowed:
            raise ValueError(f"Invalid value for '{col}': {val!r}. Allowed: {sorted(allowed)}")
        record[col] = val

    # Logical consistency enforcement
    if record["InternetService"] == "No":
        for addon in INTERNET_ADDON_COLS:
            record[addon] = "No"
    if record["PhoneService"] == "No":
        record["MultipleLines"] = "No"

    # Reuse stateless deterministic cleaner from src.data
    raw_df = pd.DataFrame([record])
    cleaned_df = clean_data(raw_df)
    if TARGET_COL in cleaned_df.columns:
        cleaned_df = cleaned_df.drop(columns=[TARGET_COL])
    return cleaned_df


def predict_one(
    raw_input_dict: dict[str, Any],
    pipeline: Any | None = None,
    threshold: float | None = None,
) -> dict[str, Any]:
    """Score one customer using the frozen pipeline (including FeatureEngineer) and threshold.

    Returns a risk score (class-weighted model output, not a calibrated probability),
    whether the customer is flagged (`risk_score >= threshold`), and the risk band.
    """
    if pipeline is None or threshold is None:
        loaded_pipe, loaded_thresh, _ = load_model_artifacts()
        pipeline = loaded_pipe if pipeline is None else pipeline
        threshold = loaded_thresh if threshold is None else threshold

    prepared_df = validate_and_prepare_input(raw_input_dict)
    raw_score = float(pipeline.predict_proba(prepared_df)[:, 1][0])
    risk_score = round(raw_score, 4)
    flagged = bool(raw_score >= threshold)
    band = assign_risk_band(raw_score, threshold=threshold)

    return {
        "risk_score": risk_score,
        "threshold": round(float(threshold), 4),
        "flagged": flagged,
        "band": band,
        "normalized_input": prepared_df.iloc[0].to_dict(),
    }


def compute_train_oof_risk_bands(
    train_path: str | Path = PROJECT_ROOT / "data" / "processed" / "train.csv",
    output_path: str | Path = PROJECT_ROOT / "reports" / "oof_risk_bands.json",
) -> dict[str, Any]:
    """Compute customer share and observed churn rate per risk band on TRAIN OOF only."""
    pipeline, threshold, _ = load_model_artifacts()
    train_df = pd.read_csv(train_path)
    X_train = train_df.drop(columns=[TARGET_COL])
    y_train = train_df[TARGET_COL].to_numpy(dtype=int)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_scores = cross_val_predict(
        clone(pipeline),
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]

    bands = np.array([assign_risk_band(float(s), threshold=threshold) for s in oof_scores])
    total_n = len(y_train)
    band_specs = [
        ("Low", f"< {threshold:.2f}"),
        ("Elevated", f"{threshold:.2f} - {ELEVATED_CUTOFF:.2f}"),
        ("High", f">= {ELEVATED_CUTOFF:.2f}"),
    ]

    rows = []
    for band_name, rule in band_specs:
        mask = bands == band_name
        count = int(mask.sum())
        churned = int(y_train[mask].sum())
        rows.append(
            {
                "band": band_name,
                "score_range": rule,
                "customer_count": count,
                "share_of_customers": round(count / total_n, 4),
                "observed_churn_count": churned,
                "observed_churn_rate": round(float(y_train[mask].mean()) if count > 0 else 0.0, 4),
            }
        )

    payload = {
        "source": "data/processed/train.csv (5-fold OOF predictions only; test set untouched)",
        "train_rows": int(total_n),
        "threshold": threshold,
        "elevated_cutoff": ELEVATED_CUTOFF,
        "bands": rows,
    }

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


if __name__ == "__main__":
    band_report = compute_train_oof_risk_bands()
    print("=== Train OOF Risk Band Distribution ===")
    for row in band_report["bands"]:
        print(
            f"  {row['band']:8s} ({row['score_range']:12s}) | n={row['customer_count']:4d} "
            f"({row['share_of_customers']*100:5.2f}%) | observed churn={row['observed_churn_rate']*100:5.2f}%"
        )
