"""Unit tests for single-customer prediction, domain consistency, and validation."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import pytest

from src.predict import DEFAULT_MODEL_PATH, predict_one


def _base_customer() -> dict[str, object]:
    return {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 95.0,
        "TotalCharges": 1140.0,
    }


def test_predict_one_output_keys_and_range() -> None:
    """predict_one returns expected keys, valid score range [0, 1], and consistent band/flag."""
    res = predict_one(_base_customer())

    assert {"risk_score", "threshold", "flagged", "band", "normalized_input"}.issubset(res.keys())
    assert 0.0 <= res["risk_score"] <= 1.0
    assert res["threshold"] == 0.33
    assert isinstance(res["flagged"], bool)
    assert res["band"] in {"Low", "Elevated", "High"}
    assert res["flagged"] == (res["risk_score"] >= res["threshold"])


def test_predict_one_internet_no_consistency_rule() -> None:
    """When InternetService='No', all 6 internet add-ons are forced to 'No'."""
    customer = _base_customer()
    customer["InternetService"] = "No"
    customer["StreamingTV"] = "Yes"
    customer["StreamingMovies"] = "Yes"
    customer["OnlineSecurity"] = "Yes"
    customer["TechSupport"] = "Yes"
    customer["MonthlyCharges"] = 20.0
    customer["TotalCharges"] = 240.0

    res = predict_one(customer)
    norm = res["normalized_input"]
    for addon in (
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
    ):
        assert norm[addon] == "No"


def test_predict_one_handles_tenure_zero() -> None:
    """tenure=0 with blank/None TotalCharges defaults cleanly to TotalCharges=0.0."""
    customer = _base_customer()
    customer["tenure"] = 0
    customer["TotalCharges"] = ""

    res = predict_one(customer)
    assert res["normalized_input"]["TotalCharges"] == 0.0
    assert 0.0 <= res["risk_score"] <= 1.0


@pytest.mark.parametrize(
    "mutator",
    [
        lambda c: c.update({"tenure": -1}),
        lambda c: c.update({"Contract": "Three year"}),
        lambda c: c.pop("MonthlyCharges"),
        lambda c: c.update({"TotalCharges": "not-a-number"}),
    ],
)
def test_predict_one_rejects_invalid_input(mutator) -> None:
    """Invalid values or missing required fields raise ValueError."""
    customer = _base_customer()
    mutator(customer)
    with pytest.raises(ValueError):
        predict_one(customer)


def test_pipeline_handles_unseen_category_in_predict_proba() -> None:
    """FeatureEngineer + saved ColumnTransformer/pipeline handles unseen categories cleanly."""
    pipeline = joblib.load(DEFAULT_MODEL_PATH)
    row = _base_customer()
    row["Contract"] = "Quarterly"
    row["PaymentMethod"] = "Wire transfer"
    df = pd.DataFrame([row])

    probs = pipeline.predict_proba(df)
    assert probs.shape == (1, 2)
    assert np.all(np.isfinite(probs))
    assert np.isclose(probs.sum(), 1.0)
    assert 0.0 <= float(probs[0, 1]) <= 1.0
