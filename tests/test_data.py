"""Unit tests for data cleaning and stratified splitting."""

from __future__ import annotations

import pandas as pd

from src.data import clean_data, split_data


def _sample_raw_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "customerID": "0001-AAA",
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 0,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "DSL",
                "OnlineSecurity": "Yes",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Two year",
                "PaperlessBilling": "No",
                "PaymentMethod": "Mailed check",
                "MonthlyCharges": 50.0,
                "TotalCharges": "   ",
                "Churn": "No",
            },
            {
                "customerID": "0002-BBB",
                "gender": "Male",
                "SeniorCitizen": 1,
                "Partner": "No",
                "Dependents": "No",
                "tenure": 5,
                "PhoneService": "No",
                "MultipleLines": "No phone service",
                "InternetService": "No",
                "OnlineSecurity": "No internet service",
                "OnlineBackup": "No internet service",
                "DeviceProtection": "No internet service",
                "TechSupport": "No internet service",
                "StreamingTV": "No internet service",
                "StreamingMovies": "No internet service",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 20.0,
                "TotalCharges": "100.5",
                "Churn": "Yes",
            },
        ]
    )


def test_clean_data_handles_blank_total_charges_and_standardizes_categories() -> None:
    """Blank TotalCharges with tenure=0 becomes 0.0, customerID is dropped, and categories normalize."""
    cleaned = clean_data(_sample_raw_df())

    assert "customerID" not in cleaned.columns
    assert pd.api.types.is_numeric_dtype(cleaned["TotalCharges"])
    assert cleaned.loc[0, "TotalCharges"] == 0.0
    assert cleaned.loc[1, "TotalCharges"] == 100.5
    assert cleaned.loc[1, "MultipleLines"] == "No"
    assert cleaned.loc[1, "OnlineSecurity"] == "No"
    assert cleaned.loc[1, "StreamingMovies"] == "No"
    assert list(cleaned["Churn"]) == [0, 1]


def test_split_data_stratified_and_disjoint() -> None:
    """Train/test split preserves target proportion and produces disjoint splits."""
    base = _sample_raw_df()
    # Replicate to have enough rows for stratified 80/20 split
    df = clean_data(pd.concat([base] * 10, ignore_index=True))
    X_train, X_test, y_train, y_test = split_data(df, test_size=0.2, random_state=42)

    assert len(X_train) == 16
    assert len(X_test) == 4
    assert abs(y_train.mean() - y_test.mean()) < 1e-9
    assert set(X_train.index).isdisjoint(set(X_test.index))
