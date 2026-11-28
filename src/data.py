"""Data loading, deterministic cleaning, stratified splitting, and preprocessing."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
TARGET_COL = "Churn"
ID_COL = "customerID"

NUMERIC_FEATURES = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]

CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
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
]

INTERNET_ADDON_COLS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]


def load_raw_data(filepath: str | Path) -> pd.DataFrame:
    """Load the raw Telco Customer Churn CSV file."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")
    return pd.read_csv(path)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Apply stateless, row-level cleaning with zero cross-row data leakage.

    Steps:
    1. Strip leading/trailing whitespace from string/object columns.
    2. Drop customerID if present.
    3. Convert TotalCharges to numeric; set TotalCharges = 0.0 when NaN and tenure == 0
       (brand-new customers not yet billed). Any remaining NaNs are imputed later
       inside the sklearn Pipeline using only training-fold statistics.
    4. Standardize redundant service-specific 'No internet service' and
       'No phone service' categories to 'No'.
    5. Encode target column Churn ('Yes'/'No' -> 1/0) when present.
    """
    cleaned = df.copy()

    for col in cleaned.select_dtypes(include=["object", "string"]).columns:
        cleaned[col] = cleaned[col].astype(str).str.strip()

    if ID_COL in cleaned.columns:
        cleaned = cleaned.drop(columns=[ID_COL])

    cleaned["tenure"] = pd.to_numeric(cleaned["tenure"], errors="coerce")
    cleaned["MonthlyCharges"] = pd.to_numeric(cleaned["MonthlyCharges"], errors="coerce")
    cleaned["SeniorCitizen"] = pd.to_numeric(cleaned["SeniorCitizen"], errors="coerce")
    cleaned["TotalCharges"] = pd.to_numeric(cleaned["TotalCharges"], errors="coerce")

    new_customer_mask = cleaned["TotalCharges"].isna() & (cleaned["tenure"] == 0)
    cleaned.loc[new_customer_mask, "TotalCharges"] = 0.0

    for col in INTERNET_ADDON_COLS:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].replace({"No internet service": "No"})

    if "MultipleLines" in cleaned.columns:
        cleaned["MultipleLines"] = cleaned["MultipleLines"].replace({"No phone service": "No"})

    if TARGET_COL in cleaned.columns:
        if cleaned[TARGET_COL].dtype == object or pd.api.types.is_string_dtype(cleaned[TARGET_COL]):
            cleaned[TARGET_COL] = cleaned[TARGET_COL].map({"No": 0, "Yes": 1})
        cleaned[TARGET_COL] = cleaned[TARGET_COL].astype(int)

    return cleaned


def split_data(
    df: pd.DataFrame,
    target_col: str = TARGET_COL,
    test_size: float = 0.2,
    random_state: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform stratified train/test split prior to any stateful preprocessing."""
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )


def build_preprocessor(
    numeric_features: Iterable[str] | None = None,
    categorical_features: Iterable[str] | None = None,
) -> ColumnTransformer:
    """Build an unfitted ColumnTransformer for numeric and categorical features."""
    num_cols = list(numeric_features) if numeric_features is not None else list(NUMERIC_FEATURES)
    cat_cols = list(categorical_features) if categorical_features is not None else list(CATEGORICAL_FEATURES)

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    drop="if_binary",
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, num_cols),
            ("cat", categorical_pipeline, cat_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def save_processed_splits(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    output_dir: str | Path,
) -> tuple[Path, Path]:
    """Persist cleaned, unscaled train and test splits to CSV for reproducibility."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    train_df = X_train.copy()
    train_df[TARGET_COL] = y_train
    test_df = X_test.copy()
    test_df[TARGET_COL] = y_test

    train_path = out / "train.csv"
    test_path = out / "test.csv"
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    return train_path, test_path


def run_data_prep(
    raw_path: str | Path = Path("data/raw/telco_churn.csv"),
    processed_dir: str | Path = Path("data/processed"),
) -> dict[str, object]:
    """Load, clean, split, save processed splits, and verify preprocessor fitting."""
    raw_df = load_raw_data(raw_path)
    cleaned_df = clean_data(raw_df)
    X_train, X_test, y_train, y_test = split_data(cleaned_df)
    train_path, test_path = save_processed_splits(X_train, X_test, y_train, y_test, processed_dir)

    preprocessor = build_preprocessor()
    X_train_transformed = preprocessor.fit_transform(X_train)
    X_test_transformed = preprocessor.transform(X_test)

    return {
        "raw_shape": raw_df.shape,
        "cleaned_shape": cleaned_df.shape,
        "train_shape": X_train.shape,
        "test_shape": X_test.shape,
        "train_churn_rate": float(y_train.mean()),
        "test_churn_rate": float(y_test.mean()),
        "transformed_train_shape": X_train_transformed.shape,
        "transformed_test_shape": X_test_transformed.shape,
        "feature_names_out": list(preprocessor.get_feature_names_out()),
        "remaining_nulls": int(cleaned_df.isna().sum().sum()),
        "train_path": str(train_path),
        "test_path": str(test_path),
    }


if __name__ == "__main__":
    summary = run_data_prep()
    for key, value in summary.items():
        print(f"{key}: {value}")
